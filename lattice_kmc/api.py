r"""
The user-facing functions: simulate_binary(_generator) and simulate_occupancy(_generator), which choose and run
the algorithms of binary.py and occupancy.py, and conveniences for writing rate functions (get_neighbors,
bin_to_spin). The automatic choice of method=None (or a collection of methods) is here: the estimates of each
algorithm's cost, and the driver that switches between algorithms during a run (see "engine switching").

"""
import math
import operator
import os
import time
import warnings
from itertools import product as itprod
from types import SimpleNamespace
from typing import Any, Callable, Optional
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
import numba as nb

from . import simdata as sd
from ._common import (_console, _FlipRecord, Rate, RateLike, _as_rate, _is_jitted, _row_tuple, _unravel_tuple, _Drive,
					  _bind_params, _unbind)
from .binary import (tabulate_rates, _num_relevant_sites, _validate_rate_table, _sample_rates, _check_rate_table,
					 _bkl_generator, _queue_generator, _rejection_generator as _binary_rejection_generator,
					 _rejection_loop as _binary_rejection_loop, _no_flip,
					 _AUTO_BKL_MAX_K, _TABLE_COST_PER_CONFIG, _QUEUE_COST_PER_RATE)
from .occupancy import (STATISTICS, _INT32_MAX, hop_directions, _Model, _validate_max_rates, _site_bound, _positive_bound,
						_check_degrees, _python_generator, _rejection_generator, _numba_rejection_generator,
						_numba_rejection_free_generator, _rejection_loop as _occupancy_rejection_loop,
						_rejection_free_loop, _make_stencils, _no_hop, _no_site_rate, _m_bool)


# ---- method and engine names ---- #
_ENGINES = ('auto', 'python', 'numba')
_BINARY_METHODS = (None, 'rejection_free', 'bkl', 'queue', 'gillespie_tree', 'rejection')
_OCCUPANCY_METHODS = (None, 'rejection_free', 'gillespie_tree', 'rejection', 'bkl', 'queue')
_TREE_COST_PER_RATE = 0.12e-6		# compiled Gillespie tree: seconds per flip, per rate recomputed (K per flip)

# The automatic choice of method=None between rejection and the rejection-free algorithms, when every rate has a bound.
# Costs in seconds, measured on an Intel Core Ultra 5 226V with numba 0.65: other machines differ by up to a factor of
# about 2, which only matters for runs whose total cost is close to a compile time (a wrong choice costs at most that).
_COMPILE_TIME = {'binary rejection': 0.4, 'occupancy rejection': 1.0, 'gillespie_tree': 1.15}
_PROPOSAL_COST = {('binary', 'python'): (3e-6, 0.), ('binary', 'numba'): (60e-9, 40e-9),	# rejection: per proposal,
				  ('occupancy', 'python'): (5e-6, 0.), ('occupancy', 'numba'): (60e-9, 70e-9)}	# and per accepted one
_TREE_MOVE_COST = {'python': (25e-6, 2.4e-6), 'numba': (0.26e-6, 0.01e-6)}	# occupancy tree: per move, per rate recomputed
_BKL_FLIP_COST = 0.13e-6
_LOW_ACCEPTANCE = 0.02		# an explicit method='rejection' warns below this sampled acceptance (check_rates)

def _proposal_cost(kind, engine, acceptance):
	r"""Seconds per proposal of rejection (kind 'binary' or 'occupancy'), at an acceptance (accepted moves cost more)."""
	per_proposal, per_move = _PROPOSAL_COST[kind, engine]
	return per_proposal + acceptance*per_move

def _compiled_with(dispatcher, funs, rate_funs):
	r"""
	Whether a compiled loop (numba dispatcher) has been compiled in this process for these function arguments (rate
	functions unbound from their parameters) and for the types of the parameters of rate_funs, the loop's rate
	functions in its order (see "rate function parameters" in _common.py).

	"""
	types = [nb.typeof(_unbind(f)[0]) for f in funs] + [nb.typeof(tuple(_unbind(f)[1] for f in rate_funs))]
	return any(all(t in sig for t in types) for sig in dispatcher.signatures)

def _warn_low_acceptance(acceptance):
	r"""The warning of an explicit method='rejection' whose sampled acceptance is low (see _LOW_ACCEPTANCE)."""
	if acceptance is not None and acceptance < _LOW_ACCEPTANCE:
		warnings.warn(f"method='rejection' would accept about {acceptance:.2%} of its proposals on the initial state "
					  f"(sampled), so a rejection-free method (method=None, or 'gillespie_tree') is probably faster. "
					  f"check_rates=False skips this check.", RuntimeWarning, stacklevel=4)

def _binary_bounds(max_rate):
	r"""The bounds (max0, max1) at sites in state 0 and 1 from the max_rate of a binary rate: a number, or a pair."""
	if np.ndim(max_rate) == 0:
		bound = _positive_bound(max_rate, 'the max_rate of rate')
		return bound, bound
	if len(max_rate) != 2:
		raise ValueError(f'the max_rate of rate must be a number or a pair (bound at sites in state 0, bound at sites in '
						 f'state 1), not {max_rate!r}')
	return (_positive_bound(max_rate[0], 'the first entry of the max_rate of rate'),
			_positive_bound(max_rate[1], 'the second entry of the max_rate of rate'))

def _binary_rejection_option(lattice, obc, decay, donation, engine, tmax):
	r"""
	The estimated cost of method='rejection' for a binary model whose rates all have bounds, for the automatic choice.
	decay and donation are the Rates at occupied and empty sites, as in simulate_occupancy (simulate_binary passes its
	rate as both). Returns a namespace with the cost (seconds), the expected number of flips, the sampled acceptance,
	the engine of the cheaper rejection engine ('python' or 'numba'), its compile time (0 if compiled or Python), and
	the bounds max0 and max1; or None if rejection is not a candidate (a lattice too small to sample, or no engine
	allowed). The caller adds run() (a static run) and start(lattice, record, t_start, drive, verbose) (a driven engine).

	"""
	acceptance = _sample_acceptance_rate(lattice, None, decay, donation, 'indistinguishable', 1)
	if acceptance is None:
		return None
	max1 = 0. if decay is None else _site_bound(decay.max_rate, 'decay')
	max0 = 0. if donation is None else _site_bound(donation.max_rate, 'donation')
	interior = lattice[tuple(slice(1, -1) for _ in lattice.shape)] if obc else lattice
	N1 = int(np.count_nonzero(interior))
	proposals = (N1*max1 + (interior.size - N1)*max0)*tmax
	funs = [None if rate is None else rate.fun for rate in (donation, decay)]
	options = []
	if engine != 'numba':
		options.append((proposals*_proposal_cost('binary', 'python', acceptance), 'python', 0.))
	if all(_is_jitted(f) for f in funs if f is not None) and engine != 'python':
		rate_funs = [_no_flip if f is None else f for f in funs]
		loop_funs = rate_funs + [_unravel_tuple(lattice.ndim)]
		compile_time = (0. if _compiled_with(_binary_rejection_loop, loop_funs, rate_funs)
						else _COMPILE_TIME['binary rejection'])
		options.append((compile_time + proposals*_proposal_cost('binary', 'numba', acceptance), 'numba', compile_time))
	if not options:
		return None
	cost, chosen, compile_time = min(options)
	return SimpleNamespace(cost=cost, flips=acceptance*proposals, acceptance=acceptance, engine=chosen,
						   compile_time=compile_time, max0=max0, max1=max1, run=None, start=None)

def _occupancy_choice(lattice, hop, decay, donation, statistics, max_occ, m_fun, obc, engine, tmax):
	r"""
	The automatic choice of method=None for an occupancy model that is not binary, when every rate has a bound: the
	cheapest of rejection and the Gillespie tree, each with the engines allowed, from the sampled acceptance, the exact
	proposal rate on the initial state and the cost table; or None if the lattice is too small to sample (or a degree is
	invalid, which the run then reports). Returns a namespace: method, engine, reason (for messages), acceptance,
	degrees, rates_per_move and rates_per_site (of the tree), compile (seconds of compiling each algorithm's compiled
	loop, 0 if it is compiled) and options, the (method, engine, estimated seconds) allowed.

	"""
	acceptance = _sample_acceptance_rate(lattice, hop, decay, donation, statistics, max_occ)
	if acceptance is None:
		return None
	dim = lattice.ndim
	degrees = []
	for rate in (hop, decay, donation):
		degree = 0 if rate is None else (1 if rate.degree is None else rate.degree)
		if not (isinstance(degree, (int, np.integer)) and 0 <= degree <= dim):
			return None
		degrees.append(int(degree))
	hop_max, dec_max, don_max = _validate_max_rates(dim, hop, decay, donation)
	interior = lattice[tuple(slice(1, -1) for _ in lattice.shape)] if obc else lattice
	carriers = int(interior.sum(dtype=np.int64)) if statistics == 'distinguishable' else int(np.count_nonzero(interior))
	hop_bound = carriers*sum(hop_max)
	bound = hop_bound + carriers*dec_max + interior.size*don_max
	proposals = bound*tmax
	moves = acceptance*proposals

	# rates the tree recomputes per move, from its update stencils (hops weighted by their share of the proposals)
	funs = [None if rate is None else rate.fun for rate in (hop, decay, donation)]
	shape = SimpleNamespace(dim=dim, dirs=hop_directions(dim), hop_degree=degrees[0], decay_degree=degrees[1],
							donation_degree=degrees[2], hop_rate=funs[0], decay_rate=funs[1], donation_rate=funs[2])
	hop_stencils, bath_stencil = _make_stencils(shape)
	def size(stencil):
		return len(stencil.decay) + len(stencil.donation) + sum(len(ks) for _, ks in stencil.hop)
	share = hop_bound/bound if bound > 0. else 0.
	rates_per_move = share*size(hop_stencils[0]) + (1. - share)*size(bath_stencil)

	options = []
	def tree_cost(eng):
		per_move, per_rate = _TREE_MOVE_COST[eng]
		return moves*(per_move + rates_per_move*per_rate)
	compile_times = {'rejection': 0., 'gillespie_tree': 0.}
	if engine != 'numba':
		options.append((proposals*_proposal_cost('occupancy', 'python', acceptance), 'rejection', 'python'))
		options.append((tree_cost('python'), 'gillespie_tree', 'python'))
	jitted = all(_is_jitted(f) for f in funs if f is not None) and (m_fun is bool or _is_jitted(m_fun))
	if jitted and engine != 'python':
		loop_funs = [funs[0] or _no_hop, funs[1] or _no_site_rate, funs[2] or _no_site_rate,
					 _m_bool if m_fun is bool else m_fun, _row_tuple(dim), _unravel_tuple(dim)]
		compile_times['rejection'] = (0. if _compiled_with(_occupancy_rejection_loop, loop_funs, loop_funs[:3])
									  else _COMPILE_TIME['occupancy rejection'])
		compile_times['gillespie_tree'] = (0. if _compiled_with(_rejection_free_loop, loop_funs, loop_funs[:3])
										   else _COMPILE_TIME['gillespie_tree'])
		options.append((compile_times['rejection'] + proposals*_proposal_cost('occupancy', 'numba', acceptance), 'rejection',
						'numba'))
		options.append((compile_times['gillespie_tree'] + tree_cost('numba'), 'gillespie_tree', 'numba'))
	if not options:
		return None
	cost, method, chosen = min(options)
	reason = (f'sampled acceptance {acceptance:.2g}, about {moves:.3g} moves: ' +
			  ', '.join(f'{m} ({e}) ~{c:.3g} s' for c, m, e in sorted(options)))
	rates_per_site = (2*dim if funs[0] is not None else 0) + (funs[1] is not None) + (funs[2] is not None)
	return SimpleNamespace(method=method, engine=chosen, reason=reason, acceptance=acceptance, degrees=degrees,
						   rates_per_move=rates_per_move, rates_per_site=rates_per_site, compile=compile_times,
						   options=[(m, e, c) for c, m, e in options])

def _check_choice(value, allowed, name):
	if value not in allowed:
		raise ValueError(f'{name} must be one of {allowed}, not {value!r}')

_REJECTION_FREE = frozenset(('bkl', 'queue', 'gillespie_tree'))

def _logged(runs, name):
	r"""
	Yields the SimData of 'runs', a run of one algorithm from time 0, each with algorithm_log = [(0., name)] (a run that
	switches algorithms sets its own: see "engine switching").

	"""
	try:
		for data in runs:
			if not hasattr(data, 'algorithm_log'):
				data.algorithm_log = [(0., name)]
			yield data
	finally:
		runs.close()

def _method_choice(method, methods):
	r"""
	Validates 'method' against 'methods' (the names a simulate function takes). A name or None is returned as
	(method, None). A collection of names (list, tuple, set or frozenset) is returned as (None, the set of algorithms),
	with 'rejection_free' standing for every rejection-free algorithm: the run then chooses among them as method=None
	does among all (see _warn_unavailable). Unknown names raise.

	"""
	if isinstance(method, (list, tuple, set, frozenset)):
		names = set()
		for name in method:
			if not isinstance(name, str) or name not in methods:
				raise ValueError(f'a collection of methods may hold only '
								 f'{tuple(m for m in methods if m is not None)}, not {name!r}')
			names |= _REJECTION_FREE if name == 'rejection_free' else {name}
		if not names:
			raise ValueError('method is an empty collection: list the algorithms to choose among')
		return None, frozenset(names)
	_check_choice(method, methods, 'method')
	return method, None

def _warn_unavailable(name, reason):
	r"""Warns that the method 'name', listed in a collection of methods, cannot run the model, and why."""
	warnings.warn(f'method {name!r} cannot run this model ({reason}); choosing among the other methods listed',
				  RuntimeWarning, stacklevel=4)

def _check_record(record, record_dir):
	if record not in ('auto', 'memory', 'disk'):
		raise ValueError(f"record must be 'auto', 'memory' or 'disk', not {record!r}")
	if record_dir is not None and not os.path.isdir(record_dir):
		raise ValueError(f'record_dir {record_dir!r} is not a directory')

_PROGRESS_STEPS = 20		# with verbose, simulate_binary / simulate_occupancy pause at every 1/20 of tmax to draw the bar

def _progress_bar(t, tmax, seconds):
	r"""The progress bar at time t of tmax, after 'seconds' of running."""
	filled = min(_PROGRESS_STEPS, int(_PROGRESS_STEPS*t/tmax + 1e-9))
	return f'[{"#"*filled}{"-"*(_PROGRESS_STEPS - filled)}] {100*t/tmax:3.0f}%  t = {t:.4g} of {tmax:.4g}  ({seconds:.0f} s)'

def _run_to_end(g, tmax, verbose):
	r"""
	The last SimData of a generator run (with verbose, one with time_interval = tmax/_PROGRESS_STEPS, which draws the
	progress bar at every yield).

	"""
	data = None
	start = time.perf_counter()
	try:
		if verbose:
			_console.progress(_progress_bar(0., tmax, 0.))
		for data in g:
			if verbose:
				_console.progress(_progress_bar(data.tmax, tmax, time.perf_counter() - start))
	finally:
		if verbose:
			_console.finish()
	return data


# ---- binary lattices ---- #
def simulate_binary(
		initial_state: npt.NDArray[np.integer[Any]],
		rate: RateLike,
		tmax: float,
		neighbor_degree: Optional[int] = None,
		obc: bool = False,
		method: Optional[str] = None,
		engine: str = 'auto',
		check_rates: bool = True,
		rate_table: Optional[tuple[npt.NDArray[np.integer[Any]], npt.NDArray[np.floating[Any]]]] = None,
		save_final_state: bool = False,
		verbose: bool = False,
		max_heap_factor: float = 1.75,
		record: str = 'auto',
		record_dir: Optional[str] = None,
		params: Optional[dict[str, Any]] = None
	) -> sd.SimData:
	r"""
	Simulates a continuous time Markov chain on a binary lattice, where the allowed transitions are single-site flips,
	up to tmax, and returns the data as a simdata.SimData object. Same arguments as simulate_binary_generator, which does
	the work. With verbose, the messages of the run are printed above a progress bar.

	"""
	g = simulate_binary_generator(initial_state, rate, tmax, neighbor_degree=neighbor_degree, obc=obc, method=method,
								  engine=engine, check_rates=check_rates, rate_table=rate_table,
								  save_final_state=save_final_state, time_interval=tmax/_PROGRESS_STEPS if verbose else None,
								  verbose=verbose, max_heap_factor=max_heap_factor, record=record,
								  record_dir=record_dir, params=params)
	return _run_to_end(g, tmax, verbose)


def simulate_binary_generator(
		initial_state: npt.NDArray[np.integer[Any]],
		rate: RateLike,
		tmax: float,
		neighbor_degree: Optional[int] = None,
		obc: bool = False,
		method: Optional[str] = None,
		engine: str = 'auto',
		check_rates: bool = True,
		rate_table: Optional[tuple[npt.NDArray[np.integer[Any]], npt.NDArray[np.floating[Any]]]] = None,
		save_final_state: bool = False,
		time_interval: Optional[float] = None,
		step_interval: Optional[int] = None,
		verbose = False,
		max_heap_factor: float = 1.75,
		record: str = 'auto',
		record_dir: Optional[str] = None,
		params: Optional[dict[str, Any]] = None
	) -> Iterator[sd.SimData]:
	r"""
	Simulates a continuous time Markov chain on a binary lattice, where the allowed transitions are single-site flips,
	yielding the data so far at user-defined intervals. If only the final simdata.SimData object is desired, run
	simulate_binary.

	The flip rate is given by a rate function, rate_fun(lattice, loc), which returns the (non-negative) rate at which the
	site at multi-index loc flips (see 'rate').

	Algorithms
	----------
	'bkl':				The Bortz-Kalos-Lebowitz (n-fold way) algorithm. The rate of every local configuration is
						tabulated before the simulation, and sites are grouped into classes of equal rate, so a flip takes
						about a microsecond, whatever the size of the lattice and even with a plain Python rate function.
						The rate must depend only on the configuration of the site and of its neighbors up to the degree,
						which must involve at most 31 sites (K <= 31; see below). Tabulating takes 2^K rate function
						calls, which is negligible for K <= 15 but grows quickly beyond.
	'queue':			Every site holds its next flip time in a priority queue, and the rates of the flipped site and its
						neighbors are recomputed after each flip, so rates may also depend on the position of the site
						(e.g. through quenched disorder). A flip takes about K rate function calls, typically tens of
						microseconds. Python engine only.
	'gillespie_tree':	The rejection-free engine of simulate_occupancy (with the flip 0 -> 1 as a donation and 1 -> 0 as a
						decay, at most one particle per site): every flip rate is cached in a sum tree, and after a flip
						the rates of the site and its neighbors are recomputed. Like the queue, rates may depend on the
						position. With a jitted rate function (engine 'numba'), a flip takes about half a microsecond;
						the Python engine is slower than the queue.
	'rejection':		Flips are proposed at a bound on the rate (Rate.max_rate, required) and accepted with probability
						rate/bound, so nothing is cached, rates may depend on the position, and the degree is not used
						(rates may read any site within one step along every axis). The bound is a number, or a pair
						(bound at sites in state 0, bound at sites in state 1): the sites in each state are then proposed
						at their own bound, which saves most proposals when one state flips much more slowly than the
						other (e.g. the 0s of a facilitated model at low temperature). A proposal takes one rate function
						call, about 0.1 microseconds with a jitted rate function (engine 'numba'), so this is fastest when
						a good fraction of proposals is accepted.
	'rejection_free':	The fastest rejection-free algorithm for the model: BKL if its rate check passes and tabulating
						is estimated to cost less than the time it saves; otherwise the Gillespie tree with a jitted rate
						function (unless engine='python'), or the queue.
	None (default):		The fastest algorithm. Without a max_rate, the same as 'rejection_free'. With one, rejection is
						also a candidate: the fraction of proposals it would accept is estimated from the rates at 1000
						random sites of initial_state, which with the exact proposal rate gives the expected numbers of
						proposals and flips, and the algorithm and engine with the lowest estimated cost run, including
						the time to compile a numba engine that this Python process has not compiled for these rate
						functions yet (a short run can be cheaper in Python than compiling). The choice is then revised
						during the run: at decision points (after 0.01 s of work at first, then twice as much each time,
						up to 0.1 s), from the measured acceptance and costs, the run switches between rejection, BKL and
						the Gillespie tree (or the queue, without jitted rates) when another is clearly cheaper for the
						rest of the run, including its cost of starting. Switches are exact (they happen at stopping
						times of a Markov process), but their timing depends on the speed of the machine, so
						random.seed reproduces such runs only in distribution: name the method (and engine) for
						identical trajectories. (A run that does not switch is identical to one with its algorithm
						named: pausing an engine at a decision point does not change its trajectory.) The SimData of
						every run carry the algorithms used, with their start times, as algorithm_log: [(0., name)]
						for a run of one algorithm.

	K is the number of sites a rate depends on: K = 1 + 2d for nearest neighbors in d dimensions, and in 3d, K = 19 up to
	next-nearest neighbors and 27 up to degree 3.

	Before running BKL, the rate function is checked (unless check_rates is False) at random sites of a randomized copy of
	the lattice, comparing its output to the tabulated rate of the local configuration. A mismatch means the rate depends
	on something else (the location, or sites beyond the degree). The check is a spot check, so it cannot rule out
	dependence that is rare among random configurations. If BKL was chosen automatically, a failed check selects another
	algorithm; with method='bkl', or with a rate_table, it raises an error.

	BKL draws its random numbers from numba's generator, which it seeds from Python's random module, so random.seed
	reproduces runs of every algorithm, except runs with method=None that switch algorithms (see above). Every engine
	keeps its next event when it stops at a checkpoint, so a trajectory does not depend on time_interval or
	step_interval.

	Parameters
	----------
	initial_state:		integer numpy.ndarray
						The initial state, 0 or 1 at each site (only the least significant bit is used). It is copied, not
						modified. If obc, it includes a padding layer one site thick on every side, which is not dynamical.
	rate:				Rate, rate function, or tuple of Rate's arguments (fun, degree, max_rate)
						The rate function, rate_fun(lattice, loc), with the degree of the sites it depends on (default 1,
						or neighbor_degree) and, for method='rejection' only, a bound on its value: a number, or a pair
						(bound at sites in state 0, bound at sites in state 1) (see Rate). The rate may depend on the sites
						within the degree of loc, with arbitrary anisotropy, and, except with BKL, on loc itself. Any
						dependence on farther sites silently produces wrong dynamics (except with 'rejection', which
						ignores the degree). 'lattice' is an int32 array (including the padding, if obc).
						The rate function need not wrap neighbor indices periodically: BKL tabulates it at the center of a
						test lattice of 3 sites along each axis, and otherwise, with periodic boundary conditions, every
						algorithm passes a lattice extended by ghost layers along each axis (holding copies of the first
						and last layers, so loc + 1 and loc - 1 read the periodic neighbors). Wrapping with lattice.shape
						also gives the right neighbors. For this reason, lattice.shape is not the physical shape, and the rate
						function should not use it otherwise.
	tmax:				float
						Time at which to terminate the simulation
	neighbor_degree:	int, optional
						The degree, as an alternative to giving it in 'rate': the highest adjacency degree of the
						neighbors that the rate depends on. 0 is the site itself, 1 adds the nearest neighbors, 2 the
						next-nearest (diagonal) ones, and so on up to the lattice dimension. A ValueError is raised if
						'rate' gives a different one. Default is the degree of 'rate', or 1.
	obc:				bool, default is False
						Open boundary conditions. If True, the physical lattice is the interior of initial_state, and the
						outermost layer is a fixed boundary. Otherwise, boundary conditions are periodic.
	method:				None, 'rejection_free', 'bkl', 'queue', 'gillespie_tree' or 'rejection', or a collection of them,
						default is None
						The algorithm (see "Algorithms"). A named algorithm always runs as requested; only None and
						'rejection_free' choose.
						A collection of names (list, tuple, set or frozenset, e.g. {'rejection', 'queue'}) chooses among
						those algorithms as None does among all of them, switching between them during the run as None
						does ('rejection_free' in it stands for every rejection-free algorithm). A listed algorithm
						that cannot run the model (e.g. 'rejection' without a max_rate, 'bkl' with K > 31 or a failed
						rate check, 'queue' with engine='numba') is left out with a RuntimeWarning; the run raises only
						if none can run it. A name that is not an algorithm raises.
	engine:				'auto', 'python' or 'numba', default is 'auto'
						For 'gillespie_tree' and 'rejection', which have both: 'auto' uses the compiled engine when the
						rate function is jitted (@numba.njit), 'numba' requires it, and 'python' always runs the Python
						engine. For None and 'rejection_free', it restricts the candidates in the same way ('python'
						excludes the compiled tree, 'numba' the queue). BKL is always a candidate, since it runs compiled
						with any rate function, so with engine='numba' and a rate function that is not jitted it is the
						only candidate. With method='bkl', engine is ignored. method='queue' with engine='numba' raises a
						ValueError.
	check_rates:		bool, default is True
						Whether to spot check the rate function against the rate table before running BKL (see above), and
						its degree before running the Gillespie tree (see check_rates in simulate_occupancy_generator).
						With method='rejection', whether to warn (RuntimeWarning) when it would accept less than 2% of
						its proposals on initial_state (from the rates at 1000 random sites), so that a rejection-free
						algorithm is probably faster.
	rate_table:			(rate_class_lookup, rate_lookup), optional
						BKL only: the rate table of the rate function from tabulate_rates, with the same dimension and
						degree, to skip tabulating. A table can be reused only while the rates stay the same, e.g. for
						repeated runs, or for a sweep over initial states; changing a model parameter of the rate function
						needs a new table. It is spot checked like a table built here (unless check_rates is False), so a
						table from other model parameters is caught at most sites. Giving a rate_table selects BKL, unless
						another method is named.
	save_final_state:	bool, default is False
						If True, a copy of the current lattice (the interior, if obc) is attached to each yielded SimData
						object as .final_state
	time_interval:		float, optional
						Simulation time to run for before yielding the next simdata.SimData object
	step_interval:		int, optional
						Maximum number of transitions to perform before yielding the next simdata.SimData object.
						If both time_interval and step_interval are provided, then the next yield will be triggered by
						whichever condition is met first.
	verbose:			bool, default is False
						print what the run does (the algorithm chosen, switches between algorithms, ...); the
						non-generator function also draws a progress bar below these messages
	max_heap_factor:	float, default is 1.75
						Queue only. Replaced events stay in the queue until it holds more than max_heap_factor times the
						number of sites, when they are purged. Larger values purge less often but use more memory.
	record:				'auto', 'memory' or 'disk', default is 'auto'
						Where the flip record (the lists of every yielded SimData) is kept. 'memory' keeps it in RAM;
						'disk' in temporary files mapped into memory, whose pages the operating system writes to disk and
						drops from RAM as needed; 'auto' keeps it in RAM until it would take more than a quarter of the
						available memory (and at least 1 GiB), then moves it to disk. The trajectory is the same in all
						cases. The lists of a SimData from a record on disk are views of its files, which are deleted once
						nothing refers to them anymore.
	record_dir:			str, optional
						Directory of the temporary files of a record on disk. Default is tempfile.gettempdir() (set by the
						TMPDIR, TEMP or TMP environment variables), or /var/tmp on Linux if that is held in RAM (tmpfs).
	params:				dict, optional
						Parameters of the rate function, by name: each argument of the rate function after (lattice, loc)
						that params names receives its value, and the function is called as rate_fun(lattice, loc,
						*values), in the order of its signature (arguments params does not name keep their defaults).
						This sweeps a parameter of a jitted rate function without compiling again: numba compiles the
						rate function and the engines once per set of parameter types, not values (so keep the types
						fixed across a sweep, e.g. 1.0 rather than 1 for a float). Python rate functions take them the
						same way. A ValueError is raised if a key is not an argument of the rate function. A rate_table
						must have been tabulated with the same params (see tabulate_rates).

	Yields
	------
	data:	simdata.SimData
			All data from time 0 up to the latest checkpoint, which is data.tmax. m is the number of sites in state 1.

	Raises
	------
	ValueError:	for invalid arguments; if method='bkl' and K > 31, or the rate check fails; if a rate is negative; if
				rate_table does not have 2^K configurations; with method='rejection', if rate has no max_rate or a rate
				exceeds it; with engine='numba' and a rate function that is not jitted, if BKL cannot run the model

	"""
	method, allowed = _method_choice(method, _BINARY_METHODS)
	_check_choice(engine, _ENGINES, 'engine')
	_check_record(record, record_dir)
	rate = _as_rate(rate, 'rate')
	if rate is None:
		raise ValueError('rate is required: a Rate, a rate function, or a tuple (fun, degree, max_rate)')
	rate = _bind_params({'rate': (rate, 2)}, params)['rate']
	# Private C-contiguous copy (C order is required by BKL, which flattens it and steps through it with its strides,
	# even for a transposed or Fortran-ordered initial_state). The algorithms work in this copy, never in initial_state.
	# The rate function sees int32 lattices with every algorithm (as in tabulate_rates), since its output can depend on
	# the dtype (e.g. numpy evaluates np.exp of an int8 in float16)
	lattice = np.array(initial_state, dtype=np.int32, order='C') & 1
	shape = lattice.shape
	d = len(shape)
	if rate.degree is not None and neighbor_degree is not None and rate.degree != neighbor_degree:
		raise ValueError(f'the degree of rate ({rate.degree}) and neighbor_degree ({neighbor_degree}) differ')
	degree = rate.degree if rate.degree is not None else (neighbor_degree if neighbor_degree is not None else 1)
	if not (isinstance(degree, (int, np.integer)) and 0 <= degree <= d):
		raise ValueError(f'the degree must be an integer between 0 and the lattice dimension ({d}), not {degree!r}')
	degree = int(degree)
	if obc and min(shape) < 3:
		raise ValueError('with obc, initial_state must be at least 3 sites wide in every dimension (including padding)')
	if not obc and min(shape) < 2:
		raise ValueError('with periodic boundaries, every dimension of initial_state must be at least 2 sites long')
	rate_fun = rate.fun
	if method == 'rejection':
		if rate.max_rate is None:
			raise ValueError("method='rejection' needs a bound on the rate: pass rate as (fun, degree, max_rate), or "
							 "Rate(fun, max_rate=...)")
		max0, max1 = _binary_bounds(rate.max_rate)
		if check_rates:
			flip = Rate(rate_fun, max_rate=rate.max_rate)
			_warn_low_acceptance(_sample_acceptance_rate(lattice, None, flip, flip, 'indistinguishable', 1))
		yield from _run_binary_rejection(lattice, rate_fun, rate_fun, max0, max1, ('the rate function',)*2, engine,
										 tmax, obc, save_final_state, time_interval, step_interval, verbose, record,
										 record_dir)
		return
	if method == 'gillespie_tree':
		flip = Rate(rate_fun, degree)
		yield from _run_occupancy(lattice, tmax, None, flip, flip, 'indistinguishable', method, engine, 1, bool, obc,
								  False, check_rates, save_final_state, time_interval, step_interval, verbose, record,
								  record_dir)
		return
	def tree(state=lattice, records=None, t_start=0., drive=None, verbose=verbose, engine='numba'):
		r"""The Gillespie tree (compiled by default), statically, or driven from state at t_start (see "engine
		switching")."""
		flip = Rate(rate_fun, degree)
		return _run_occupancy(state, tmax, None, flip, flip, 'indistinguishable', 'gillespie_tree', engine, 1, bool,
							  obc, False, check_rates and drive is None, save_final_state, time_interval, step_interval,
							  verbose, record, record_dir, records=records, t_start=t_start, drive=drive)
	rejection = rejection_run = None
	rejection_allowed = method is None and rate_table is None and (allowed is None or 'rejection' in allowed)
	if rejection_allowed and rate.max_rate is None and allowed is not None:
		_warn_unavailable('rejection', 'rate has no max_rate, a bound on the rate')
	elif rejection_allowed and allowed is not None and engine == 'numba' and not _is_jitted(rate_fun):
		_warn_unavailable('rejection', "engine='numba' needs a jitted rate function")
	elif rejection_allowed and rate.max_rate is not None:
		max0, max1 = _binary_bounds(rate.max_rate)
		flip = Rate(rate_fun, max_rate=rate.max_rate)
		# rejection without the automatic estimate (a lattice too small to sample), if nothing else can run the model
		rejection_run = lambda: _run_binary_rejection(lattice, rate_fun, rate_fun, max0, max1,
													  ('the rate function',)*2, engine, tmax, obc, save_final_state,
													  time_interval, step_interval, verbose, record, record_dir)
		rejection = _binary_rejection_option(lattice, obc, flip, flip, engine, tmax)
		if rejection is not None:
			rejection.run = lambda: _run_binary_rejection(lattice, rate_fun, rate_fun, max0, max1, ('the rate function',)*2,
														  rejection.engine, tmax, obc, save_final_state, time_interval,
														  step_interval, verbose, record, record_dir)
			rejection.start = lambda state, rec, t, drive, verbose: _binary_rejection_generator(
				state, rate_fun, rate_fun, max0, max1, ('the rate function',)*2, rejection.engine == 'numba', tmax, obc,
				save_final_state, time_interval, step_interval, verbose, rec, t, drive)
	yield from _run_binary(lattice, rate_fun, _is_jitted(rate_fun), degree, obc, tmax, method, engine, check_rates,
						   rate_table, save_final_state, time_interval, step_interval, verbose, max_heap_factor, record,
						   record_dir, tree, (_no_hop, rate_fun, rate_fun, _m_bool), rejection, allowed, rejection_run)


def _run_binary(lattice, rate_fun, jitted, degree, obc, tmax, method, engine, check_rates, rate_table, save_final_state,
				time_interval, step_interval, verbose, max_heap_factor, record, record_dir, tree, tree_funs, rejection,
				allowed=None, rejection_run=None):
	r"""
	Runs a binary model with method None, 'rejection_free', 'bkl' or 'queue' (see simulate_binary_generator): chooses
	the algorithm for None and 'rejection_free', and runs BKL or the queue here, or the compiled Gillespie tree by
	yielding from tree(), a generator of the caller (so that simulate_occupancy runs its own rate functions in it).
	'lattice' is the private C-contiguous int32 copy, 'jitted' whether rate_fun is (or only calls) jitted functions.
	tree_funs are the function arguments of the tree's compiled loop (to know whether it is compiled already).
	'rejection' (method None, with bounds) is the option of _binary_rejection_option, with its runners .run() and
	.start(): the run switches between rejection and the rejection-free algorithms the model allows (BKL, and the
	compiled tree or the queue) as it goes (see "engine switching"), starting with rejection if it is estimated to cost
	less. 'allowed' (method None) is the set of algorithms of a collection of methods (None: all), and each listed one
	that cannot run the model is warned about; rejection_run() runs rejection without its estimate (a lattice too small
	to sample), for when no other algorithm can run the model.

	"""
	shape = lattice.shape
	d = len(shape)
	if method == 'queue' and engine == 'numba':
		raise ValueError("the queue has no compiled engine: use engine='python' or 'auto', or method='gillespie_tree'")
	K = _num_relevant_sites(d, degree)

	reason = None
	if method == 'queue':
		rate_table = None
	if method == 'bkl' and K > 31:
		raise ValueError(f'the rates depend on K = {K} sites, but bkl supports at most 31; use another method')
	listed = allowed is not None
	if allowed is None:
		allowed = _REJECTION_FREE
	if rate_table is not None:
		rate_class_lookup, rate_lookup = _validate_rate_table(rate_table, K)
		if method == 'rejection_free' or (method is None and 'bkl' in allowed):
			method = 'bkl'		# a supplied table is an explicit choice of BKL
		elif method is None:
			rate_table = None	# BKL is not among the methods listed
	# The alternative to BKL: the compiled tree if the rates are jitted (much faster than the queue), else the queue;
	# the Python tree (slower than the queue) only if a collection of methods allows neither
	compiled_tree = 'gillespie_tree' in allowed and jitted and engine != 'python'
	fallback = ('gillespie_tree' if compiled_tree else 'queue' if 'queue' in allowed and engine != 'numba' else
				'gillespie_tree' if 'gillespie_tree' in allowed and engine != 'numba' else None)
	tree_engine = 'numba' if compiled_tree else 'python'
	auto = method is None or method == 'rejection_free'
	bkl_ok = 'bkl' in allowed and K <= 31
	if auto and listed:
		if 'bkl' in allowed and K > 31:
			_warn_unavailable('bkl', f'the rates depend on K = {K} sites, more than the 31 it supports')
		if 'queue' in allowed and engine == 'numba':
			_warn_unavailable('queue', "it has no compiled engine, and engine='numba'")
		if 'gillespie_tree' in allowed and engine == 'numba' and not jitted:
			_warn_unavailable('gillespie_tree', "engine='numba' needs a jitted rate function")
	if listed:
		no_fallback = 'none of the other methods listed can run it'
	else:
		no_fallback = ("engine='numba' with a rate function that is not jitted leaves only BKL (the compiled Gillespie "
					   "tree needs @numba.njit rate functions, and the queue has no compiled engine)")
	costs = {}		# estimated seconds of BKL and of the fallback, when the automatic choice needs them
	if auto and (rejection is not None or (_AUTO_BKL_MAX_K < K and bkl_ok and fallback is not None)):
		mean_rate, t_rf = _sample_rates(rate_fun, lattice, obc)
		n_sites = math.prod([s - 2 for s in shape]) if obc else lattice.size
		expected_flips = rejection.flips if rejection is not None else n_sites*mean_rate*tmax
		costs['bkl'] = 2**K*(t_rf + _TABLE_COST_PER_CONFIG) + expected_flips*_BKL_FLIP_COST if bkl_ok else math.inf
		if fallback == 'queue':
			costs['queue'] = expected_flips*_QUEUE_COST_PER_RATE*K*t_rf
		elif fallback == 'gillespie_tree' and tree_engine == 'python':
			per_move, per_rate = _TREE_MOVE_COST['python']
			tree_once = 0.
			costs['gillespie_tree'] = expected_flips*(per_move + K*per_rate)
		elif fallback == 'gillespie_tree':
			compiled = _compiled_with(_rejection_free_loop, list(tree_funs) + [_row_tuple(d), _unravel_tuple(d)],
									  tree_funs[:3])
			tree_once = 0. if compiled else _COMPILE_TIME['gillespie_tree']
			costs['gillespie_tree'] = tree_once + expected_flips*_TREE_COST_PER_RATE*K
	def rejection_wins(free_method, why):
		r"""Whether the rejection option is estimated to cost less than free_method (None: there is none), and says so."""
		free_cost = costs.get(free_method, math.inf)
		if rejection is None or not rejection.cost < free_cost:
			return False
		if verbose:
			versus = f'{free_method} ~{free_cost:.3g} s' if free_method is not None else 'no rejection-free algorithm'
			_console.message(f"Running rejection ({rejection.engine}) (sampled acceptance {rejection.acceptance:.2g}, about "
				  f"{rejection.flips:.3g} flips: ~{rejection.cost:.3g} s vs {versus}" + (f'; {why}' if why else '') + ')')
		return True
	if auto:
		if not bkl_ok:
			if fallback is None and rejection is None:
				if rejection_run is not None:
					yield from rejection_run()
					return
				if listed:
					raise ValueError('none of the methods listed can run this model')
				raise ValueError(f'the rates depend on K = {K} sites, more than BKL supports (31), and {no_fallback}')
			method, reason = fallback, (f'K = {K} > 31' if K > 31 else 'BKL is not among the methods listed')
		elif K <= _AUTO_BKL_MAX_K:
			method, reason = 'bkl', f'K = {K}'
		elif fallback is None:
			method, reason = 'bkl', f'K = {K}' + (", engine='numba'" if engine == 'numba' else '')
		else:
			name = 'queue' if fallback == 'queue' else 'tree'
			method = 'bkl' if costs[fallback] > costs['bkl'] else fallback
			reason = (f'K = {K}, estimated {expected_flips:.3g} flips: tabulating ~{costs["bkl"]:.3g} s vs {name} '
					  f'~{costs[fallback]:.3g} s')
		if rejection is not None:
			if method is None:		# no rejection-free algorithm can run the model
				rejection_wins(None, '')
				yield from rejection.run()
				return
			if rejection_wins(method, ''):
				start = 'rejection'
			else:
				start = method
				if verbose:
					name = {'bkl': 'BKL', 'gillespie_tree': 'the Gillespie tree', 'queue': 'the queue algorithm'}[method]
					_console.message(f"Running {name} ({reason}; rejection ({rejection.engine}) ~{rejection.cost:.3g} s, sampled "
						  f"acceptance {rejection.acceptance:.2g})")
			yield from _binary_switching(lattice, rate_fun, degree, obc, tmax, K, t_rf, costs, check_rates,
										 save_final_state, time_interval, step_interval, verbose, record, record_dir,
										 tree, rejection, start, tree_once if 'gillespie_tree' in costs else 0.,
										 max_heap_factor, tree_engine, listed)
			return

	if method == 'bkl':
		explicit = reason is None
		if rate_table is None:
			if verbose:
				_console.begin('Tabulating rates...')
			rate_class_lookup, rate_lookup = tabulate_rates(rate_fun, d, neighbor_degree=degree)
			if verbose:
				_console.done(f' done ({len(rate_lookup)} rate classes).')
		elif verbose:
			_console.message(f'Using the given rate table ({len(rate_lookup)} rate classes)')
		if np.any(rate_lookup < 0) or np.any(np.isnan(rate_lookup)):
			raise ValueError(('rate_table holds' if rate_table is not None else 'the rate function returned') +
							 ' a negative or nan rate; rates must be non-negative')
		if check_rates:
			mismatch = _check_rate_table(rate_fun, lattice, degree, obc, rate_class_lookup, rate_lookup)
			if mismatch is not None:
				loc, value, tabulated = mismatch
				message = (f'the rate function returns {value} at {loc} of a random lattice, but {tabulated} for the same '
						   f'local configuration at the center of a test lattice: the rates depend on more than the sites '
						   f'within degree {degree} (e.g. on the position of the site, as with disorder)')
				if explicit or rate_table is not None:
					if rate_table is not None:
						message += ', or rate_table was not tabulated from this rate function with these parameters'
					raise ValueError(message + ". Use another method (e.g. 'rejection_free'), or check_rates=False to "
											   "skip this check.")
				if listed:
					_warn_unavailable('bkl', 'its rate check failed: the rates depend on more than the sites within '
											 f'degree {degree}')
				if rejection_wins(fallback, 'BKL check failed'):
					yield from rejection.run()
					return
				if fallback is None:
					raise ValueError(f'{message}, and {no_fallback}')
				method, reason = fallback, message
		if method == 'bkl' and verbose:
			_console.message('Running BKL' + ('' if explicit else f' ({reason})'))
	if method == 'queue' and verbose:
		_console.message('Running the queue algorithm' + ('' if reason is None else f' ({reason})'))

	if method == 'bkl':
		yield from _logged(_bkl_generator(lattice, rate_class_lookup, rate_lookup, tmax, degree, obc, save_final_state,
										  time_interval, step_interval, verbose, _FlipRecord(record, record_dir, verbose)),
						   'BKL')
	elif method == 'queue':
		yield from _logged(_queue_generator(lattice, rate_fun, tmax, degree, obc, save_final_state, time_interval,
											step_interval, verbose, max_heap_factor,
											_FlipRecord(record, record_dir, verbose)), 'the queue')
	else:
		if verbose:
			_console.message(f'Running the Gillespie tree ({tree_engine}) ({reason})')
		yield from tree(engine=tree_engine)


def _run_binary_rejection(lattice, fun0, fun1, max0, max1, names, engine, tmax, obc, save_final_state, time_interval,
						  step_interval, verbose, record, record_dir):
	r"""
	Runs the binary rejection engine (see "rejection core" in binary.py), compiled if the rate functions in use are
	jitted, unless engine='python'. fun0 and fun1 are the rate functions at sites in state 0 and 1 (either may be None),
	with bounds max0 and max1; 'names' describe them in error messages.

	"""
	jitted = all(_is_jitted(f) for f in (fun0, fun1) if f is not None)
	if engine == 'numba' and not jitted:
		raise ValueError("engine='numba' needs the rate functions to be numba-jitted (@numba.njit)")
	compiled = jitted and engine != 'python'
	yield from _logged(_binary_rejection_generator(lattice, fun0, fun1, max0, max1, names, compiled, tmax, obc,
												   save_final_state, time_interval, step_interval, verbose,
												   _FlipRecord(record, record_dir, verbose)),
					   f"rejection ({'numba' if compiled else 'python'})")


# ---- sampling the acceptance of rejection ---- #
_ACCEPTANCE_SAMPLES = 1000		# sites sampled by _sample_acceptance_rate
_SAMPLE_MARGIN = 2				# sampled sites stay this far from the edges of the lattice (a hop rate reads up to 2 sites away)

def _sample_acceptance_rate(lattice, hop, decay, donation, statistics, max_occ, n_samples=_ACCEPTANCE_SAMPLES):
	r"""
	Estimates, without running the dynamics, the fraction of proposals method='rejection' would accept on 'lattice' (an
	int32 array of occupations, including the padding with obc), and the total rate of its moves: rejection accepts
	total rate / total proposal rate, a ratio of sums over the sites, which is estimated from n_samples sites drawn
	uniformly from those at least _SAMPLE_MARGIN sites from every edge of the array. Every rate function read then
	stays inside the array, which therefore needs no ghost layers (and no copy), and the sites near the edges, which are
	excluded, are rarely different. hop, decay and donation are Rates (or None) with their max_rate; statistics is
	canonical (not 'bosonic', unless the model is binary). Uses its own random generator, so it leaves the random
	module's state (and the trajectory of a later run) unchanged.

	The proposals are those of the engine that would run: for a binary model (no hops, max_occ=1), the binary rejection
	engine (a site proposes its decay at the decay bound if occupied, its donation at the donation bound if empty); else
	the occupancy rejection engine (each carrier proposes every hop at its bound and a decay at the decay bound, and
	every site a donation at the donation bound; a carrier is a particle with distinguishable statistics, an occupied
	site with indistinguishable ones; proposals into a full site are rejected without a rate call).

	Returns the estimated acceptance (0 if nothing can be proposed), or None if no site is far enough from the edges (an
	axis of 2*_SAMPLE_MARGIN sites or fewer) or a sampled rate is invalid (negative, infinite or nan; the run reports it).

	"""
	shape = lattice.shape
	dim = len(shape)
	low, high = _SAMPLE_MARGIN, [L - _SAMPLE_MARGIN for L in shape]
	if any(h <= low for h in high):
		return None
	view = lattice.view()
	view.flags.writeable = False
	rng = np.random.default_rng(0)
	locs = [tuple(c) for c in rng.integers(low, high, size=(n_samples, dim)).tolist()]

	binary = hop is None and max_occ == 1
	dirs = hop_directions(dim)
	hop_fun = None if hop is None else hop.fun
	dec_fun = None if decay is None else decay.fun
	don_fun = None if donation is None else donation.fun
	if binary:
		dec_max = 0. if decay is None else _site_bound(decay.max_rate, 'decay')
		don_max = 0. if donation is None else _site_bound(donation.max_rate, 'donation')
	else:
		hop_max, dec_max, don_max = _validate_max_rates(dim, hop, decay, donation)
		carrier_bound = sum(hop_max) + dec_max
	distinguishable = statistics == 'distinguishable'

	total_rate = total_bound = 0.
	for loc in locs:
		n = int(view[loc])
		rates = []		# the rates of the moves this site proposes, each times its number of carriers
		if binary:
			if n:
				total_bound += dec_max
				if dec_fun is not None:
					rates.append(dec_fun(view, loc))
			else:
				total_bound += don_max
				if don_fun is not None:
					rates.append(don_fun(view, loc))
		else:
			carriers = n if distinguishable else (1 if n > 0 else 0)
			total_bound += carriers*carrier_bound + don_max
			if carriers:
				if hop_fun is not None:
					for d in dirs:
						if int(view[tuple([x + e for x, e in zip(loc, d)])]) < max_occ:
							rates.append(carriers*float(hop_fun(view, loc, d)))
				if dec_fun is not None:
					rates.append(carriers*float(dec_fun(view, loc)))
			if don_fun is not None and n < max_occ:
				rates.append(don_fun(view, loc))
		for rate in rates:
			rate = float(rate)
			if not 0. <= rate < math.inf:
				return None		# an invalid rate: the run reports it
			total_rate += rate
	return total_rate/total_bound if total_bound > 0. else 0.


# ---- lattices of occupation numbers ---- #
def simulate_occupancy(
		initial_state: npt.NDArray[np.integer[Any]],
		tmax: float,
		hop: RateLike = None,
		decay: RateLike = None,
		donation: RateLike = None,
		statistics: str = 'distinguishable',
		method: Optional[str] = None,
		engine: str = 'auto',
		max_occ: Optional[int] = None,
		m_fun: Callable[[int], int] = bool,
		obc: bool = False,
		track_n: bool = False,
		check_rates: bool = True,
		save_final_state: bool = False,
		verbose: bool = False,
		record: str = 'auto',
		record_dir: Optional[str] = None,
		params: Optional[dict[str, Any]] = None
	) -> sd.SimData:
	r"""
	Runs a simulation of a lattice of occupation numbers up to tmax and returns the data as a simdata.SimData object.
	Same arguments as simulate_occupancy_generator, which does the work. With verbose, the messages of the run are
	printed above a progress bar.

	"""
	g = simulate_occupancy_generator(initial_state, tmax, hop=hop, decay=decay, donation=donation, statistics=statistics,
									 method=method, engine=engine, max_occ=max_occ, m_fun=m_fun, obc=obc,
									 track_n=track_n, check_rates=check_rates, save_final_state=save_final_state,
									 time_interval=tmax/_PROGRESS_STEPS if verbose else None, verbose=verbose,
									 record=record, record_dir=record_dir, params=params)
	return _run_to_end(g, tmax, verbose)


def simulate_occupancy_generator(
		initial_state: npt.NDArray[np.integer[Any]],
		tmax: float,
		hop: RateLike = None,
		decay: RateLike = None,
		donation: RateLike = None,
		statistics: str = 'distinguishable',
		method: Optional[str] = None,
		engine: str = 'auto',
		max_occ: Optional[int] = None,
		m_fun: Callable[[int], int] = bool,
		obc: bool = False,
		track_n: bool = False,
		check_rates: bool = True,
		save_final_state: bool = False,
		time_interval: Optional[float] = None,
		step_interval: Optional[int] = None,
		verbose = False,
		record: str = 'auto',
		record_dir: Optional[str] = None,
		params: Optional[dict[str, Any]] = None
	) -> Iterator[sd.SimData]:
	r"""
	Simulates a continuous time Markov chain on a lattice of occupation numbers, with hops between nearest neighbors,
	decays to a bath and donations from a bath, yielding the data so far at user-defined intervals. If only the final
	simdata.SimData object is desired, run simulate_occupancy.

	Move types and rate functions
	-----------------------------
	Each move type is given as a Rate(fun, degree, max_rate), or as a plain rate function, or as a tuple of Rate's
	arguments; None disables it (see Rate). Its rate function returns the base rate of a move (a non-negative float),
	which the engine multiplies by the statistics factor of the move (see 'statistics'):

		hop:		fun(lattice, origin, direction)		a particle hops from 'origin' to origin + direction, where direction
														is one of hop_directions(dim): a tuple with a single entry +1 or -1
		decay:		fun(lattice, loc)					a particle at loc leaves to the bath
		donation:	fun(lattice, loc)					the bath adds a particle at loc

	Rate functions are only called for moves the engine allows, so they need not check for them: never for a move out of
	an empty site, into a site at max_occ, or (with obc) into the boundary padding. 'origin' and 'loc' are tuples of
	Python ints. A rate may depend on the position of the site, and on the occupations of nearby sites (see "Algorithms" for
	how far).

	'lattice' is a read-only int32 array. With periodic boundary conditions, it is the lattice extended by two ghost
	layers on each side of every axis, appended at the end of the axis: along an axis of length L, the extended axis
	holds the sites 0..L-1, then copies of 0, 1, L-2, L-1. So a rate function can read loc + 1 and loc + 2 past the high
	edge, and loc - 1 and loc - 2 past the low edge (through negative indexing), without wrapping indices itself; this
	reaches the neighbors of a hop's destination. Wrapping indices with lattice.shape gives the same values. For this
	reason, lattice.shape is not the physical shape, and rate functions should not use it otherwise. With obc, 'lattice'
	is the padded lattice itself.

	Algorithms
	----------
	method='gillespie_tree': every step is a move. The rates of all moves are cached, and after each move only
		those that can have changed are recomputed, according to the declared degrees (Rate.degree): a hop rate may
		depend on the sites within its degree of its origin or of its destination, a decay or donation rate on the sites
		within its degree of its site. A rate that depends on farther sites silently produces wrong dynamics; the smaller
		the degrees, the fewer rates are recomputed. The degrees are spot checked before the run (see 'check_rates').
		Maximum rates are ignored.
	method='rejection': moves are proposed at their maximum rates (Rate.max_rate, required for every move type in use)
		and accepted with probability (rate/maximum), so a rate is only computed when its move is proposed. A rate may
		then depend on any sites the rate function can reach (up to two sites past a hop's origin), and the degrees are
		ignored. A rate above its maximum raises a ValueError when it is computed. Proposals:
			'distinguishable':		each particle proposes hops in each direction at their maximum rates, and a decay at
									its maximum rate
			'indistinguishable':	each occupied site does the same
			donations:				each site proposes a donation at its maximum rate
		Proposals of moves the engine forbids (into a full site or the padding) are rejected without calling the rate
		function. Each proposal costs one rate function call, whether or not it is accepted, so this method is faster
		than 'rejection_free' when a good fraction of proposals is accepted, and slower when most are rejected (e.g. in
		kinetically constrained or frozen regimes). Bosonic statistics are not supported (except in binary models,
		where every statistics factor is 1): their stimulated factors have no useful bound. The max_rate of a decay or
		a donation may also be a pair (bound of donations, bound of decays): a donation reads the first entry and a
		decay the second, so one flip Rate of simulate_binary serves as both. A binary model (no hops and max_occ=1)
		runs on the rejection engine of simulate_binary, which proposes decays only at occupied sites and donations
		only at empty ones.
	method='rejection_free': the fastest rejection-free algorithm for the model. For a binary model (no hops and
		max_occ=1) this can be BKL or the queue of simulate_binary, with the flip rate decay(lattice, loc) at occupied
		sites and donation(lattice, loc) at empty ones; otherwise it is the Gillespie tree.
	method=None (default): the fastest algorithm. Without a max_rate for every move type in use (or with bosonic
		statistics), the same as 'rejection_free'. Otherwise, rejection is also a candidate: the fraction of proposals
		it would accept is estimated from the rates at 1000 random sites of initial_state, which with the exact
		proposal rate gives the expected numbers of proposals and moves, and the algorithm and engine with the lowest
		estimated cost run, including the time to compile a numba engine that this Python process has not compiled for
		these functions yet (a short run can be cheaper in Python than compiling). The choice is then revised during
		the run, between rejection and the Gillespie tree (and BKL or the queue, for a binary model), as in
		simulate_binary_generator: switches are exact, but random.seed then reproduces runs only in distribution, and
		the SimData carry the algorithms used, with their start times, as algorithm_log.
	method='bkl' or 'queue': for binary models only, the algorithm of simulate_binary (see simulate_binary_generator).
	Since a Rate can carry both its degree and its maximum rate, the same arguments run with any method.

	Every algorithm runs a binary model with m = N, the number of occupied sites, and m_fun is applied afterwards:
	m = m_fun(0)*(sites - N) + m_fun(1)*N, which is exact for any m_fun, and with track_n, particle_data holds N without
	a separate record (if m_fun agrees with bool, the two share their arrays). Only method='gillespie_tree' keeps a
	binary model in the engines of this function.

	Each method has a Python engine, which runs any rate functions, and a compiled (numba) engine, which needs every rate
	function in use, and m_fun unless it is bool or the model is binary, to be numba-jitted (@numba.njit), and is many
	times faster (see 'engine'). The compiled engines are compiled again for each new combination of rate functions,
	which takes about a second. Runs are reproducible with random.seed, for every engine (with method=None and
	bounds, only in distribution: see method=None).

	Parameters
	----------
	initial_state:		integer numpy.ndarray
						The initial occupations, between 0 and max_occ. It is copied, not modified. If obc, it includes
						a padding layer one site thick on every side, which is never changed: rate functions can read
						it (its values may be nonzero), but particles cannot enter it.
	tmax:				float
						Time at which to terminate the simulation
	hop, decay, donation:	Rate, rate function, tuple of Rate's arguments, or None. Default is None.
						The move types (see above)
	statistics:			str, default is 'distinguishable'
						How the rates scale with the occupations (n_o of the origin, n_d of the destination, n of the site):
							'distinguishable' (alias 'maxwell'):	hop n_o,			decay n,	donation 1
							'indistinguishable' (alias 'site'):		hop 1,				decay 1,	donation 1
							'bosonic':								hop n_o*(n_d+1),	decay n,	donation n+1
						'distinguishable' treats every particle as its own entity, so a site with n particles has n times
						the rate of departures. 'indistinguishable' gives every move a single rate, whatever the
						occupations. 'bosonic' adds the stimulated factors of second-quantized bosons (as in the
						Bose-Hubbard model), the squared matrix elements of a_d^dagger a_o, a and a^dagger.
	method:				None, 'rejection_free', 'gillespie_tree', 'rejection', 'bkl' or 'queue', or a collection of them,
						default is None
						The algorithm (see "Algorithms"). A named algorithm always runs as requested; only None and
						'rejection_free' choose.
						A collection of names (list, tuple, set or frozenset, e.g. {'rejection', 'queue'}) chooses among
						those algorithms as None does among all of them, switching between them during the run as None
						does ('rejection_free' in it stands for every rejection-free algorithm). A listed algorithm
						that cannot run the model (e.g. 'rejection' without a max_rate, 'bkl' with K > 31 or a failed
						rate check, 'queue' with engine='numba') is left out with a RuntimeWarning; the run raises only
						if none can run it. A name that is not an algorithm raises.
	engine:				'auto', 'python' or 'numba', default is 'auto'
						For 'gillespie_tree' and 'rejection': 'auto' uses the compiled engine when every function is
						jitted, and the Python engine otherwise. 'numba' raises a ValueError if the functions are not all
						jitted. For None and 'rejection_free', it restricts the candidates in the same way.
	max_occ:			int, optional
						Maximum occupation of a site. Default is None: the int32 maximum.
	m_fun:				Callable[[int], int], default is bool
						The tracked quantity is m = sum of m_fun(occupation) over the dynamical sites. m_fun must return an
						integer (or bool). A point (t, m) is recorded only when m changes.
	obc:				bool, default is False
						Open boundary conditions (see initial_state). Otherwise, boundary conditions are periodic.
	track_n:			bool, default is False
						If True, the total particle number N is recorded at every decay and donation, in a separate
						simdata.SimData attached to each yielded SimData as .particle_data (with the same n and tmax)
	check_rates:		bool, default is True
						'gillespie_tree': before the run, spot check that each rate function depends only on the sites
						within its degree. Moves are sampled on randomized copies of the lattice (uniform and sparse), the
						sites near each move but outside its degree are set to three backgrounds in turn (as they are, all
						empty, all full), and in each the occupation of every such site is changed, one at a time: the
						rate must not change. A failure raises a ValueError. The check is a spot check, so it cannot rule
						out dependence that is rare among random configurations. For a binary model run by BKL, the check
						of simulate_binary_generator instead. 'rejection': whether to warn (RuntimeWarning) when it would
						accept less than 2% of its proposals on initial_state (from the rates at 1000 random sites), so
						that a rejection-free algorithm is probably faster.
	save_final_state:	bool, default is False
						If True, a copy of the current lattice (the interior, if obc) is attached to each yielded SimData
						object as .final_state
	time_interval:		float, optional
						Simulation time to run for before yielding the next simdata.SimData object
	step_interval:		int, optional
						Maximum number of moves to perform before yielding the next simdata.SimData object (all moves count,
						including those that do not change m, but not rejected proposals). If both time_interval and
						step_interval are provided, the next yield is triggered by whichever condition is met first.
	verbose:			bool, default is False
						print what the run does (the algorithm chosen, switches between algorithms, ...); the
						non-generator function also draws a progress bar below these messages
	record, record_dir:	as in simulate_binary_generator: where the record of (t, m) points is kept
	params:				dict, optional
						Parameters of the rate functions, shared by name: each argument of hop, decay or donation after
						its fixed ones ((lattice, origin, direction) or (lattice, loc)) that params names receives its
						value, and the function is called as fun(lattice, loc, *values), in the order of its signature
						(arguments params does not name keep their defaults). This sweeps a parameter of jitted rate
						functions without compiling again: numba compiles them and the engines once per set of parameter
						types, not values (so keep the types fixed across a sweep, e.g. 1.0 rather than 1 for a float).
						Python rate functions take them the same way. A ValueError is raised if a key is not an argument
						of any of the rate functions.

	Yields
	------
	data:	simdata.SimData
			All data from time 0 up to the latest checkpoint, which is data.tmax

	Raises
	------
	ValueError:	for invalid arguments; if a rate function returns a negative, infinite or nan rate, or (rejection) a
				rate above its maximum; if the degree check fails
	TypeError:	if m_fun does not return an integer

	"""
	method, allowed = _method_choice(method, _OCCUPANCY_METHODS)
	_check_choice(engine, _ENGINES, 'engine')
	_check_record(record, record_dir)
	if statistics not in STATISTICS:
		raise ValueError(f'statistics must be one of {sorted(STATISTICS)}, not {statistics!r}')
	statistics = STATISTICS[statistics]
	max_occ = _INT32_MAX if max_occ is None else int(max_occ)
	if not 1 <= max_occ <= _INT32_MAX:
		raise ValueError(f'max_occ must be between 1 and {_INT32_MAX}')
	hop, decay, donation = _as_rate(hop, 'hop'), _as_rate(decay, 'decay'), _as_rate(donation, 'donation')
	bound = _bind_params({'hop': (hop, 3), 'decay': (decay, 2), 'donation': (donation, 2)}, params)
	hop, decay, donation = bound['hop'], bound['decay'], bound['donation']

	lattice = np.array(initial_state, dtype=np.int64, order='C')
	if lattice.ndim == 0:
		raise ValueError('initial_state must be an array of at least one dimension')
	if lattice.min() < 0 or lattice.max() > max_occ:
		raise ValueError('the occupations of initial_state must be between 0 and max_occ')
	lattice = lattice.astype(np.int32)
	if not obc and min(lattice.shape) < 2:
		raise ValueError('with periodic boundaries, every dimension of initial_state must be at least 2 sites long')
	binary = hop is None and max_occ == 1 and (decay is not None or donation is not None)
	if method == 'rejection' and statistics == 'bosonic' and not binary:
		raise ValueError("bosonic statistics need method='rejection_free': their stimulated factors have no useful bound")
	if method in ('bkl', 'queue') and not binary:
		raise ValueError(f"method={method!r} runs binary models only: no hops, max_occ=1, and a decay or a donation")
	if allowed is not None and not binary:
		for name in sorted(allowed & {'bkl', 'queue'}):
			_warn_unavailable(name, 'it runs binary models only: no hops, max_occ=1, and a decay or a donation')
		allowed = allowed - {'bkl', 'queue'}
		if 'rejection' in allowed:
			if statistics == 'bosonic':
				_warn_unavailable('rejection', 'bosonic statistics have no useful bound')
				allowed = allowed - {'rejection'}
			elif any(rate.max_rate is None for rate in (hop, decay, donation) if rate is not None):
				_warn_unavailable('rejection', 'every move type in use needs a max_rate, a bound on its rate')
				allowed = allowed - {'rejection'}
		if not allowed:
			raise ValueError('none of the methods listed can run this model')
		if len(allowed) == 1:		# one algorithm left: it runs as if named (without the warning of low acceptance)
			method, = allowed
	if binary:
		# every engine runs m = N (m_fun=bool, no separate N record); m_fun and track_n are applied to the output
		m0, m1 = operator.index(m_fun(0)), operator.index(m_fun(1))
		if method in (None, 'rejection_free', 'bkl', 'queue'):
			runs = _occupancy_as_binary(lattice, tmax, decay, donation, method, engine, obc, check_rates,
										save_final_state, time_interval, step_interval, verbose, record, record_dir,
										allowed)
		elif method == 'rejection':
			if obc and min(lattice.shape) < 3:
				raise ValueError('with obc, initial_state must be at least 3 sites wide in every dimension (including '
								 'padding)')
			for name, rate in (('donation', donation), ('decay', decay)):
				if rate is not None and rate.max_rate is None:
					raise ValueError(f"method='rejection' needs the max_rate of {name}, a bound on its rate")
			if check_rates:
				_warn_low_acceptance(_sample_acceptance_rate(lattice, None, decay, donation, 'indistinguishable', 1))
			runs = _occupancy_binary_rejection(lattice, tmax, decay, donation, engine, obc, save_final_state,
											   time_interval, step_interval, verbose, record, record_dir)
		else:
			runs = _run_occupancy(lattice, tmax, None, decay, donation, statistics, method, engine, 1, bool, obc,
								  False, check_rates, save_final_state, time_interval, step_interval, verbose, record,
								  record_dir)
		yield from _from_n(runs, m0, m1, track_n)
		return
	if method is None and statistics != 'bosonic' and all(rate.max_rate is not None
														   for rate in (hop, decay, donation) if rate is not None):
		choice = _occupancy_choice(lattice, hop, decay, donation, statistics, max_occ, m_fun, obc, engine, tmax)
		if choice is not None:
			if verbose:
				_console.message(f"Running {'rejection' if choice.method == 'rejection' else 'the Gillespie tree'} ({choice.engine}) "
					  f"({choice.reason})")
			yield from _occupancy_switching(lattice, tmax, hop, decay, donation, statistics, max_occ, m_fun, obc,
											track_n, check_rates, save_final_state, time_interval, step_interval,
											verbose, record, record_dir, choice)
			return
	elif method == 'rejection' and check_rates and allowed is None:
		_warn_low_acceptance(_sample_acceptance_rate(lattice, hop, decay, donation, statistics, max_occ))
	if method is None or method == 'rejection_free':
		method = 'gillespie_tree'
	yield from _run_occupancy(lattice, tmax, hop, decay, donation, statistics, method, engine, max_occ, m_fun, obc,
							  track_n, check_rates, save_final_state, time_interval, step_interval, verbose, record,
							  record_dir)


def _run_occupancy(lattice, tmax, hop, decay, donation, statistics, method, engine, max_occ, m_fun, obc, track_n,
				   check_rates, save_final_state, time_interval, step_interval, verbose, record, record_dir, records=None,
				   t_start=0., drive=None):
	r"""
	Runs the occupancy engines: method 'gillespie_tree' or 'rejection', with validated arguments ('lattice' is an int32
	array of occupations between 0 and max_occ, 'statistics' is canonical, the move types are Rates or None). With
	'drive', the engine is driven from t_start (see "engine switching"), with records = (record, n_record), the
	_FlipRecords of the run.

	"""
	shape = lattice.shape
	dim = len(shape)
	if obc and min(shape) < 3:
		raise ValueError('with obc, initial_state must be at least 3 sites wide in every dimension (including padding)')
	if not obc and min(shape) < 2:
		raise ValueError('with periodic boundaries, every dimension of initial_state must be at least 2 sites long')
	degrees = []
	for name, rate in (('hop', hop), ('decay', decay), ('donation', donation)):
		if rate is None:
			degrees.append(0)
			continue
		degree = 1 if rate.degree is None else rate.degree
		if not (isinstance(degree, (int, np.integer)) and 0 <= degree <= dim):
			raise ValueError(f'the degree of {name} must be an integer between 0 and the lattice dimension ({dim}), '
							 f'not {degree!r}')
		degrees.append(int(degree))
	if method == 'rejection':
		max_rates = _validate_max_rates(dim, hop, decay, donation)

	funs = [None if rate is None else rate.fun for rate in (hop, decay, donation)]
	jitted = all(_is_jitted(f) for f in funs if f is not None) and (m_fun is bool or _is_jitted(m_fun))
	if engine == 'numba':
		if not jitted:
			raise ValueError("engine='numba' needs every rate function in use, and m_fun unless it is bool, to be "
							 "numba-jitted (@numba.njit)")
	compiled = jitted and engine != 'python'

	model = _Model(lattice, *funs, *degrees, statistics, max_occ, m_fun, obc)
	if records is None:
		record = _FlipRecord(record, record_dir, verbose)
		n_record = _FlipRecord(record.mode, record_dir, verbose) if track_n else None
	else:
		record, n_record = records
	engine_name = 'numba' if compiled else 'python'
	if method == 'rejection':
		generator = _numba_rejection_generator if compiled else _rejection_generator
		runs = generator(model, tmax, *max_rates, save_final_state, time_interval, step_interval, verbose, record,
						 n_record, t_start=t_start, drive=drive)
		name = f'rejection ({engine_name})'
	else:
		if check_rates:
			message = _check_degrees(model)
			if message is not None:
				raise ValueError(message + ' Declare a larger degree, or use check_rates=False to skip this check.')
		generator = _numba_rejection_free_generator if compiled else _python_generator
		runs = generator(model, tmax, track_n, save_final_state, time_interval, step_interval, verbose, record,
						 n_record, t_start=t_start, drive=drive)
		name = f'the Gillespie tree ({engine_name})'
	if drive is None:		# a driven engine's run sets its own log (see "engine switching")
		runs = _logged(runs, name)
	yield from runs


def _from_n(runs, m0, m1, track_n):
	r"""
	Maps the SimData of a binary model whose m is the number of occupied sites, N, to m_fun, which has m0 = m_fun(0) and
	m1 = m_fun(1): m = m0*(sites - N) + m1*N. With track_n, particle_data is the SimData of N. The arrays are read-only
	and shared, never copied: if m_fun agrees with bool, m and particle_data hold the very same tlist and mlist.

	"""
	for data in runs:
		if (m0, m1) == (0, 1):
			if not track_n:
				yield data
				continue
			out = sd.SimData(data.n, data.tmax, data.tlist, data.mlist)
		elif m0 == m1:		# m never changes: only its initial point
			out = sd.SimData(data.n, data.tmax, data.tlist[:1], m0*data.n + 0*data.mlist[:1])
		else:
			out = sd.SimData(data.n, data.tmax, data.tlist, m0*data.n + (m1 - m0)*np.asarray(data.mlist, dtype=np.int64))
		for name in ('final_state', 'algorithm_log'):
			if hasattr(data, name):
				setattr(out, name, getattr(data, name))
		if track_n:
			out.particle_data = data
		yield out


def _occupancy_as_binary(lattice, tmax, decay, donation, method, engine, obc, check_rates, save_final_state,
						 time_interval, step_interval, verbose, record, record_dir, allowed=None):
	r"""
	Runs a binary occupancy model (no hops, max_occ=1, see simulate_occupancy_generator) with method None,
	'rejection_free', 'bkl' or 'queue' through the binary engines, with the flip rate decay(lattice, loc) at occupied
	sites and donation(lattice, loc) at empty ones (every statistics preset has factor 1 at max_occ=1). If the compiled
	Gillespie tree is chosen, it runs the rate functions as given. Either way, m is the number of occupied sites, N
	(see _from_n). 'allowed': as in _run_binary.

	"""
	dim = lattice.ndim
	degrees = []
	for name, rate in (('decay', decay), ('donation', donation)):
		if rate is not None:
			degree = 1 if rate.degree is None else rate.degree
			if not (isinstance(degree, (int, np.integer)) and 0 <= degree <= dim):
				raise ValueError(f'the degree of {name} must be an integer between 0 and the lattice dimension ({dim}), '
								 f'not {degree!r}')
			degrees.append(int(degree))
	degree = max(degrees)
	if obc and min(lattice.shape) < 3:
		raise ValueError('with obc, initial_state must be at least 3 sites wide in every dimension (including padding)')
	dec = None if decay is None else decay.fun
	don = None if donation is None else donation.fun
	if dec is not None and don is not None:
		def flip(lattice, loc):
			return dec(lattice, loc) if lattice[loc] else don(lattice, loc)
	elif dec is not None:
		def flip(lattice, loc):
			return dec(lattice, loc) if lattice[loc] else 0.
	else:
		def flip(lattice, loc):
			return 0. if lattice[loc] else don(lattice, loc)
	jitted = all(_is_jitted(f) for f in (dec, don) if f is not None)

	def tree(state=lattice, records=None, t_start=0., drive=None, verbose=verbose, engine='numba'):
		r"""The Gillespie tree (compiled by default), statically, or driven from state at t_start (see "engine
		switching")."""
		return _run_occupancy(state, tmax, None, decay, donation, 'indistinguishable', 'gillespie_tree', engine, 1,
							  bool, obc, False, check_rates and drive is None, save_final_state, time_interval,
							  step_interval, verbose, record, record_dir, records=records, t_start=t_start, drive=drive)
	rejection = rejection_run = None
	rejection_allowed = method is None and (allowed is None or 'rejection' in allowed)
	bounded = all(rate.max_rate is not None for rate in (decay, donation) if rate is not None)
	if rejection_allowed and not bounded and allowed is not None:
		_warn_unavailable('rejection', 'every move type in use needs a max_rate, a bound on its rate')
	elif rejection_allowed and allowed is not None and engine == 'numba' and not jitted:
		_warn_unavailable('rejection', "engine='numba' needs jitted rate functions")
	elif rejection_allowed and bounded:
		rejection_run = lambda: _occupancy_binary_rejection(lattice, tmax, decay, donation, engine, obc,
															save_final_state, time_interval, step_interval, verbose,
															record, record_dir)
		rejection = _binary_rejection_option(lattice, obc, decay, donation, engine, tmax)
		if rejection is not None:
			rejection.run = lambda: _occupancy_binary_rejection(lattice, tmax, decay, donation, rejection.engine, obc,
																save_final_state, time_interval, step_interval,
																verbose, record, record_dir)
			names = ('the rate function of donation', 'the rate function of decay')
			rejection.start = lambda state, rec, t, drive, verbose: _binary_rejection_generator(
				state, None if donation is None else donation.fun, None if decay is None else decay.fun, rejection.max0,
				rejection.max1, names, rejection.engine == 'numba', tmax, obc, save_final_state, time_interval,
				step_interval, verbose, rec, t, drive)
	tree_funs = (_no_hop, dec or _no_site_rate, don or _no_site_rate, _m_bool)
	yield from _run_binary(lattice, flip, jitted, degree, obc, tmax, method, engine, check_rates, None, save_final_state,
						   time_interval, step_interval, verbose, 1.75, record, record_dir, tree, tree_funs, rejection,
						   allowed, rejection_run)


def _occupancy_binary_rejection(lattice, tmax, decay, donation, engine, obc, save_final_state, time_interval,
								step_interval, verbose, record, record_dir):
	r"""Runs a binary occupancy model (see _occupancy_as_binary) on the binary rejection engine, with its bounds."""
	max1 = 0. if decay is None else _site_bound(decay.max_rate, 'decay')
	max0 = 0. if donation is None else _site_bound(donation.max_rate, 'donation')
	return _run_binary_rejection(lattice, None if donation is None else donation.fun, None if decay is None else decay.fun,
								 max0, max1, ('the rate function of donation', 'the rate function of decay'), engine,
								 tmax, obc, save_final_state, time_interval, step_interval, verbose, record, record_dir)


# ---- engine switching (method=None) ---- #
r"""
With method=None and a bound on every rate, a run starts with the algorithm estimated to be the cheapest (see
_binary_rejection_option and _occupancy_choice), and _switching_run revises the choice during the run, between rejection
and the rejection-free algorithms. The engines are driven (see _Drive and _segment in _common.py): each runs the
segments the driver sends, which end at a time (the horizon) or after a number of moves, and between segments the driver
reads what the engine reports and decides whether to switch.

Decision points come after budgets of work, independent of the user's checkpoints: the first after _FIRST_BUDGET
seconds of estimated work, each next one after twice as much, up to _MAX_BUDGET (from _FIRST_BUDGET again after a
switch). A budget becomes a segment through the current estimate of the cost per unit of simulated time:
	rejection:			R*c, with c the cost of a proposal
	rejection-free:		a*R*c, with c the cost of a move
where R is the proposal rate of rejection (exact, from the bounds and the current number of carriers) and a its
acceptance (when rejection runs: its accepted moves over its proposals, over at least _MIN_PROPOSALS proposals; when a
rejection-free algorithm runs: its total rate over R, exact). An algorithm that has run uses its measured c (wall time
over its proposals or moves), the others the cost table, plus the excess cost of a rate call over the table's, inferred
from the running algorithm (every candidate counts its rate calls per proposal or move). Pausing a compiled engine
costs some tens of microseconds, under 1% of the shortest budget.

The run switches when another algorithm is estimated _SWITCH_SPEEDUP times cheaper, and its saving over the next stretch
of the run (as long as the run so far, at most the rest of it) is _SWITCH_PAYBACK times its cost of starting (its setup,
plus compiling or tabulating the first time): so a switch pays for itself twice over, and the run does not switch back
and forth on noise.

A switch happens at the end of a segment: a time fixed in advance, or the time of a move. These are stopping times, and
the process is Markov, so starting the next engine from the state at that time samples the same process: runs with
method=None are exact. The timing of the decisions makes them reproducible only in distribution (name the method and
engine for identical trajectories from a seed). Pausing does not change an engine's trajectory (it keeps its pending
event), so a run that never switches is identical to a run of its first algorithm. All engines append to the same
records; the SimData of a run carry the algorithms used, with their start times, as algorithm_log.

"""
_FIRST_BUDGET = 0.01		# seconds of work before the first decision point
_MAX_BUDGET = 0.1			# the longest stretch of work between decision points (seconds)
_SWITCH_SPEEDUP = 1.3		# switch only to an algorithm estimated this many times cheaper...
_SWITCH_PAYBACK = 2.		# ...whose saving over the next stretch is this many times its cost of starting
_MIN_PROPOSALS = 200		# the acceptance of rejection is measured over at least this many proposals

class _CandidateUnavailable(Exception):
	r"""Raised when a candidate cannot run the model (BKL whose rate check fails)."""

class _Candidate:
	r"""
	An algorithm _switching_run can run. 'name' (for messages and algorithm_log); 'rejection' (its cost is per proposal,
	else per move); 'cost' (seconds per proposal or move, from the cost table, for rejection a pair: per proposal, and
	per accepted one) and 'calls' (rate calls per proposal or move); 'setup' (estimated seconds to start it) and 'once'
	(seconds of compiling or tabulating, the first time); 'estimate' (the estimated cost of the whole run, which orders
	the candidates at the start); and start(lattice, t_start, drive, first), which returns its engine, driven.

	"""
	def __init__(self, name, rejection, cost, calls, setup, once, estimate, start):
		self.name, self.rejection, self.cost, self.calls = name, rejection, cost, calls
		self.setup, self.once, self.estimate, self.start = setup, once, estimate, start
		self.wall = 0.		# measured seconds in its segments...
		self.units = 0		# ...and its proposals or moves in them

	def table(self, acceptance):
		r"""Seconds per proposal or move, from the cost table."""
		if self.rejection:
			return self.cost[0] + acceptance*self.cost[1]
		return self.cost

	def unit_cost(self, excess, acceptance):
		r"""Seconds per proposal or move: measured if it has run, else the table plus 'excess' per rate call."""
		if self.units > 0:
			return self.wall/self.units
		return self.table(acceptance) + self.calls*excess

	def excess(self, acceptance):
		r"""The measured cost of a rate call beyond the table's (0 if it has not run, or calls no rate functions)."""
		if self.units == 0 or self.calls == 0:
			return 0.
		return max(0., (self.wall/self.units - self.table(acceptance))/self.calls)


def _switching_run(candidates, first, bound_rate, acceptance, lattice, tmax, time_interval, step_interval, verbose):
	r"""
	Runs a model with method=None, switching between the candidates (see "engine switching"), and yields the SimData at
	the user's checkpoints. 'first' is the candidate to start with, bound_rate(carriers) the proposal rate of rejection,
	acceptance the sampled acceptance of rejection on the initial state.

	"""
	big = np.iinfo(np.int64).max
	interval = tmax if time_interval is None or time_interval <= 0. else time_interval
	user_steps_max = big if step_interval is None or step_interval <= 0 else step_interval
	candidates = list(candidates)
	log = []
	run_start = time.perf_counter()

	def launch(cand, state, t):
		r"""Starts cand from state at time t: its generator (set up) and its _Drive."""
		drive = _Drive()
		w = time.perf_counter()
		gen = cand.start(state, t, drive, not log)
		next(gen)
		cand.setup, cand.once = time.perf_counter() - w, 0.
		log.append((t, cand.name))
		return gen, drive

	order = [first] + sorted((c for c in candidates if c is not first), key=lambda c: c.estimate)
	gen = None
	for cand in order:
		try:
			gen, drive = launch(cand, lattice, 0.)
		except _CandidateUnavailable as e:
			candidates.remove(cand)
			if verbose:
				_console.message(f'{cand.name} cannot run this model: {e}')
			continue
		current = cand
		break
	if verbose and current is not first:
		_console.message(f'Running {current.name}')

	t = last_user = 0.
	user_steps = 0
	budget = _FIRST_BUDGET
	moves_seen = proposals_seen = 0		# the drive's counters at the end of the last segment
	window_moves = window_proposals = 0	# rejection: moves and proposals not yet counted in the acceptance
	while t < tmax:
		next_user = min(last_user + interval, tmax)
		R = bound_rate(drive.carriers)
		unit = current.unit_cost(0., acceptance)
		per_time = R*unit*(1. if current.rejection else acceptance)
		horizon = min(t + budget/per_time, next_user) if per_time > 0. else next_user
		left = user_steps_max - user_steps
		steps = min(max(1, int(budget/unit)), left)
		user = horizon >= next_user or steps == left
		w = time.perf_counter()
		data = gen.send((horizon, steps, user))
		wall = time.perf_counter() - w

		moves, proposals = drive.moves - moves_seen, drive.proposals - proposals_seen
		moves_seen, proposals_seen = drive.moves, drive.proposals
		user_steps += moves
		t = drive.t
		current.wall += wall
		current.units += proposals if current.rejection else moves
		if current.rejection:
			window_moves += moves
			window_proposals += proposals
			if window_proposals >= _MIN_PROPOSALS:
				acceptance = window_moves/window_proposals
				window_moves = window_proposals = 0
		else:
			R = bound_rate(drive.carriers)
			acceptance = min(1., drive.total_rate/R) if R > 0. else 1.

		if user and (t >= next_user or user_steps >= user_steps_max):
			data.algorithm_log = list(log)
			yield data
			last_user, user_steps = t, 0
		if t >= tmax:
			break
		budget = min(2.*budget, _MAX_BUDGET)

		# the decision
		R = bound_rate(drive.carriers)
		excess = current.excess(acceptance)
		def cost_per_time(c):
			return R*c.unit_cost(excess, acceptance)*(1. if c.rejection else acceptance)
		now = cost_per_time(current)
		others = [c for c in candidates if c is not current]
		if not others or not now > 0.:
			continue
		best = min(others, key=cost_per_time)
		then = cost_per_time(best)
		if not then*_SWITCH_SPEEDUP < now:
			continue
		stretch = min(time.perf_counter() - run_start, (tmax - t)*now)
		if not stretch*(1. - then/now) > _SWITCH_PAYBACK*(best.setup + best.once):
			continue
		try:
			new_gen, new_drive = launch(best, drive.get_state(), t)
		except _CandidateUnavailable as e:
			candidates.remove(best)
			if verbose:
				_console.message(f'{best.name} cannot run this model: {e}')
			continue
		gen.close()
		if verbose:
			_console.message(f'Switched to {best.name} at t = {t:.4g} (acceptance {acceptance:.2g}: ~{then:.3g} s vs '
				  f'~{now:.3g} s of work per unit of time)')
		gen, drive, current = new_gen, new_drive, best
		moves_seen = proposals_seen = window_moves = window_proposals = 0
		budget = _FIRST_BUDGET
	gen.close()


def _occupancy_switching(lattice, tmax, hop, decay, donation, statistics, max_occ, m_fun, obc, track_n, check_rates,
						 save_final_state, time_interval, step_interval, verbose, record, record_dir, choice):
	r"""
	Runs an occupancy model (not binary) with method=None and bounds, starting with the choice of _occupancy_choice, and
	switching between rejection and the Gillespie tree (see "engine switching").

	"""
	dim = lattice.ndim
	hop_max, dec_max, don_max = _validate_max_rates(dim, hop, decay, donation)
	carrier_rate = sum(hop_max) + dec_max
	n_sites = lattice[tuple(slice(1, -1) for _ in lattice.shape)].size if obc else lattice.size
	records = (_FlipRecord(record, record_dir, verbose), None)
	if track_n:
		records = (records[0], _FlipRecord(records[0].mode, record_dir, verbose))
	unchecked = [check_rates]		# the degree check of the tree (which needs the degrees), at its first start only

	def starter(method, engine):
		def start(state, t, drive, first):
			check = unchecked[0] and method == 'gillespie_tree'
			if check:
				unchecked[0] = False
			return _run_occupancy(state, tmax, hop, decay, donation, statistics, method, engine, max_occ, m_fun, obc,
								  track_n, check, save_final_state, time_interval, step_interval, verbose if first else False,
								  record, record_dir, records=records, t_start=t, drive=drive)
		return start
	candidates = []
	for method, engine, estimate in choice.options:
		numba = engine == 'numba'
		if method == 'rejection':
			cand = _Candidate(f'rejection ({engine})', True, _PROPOSAL_COST['occupancy', engine], 1,
							  n_sites*(30e-9 if numba else 150e-9), choice.compile['rejection'] if numba else 0.,
							  estimate, starter(method, engine))
		else:
			per_move, per_rate = _TREE_MOVE_COST[engine]
			cand = _Candidate(f'the Gillespie tree ({engine})', False, per_move + choice.rates_per_move*per_rate,
							  choice.rates_per_move, n_sites*(30e-9 + choice.rates_per_site*per_rate),
							  choice.compile['gillespie_tree'] if numba else 0., estimate, starter(method, engine))
		if (method, engine) == (choice.method, choice.engine):
			first = cand
		candidates.append(cand)
	# one engine per algorithm: the chosen one, and the cheaper engine of the other algorithm
	kept = [first]
	for cand in sorted(candidates, key=lambda c: c.estimate):
		if cand.rejection != first.rejection:
			kept.append(cand)
			break
	yield from _switching_run(kept, first, lambda C: C*carrier_rate + n_sites*don_max, choice.acceptance, lattice, tmax,
							  time_interval, step_interval, verbose)


def _binary_switching(lattice, rate_fun, degree, obc, tmax, K, t_rf, costs, check_rates, save_final_state,
					  time_interval, step_interval, verbose, record, record_dir, tree, rejection, start_method, tree_once,
					  max_heap_factor, tree_engine='numba', listed=False):
	r"""
	Runs a binary model with method=None and bounds (see _run_binary), switching between rejection, BKL, and the
	compiled Gillespie tree or the queue (those of them that can run it, as 'costs' lists), starting with start_method
	(see "engine switching"). The tree runs on tree_engine; 'listed': the algorithms come from a collection of methods
	(a failed rate check of BKL is then warned about).

	"""
	d = lattice.ndim
	n_sites = math.prod([s - 2 for s in lattice.shape]) if obc else lattice.size
	rec = _FlipRecord(record, record_dir, verbose)
	numba = rejection.engine == 'numba'
	candidates = [_Candidate(f'rejection ({rejection.engine})', True, _PROPOSAL_COST['binary', rejection.engine], 1,
							 n_sites*(12e-9 if numba else 25e-9), rejection.compile_time, rejection.cost,
							 lambda state, t, drive, first: rejection.start(state, rec, t, drive, verbose if first else False))]
	if 'bkl' in costs and costs['bkl'] < math.inf:
		table = []
		def bkl_start(state, t, drive, first):
			if not table:
				if verbose and first:
					_console.begin('Tabulating rates...')
				rate_class_lookup, rate_lookup = tabulate_rates(rate_fun, d, neighbor_degree=degree)
				if verbose and first:
					_console.done(f' done ({len(rate_lookup)} rate classes).')
				if np.any(rate_lookup < 0) or np.any(np.isnan(rate_lookup)):
					raise ValueError('the rate function returned a negative or nan rate; rates must be non-negative')
				if check_rates:
					mismatch = _check_rate_table(rate_fun, lattice, degree, obc, rate_class_lookup, rate_lookup)
					if mismatch is not None:
						reason = (f'its rate check failed: the rates depend on more than the sites within degree '
								  f'{degree} (e.g. on the position of the site, as with disorder)')
						if listed:
							_warn_unavailable('bkl', reason)
						raise _CandidateUnavailable(reason)
				table.append((rate_class_lookup, rate_lookup))
			return _bkl_generator(state, *table[0], tmax, degree, obc, save_final_state, time_interval, step_interval,
								  verbose if first else False, rec, t, drive)
		candidates.append(_Candidate('BKL', False, _BKL_FLIP_COST, 0, n_sites*30e-9,
									 2**K*(t_rf + _TABLE_COST_PER_CONFIG), costs['bkl'], bkl_start))
	if 'gillespie_tree' in costs:
		if tree_engine == 'numba':
			per_flip, setup = _TREE_COST_PER_RATE*K, n_sites*50e-9
		else:
			per_move, per_rate = _TREE_MOVE_COST['python']
			per_flip, setup = per_move + K*per_rate, n_sites*(1e-6 + K*per_rate)
		candidates.append(_Candidate(f'the Gillespie tree ({tree_engine})', False, per_flip, K, setup, tree_once,
									 costs['gillespie_tree'],
									 lambda state, t, drive, first: tree(state, (rec, None), t, drive,
																		 verbose if first else False, tree_engine)))
	if 'queue' in costs:
		candidates.append(_Candidate('the queue', False, _QUEUE_COST_PER_RATE*K*t_rf, K, n_sites*(t_rf + 1e-6), 0.,
									 costs['queue'],
									 lambda state, t, drive, first: _queue_generator(
										 state, rate_fun, tmax, degree, obc, save_final_state, time_interval,
										 step_interval, verbose if first else False, max_heap_factor, rec, t, drive)))
	names = {'rejection': 'rejection', 'bkl': 'BKL', 'gillespie_tree': 'the Gillespie tree', 'queue': 'the queue'}
	first = next(c for c in candidates if c.name.startswith(names[start_method]))
	max0, max1 = rejection.max0, rejection.max1
	yield from _switching_run(candidates, first, lambda N1: N1*max1 + (n_sites - N1)*max0, rejection.acceptance,
							  lattice, tmax, time_interval, step_interval, verbose)


# ---- conveniences ---- #
def bin_to_spin(i: int | np.integer[Any]) -> int:
	r"""
	Returns 1 if the i is odd, and -1 if i is even.
	"""
	return 1 if (i & 1) else -1


# ---- user-facing adjacency functions ---- #
_USER_TEMPLATE_CACHE = [] # list indexed by dimension, contining tuples of tuples of neighbors for each adjacency degree

def get_neighbors(loc: tuple[int, ...], degree: int = 1, shape: Optional[tuple[int, ...]] = None) -> list[tuple[int, ...]]:
	r"""
	Returns the multi-indices of neighboring lattice sites on a hypercubic lattice with periodic boundary conditions.

	Parameters
	----------
	loc:    tuple[int, ...]
			multi-index on a hypercubic lattice to find the neighbors of
	degree: int, optional. Default is 1
			adjacency degree of the neighbors to return, equal to the codimension of the boundary between loc and the neighbors
	shape:  tuple[int, ...], optional. Default is None
			shape of the overall lattice, used for periodic boundary condition wrapping.
			If omitted, it is assumed that loc is very far from the boundaries. Note that if loc[i] == 0, then get_neighbors
			will return multi-indices with negative values if shape is not included.

	Returns
	-------
	neighbor_list:  list[tuple[int, ...]]
	List of multi-indices of all neighbors of loc with the specified adjacency degree

	"""
	dim = len(loc)

	if degree == 0:
		return [loc]

	if degree < 0 or degree > dim:
		raise ValueError(f"Degree must be between 1 and the dimension of the coordinate ({dim}).")

	global _USER_TEMPLATE_CACHE

	# 1. Expand the outer list on-the-fly if this dimension exceeds current tracking
	if dim >= len(_USER_TEMPLATE_CACHE):
		# Grow the list with None placeholders up to the required dimension size
		for _ in range(len(_USER_TEMPLATE_CACHE), dim + 1):
			_USER_TEMPLATE_CACHE.append(None)

	# 1. One-Shot Generation: If this specific dimension row is unpopulated, prime it entirely
	if _USER_TEMPLATE_CACHE[dim] is None:
		# Pre-allocate buckets for degree 0 up to degree dim
		degree_buckets = [[] for _ in range(dim + 1)]

		for relloc in itprod((-1, 0, 1), repeat=dim):
			manhattan_dist = sum(map(abs, relloc))
			degree_buckets[manhattan_dist].append(relloc)
		_USER_TEMPLATE_CACHE[dim] = tuple([tuple(bucket) for bucket in degree_buckets])

	neighbor_template = _USER_TEMPLATE_CACHE[dim][degree]

	if shape is not None:
		return [
			tuple([(l+n) % s for l, n, s in zip(loc, neighbor, shape)])
			for neighbor in neighbor_template
		]
	else:
		return [
			tuple([(l+n) for l, n in zip(loc, neighbor)])
			for neighbor in neighbor_template
		]
