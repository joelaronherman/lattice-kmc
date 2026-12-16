r"""
Kinetic Monte Carlo simulation of lattice models with multiple occupancy: continuous time Markov chains on a hypercubic
lattice of occupation numbers 0..max_occ, with three kinds of moves, each at a rate set by a user-defined function of the
local configuration:

	hop:		a particle moves from a site to a nearest neighbor (Kawasaki move; conserves the particle number)
	decay:		a particle leaves a site to the bath
	donation:	the bath adds a particle to a site

A model is three move types, each a Rate (its rate function, plus what each algorithm needs), and a statistics preset.
Two algorithms run the same models, each with a Python and a compiled (numba) engine:

	'gillespie_tree':	the rates of all possible moves are cached and summed in one sum tree per move type (one leaf per
						site), and after each move only the rates that can have changed are recomputed (see "update
						stencils"). Every step is a move. Supports every statistics preset.
	'rejection':		moves are proposed at the user's maximum rates, and accepted with probability rate/maximum. Rates
						are only computed for proposed moves, and nothing is cached. Fastest when most proposals are
						accepted. Does not support bosonic statistics.

The user-facing functions are in api.py (simulate_occupancy, simulate_occupancy_generator); this module also holds the
initializers init_occupancy_lattice and init_occupancy_lattice_from_mask, and hop_directions.

"""
import math
import random
import operator
from itertools import product as itprod
from typing import Any, Optional, Union

import numpy as np
import numpy.typing as npt
import numba as nb

from ._common import (_console, _unbind, _degree_offsets, _nb_seed, _row_tuple, _unravel_tuple, _python_unravel, _python_ravel,
					  _write_site, _segment, _tree_set, _tree_build, _tree_pick)

STATISTICS = {'distinguishable': 'distinguishable', 'maxwell': 'distinguishable',
			  'indistinguishable': 'indistinguishable', 'site': 'indistinguishable',
			  'bosonic': 'bosonic'}
_INT32_MAX = int(np.iinfo(np.int32).max)
_GHOST_DEPTH = 2				# ghost layers on each side of every axis, with periodic boundaries
_NUM_CHECK_SAMPLES = 32			# moves of each type sampled by the degree check
_CHECK_RADIUS = 2				# the degree check perturbs sites up to this distance (along every axis) from a move's sites
_MAX_RATE_TOLERANCE = 1e-12		# relative excess of a rate over its declared maximum that is forgiven as rounding



def hop_directions(dim: int) -> list[tuple[int, ...]]:
	r"""The 2*dim nearest-neighbor hop directions, in the order the engine uses: +e_0, -e_0, +e_1, -e_1, ..."""
	out = []
	for k in range(dim):
		for s in (1, -1):
			out.append(tuple(s if i == k else 0 for i in range(dim)))
	return out


# -- initialization functions -- #
_FILLINGS = ('mean', 'fluence', 'exact')

def _place(n_sites: int, f: float, max_occ: Optional[int], clump: int, filling: str, rng) -> npt.NDArray[np.int64]:
	r"""Random occupations of n_sites sites (see init_occupancy_lattice for the arguments)."""
	if filling not in _FILLINGS:
		raise ValueError(f"filling must be 'mean', 'fluence' or 'exact', not {filling!r}")
	if not f >= 0:		# (also refuses nan)
		raise ValueError("'f' must be a non-negative number")
	if not (isinstance(clump, (int, np.integer)) and clump >= 1):
		raise ValueError("'clump' must be a positive integer")
	if max_occ is not None and max_occ < clump:
		raise ValueError("'clump' cannot exceed max_occ")
	capacity = None if max_occ is None else int(max_occ//clump)		# clumps per site
	if capacity is not None and filling != 'fluence' and f > capacity*clump:
		raise ValueError(f'f = {f} does not fit: at most {capacity*clump} particles per site (max_occ = {max_occ}, '
						 f'clump = {clump})')

	# 'counts': the number of clumps on each site
	if filling == 'exact':
		n_clumps = int(round(f*n_sites/clump))
		if capacity is None:
			counts = np.bincount(rng.integers(0, n_sites, size=n_clumps), minlength=n_sites) if n_sites else np.zeros(0, int)
		else:
			counts = np.bincount(rng.choice(capacity*n_sites, size=n_clumps, replace=False)//capacity, minlength=n_sites)
	elif filling == 'mean' and capacity is not None:
		counts = rng.binomial(capacity, f/(capacity*clump), size=n_sites)
	else:
		counts = rng.poisson(f/clump, size=n_sites)
		if capacity is not None:		# 'fluence': the clumps that do not fit are lost
			counts = np.minimum(counts, capacity)
	return clump*counts.astype(np.int64)

def init_occupancy_lattice(
		shape: tuple[int, ...],
		f: float,
		max_occ: Optional[int] = None,
		clump: int = 1,
		obc: bool = False,
		boundary_val: int = 0,
		dtype: npt.DTypeLike = np.int32,
		rng: Optional[np.random.Generator] = None,
		filling: str = 'mean'
	) -> npt.NDArray[np.integer[Any]]:
	r"""
	A random lattice of occupation numbers. Particles are placed in clumps of 'clump' particles, e.g. the phonons that
	one absorbed photon creates. With max_occ, a site has room for s = max_occ//clump clumps. By default, every site is
	independent, with mean occupation f; 'filling' selects other distributions.

	Parameters
	----------
	shape:			tuple[int, ...]
					Shape of the lattice (excluding the padding, with obc)
	f:				float
					Mean number of particles per site; with filling='fluence', the mean number delivered per site, before
					losses
	max_occ:		int, optional
					Maximum occupation of a site. Default is None: no maximum.
	clump:			int, default is 1
					Number of particles placed together
	obc:			bool, default is False
					If True, a padding layer one site thick is added on every side, filled with boundary_val
	boundary_val:	int, default is 0
					Occupation of the padding, with obc
	dtype:			default is numpy.int32
	rng:			numpy.random.Generator, optional. Default is numpy.random.default_rng().
	filling:		'mean', 'fluence' or 'exact', default is 'mean'
					'mean':		independent sites with mean occupation f. The number of clumps on a site is Poisson
								distributed with mean f/clump or, with max_occ, binomial: each of the s places for a clump
								is filled with probability f/(s*clump) (with max_occ=1, as in init_bin_lattice).
					'fluence':	independent sites, each receiving a Poisson distributed number of clumps with mean
								f/clump. Clumps that do not fit within max_occ are lost, as light reflected by a saturated
								site, so the mean occupation is below f, and f can exceed max_occ. Without max_occ, the
								same as 'mean'.
					'exact':	a fixed total of round(f*N/clump) clumps for N sites, placed uniformly at random (with
								max_occ, among the free places). For example, to fix the density of a model with hops
								only, which conserves the number of particles.

	Returns
	-------
	numpy.ndarray of shape 'shape' (each dimension 2 larger with obc)

	"""
	if rng is None:
		rng = np.random.default_rng()
	values = _place(math.prod(shape), f, max_occ, clump, filling, rng).reshape(shape)
	if not obc:
		return values.astype(dtype)
	out = np.full(tuple(s + 2 for s in shape), boundary_val, dtype=dtype)
	out[tuple(slice(1, -1) for _ in shape)] = values
	return out

def init_occupancy_lattice_from_mask(
		mask: npt.ArrayLike,
		f: float,
		default: Union[int, npt.ArrayLike] = 0,
		max_occ: Optional[int] = None,
		clump: int = 1,
		dtype: npt.DTypeLike = np.int32,
		rng: Optional[np.random.Generator] = None,
		filling: str = 'mean'
	) -> npt.NDArray[np.integer[Any]]:
	r"""
	Flexible version of init_occupancy_lattice: randomizes the sites where mask is True as init_occupancy_lattice does
	(f is per masked site), and gives every other site its value from 'default'.

	Parameters
	----------
	mask:		boolean array: where to randomize. Its shape is the shape of the returned lattice (with obc, include the
				padding in the mask, as False).
	f, max_occ, clump, dtype, rng, filling:	as in init_occupancy_lattice
	default:	int, or an array of the same shape as mask, default is 0
				The values of the sites outside the mask (where mask is True, an array's values are ignored). An array
				allows boundaries or backgrounds that are not uniform.

	Returns
	-------
	numpy.ndarray of the shape of mask

	"""
	if rng is None:
		rng = np.random.default_rng()
	mask = np.asarray(mask, dtype=bool)
	default = np.asarray(default)
	if default.ndim and default.shape != mask.shape:
		raise ValueError(f'default must be a number or an array of the shape of mask {mask.shape}, not {default.shape}')
	out = np.empty(mask.shape, dtype=dtype)
	out[...] = default
	out[mask] = _place(int(np.count_nonzero(mask)), f, max_occ, clump, filling, rng)
	return out


# -- simulation -- #

def _positive_bound(value, what):
	r"""A bound on a rate as a float, or a ValueError naming 'what' if it is not a positive finite number."""
	try:
		value = float(value)
	except (TypeError, ValueError):
		raise ValueError(f'{what} must be a number, not {value!r}') from None
	if not 0. < value < math.inf:
		raise ValueError(f'{what} must be positive and finite, not {value}')
	return value

def _site_bound(max_rate, name):
	r"""
	The bound of a decay or donation from its max_rate: a number, or a pair (bound of donations, bound of decays), of
	which a donation reads the first entry and a decay the second (so one flip Rate serves as both, see Rate).

	"""
	if np.ndim(max_rate) == 0:
		return _positive_bound(max_rate, f'the max_rate of {name}')
	if len(max_rate) != 2:
		raise ValueError(f'the max_rate of {name} must be a number or a pair (bound of donations, bound of decays), not '
						 f'{max_rate!r}')
	entry = 1 if name == 'decay' else 0
	return _positive_bound(max_rate[entry], f"the {('first', 'second')[entry]} entry of the max_rate of {name}")

def _validate_max_rates(dim, hop, decay, donation):
	r"""The maximum rates for method='rejection', as (list of 2*dim hop maxima, decay maximum, donation maximum)."""
	positive = _positive_bound
	hop_max = [0.]*(2*dim)
	if hop is not None:
		if hop.max_rate is None:
			raise ValueError("method='rejection' needs the max_rate of hop, a bound on its rate")
		if np.ndim(hop.max_rate) == 0:
			hop_max = [positive(hop.max_rate, 'the max_rate of hop')]*(2*dim)
		else:
			if len(hop.max_rate) != 2*dim:
				raise ValueError(f'the max_rate of hop must be a number or a sequence of 2*dim = {2*dim} numbers (one per '
								 f'direction of hop_directions), not {len(hop.max_rate)}')
			hop_max = [positive(x, 'every entry of the max_rate of hop') for x in hop.max_rate]
	maxima = []
	for rate, name in ((decay, 'decay'), (donation, 'donation')):
		if rate is None:
			maxima.append(0.)
		elif rate.max_rate is None:
			raise ValueError(f"method='rejection' needs the max_rate of {name}, a bound on its rate")
		else:
			maxima.append(_site_bound(rate.max_rate, name))
	return hop_max, maxima[0], maxima[1]


# -------- lattice geometry -------- #
def _add(a, b):
	return tuple([x + y for x, y in zip(a, b)])

def _sub(a, b):
	return tuple([x - y for x, y in zip(a, b)])


class _Model:
	r"""
	The lattice, the rate functions and the geometry of a simulation, shared by the engines and the degree check. It
	holds no data per site.

	'ext' is the array the rate functions see: with periodic boundaries the lattice extended by _GHOST_DEPTH ghost layers
	at the end of each axis (see simulate_occupancy_generator), with obc the padded lattice. The dynamical sites form a
	lattice of shape 'dims' (with obc, the padding removed), numbered 0..n_sites-1 in its index order; a site's loc is
	its multi-index in ext, its coordinates plus 'offset' (1 with obc, else 0). loc_of and id_of convert between the two
	with arithmetic (no tables).

	"""
	def __init__(self, lattice, hop_rate, decay_rate, donation_rate, hop_degree, decay_degree, donation_degree,
				 statistics, max_occ, m_fun, obc):
		self.shape = lattice.shape
		self.dim = len(self.shape)
		self.obc = obc
		self.hop_rate, self.decay_rate, self.donation_rate = hop_rate, decay_rate, donation_rate
		self.hop_degree, self.decay_degree, self.donation_degree = hop_degree, decay_degree, donation_degree
		self.statistics = statistics
		self.max_occ = max_occ
		self.m_fun = m_fun
		self.dirs = hop_directions(self.dim)
		self.hop_axes = [(k >> 1, 1 - 2*(k & 1)) for k in range(len(self.dirs))]		# (axis, step) of direction k

		if obc:
			self.dims = tuple(int(s) - 2 for s in self.shape)
			self.offset = 1
			self.interior = tuple(slice(1, -1) for _ in self.shape)
		else:
			self.dims = tuple(int(s) for s in self.shape)
			self.offset = 0
			self.interior = tuple(slice(0, L) for L in self.shape)
		self.n_sites = math.prod(self.dims)
		self.loc_of = _python_unravel(list(self.dims), self.offset)
		self.id_of = _python_ravel(list(self.dims), self.offset)
		self.ext = self.extend(lattice)

		# ghost copies of each coordinate value, along each axis (periodic boundaries only)
		self.ghosts = []
		if not obc:
			for L in self.shape:
				g = [[l] for l in range(L)]
				for l, copy in zip((0, 1, L - 2, L - 1), range(L, L + 2*_GHOST_DEPTH)):
					g[l].append(copy)
				self.ghosts.append(g)

	def extend(self, lattice):
		r"""The array the rate functions see, for a lattice of this model's shape (a new array)."""
		if self.obc:
			return np.array(lattice, dtype=np.int32, order='C')
		return np.ascontiguousarray(lattice[np.ix_(*[np.r_[0:L, 0, 1, L-2, L-1] for L in self.shape])], dtype=np.int32)

	def set_occ(self, ext, loc, value):
		r"""Sets the occupation at loc in 'ext' (an array from 'extend'), and its ghost copies."""
		if self.obc:
			ext[loc] = value
			return
		alternatives = [g[l] for g, l in zip(self.ghosts, loc)]
		if all(len(a) == 1 for a in alternatives):
			ext[loc] = value
		else:
			for copy in itprod(*alternatives):
				ext[copy] = value

	def site(self, loc):
		r"""The dynamical site at loc (wrapped, with periodic boundaries), or None if there is none (obc padding or beyond)."""
		if self.obc:
			for x, L in zip(loc, self.dims):
				if x < 1 or x > L:
					return None
			return loc
		return tuple([x % L for x, L in zip(loc, self.dims)])

	def state(self):
		r"""A copy of the lattice, in the form the engines take (with obc, including the padding)."""
		return self.ext.copy() if self.obc else self.ext[self.interior].copy()

	def destination(self, loc, k):
		r"""The destination of a hop from loc in direction k, or None if it is not a dynamical site."""
		a, step = self.hop_axes[k]
		x = loc[a] + step
		if self.obc:
			if x < 1 or x > self.dims[a]:
				return None
		else:
			L = self.dims[a]
			x = x - L if x == L else (x + L if x < 0 else x)
		return loc[:a] + (x,) + loc[a + 1:]

	def factor(self, kind, n, n_d=0):
		r"""Statistics factor of a move: kind is 'hop', 'decay' or 'donation'; n is the occupation of the origin/site."""
		s = self.statistics
		if s == 'indistinguishable':
			return 1
		if kind == 'hop':
			return n*(n_d + 1) if s == 'bosonic' else n
		if kind == 'decay':
			return n
		return n + 1 if s == 'bosonic' else 1


def _checked(rate, what, loc):
	rate = float(rate)
	if not (0. <= rate < math.inf):
		raise ValueError(f'{what} returned {rate} at {loc}; rates must be finite and non-negative')
	return rate


# -------- update stencils -------- #
r"""
After a move, a rate must be recomputed if it may depend on a site whose occupation changed (the statistics factors and
the engine's own limits only depend on the move's sites, which are included in every degree). With S_D the offsets
within degree D (including 0), and changed site c:

	decay or donation at a:		reads a + S_D, so it changes if a is in c + S_D (S_D is symmetric)
	hop from a in direction e:	reads (a + S_D) and (a + e + S_D), so it changes if a is in c + S_D or c - e + S_D

A bath move changes only its site c; a hop in direction f changes c and c + f. The stencil of a move lists, relative
to c, the sites whose decay and donation rates must be recomputed, and for each site the hop directions whose rates must
be recomputed. Rates are recomputed from the current lattice, so a site listed twice (possible on small periodic
lattices, where different offsets wrap to the same site) is only recomputed twice, which is harmless.

"""
class _Stencil:
	def __init__(self, decay, donation, hop):
		self.decay = decay			# list of offsets
		self.donation = donation	# list of offsets
		self.hop = hop				# list of (offset, tuple of direction indices)

def _make_stencils(model):
	r"""The stencils of a hop in each direction (list) and of a bath move."""
	dim, dirs = model.dim, model.dirs
	S_hop = _degree_offsets(dim, model.hop_degree)
	S_decay = _degree_offsets(dim, model.decay_degree)
	S_donation = _degree_offsets(dim, model.donation_degree)
	# origins (relative to a changed site) of the hops in direction k whose rates read the changed site
	hop_origins = [set(S_hop) | {_sub(s, e) for s in S_hop} for e in dirs]

	def stencil(changed):
		decay = sorted({_add(c, s) for c in changed for s in S_decay}) if model.decay_rate is not None else []
		donation = sorted({_add(c, s) for c in changed for s in S_donation}) if model.donation_rate is not None else []
		hop = {}
		if model.hop_rate is not None:
			for k in range(len(dirs)):
				for c in changed:
					for o in hop_origins[k]:
						hop.setdefault(_add(c, o), set()).add(k)
		return _Stencil(decay, donation, [(o, tuple(sorted(ks))) for o, ks in sorted(hop.items())])

	zero = (0,)*dim
	return [stencil([zero, f]) for f in dirs], stencil([zero])


# -------- python engine -------- #
def _python_generator(model, tmax, track_n, save_final_state, time_interval, step_interval, verbose, record, n_record,
					  verify=False, t_start=0., drive=None):
	r"""
	The engine for plain Python rate functions (see simulate_occupancy_generator and "update stencils").

	Cached rates: hop_rates[i*nd + k] for site i and direction k, decay_rates[i] and donation_rates[i], all including the
	statistics factors (0 for moves the engine forbids). Each move type has a sum tree over the sites (see
	binary.py, "class selection"), whose leaves are the decay or donation rate of a site, or the sum of
	its hop rates (summed again from the cached rates at every update, so rounding does not accumulate). A move is drawn
	with one random number: it picks a move type in proportion to the tree totals, then descends that tree, and for a hop
	the remainder picks the direction.

	Every move time is drawn when the previous move is done, and kept if it falls after the next checkpoint, so the
	trajectory of a given seed (of the random module) does not depend on time_interval or step_interval.

	verify (for tests only): after every move, recompute every rate from scratch and check that the cached rates and the
	sum trees agree with them exactly, raising an AssertionError otherwise. This checks the update stencils.

	With 'drive' (a _Drive), the engine is driven (see "engine switching" in api.py): it starts at time t_start,
	continuing the records if they hold data, yields None once set up, and then runs the segments the driver sends.

	"""
	if time_interval is None or time_interval <= 0.:
		time_interval = tmax
	if step_interval is None or step_interval <= 0:
		step_interval = math.inf

	ext, view = model.ext, model.ext.view()
	view.flags.writeable = False
	loc_of, id_of, n_sites = model.loc_of, model.id_of, model.n_sites
	dirs = model.dirs
	nd = len(dirs)
	max_occ = model.max_occ
	hop_rate, decay_rate, donation_rate = model.hop_rate, model.decay_rate, model.donation_rate
	site, destination, factor, set_occ = model.site, model.destination, model.factor, model.set_occ
	m_fun = model.m_fun
	hop_stencils, bath_stencil = _make_stencils(model)

	def m_of(n):
		return operator.index(m_fun(n))

	# rates (with factors), as Python floats
	def hop_value(loc, k):
		n = int(ext[loc])
		if n == 0:
			return 0.
		dest = destination(loc, k)
		if dest is None:
			return 0.
		n_d = int(ext[dest])
		if n_d >= max_occ:
			return 0.
		return factor('hop', n, n_d)*_checked(hop_rate(view, loc, dirs[k]), 'hop_rate', loc)

	def decay_value(loc):
		n = int(ext[loc])
		if n == 0:
			return 0.
		return factor('decay', n)*_checked(decay_rate(view, loc), 'decay_rate', loc)

	def donation_value(loc):
		n = int(ext[loc])
		if n >= max_occ:
			return 0.
		return factor('donation', n)*_checked(donation_rate(view, loc), 'donation_rate', loc)

	# sum trees (flat lists: node 1 is the root, node j has children 2j and 2j+1, leaves at P..P+n_sites-1)
	P = 1
	while P < n_sites:
		P *= 2

	def build(leaves):
		tree = [0.]*(2*P)
		tree[P:P + len(leaves)] = leaves
		for node in range(P - 1, 0, -1):
			tree[node] = tree[2*node] + tree[2*node + 1]
		return tree

	def tree_set(tree, i, rate):
		node = P + i
		tree[node] = rate
		node >>= 1
		while node:
			tree[node] = tree[2*node] + tree[2*node + 1]
			node >>= 1

	def tree_pick(tree, v):
		r"""The leaf in which v (between 0 and the total) falls, and the remainder of v within that leaf."""
		node = 1
		while node < P:
			left = tree[2*node]
			if v < left:
				node = 2*node
			else:
				v -= left
				node = 2*node + 1
		i = node - P
		if i >= n_sites or tree[node] <= 0.:
			# rounding carried v onto a zero leaf: take the nearest positive leaf below, or above if there is none
			i = min(i, n_sites - 1)
			j = i
			while j >= 0 and tree[P + j] <= 0.:
				j -= 1
			if j < 0:
				j = i
				while tree[P + j] <= 0.:
					j += 1
			i = j
			v = 0.5*tree[P + i]
		return i, v

	if verbose:
		_console.begin('Initializing rates...')
	hop_rates = [0.]*(n_sites*nd)
	decay_rates = [0.]*n_sites
	donation_rates = [0.]*n_sites
	for i in range(n_sites):
		loc = loc_of(i)
		if hop_rate is not None:
			for k in range(nd):
				hop_rates[i*nd + k] = hop_value(loc, k)
		if decay_rate is not None:
			decay_rates[i] = decay_value(loc)
		if donation_rate is not None:
			donation_rates[i] = donation_value(loc)
	hop_tree = build([sum(hop_rates[i*nd:(i + 1)*nd]) for i in range(n_sites)])
	decay_tree = build(decay_rates)
	donation_tree = build(donation_rates)
	if verbose:
		_console.done()

	def update(c, stencil):
		r"""Recomputes the rates that a move at site c can have changed (see "update stencils")."""
		for o in stencil.decay:
			a = site(_add(c, o))
			if a is not None:
				i = id_of(a)
				r = decay_value(a)
				decay_rates[i] = r
				tree_set(decay_tree, i, r)
		for o in stencil.donation:
			a = site(_add(c, o))
			if a is not None:
				i = id_of(a)
				r = donation_value(a)
				donation_rates[i] = r
				tree_set(donation_tree, i, r)
		for o, ks in stencil.hop:
			a = site(_add(c, o))
			if a is not None:
				i = id_of(a)
				base = i*nd
				for k in ks:
					hop_rates[base + k] = hop_value(a, k)
				tree_set(hop_tree, i, sum(hop_rates[base:base + nd]))

	def verify_cache():
		for i in range(n_sites):
			loc = loc_of(i)
			for k in range(nd):
				expected = hop_value(loc, k) if hop_rate is not None else 0.
				if hop_rates[i*nd + k] != expected:
					raise AssertionError(f'stale hop rate at {loc} direction {dirs[k]}: {hop_rates[i*nd + k]} != {expected}')
			for name, cache, value, fun in (('decay', decay_rates, decay_value, decay_rate),
											('donation', donation_rates, donation_value, donation_rate)):
				expected = value(loc) if fun is not None else 0.
				if cache[i] != expected:
					raise AssertionError(f'stale {name} rate at {loc}: {cache[i]} != {expected}')
		for tree, leaves in ((hop_tree, [sum(hop_rates[i*nd:(i + 1)*nd]) for i in range(n_sites)]),
							 (decay_tree, decay_rates), (donation_tree, donation_rates)):
			if tree != build(leaves):
				raise AssertionError('a sum tree does not match its cached rates')
		if m != sum(m_of(int(n)) for n in ext[model.interior].flat):
			raise AssertionError('m does not match the lattice')
		if N != int(np.sum(ext[model.interior], dtype=np.int64)):
			raise AssertionError('N does not match the lattice')
		if not model.obc and not np.array_equal(ext, model.extend(ext[model.interior])):
			raise AssertionError('ghost layers out of sync')

	interior_view = ext[model.interior]
	m = sum(m_of(int(n)) for n in interior_view.flat)
	N = int(np.sum(interior_view, dtype=np.int64))
	n_occ = int(np.count_nonzero(interior_view))		# occupied sites
	if record.count == 0:
		record.append(t_start, m)
	if n_record is not None and n_record.count == 0:
		n_record.append(t_start, N)
	distinguishable = model.statistics == 'distinguishable'

	rand, expovariate = random.random, random.expovariate
	t_now = t_start		# time of the last move
	t_next = None		# time of the next move, once drawn
	last_checkpoint = t_start
	control = None
	if drive is not None:
		drive.get_state = model.state
		drive.t, drive.carriers = t_start, N if distinguishable else n_occ
		drive.total_rate = hop_tree[1] + decay_tree[1] + donation_tree[1]
		control = yield None
	while last_checkpoint < tmax:
		next_checkpoint, budget, user = _segment(control, last_checkpoint, time_interval, step_interval, tmax)
		steps = 0
		step_limited = False
		while True:
			hop_total, decay_total, donation_total = hop_tree[1], decay_tree[1], donation_tree[1]
			total = hop_total + decay_total + donation_total
			if t_next is None:
				t_next = t_now + expovariate(total) if total > 0. else math.inf
			if t_next >= next_checkpoint:
				break

			v = rand()*total
			if v < hop_total:
				i, v = tree_pick(hop_tree, v)
				base = i*nd
				k = 0
				while k < nd - 1 and (v >= hop_rates[base + k] or hop_rates[base + k] <= 0.):
					v -= hop_rates[base + k]
					k += 1
				while hop_rates[base + k] <= 0.:		# rounding fallback: the last direction with a positive rate
					k -= 1
				origin = loc_of(i)
				dest = destination(origin, k)
				n_o, n_d = int(ext[origin]), int(ext[dest])
				set_occ(ext, origin, n_o - 1)
				set_occ(ext, dest, n_d + 1)
				dm = m_of(n_o - 1) + m_of(n_d + 1) - m_of(n_o) - m_of(n_d)
				n_occ += (n_d == 0) - (n_o == 1)
				update(origin, hop_stencils[k])
			else:
				if v < hop_total + decay_total:
					i, _ = tree_pick(decay_tree, v - hop_total)
					delta = -1
				else:
					i, _ = tree_pick(donation_tree, min(v - hop_total - decay_total, donation_total))
					delta = 1
				loc = loc_of(i)
				n = int(ext[loc])
				set_occ(ext, loc, n + delta)
				dm = m_of(n + delta) - m_of(n)
				n_occ += (n == 0) if delta > 0 else -(n == 1)
				update(loc, bath_stencil)
				N += delta
				if n_record is not None:
					n_record.append(t_next, N)
			if dm:
				m += dm
				record.append(t_next, m)
			if verify:
				verify_cache()
			t_now = t_next
			t_next = None

			steps += 1
			if steps >= budget:
				step_limited = True
				break

		last_checkpoint = t_now if step_limited else next_checkpoint

		if drive is not None:
			drive.t, drive.carriers = last_checkpoint, N if distinguishable else n_occ
			drive.moves += steps
			drive.total_rate = hop_tree[1] + decay_tree[1] + donation_tree[1]
		if not user:
			control = yield None
			continue
		record.flush()
		data = record.simdata(n_sites, last_checkpoint)
		if n_record is not None:
			n_record.flush()
			data.particle_data = n_record.simdata(n_sites, last_checkpoint)
		if save_final_state:
			data.final_state = ext[model.interior].copy()
		control = yield data


# -------- rejection engine -------- #
_VERIFY_STATE = False		# tests only: check the rejection engines' state at every checkpoint

def _verify_rejection_state(model, occ, carriers, C, pos, m, N):
	r"""
	Test-only check of a rejection engine's state (enabled by _VERIFY_STATE): the ghost copies, the occupation mirror,
	the carriers, m and N must all agree with the lattice. Raises an AssertionError otherwise.

	"""
	ext = model.ext
	real = ext[model.interior]
	if not model.obc and not np.array_equal(ext, model.extend(real)):
		raise AssertionError('ghost layers out of sync with the lattice')
	occ = np.asarray(occ, dtype=np.int64)
	if not np.array_equal(occ, real.reshape(-1)):
		raise AssertionError('occupation mirror out of sync with the lattice')
	carriers = np.asarray(carriers[:C], dtype=np.int64)
	if model.statistics == 'distinguishable':
		if not np.array_equal(np.bincount(carriers, minlength=len(occ)), occ):
			raise AssertionError('carriers do not list each particle once')
	else:
		if not np.array_equal(np.sort(carriers), np.flatnonzero(occ > 0)):
			raise AssertionError('carriers do not list each occupied site once')
		pos = np.asarray(pos)
		if not (np.all(pos[carriers] == np.arange(C)) and np.count_nonzero(pos >= 0) == C):
			raise AssertionError('carrier positions out of sync')
	m_fun = model.m_fun
	if m != sum(operator.index(m_fun(int(n))) for n in occ) or N != int(occ.sum()):
		raise AssertionError('m or N out of sync with the lattice')


def _rejection_generator(model, tmax, hop_max, decay_max, donation_max, save_final_state, time_interval, step_interval,
						 verbose, record, n_record, t_start=0., drive=None):
	r"""
	The rejection engine (method='rejection', see simulate_occupancy_generator), for distinguishable or
	indistinguishable statistics.

	Proposals come from a few classes with known total rates, like a rejection-free algorithm over the maximum rates:
		carriers:	the particles (distinguishable) or the occupied sites (indistinguishable), in the list 'carriers' of
					site ids. Each proposes moves at carrier_rate = sum(hop_max) + decay_max: a hop in direction k in
					proportion to hop_max[k], or a decay in proportion to decay_max.
		donations:	every dynamical site, at donation_max.
	The total proposal rate R = len(carriers)*carrier_rate + n_sites*donation_max only changes when the carriers do. Each
	proposal comes after an exponential time of rate R; one random number picks its class, its carrier or site, and its
	direction; a second accepts it with probability rate/maximum. This samples the same Markov chain as the rejection-free
	engine (thinning), with no queue: a proposal costs O(1) plus one rate function call.

	Carrier lists are updated in O(1), since the proposal knows the position j of its carrier in the list:
		distinguishable:	a hop overwrites carriers[j] with the destination; a decay swaps the last entry into j; a
							donation appends.
		indistinguishable:	a site is appended when it becomes occupied, and swapped out (through 'pos', the position of
							each site in the list, -1 if absent) when it becomes empty.

	'drive' and t_start: as in _python_generator.

	"""
	if time_interval is None or time_interval <= 0.:
		time_interval = tmax
	if step_interval is None or step_interval <= 0:
		step_interval = math.inf

	ext, view = model.ext, model.ext.view()
	view.flags.writeable = False
	loc_of, id_of, n_sites = model.loc_of, model.id_of, model.n_sites
	dirs = model.dirs
	nd = len(dirs)
	max_occ = model.max_occ
	hop_rate, decay_rate, donation_rate = model.hop_rate, model.decay_rate, model.donation_rate
	destination, set_occ, m_fun = model.destination, model.set_occ, model.m_fun
	distinguishable = model.statistics == 'distinguishable'
	tolerance = 1. + _MAX_RATE_TOLERANCE

	hop_total = sum(hop_max)
	hop_cumulative = []
	acc = 0.
	for x in hop_max:
		acc += x
		hop_cumulative.append(acc)
	carrier_rate = hop_total + decay_max
	donation_total = n_sites*donation_max

	def m_of(n):
		return operator.index(m_fun(n))

	def too_high(name, rate, maximum, loc, direction=None):
		where = f'{loc}' + (f' in direction {direction}' if direction is not None else '')
		return ValueError(f'the rate function of {name} returned {rate} at {where}, above its max_rate {maximum}')

	occ_array = ext[model.interior].reshape(-1)
	occ = occ_array.tolist()		# occupations by site id (a mirror of ext, faster to read)
	pos = [-1]*n_sites
	if distinguishable:
		carriers = np.repeat(np.arange(n_sites), occ_array).tolist()
	else:
		carriers = np.flatnonzero(occ_array).tolist()
		for j, i in enumerate(carriers):
			pos[i] = j

	def remove_carrier(j):
		r"""Removes carriers[j], moving the last entry into its place."""
		last = carriers.pop()
		if j < len(carriers):
			carriers[j] = last
			if not distinguishable:
				pos[last] = j

	m = sum(m_of(n) for n in occ)
	N = sum(occ)
	if record.count == 0:
		record.append(t_start, m)
	if n_record is not None and n_record.count == 0:
		n_record.append(t_start, N)

	rand, expovariate = random.random, random.expovariate
	t_now = t_start		# time of the last proposal
	t_move = t_start	# time of the last (accepted) move
	t_next = None		# time of the next proposal, once drawn
	last_checkpoint = t_start
	control = None
	if drive is not None:
		drive.get_state = model.state
		drive.t, drive.carriers = t_start, len(carriers)
		control = yield None
	while last_checkpoint < tmax:
		next_checkpoint, budget, user = _segment(control, last_checkpoint, time_interval, step_interval, tmax)
		steps = proposals = 0
		step_limited = False
		while True:
			C = len(carriers)
			carrier_total = C*carrier_rate
			R = carrier_total + donation_total
			if t_next is None:
				t_next = t_now + expovariate(R) if R > 0. else math.inf
			if t_next >= next_checkpoint:
				break
			t_now = t_next
			t_next = None
			proposals += 1

			v = rand()*R
			dm = 0
			if v < carrier_total:
				j = min(int(v/carrier_rate), C - 1)
				w = v - j*carrier_rate
				i = carriers[j]
				loc = loc_of(i)
				if w < hop_total:
					k = 0
					while k < nd - 1 and w >= hop_cumulative[k]:
						k += 1
					dest = destination(loc, k)
					if dest is None:
						continue
					d = id_of(dest)
					n_d = occ[d]
					if n_d >= max_occ:
						continue
					rate = _checked(hop_rate(view, loc, dirs[k]), 'hop_rate', loc)
					if rate > hop_max[k]*tolerance:
						raise too_high('hop', rate, hop_max[k], loc, dirs[k])
					if rand()*hop_max[k] >= rate:
						continue
					n_o = occ[i]
					occ[i] = n_o - 1
					occ[d] = n_d + 1
					set_occ(ext, loc, n_o - 1)
					set_occ(ext, dest, n_d + 1)
					dm = m_of(n_o - 1) + m_of(n_d + 1) - m_of(n_o) - m_of(n_d)
					if distinguishable:
						carriers[j] = d
					else:
						if n_o == 1:
							remove_carrier(j)
							pos[i] = -1
						if n_d == 0:
							pos[d] = len(carriers)
							carriers.append(d)
				else:
					rate = _checked(decay_rate(view, loc), 'decay_rate', loc)
					if rate > decay_max*tolerance:
						raise too_high('decay', rate, decay_max, loc)
					if rand()*decay_max >= rate:
						continue
					n = occ[i]
					occ[i] = n - 1
					set_occ(ext, loc, n - 1)
					dm = m_of(n - 1) - m_of(n)
					if distinguishable or n == 1:
						remove_carrier(j)
						pos[i] = -1
					N -= 1
					if n_record is not None:
						n_record.append(t_now, N)
			else:
				i = min(int((v - carrier_total)/donation_max), n_sites - 1)
				n = occ[i]
				if n >= max_occ:
					continue
				loc = loc_of(i)
				rate = _checked(donation_rate(view, loc), 'donation_rate', loc)
				if rate > donation_max*tolerance:
					raise too_high('donation', rate, donation_max, loc)
				if rand()*donation_max >= rate:
					continue
				occ[i] = n + 1
				set_occ(ext, loc, n + 1)
				dm = m_of(n + 1) - m_of(n)
				if distinguishable or n == 0:
					if not distinguishable:
						pos[i] = len(carriers)
					carriers.append(i)
				N += 1
				if n_record is not None:
					n_record.append(t_now, N)

			# an accepted move
			if dm:
				m += dm
				record.append(t_now, m)
			t_move = t_now
			steps += 1
			if steps >= budget:
				step_limited = True
				break

		last_checkpoint = t_move if step_limited else next_checkpoint
		if _VERIFY_STATE:
			_verify_rejection_state(model, occ, carriers, len(carriers), pos, m, N)

		if drive is not None:
			drive.t, drive.carriers = last_checkpoint, len(carriers)
			drive.moves += steps
			drive.proposals += proposals
		if not user:
			control = yield None
			continue
		record.flush()
		data = record.simdata(n_sites, last_checkpoint)
		if n_record is not None:
			n_record.flush()
			data.particle_data = n_record.simdata(n_sites, last_checkpoint)
		if save_final_state:
			data.final_state = ext[model.interior].copy()
		control = yield data


# -------- numba rejection engine -------- #
r"""
The numba engine runs the same algorithm as _rejection_generator, compiled, when every rate function in use and m_fun
are numba-jitted functions (m_fun may also be the default, bool). Functions passed to a compiled function are
compile-time arguments, so numba compiles the loop again for each new combination of rate functions, which takes about
a second, and for each lattice dimension (through _row_tuple(dim) and _unravel_tuple(dim), which build the tuples passed
to rate functions).

No tables of sites are kept. Sites are numbered 0..n_sites-1 in index order of the dynamical lattice, of shape dims and
strides rstrides (in sites), and occ[i] mirrors the occupation of site i. The loc of site i is computed with one
division per axis (_unravel_tuple); the destination of a hop from the loc of its origin (_hop_dest); and a change of
site i is written to 'ext' at the site and, with periodic boundaries, at its ghost copies, found from its coordinates
(_write_site).

The loop returns to Python at each checkpoint, at the step limit, when a record or the carrier array is full (Python
grows it and calls again, with the pending proposal time, so the trajectory is the same as without stopping), and when a
rate is invalid (Python raises the error). Random numbers come from numba's generator, seeded at the start of each run
from Python's random module, so random.seed reproduces runs of every occupancy engine.

"""
_STOP_CHECKPOINT, _STOP_STEPS, _STOP_RECORD, _STOP_N_RECORD, _STOP_CARRIERS, _STOP_BAD_RATE, _STOP_ABOVE_MAX = range(7)

@nb.njit(cache=True)
def _m_bool(n):
	return 1 if n > 0 else 0

@nb.njit(cache=True)
def _no_hop(lattice, loc, direction):
	return 0.

@nb.njit(cache=True)
def _no_site_rate(lattice, loc):
	return 0.

@nb.njit
def _hop_dest(i, loc, k, dims, rstrides, offset, obc):
	r"""
	The site id of the destination of a hop from site i (at loc, in the coordinates of ext) in direction k of
	hop_directions (+e_0, -e_0, +e_1, ...), or -1 if it is not a dynamical site (obc).

	"""
	a = k >> 1
	x = loc[a] - offset
	L = dims[a]
	if k & 1:
		if x > 0:
			return i - rstrides[a]
		return -1 if obc else i + (L - 1)*rstrides[a]
	if x < L - 1:
		return i + rstrides[a]
	return -1 if obc else i - (L - 1)*rstrides[a]

def _loop_rates(model):
	r"""
	The rate functions of the compiled loops (placeholders for disabled moves), unbound from their parameters, and the
	tuple of the three parameter tuples, which the loops unpack into the calls (see "rate function parameters" in
	_common.py).

	"""
	funs, rargs = [], []
	for f, none in ((model.hop_rate, _no_hop), (model.decay_rate, _no_site_rate), (model.donation_rate, _no_site_rate)):
		f, args = _unbind(f) if f is not None else (none, ())
		funs.append(f)
		rargs.append(args)
	return funs[0], funs[1], funs[2], tuple(rargs)

@nb.njit
def _rejection_loop(ext_ro, ext_flat, dims, rstrides, ext_strides, offset, obc, dirs, occ, carriers, pos, C,
					distinguishable, hop_fun, decay_fun, donation_fun, rargs, m_fun, tup, unravel, hop_max, hop_cum, decay_max,
					donation_max, max_occ, t_now, t_next, t_move, next_checkpoint, max_steps, m, N,
					tlist, mlist, count, ntlist, nlist, ncount, track_n, info, alt, n_alt):
	n_sites = len(occ)
	nd = len(hop_max)
	hop_total = hop_cum[nd - 1]
	carrier_rate = hop_total + decay_max
	donation_total = n_sites*donation_max
	tolerance = 1. + _MAX_RATE_TOLERANCE
	steps = 0
	proposals = 0
	status = _STOP_CHECKPOINT
	while True:
		if count == len(tlist):
			status = _STOP_RECORD
			break
		if track_n and ncount == len(ntlist):
			status = _STOP_N_RECORD
			break
		if C == len(carriers):
			status = _STOP_CARRIERS
			break
		carrier_total = C*carrier_rate
		R = carrier_total + donation_total
		if np.isnan(t_next):
			t_next = t_now + np.random.exponential(1./R) if R > 0. else np.inf
		if t_next >= next_checkpoint:
			status = _STOP_CHECKPOINT
			break
		t_now = t_next
		t_next = np.nan
		proposals += 1

		v = np.random.random()*R
		dm = 0
		bath = 0
		if v < carrier_total:
			j = min(int(v/carrier_rate), C - 1)
			w = v - j*carrier_rate
			i = carriers[j]
			loc = unravel(i, dims, offset)
			if w < hop_total:
				k = 0
				while k < nd - 1 and w >= hop_cum[k]:
					k += 1
				d = _hop_dest(i, loc, k, dims, rstrides, offset, obc)
				if d < 0:
					continue
				n_d = occ[d]
				if n_d >= max_occ:
					continue
				rate = hop_fun(ext_ro, loc, tup(dirs, k), *rargs[0])
				if not (rate >= 0. and rate < np.inf):
					info[0], info[1], info[2] = rate, i, k
					status = _STOP_BAD_RATE
					break
				if rate > hop_max[k]*tolerance:
					info[0], info[1], info[2] = rate, i, k
					status = _STOP_ABOVE_MAX
					break
				if np.random.random()*hop_max[k] >= rate:
					continue
				n_o = occ[i]
				occ[i] = n_o - 1
				occ[d] = n_d + 1
				_write_site(ext_flat, i, dims, ext_strides, obc, _GHOST_DEPTH, n_o - 1, alt, n_alt)
				_write_site(ext_flat, d, dims, ext_strides, obc, _GHOST_DEPTH, n_d + 1, alt, n_alt)
				dm = (np.int64(m_fun(n_o - 1)) + np.int64(m_fun(n_d + 1)) - np.int64(m_fun(n_o))
					  - np.int64(m_fun(n_d)))
				if distinguishable:
					carriers[j] = d
				else:
					if n_o == 1:
						C -= 1
						last = carriers[C]
						carriers[j] = last
						pos[last] = j
						pos[i] = -1
					if n_d == 0:
						pos[d] = C
						carriers[C] = d
						C += 1
			else:
				rate = decay_fun(ext_ro, loc, *rargs[1])
				if not (rate >= 0. and rate < np.inf):
					info[0], info[1], info[2] = rate, i, -1
					status = _STOP_BAD_RATE
					break
				if rate > decay_max*tolerance:
					info[0], info[1], info[2] = rate, i, -1
					status = _STOP_ABOVE_MAX
					break
				if np.random.random()*decay_max >= rate:
					continue
				n = occ[i]
				occ[i] = n - 1
				_write_site(ext_flat, i, dims, ext_strides, obc, _GHOST_DEPTH, n - 1, alt, n_alt)
				dm = np.int64(m_fun(n - 1)) - np.int64(m_fun(n))
				if distinguishable or n == 1:
					C -= 1
					last = carriers[C]
					carriers[j] = last
					if not distinguishable:
						pos[last] = j
						pos[i] = -1
				bath = -1
		else:
			i = min(int((v - carrier_total)/donation_max), n_sites - 1)
			n = occ[i]
			if n >= max_occ:
				continue
			rate = donation_fun(ext_ro, unravel(i, dims, offset), *rargs[2])
			if not (rate >= 0. and rate < np.inf):
				info[0], info[1], info[2] = rate, i, -2
				status = _STOP_BAD_RATE
				break
			if rate > donation_max*tolerance:
				info[0], info[1], info[2] = rate, i, -2
				status = _STOP_ABOVE_MAX
				break
			if np.random.random()*donation_max >= rate:
				continue
			occ[i] = n + 1
			_write_site(ext_flat, i, dims, ext_strides, obc, _GHOST_DEPTH, n + 1, alt, n_alt)
			dm = np.int64(m_fun(n + 1)) - np.int64(m_fun(n))
			if distinguishable or n == 0:
				if not distinguishable:
					pos[i] = C
				carriers[C] = i
				C += 1
			bath = 1

		# an accepted move
		if bath != 0:
			N += bath
			if track_n:
				ntlist[ncount] = t_now
				nlist[ncount] = N
				ncount += 1
		if dm != 0:
			m += dm
			tlist[count] = t_now
			mlist[count] = m
			count += 1
		t_move = t_now
		steps += 1
		if steps >= max_steps:
			status = _STOP_STEPS
			break
	return status, t_now, t_next, t_move, m, N, C, count, ncount, steps, proposals


def _numba_geometry(model):
	r"""
	The arrays the compiled loops take for the geometry of 'model' (see "numba rejection engine"): ext_flat, ext_ro
	(a read-only view of ext), dims, rstrides, ext_strides, dirs, occ, and the scratch arrays alt and n_alt of
	_write_site.

	"""
	ext = model.ext
	ext_ro = ext.view()
	ext_ro.flags.writeable = False
	dims = np.array(model.dims, dtype=np.int64)
	rstrides = np.ones(model.dim, dtype=np.int64)
	for a in range(model.dim - 2, -1, -1):
		rstrides[a] = rstrides[a + 1]*dims[a + 1]
	ext_strides = np.array([s//ext.itemsize for s in ext.strides], dtype=np.int64)
	dirs = np.array(model.dirs, dtype=np.int64)
	occ = ext[model.interior].reshape(-1).astype(np.int64)
	alt = np.empty((model.dim, 3), dtype=np.int64)
	n_alt = np.empty(model.dim, dtype=np.int64)
	return ext.reshape(-1), ext_ro, dims, rstrides, ext_strides, dirs, occ, alt, n_alt


def _numba_rejection_generator(model, tmax, hop_max, decay_max, donation_max, save_final_state, time_interval,
							   step_interval, verbose, record, n_record, t_start=0., drive=None):
	r"""The compiled counterpart of _rejection_generator (see "numba rejection engine")."""
	if time_interval is None or time_interval <= 0.:
		time_interval = tmax
	if step_interval is None or step_interval <= 0:
		step_interval = np.iinfo(np.int64).max

	dim, n_sites = model.dim, model.n_sites
	ext = model.ext
	ext_flat, ext_ro, dims, rstrides, ext_strides, dirs, occ, alt, n_alt = _numba_geometry(model)
	distinguishable = model.statistics == 'distinguishable'
	hop_max = np.array(hop_max, dtype=np.float64)
	hop_cum = np.cumsum(hop_max)
	hop_fun, decay_fun, donation_fun, rargs = _loop_rates(model)
	m_fun = _m_bool if model.m_fun is bool else model.m_fun
	for n in (0, 1, 2):		# m_fun must return integers (numba would silently truncate floats)
		operator.index(m_fun(n))

	pos = np.full(n_sites, -1, dtype=np.int64)
	if distinguishable:
		particles = np.repeat(np.arange(n_sites, dtype=np.int64), occ)
		carriers = np.empty(max(64, 2*len(particles)), dtype=np.int64)
		carriers[:len(particles)] = particles
		C = len(particles)
	else:
		occupied = np.flatnonzero(occ > 0)
		carriers = np.empty(n_sites + 1, dtype=np.int64)		# never full (at most n_sites occupied sites)
		carriers[:len(occupied)] = occupied
		pos[occupied] = np.arange(len(occupied))
		C = len(occupied)

	m = int(sum(operator.index(m_fun(int(n))) for n in occ)) if model.m_fun is not bool else int(np.count_nonzero(occ))
	N = int(occ.sum())
	if record.count == 0:
		record.append(t_start, m)
	track_n = n_record is not None
	if track_n and n_record.count == 0:
		n_record.append(t_start, N)
	dummy_t, dummy_n = np.zeros(1), np.zeros(1, dtype=np.int64)
	info = np.zeros(3)
	_nb_seed(random.getrandbits(32))
	tup, unravel = _row_tuple(dim), _unravel_tuple(dim)

	t_now, t_next, t_move = t_start, np.nan, t_start
	last_checkpoint = t_start
	control = None
	if drive is not None:
		drive.get_state = model.state
		drive.t, drive.carriers = t_start, C
		control = yield None
	while last_checkpoint < tmax:
		next_checkpoint, budget, user = _segment(control, last_checkpoint, time_interval, step_interval, tmax)
		steps_left = budget
		proposals = 0
		while True:
			status, t_now, t_next, t_move, m, N, C, count, ncount, steps, done = _rejection_loop(
				ext_ro, ext_flat, dims, rstrides, ext_strides, model.offset, model.obc, dirs, occ, carriers, pos, C,
				distinguishable, hop_fun, decay_fun, donation_fun, rargs, m_fun, tup, unravel, hop_max, hop_cum, decay_max,
				donation_max, model.max_occ, t_now, t_next, t_move, next_checkpoint, steps_left, m, N,
				record.tlist, record.mlist, record.count,
				n_record.tlist if track_n else dummy_t, n_record.mlist if track_n else dummy_n,
				n_record.count if track_n else 0, track_n, info, alt, n_alt)
			record.count = count
			if track_n:
				n_record.count = ncount
			steps_left -= steps
			proposals += done
			if status == _STOP_RECORD:
				record.grow()
			elif status == _STOP_N_RECORD:
				n_record.grow()
			elif status == _STOP_CARRIERS:
				grown = np.empty(2*len(carriers), dtype=np.int64)
				grown[:C] = carriers[:C]
				carriers = grown
			elif status in (_STOP_BAD_RATE, _STOP_ABOVE_MAX):
				rate, i, k = info[0], int(info[1]), int(info[2])
				loc = model.loc_of(i)
				name = 'hop' if k >= 0 else ('decay' if k == -1 else 'donation')
				where = f'{loc}' + (f' in direction {model.dirs[k]}' if k >= 0 else '')
				if status == _STOP_BAD_RATE:
					raise ValueError(f'the rate function of {name} returned {rate} at {where}; rates must be finite and '
									 f'non-negative')
				maximum = hop_max[k] if k >= 0 else (decay_max if k == -1 else donation_max)
				raise ValueError(f'the rate function of {name} returned {rate} at {where}, above its max_rate {maximum}')
			else:
				break
		last_checkpoint = t_move if status == _STOP_STEPS else next_checkpoint
		if _VERIFY_STATE:
			_verify_rejection_state(model, occ, carriers, C, pos, m, N)

		if drive is not None:
			drive.t, drive.carriers = last_checkpoint, C
			drive.moves += budget - steps_left
			drive.proposals += proposals
		if not user:
			control = yield None
			continue
		record.flush()
		data = record.simdata(n_sites, last_checkpoint)
		if track_n:
			n_record.flush()
			data.particle_data = n_record.simdata(n_sites, last_checkpoint)
		if save_final_state:
			data.final_state = ext[model.interior].copy()
		control = yield data


# -------- numba rejection-free engine -------- #
r"""
The compiled counterpart of _python_generator, compiled per dimension and rate functions like the rejection loop, with
the same geometry (see "numba rejection engine"), cached rates, sum trees, update stencils and draws (from numba's
generator, so a seed gives other trajectories than in the Python engine).

Arrays:
	rates[i, k]			the hop rate of site i in direction k (k < nd), its decay rate (k = nd) and donation rate (k = nd + 1),
						with statistics factors
	trees[0..2]			the sum trees of hops (leaf i: the sum of the hop rates of site i), decays and donations
	st_start[kind]		the rows of the stencil of a hop in direction kind (kind < nd), or of a bath move (kind = nd):
	st_off[q], st_flags[q]	the offset of a site from the move's origin, and which of its rates to recompute (bit k for the
						hop in direction k, bit nd for the decay, bit nd + 1 for the donation)
	cur[0]				scratch: the loc of a site of the stencil (_stencil_site)

Errors and full arrays stop the loop as in the rejection engine; an invalid rate stops it before the move is complete,
but the run then raises.

"""
_STAT_CODES = {'distinguishable': 0, 'indistinguishable': 1, 'bosonic': 2}

@nb.njit
def _stencil_site(loc, off, dims, rstrides, offset, obc, cur):
	r"""
	The id of the site at loc + off (loc in the coordinates of ext), or -1 if there is none (obc); writes its loc into
	cur[0]. Wraps around with periodic boundaries.

	"""
	s = 0
	for a in range(len(loc)):		# the length of loc is a compile-time constant, so this loop is unrolled
		x = loc[a] - offset + off[a]
		L = dims[a]
		if obc:
			if x < 0 or x >= L:
				return -1
		else:
			while x < 0:		# offsets are small: cheaper than %
				x += L
			while x >= L:
				x -= L
		cur[0, a] = x + offset
		s += x*rstrides[a]
	return s

@nb.njit
def _compute(i, loc, kind, ext_ro, dims, rstrides, offset, obc, dirs, occ, stats, max_occ, hop_fun, decay_fun,
			 donation_fun, rargs, tup, info):
	r"""
	The rate of site i, at loc, (with its statistics factor) for kind: a hop direction (< nd), a decay (nd) or a
	donation (nd + 1). Returns -1. for an invalid rate, and stores (rate, site, kind) in info.

	"""
	nd = len(dirs)
	n = occ[i]
	if kind < nd:
		if n == 0:
			return 0.
		d = _hop_dest(i, loc, kind, dims, rstrides, offset, obc)
		if d < 0:
			return 0.
		n_d = occ[d]
		if n_d >= max_occ:
			return 0.
		rate = hop_fun(ext_ro, loc, tup(dirs, kind), *rargs[0])
		factor = 1. if stats == 1 else (n*(n_d + 1.) if stats == 2 else n*1.)
	elif kind == nd:
		if n == 0:
			return 0.
		rate = decay_fun(ext_ro, loc, *rargs[1])
		factor = 1. if stats == 1 else n*1.
	else:
		if n >= max_occ:
			return 0.
		rate = donation_fun(ext_ro, loc, *rargs[2])
		factor = n + 1. if stats == 2 else 1.
	if not (rate >= 0. and rate < np.inf):
		info[0], info[1], info[2] = rate, i, kind
		return -1.
	return factor*rate

@nb.njit
def _compute_all(ext_ro, dims, rstrides, offset, obc, dirs, occ, stats, max_occ, hop_fun, decay_fun, donation_fun, rargs, tup,
				 unravel, active, rates, trees, P, info):
	r"""Computes every rate and builds the trees. Returns False if a rate is invalid (see info)."""
	n_sites, nd = rates.shape[0], len(dirs)
	for i in range(n_sites):
		loc = unravel(i, dims, offset)
		hop_sum = 0.
		for kind in range(nd + 2):
			r = 0.
			if active[0 if kind < nd else kind - nd + 1]:
				r = _compute(i, loc, kind, ext_ro, dims, rstrides, offset, obc, dirs, occ, stats, max_occ, hop_fun,
							 decay_fun, donation_fun, rargs, tup, info)
				if r < 0.:
					return False
			rates[i, kind] = r
			if kind < nd:
				hop_sum += r
		trees[0, P + i] = hop_sum
		trees[1, P + i] = rates[i, nd]
		trees[2, P + i] = rates[i, nd + 1]
	for t in range(3):
		_tree_build(trees[t], P)
	return True

@nb.njit
def _rejection_free_loop(ext_ro, ext_flat, dims, rstrides, ext_strides, offset, obc, dirs, occ, stats, max_occ,
						 hop_fun, decay_fun, donation_fun, rargs, m_fun, tup, unravel, rates, trees, P, st_start, st_off,
						 st_flags, t_now, t_next, next_checkpoint, max_steps, m, N, n_occ, tlist, mlist, count, ntlist,
						 nlist, ncount, track_n, info, alt, n_alt, cur):
	n_sites, nd = rates.shape[0], len(dirs)
	hop_tree, decay_tree, donation_tree = trees[0], trees[1], trees[2]
	steps = 0
	status = _STOP_CHECKPOINT
	while True:
		if count == len(tlist):
			status = _STOP_RECORD
			break
		if track_n and ncount == len(ntlist):
			status = _STOP_N_RECORD
			break
		hop_total, decay_total, donation_total = hop_tree[1], decay_tree[1], donation_tree[1]
		total = hop_total + decay_total + donation_total
		if np.isnan(t_next):
			t_next = t_now + np.random.exponential(1./total) if total > 0. else np.inf
		if t_next >= next_checkpoint:
			status = _STOP_CHECKPOINT
			break

		v = np.random.random()*total
		bath = 0
		if v < hop_total:
			i, v = _tree_pick(hop_tree, P, n_sites, v)
			k = 0
			while k < nd - 1 and (v >= rates[i, k] or rates[i, k] <= 0.):
				v -= rates[i, k]
				k += 1
			while rates[i, k] <= 0.:		# rounding fallback: the last direction with a positive rate
				k -= 1
			loc = unravel(i, dims, offset)
			d = _hop_dest(i, loc, k, dims, rstrides, offset, obc)
			n_o, n_d = occ[i], occ[d]
			occ[i] = n_o - 1
			occ[d] = n_d + 1
			_write_site(ext_flat, i, dims, ext_strides, obc, _GHOST_DEPTH, n_o - 1, alt, n_alt)
			_write_site(ext_flat, d, dims, ext_strides, obc, _GHOST_DEPTH, n_d + 1, alt, n_alt)
			dm = (np.int64(m_fun(n_o - 1)) + np.int64(m_fun(n_d + 1)) - np.int64(m_fun(n_o))
				  - np.int64(m_fun(n_d)))
			if n_o == 1:
				n_occ -= 1
			if n_d == 0:
				n_occ += 1
			kind = k
		else:
			if v < hop_total + decay_total:
				i, _ = _tree_pick(decay_tree, P, n_sites, v - hop_total)
				bath = -1
			else:
				i, _ = _tree_pick(donation_tree, P, n_sites, min(v - hop_total - decay_total, donation_total))
				bath = 1
			loc = unravel(i, dims, offset)
			n = occ[i]
			occ[i] = n + bath
			_write_site(ext_flat, i, dims, ext_strides, obc, _GHOST_DEPTH, n + bath, alt, n_alt)
			dm = np.int64(m_fun(n + bath)) - np.int64(m_fun(n))
			if bath > 0 and n == 0:
				n_occ += 1
			elif bath < 0 and n == 1:
				n_occ -= 1
			kind = nd

		# recompute the rates the move can have changed (see "update stencils")
		bad = False
		for q in range(st_start[kind], st_start[kind + 1]):
			a = _stencil_site(loc, st_off[q], dims, rstrides, offset, obc, cur)
			if a < 0:
				continue
			loc_a = tup(cur, 0)
			flags = st_flags[q]
			hop_changed = False
			for kk in range(nd + 2):
				if flags >> kk & 1:
					r = _compute(a, loc_a, kk, ext_ro, dims, rstrides, offset, obc, dirs, occ, stats, max_occ, hop_fun,
								 decay_fun, donation_fun, rargs, tup, info)
					if r < 0.:
						bad = True
						break
					if r == rates[a, kk]:		# most recomputed rates are unchanged: the trees stay exact
						continue
					rates[a, kk] = r
					if kk < nd:
						hop_changed = True
					elif kk == nd:
						_tree_set(decay_tree, P, a, r)
					else:
						_tree_set(donation_tree, P, a, r)
			if bad:
				break
			if hop_changed:
				s = 0.
				for kk in range(nd):
					s += rates[a, kk]
				_tree_set(hop_tree, P, a, s)
		if bad:
			status = _STOP_BAD_RATE
			break

		t_now = t_next
		t_next = np.nan
		if bath != 0:
			N += bath
			if track_n:
				ntlist[ncount] = t_now
				nlist[ncount] = N
				ncount += 1
		if dm != 0:
			m += dm
			tlist[count] = t_now
			mlist[count] = m
			count += 1
		steps += 1
		if steps >= max_steps:
			status = _STOP_STEPS
			break
	return status, t_now, t_next, m, N, n_occ, count, ncount, steps


def _numba_stencils(model):
	r"""The stencils of _make_stencils as st_start, st_off, st_flags (see "numba rejection-free engine")."""
	nd = len(model.dirs)
	hop_stencils, bath_stencil = _make_stencils(model)
	st_start, st_off, st_flags = [0], [], []
	for stencil in hop_stencils + [bath_stencil]:
		flags = {}
		for o, ks in stencil.hop:
			for k in ks:
				flags[o] = flags.get(o, 0) | 1 << k
		for o in stencil.decay:
			flags[o] = flags.get(o, 0) | 1 << nd
		for o in stencil.donation:
			flags[o] = flags.get(o, 0) | 1 << (nd + 1)
		for o in sorted(flags):
			st_off.append(o)
			st_flags.append(flags[o])
		st_start.append(len(st_off))
	return (np.array(st_start, dtype=np.int64), np.array(st_off, dtype=np.int64).reshape(-1, model.dim),
			np.array(st_flags, dtype=np.int64))


def _numba_rejection_free_generator(model, tmax, track_n, save_final_state, time_interval, step_interval, verbose,
									record, n_record, t_start=0., drive=None):
	r"""The compiled counterpart of _python_generator (see "numba rejection-free engine")."""
	if time_interval is None or time_interval <= 0.:
		time_interval = tmax
	if step_interval is None or step_interval <= 0:
		step_interval = np.iinfo(np.int64).max

	dim, n_sites = model.dim, model.n_sites
	nd = len(model.dirs)
	ext = model.ext
	ext_flat, ext_ro, dims, rstrides, ext_strides, dirs, occ, alt, n_alt = _numba_geometry(model)
	offset, obc = model.offset, model.obc
	cur = np.empty((1, dim), dtype=np.int64)
	stats = _STAT_CODES[model.statistics]
	active = np.array([f is not None for f in (model.hop_rate, model.decay_rate, model.donation_rate)])
	hop_fun, decay_fun, donation_fun, rargs = _loop_rates(model)
	m_fun = _m_bool if model.m_fun is bool else model.m_fun
	for n in (0, 1, 2):
		operator.index(m_fun(n))
	st_start, st_off, st_flags = _numba_stencils(model)
	P = 1
	while P < n_sites:
		P *= 2
	rates = np.zeros((n_sites, nd + 2))
	trees = np.zeros((3, 2*P))
	info = np.zeros(3)
	tup, unravel = _row_tuple(dim), _unravel_tuple(dim)

	def raise_bad_rate():
		rate, i, kind = info[0], int(info[1]), int(info[2])
		name = 'hop_rate' if kind < nd else ('decay_rate' if kind == nd else 'donation_rate')
		raise ValueError(f'{name} returned {rate} at {model.loc_of(i)}; rates must be finite and non-negative')

	if verbose:
		_console.begin('Initializing rates...')
	if not _compute_all(ext_ro, dims, rstrides, offset, obc, dirs, occ, stats, model.max_occ, hop_fun, decay_fun,
						donation_fun, rargs, tup, unravel, active, rates, trees, P, info):
		raise_bad_rate()
	if verbose:
		_console.done()

	def verify():		# tests only (_VERIFY_STATE): the cached rates and trees must match a fresh computation exactly
		fresh_rates, fresh_trees = np.zeros_like(rates), np.zeros_like(trees)
		_compute_all(ext_ro, dims, rstrides, offset, obc, dirs, occ, stats, model.max_occ, hop_fun, decay_fun,
					 donation_fun, rargs, tup, unravel, active, fresh_rates, fresh_trees, P, info)
		if not np.array_equal(rates, fresh_rates):
			raise AssertionError('stale cached rates')
		if not np.array_equal(trees, fresh_trees):
			raise AssertionError('a sum tree does not match its cached rates')
		real = ext[model.interior]
		if not obc and not np.array_equal(ext, model.extend(real)):
			raise AssertionError('ghost layers out of sync with the lattice')
		if not np.array_equal(occ, real.reshape(-1)):
			raise AssertionError('occupation mirror out of sync with the lattice')
		if m != sum(operator.index(m_fun(int(n))) for n in occ) or N != int(occ.sum()):
			raise AssertionError('m or N out of sync with the lattice')

	m = int(sum(operator.index(m_fun(int(n))) for n in occ)) if model.m_fun is not bool else int(np.count_nonzero(occ))
	N = int(occ.sum())
	n_occ = int(np.count_nonzero(occ))
	if record.count == 0:
		record.append(t_start, m)
	if track_n and n_record.count == 0:
		n_record.append(t_start, N)
	dummy_t, dummy_n = np.zeros(1), np.zeros(1, dtype=np.int64)
	_nb_seed(random.getrandbits(32))
	distinguishable = model.statistics == 'distinguishable'

	t_now, t_next = t_start, np.nan
	last_checkpoint = t_start
	control = None
	if drive is not None:
		drive.get_state = model.state
		drive.t, drive.carriers = t_start, N if distinguishable else n_occ
		drive.total_rate = float(trees[0, 1] + trees[1, 1] + trees[2, 1])
		control = yield None
	while last_checkpoint < tmax:
		next_checkpoint, budget, user = _segment(control, last_checkpoint, time_interval, step_interval, tmax)
		steps_left = budget
		while True:
			status, t_now, t_next, m, N, n_occ, count, ncount, steps = _rejection_free_loop(
				ext_ro, ext_flat, dims, rstrides, ext_strides, offset, obc, dirs, occ, stats, model.max_occ,
				hop_fun, decay_fun, donation_fun, rargs, m_fun, tup, unravel, rates, trees, P, st_start, st_off, st_flags,
				t_now, t_next, next_checkpoint, steps_left, m, N, n_occ,
				record.tlist, record.mlist, record.count,
				n_record.tlist if track_n else dummy_t, n_record.mlist if track_n else dummy_n,
				n_record.count if track_n else 0, track_n, info, alt, n_alt, cur)
			record.count = count
			if track_n:
				n_record.count = ncount
			steps_left -= steps
			if status == _STOP_RECORD:
				record.grow()
			elif status == _STOP_N_RECORD:
				n_record.grow()
			elif status == _STOP_BAD_RATE:
				raise_bad_rate()
			else:
				break
		last_checkpoint = t_now if status == _STOP_STEPS else next_checkpoint
		if _VERIFY_STATE:
			verify()

		if drive is not None:
			drive.t, drive.carriers = last_checkpoint, N if distinguishable else n_occ
			drive.moves += budget - steps_left
			drive.total_rate = float(trees[0, 1] + trees[1, 1] + trees[2, 1])
		if not user:
			control = yield None
			continue
		record.flush()
		data = record.simdata(n_sites, last_checkpoint)
		if track_n:
			n_record.flush()
			data.particle_data = n_record.simdata(n_sites, last_checkpoint)
		if save_final_state:
			data.final_state = ext[model.interior].copy()
		control = yield data


# -------- degree check -------- #
def _check_degrees(model) -> Optional[str]:
	r"""
	Spot check of the declared degrees (see check_rates in simulate_occupancy_generator). Moves are sampled on two
	copies of the lattice with random occupations on the dynamical sites (0 to top = min(max_occ, 3)): one uniform, one
	sparse (mostly empty). For up to _NUM_CHECK_SAMPLES allowed moves of each type on each copy, the dynamical sites
	within _CHECK_RADIUS (along every axis) of the move's sites that are outside the declared degree are set to three
	backgrounds in turn: as they are, all empty, and all at 'top'. The empty and full backgrounds catch threshold rules
	(e.g. "at least r occupied neighbors"), whose dependence on a site is rare among random configurations. In each
	background, the occupation of each of these sites is changed, one at a time, and the base rate (without factors) is
	compared with its value before the change. Returns None if all agree (to a relative tolerance of 1e-9), else a
	message describing a mismatch.

	"""
	rng = np.random.default_rng(0)
	top = min(model.max_occ, 3)
	ball = list(itprod(range(-_CHECK_RADIUS, _CHECK_RADIUS + 1), repeat=model.dim))
	base_lattice = np.array(model.ext[model.interior] if not model.obc else model.ext, dtype=np.int32)
	interior_shape = base_lattice[model.interior].shape

	def check_move(ext, view, name, fun, args, anchors, degree):
		r"""Perturbs the sites near 'anchors' outside their degree, in each background; returns a message on a mismatch."""
		reads = {model.site(_add(a, s)) for a in anchors for s in _degree_offsets(model.dim, degree)}
		near = sorted({p for p in (model.site(_add(a, o)) for a in anchors for o in ball)
					   if p is not None and p not in reads})
		original = [int(ext[p]) for p in near]
		message = None
		for background in (None, 0, top):
			if background is not None:
				for p in near:
					model.set_occ(ext, p, background)
			reference = float(fun(view, *args))
			for p in near:
				old = int(ext[p])
				for new in {0, top, old + 1 if old < top else old - 1} - {old}:
					model.set_occ(ext, p, new)
					rate = float(fun(view, *args))
					model.set_occ(ext, p, old)
					if not (rate == reference or math.isclose(rate, reference, rel_tol=1e-9)):
						message = (f'{name} at {args[0]}' + (f' in direction {args[1]}' if len(args) > 1 else '') +
								   f' changes from {reference} to {rate} when the occupation at {p} changes from {old} to '
								   f'{new}, which is outside its declared degree {degree}.')
						break
				if message:
					break
			if message:
				break
		for p, v in zip(near, original):
			model.set_occ(ext, p, v)
		return message

	for sparse in (False, True):
		lattice = base_lattice.copy()
		values = rng.integers(0, top + 1, size=interior_shape)
		if sparse:
			values = np.where(rng.random(interior_shape) < .7, 0, rng.integers(1, top + 1, size=interior_shape))
		lattice[model.interior] = values
		ext = model.extend(lattice)
		view = ext.view()
		view.flags.writeable = False

		draws = 20*_NUM_CHECK_SAMPLES
		if model.hop_rate is not None:
			found = 0
			for _ in range(draws):
				loc = model.loc_of(int(rng.integers(model.n_sites)))
				k = int(rng.integers(len(model.dirs)))
				dest = model.destination(loc, k)
				if ext[loc] == 0 or dest is None or ext[dest] >= model.max_occ:
					continue
				message = check_move(ext, view, 'hop_rate', model.hop_rate, (loc, model.dirs[k]), (loc, dest),
									 model.hop_degree)
				if message is not None:
					return message
				found += 1
				if found == _NUM_CHECK_SAMPLES:
					break
		for name, fun, degree, allowed in (('decay_rate', model.decay_rate, model.decay_degree, lambda n: n > 0),
										   ('donation_rate', model.donation_rate, model.donation_degree,
											lambda n: n < model.max_occ)):
			if fun is None:
				continue
			found = 0
			for _ in range(draws):
				loc = model.loc_of(int(rng.integers(model.n_sites)))
				if not allowed(int(ext[loc])):
					continue
				message = check_move(ext, view, name, fun, (loc,), (loc,), degree)
				if message is not None:
					return message
				found += 1
				if found == _NUM_CHECK_SAMPLES:
					break
	return None
