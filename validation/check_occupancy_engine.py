r"""
Checks the engines of lattice_kmc's occupancy module ('gillespie_tree' and 'rejection') and its initializers.

1. Update stencils, deterministically: runs with verify=True (after every move, every cached rate and the sum trees are
   compared exactly with a recomputation from scratch) over dimensions 1-3, periodic (small and larger) and obc
   lattices, every statistics preset, finite and unbounded max_occ, and many combinations of degrees. The rate functions
   read exactly the sites within their declared degree (with raw indices, through the ghost layers), depend on the
   location, and are zero in some configurations.
2. The degree check: passes for correctly declared degrees, fails for each under-declared one.
3. Same seed, different time_interval / step_interval: identical trajectories. Bookkeeping, obc padding, argument errors.
4. 'rejection': rates above their maxima raise, forbidden moves are rejected without a rate call, bosonic and missing
   maxima are refused, same-seed checkpoint invariance, and bookkeeping.
5. Initializers: totals, clumps, max_occ, obc padding, masks with an array default.
6. The statistical checks of check_oracle.py (exact master equations and known physics), run on both engines: the
   rejection-free one with the smallest correct degrees, the rejection ones (Python and numba) with loose maximum rates
   (bosonic skipped).
7. The numba rejection engine: same-seed invariance under checkpoints and growth of the record and carrier arrays,
   bookkeeping, forbidden moves, errors reported from compiled code, engine selection.

Usage: python validation/check_occupancy_engine.py [--quick]
"""
import math
import os
import random
import sys
import time
from itertools import product as itprod

import numpy as np
import numba as nb

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)
sys.path.insert(0, os.path.dirname(TESTS))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests'))	# kmc_oracle
import lattice_kmc as lk
from lattice_kmc import occupancy as rok, _common as kc
import check_oracle as co

QUICK = '--quick' in sys.argv
report = co.report


def engine_sim(init, tmax, degrees=(0, 0, 0), max_rates=None, rng=None, method='gillespie_tree', **kwargs):
	r"""Adapter with the oracle's arguments: seeds the random module from rng, and passes the degrees or maximum rates."""
	if isinstance(rng, np.random.Generator):
		random.seed(int(rng.integers(2**62)))
	else:
		random.seed(rng)
	maxima = max_rates if max_rates is not None else (None, None, None)
	for name, degree, maximum in zip(('hop', 'decay', 'donation'), degrees, maxima):
		fun = kwargs.pop(name + '_rate', None)
		if fun is not None:
			kwargs[name] = (fun, degree, maximum if method == 'rejection' else None)		# the tuple form of a Rate
	return lk.simulate_occupancy(init, tmax, method=method, check_rates=False, verbose=False, **kwargs)

def rejection_sim(*args, **kwargs):
	return engine_sim(*args, method='rejection', **kwargs)

_JITTED = {}
def jit(f):
	r"""The numba-jitted version of a rate function or m_fun (memoized, so each is compiled once); bool is kept."""
	if f is None or f is bool:
		return f
	if f not in _JITTED:
		_JITTED[f] = nb.njit(f)
	return _JITTED[f]

def numba_sim(*args, method='rejection', **kwargs):
	for name in ('hop_rate', 'decay_rate', 'donation_rate', 'm_fun'):
		if name in kwargs:
			kwargs[name] = jit(kwargs[name])
	return engine_sim(*args, method=method, engine='numba', **kwargs)

def numba_rf_sim(*args, **kwargs):
	return numba_sim(*args, method='gillespie_tree', **kwargs)


# ---------------------------------------------------------------- test rate functions that read exactly their degree
def weights(dim, degree, salt):
	offsets = kc._degree_offsets(dim, degree)
	rng = np.random.default_rng(1000*dim + 10*degree + salt)
	return list(zip(offsets, rng.uniform(.2, 1., len(offsets))))

def local_sum(lat, anchor, wts):
	return sum(w*int(lat[tuple(a + o for a, o in zip(anchor, off))]) for off, w in wts)	# raw indices (ghosts / padding)

def site_term(loc):
	return .05*((7*sum((i + 1)*x for i, x in enumerate(loc))) % 5)		# location dependence

def make_rates(dim, degrees, zeros=True):
	hd, dd, nd = degrees
	wh, wd, wn = weights(dim, hd, 1), weights(dim, dd, 2), weights(dim, nd, 3)
	def gate(x):	# zero in some configurations
		return 0. if zeros and int(10*x) % 4 == 0 else 1.
	def hop(lat, o, e):
		dest = tuple(a + b for a, b in zip(o, e))
		x = local_sum(lat, o, wh) + .5*local_sum(lat, dest, wh) + site_term(o) + .1*(e.index(1) if 1 in e else 3)
		return gate(x)*(.1 + .2*x)
	def decay(lat, loc):
		x = local_sum(lat, loc, wd) + site_term(loc)
		return gate(x)*(.2 + .1*x)
	def donation(lat, loc):
		x = local_sum(lat, loc, wn) + site_term(loc)
		return gate(x)*(.3 + .05*x)
	return hop, decay, donation


def verify_run(init, degrees, statistics, max_occ, obc, steps, seed, disabled=()):
	dim = init.ndim
	hop, decay, donation = make_rates(dim, degrees)
	funs = {'hop': hop, 'decay': decay, 'donation': donation}
	for name in disabled:
		funs[name] = None
	model = rok._Model(np.array(init, dtype=np.int32), funs['hop'], funs['decay'], funs['donation'], *degrees,
					   rok.STATISTICS[statistics], max_occ if max_occ is not None else rok._INT32_MAX,
					   lambda n: n % 3, obc)
	random.seed(seed)
	g = rok._python_generator(model, math.inf, True, True, None, steps, False, kc._FlipRecord('memory', None, False),
							  kc._FlipRecord('memory', None, False), verify=True)
	data = next(g)
	return len(data.particle_data.tlist) + len(data.tlist)


def stencil_checks():
	rng = np.random.default_rng(5)
	cases = []
	stats = ['distinguishable', 'indistinguishable', 'bosonic']
	for dim, shapes in ((1, [(2,), (3,), (7,)]), (2, [(2, 2), (3, 4), (6, 5)]), (3, [(2, 3, 2), (4, 4, 4)])):
		for shape in shapes:
			for obc in (False, True):
				if obc and min(shape) < 3:
					continue
				for degrees in itprod(range(dim + 1), repeat=3):
					if dim == 3 and len(cases) % 2:		# thin out the 3d combinations
						cases.append(None)
						continue
					cases.append((shape, obc, degrees))
	cases = [c for c in cases if c is not None]
	if QUICK:
		cases = cases[::4]
	t0 = time.perf_counter()
	moves = 0
	failed = []
	for j, (shape, obc, degrees) in enumerate(cases):
		statistics = stats[j % 3]
		max_occ = (2, 3, None)[(j//3) % 3]
		top = 3 if max_occ is None else max_occ
		init = rng.integers(0, top + 1, size=shape).astype(np.int32)
		disabled = [(), ('hop',), ('decay',), ('donation',), ('decay', 'donation')][j % 5]
		try:
			moves += verify_run(init, degrees, statistics, max_occ, obc, 150 if len(shape) < 3 else 60, j, disabled)
		except AssertionError as e:
			failed.append(f'{shape} obc={obc} degrees={degrees} {statistics} max_occ={max_occ} disabled={disabled}: {e}')
	report(f'stencils: cached rates and trees match a full recomputation after every move '
		   f'({len(cases)} configurations, {moves} recorded points, {time.perf_counter() - t0:.0f} s)', not failed,
		   failed[0] if failed else '')


_JIT_RATES = {}
def make_jit_rates(dim, degrees):
	r"""Jitted versions of make_rates(dim, degrees) (the same rates), generated as source with the offsets written out."""
	key = (dim, tuple(degrees))
	if key in _JIT_RATES:
		return _JIT_RATES[key]
	hd, dd, nd = degrees
	wh, wd, wn = weights(dim, hd, 1), weights(dim, dd, 2), weights(dim, nd, 3)
	def local(anchor, wts):
		return ' + '.join(f'{float(w)!r}*int(lat[{", ".join(f"{anchor}{a} + {o}" for a, o in enumerate(off))},])'
						  for off, w in wts)
	site = f'.05*((7*({" + ".join(f"{a + 1}*o{a}" for a in range(dim))})) % 5)'
	unpack = lambda name, var: '\n\t'.join(f'{name}{a} = {var}[{a}]' for a in range(dim))
	direction = '\n\t'.join(f'{"if" if a == 0 else "elif"} e[{a}] == 1:\n\t\tidx = {a}' for a in range(dim))
	source = f"""
def gate(x):
	return 0. if int(10*x) % 4 == 0 else 1.
def hop(lat, o, e):
	{unpack('o', 'o')}
	{unpack('d', 'o')}
	{chr(10).join(f'	d{a} += e[{a}]' for a in range(dim)).lstrip()}
	idx = 3
	{direction}
	x = {local('o', wh)} + .5*({local('d', wh)}) + {site} + .1*idx
	return gate(x)*(.1 + .2*x)
def decay(lat, loc):
	{unpack('o', 'loc')}
	x = {local('o', wd)} + {site}
	return gate(x)*(.2 + .1*x)
def donation(lat, loc):
	{unpack('o', 'loc')}
	x = {local('o', wn)} + {site}
	return gate(x)*(.3 + .05*x)
"""
	namespace = {}
	exec(source, namespace)
	gate = nb.njit(namespace['gate'])
	for name in ('hop', 'decay', 'donation'):
		namespace[name].__globals__['gate'] = gate
	_JIT_RATES[key] = tuple(nb.njit(namespace[name]) for name in ('hop', 'decay', 'donation'))
	return _JIT_RATES[key]


def numba_stencil_checks():
	r"""The compiled rejection-free engine: cached rates and trees match a full recomputation after every move."""
	@nb.njit
	def m_mod3(n):
		return n % 3
	rng = np.random.default_rng(6)
	stats = ['distinguishable', 'indistinguishable', 'bosonic']
	cases = []
	for dim, shapes, degree_sets in ((1, [(2,), (3,), (7,)], list(itprod(range(2), repeat=3))),
									 (2, [(2, 2), (3, 4), (6, 5)], [(0, 0, 0), (1, 0, 1), (2, 1, 0), (0, 2, 2), (1, 1, 1), (2, 2, 2)]),
									 (3, [(2, 3, 2), (4, 4, 4)], [(1, 0, 1), (3, 2, 1), (2, 3, 3)])):
		for degrees in degree_sets:
			for shape in shapes:
				for obc in (False, True):
					if not (obc and min(shape) < 3):
						cases.append((shape, obc, degrees))
	if QUICK:
		cases = cases[::3]
	# the identical rates in Python must agree (the generated source is checked against make_rates)
	mismatch = []
	for dim in (1, 2, 3):
		for degrees in ((0, 0, 0), (1, 1, 1), (dim, dim, dim)):
			py, jt = make_rates(dim, degrees), make_jit_rates(dim, degrees)
			lat = np.random.default_rng(dim).integers(0, 4, size=(6,)*dim).astype(np.int32)
			for loc in itprod(range(2, 4), repeat=dim):
				for e in rok.hop_directions(dim):
					if py[0](lat, loc, e) != jt[0](lat, loc, e):
						mismatch.append((dim, degrees, 'hop'))
				for k in (1, 2):
					if py[k](lat, loc) != jt[k](lat, loc):
						mismatch.append((dim, degrees, k))
	report('generated jitted test rates equal the Python ones', not mismatch, str(mismatch[:2]))

	t0 = time.perf_counter()
	failed = []
	moves = 0
	rok._VERIFY_STATE = True
	try:
		for j, (shape, obc, degrees) in enumerate(cases):
			statistics = stats[j % 3]
			max_occ = (2, 3, None)[(j//3) % 3]
			top = 3 if max_occ is None else max_occ
			init = rng.integers(0, top + 1, size=shape).astype(np.int32)
			hop, decay, donation = make_jit_rates(len(shape), degrees)
			funs = {'hop': hop, 'decay': decay, 'donation': donation}
			for name in [(), ('hop',), ('decay',), ('donation',), ('decay', 'donation')][j % 5]:
				funs[name] = None
			random.seed(j)
			try:
				rates = {name: None if funs[name] is None else (funs[name], degree)
						 for name, degree in zip(('hop', 'decay', 'donation'), degrees)}
				for data in lk.simulate_occupancy_generator(init, math.inf, **rates, statistics=statistics,
												   max_occ=max_occ, m_fun=m_mod3, obc=obc, track_n=True,
												   engine='numba', check_rates=False, step_interval=1, verbose=False):
					moves += 1
					if moves % 150 == 0 or data.tmax == math.inf:
						break
			except AssertionError as e:
				failed.append(f'{shape} obc={obc} degrees={degrees} {statistics} max_occ={max_occ}: {e}')
	finally:
		rok._VERIFY_STATE = False
	report(f'numba stencils: cached rates and trees match a full recomputation after every move '
		   f'({len(cases)} configurations, {moves} moves, {time.perf_counter() - t0:.0f} s)', not failed,
		   failed[0] if failed else '')


def degree_check_checks():
	ok = True
	details = []
	for dim, shape in ((1, (9,)), (2, (7, 6))) if QUICK else ((1, (9,)), (2, (7, 6)), (3, (6, 6, 5))):
		for obc in (False, True):
			init = np.random.default_rng(dim).integers(0, 3, size=shape).astype(np.int32)
			for true in itprod(range(dim + 1), repeat=3):
				if dim == 3 and sum(true) % 2:
					continue
				hop, decay, donation = make_rates(dim, true, zeros=False)
				def run(declared):
					lk.simulate_occupancy(init, 0., hop=lk.Rate(hop, declared[0]), decay=lk.Rate(decay, declared[1]),
								 donation=lk.Rate(donation, declared[2]), obc=obc, verbose=False)
				try:
					run(true)
				except ValueError as e:
					ok = False
					details.append(f'false alarm {shape} obc={obc} {true}: {e}')
				for k in range(3):
					if true[k] == 0:
						continue
					under = list(true)
					under[k] -= 1
					try:
						run(under)
						ok = False
						details.append(f'missed {shape} obc={obc} true {true}, declared {tuple(under)}')
					except ValueError:
						pass
	report('degree check: passes correct degrees, catches every under-declared degree', ok, details[0] if details else '')

	# the legacy bos_diff rule reads the neighbors of the destination: hop_degree 0 must fail, 1 pass
	def bos_diff(lat, o, d):
		dest = tuple(a + b for a, b in zip(o, d))
		v1, v2 = int(lat[o]), int(lat[dest])
		if v1 <= v2:
			return 0.
		return 1. if v2 or sum(bool(lat[tuple(a + b for a, b in zip(dest, e))]) for e in rok.hop_directions(2)) - (v1 == 1) >= 1 else 0.
	init = np.random.default_rng(0).integers(0, 4, size=(8, 8)).astype(np.int32)
	results = []
	for deg in (0, 1):
		try:
			lk.simulate_occupancy(init, 0., hop=(bos_diff, deg), verbose=False)
			results.append('pass')
		except ValueError:
			results.append('fail')
	report('degree check on the bos_diff rule: hop_degree 0 fails, 1 passes', results == ['fail', 'pass'], str(results))


def bookkeeping_checks():
	hop, decay, donation = make_rates(2, (1, 0, 1))
	init = np.random.default_rng(1).integers(0, 4, size=(6, 5)).astype(np.int32)
	runs = []
	for ti, si in ((None, None), (.37, None), (None, 7), (.2, 13)):
		random.seed(42)
		data = None
		for data in lk.simulate_occupancy_generator(init, 4., hop=(hop, 1), decay=(decay, 0), donation=lk.Rate(donation, 1),
										   statistics='bosonic', max_occ=5,
										   m_fun=lambda n: n % 3, track_n=True, save_final_state=True,
										   time_interval=ti, step_interval=si, verbose=False):
			pass
		runs.append(data)
	ref = runs[0]
	same = all(np.array_equal(d.tlist, ref.tlist) and np.array_equal(d.mlist, ref.mlist) and
			   np.array_equal(d.particle_data.tlist, ref.particle_data.tlist) and
			   np.array_equal(d.particle_data.mlist, ref.particle_data.mlist) and
			   np.array_equal(d.final_state, ref.final_state) and d.tmax == 4. for d in runs)
	report('same seed, different time_interval / step_interval: identical trajectories', same, f'{len(ref.tlist)} m points')
	t, m, pd = ref.tlist, ref.mlist, ref.particle_data
	ok = (np.all(np.diff(t) > 0) and np.all(np.diff(m) != 0) and m[-1] == np.sum(ref.final_state % 3)
		  and pd.mlist[-1] == ref.final_state.sum() and pd.mlist[0] == init.sum() and np.all(np.abs(np.diff(pd.mlist)) == 1)
		  and ref.final_state.max() <= 5 and ref.final_state.min() >= 0)
	report('bookkeeping: m recorded only on change, final m and N match the final state, cap respected', bool(ok))

	# step_interval yields at the time of the last move, and m points never exceed the yielded tmax
	random.seed(3)
	tmaxes = [d.tmax for d in lk.simulate_occupancy_generator(init, 2., hop=(hop,), step_interval=50, verbose=False)]
	report('step_interval: checkpoints increase and end at tmax', all(np.diff(tmaxes) > 0) and tmaxes[-1] == 2.,
		   f'{len(tmaxes)} yields')

	init = np.zeros((6,), dtype=np.int32)
	init[0], init[-1] = 5, 7
	init[1:-1] = 2
	data = lk.simulate_occupancy(init, 5., hop=(lambda l, o, d: 1., 0), obc=True, track_n=True, save_final_state=True,
						verbose=False)
	report('obc: no particles enter or leave through the padding', int(data.final_state.sum()) == 8 and
		   len(data.particle_data.tlist) == 1)

	errors = 0
	for kwargs, exc in [(dict(m_fun=lambda n: n/2), TypeError),
						(dict(hop=lambda l, o, d: -1.), ValueError),
						(dict(decay=lambda l, x: math.nan), ValueError),
						(dict(statistics='fermionic'), ValueError),
						(dict(max_occ=1), ValueError),
						(dict(hop=(lambda l, o, d: 1., 2)), ValueError),
						(dict(hop=(lambda l, o, d: 1., 1, None, 4)), ValueError),
						(dict(decay=3.), ValueError),
						(dict(record='cloud'), ValueError)]:
		try:
			lk.simulate_occupancy(np.full((3,), 2, dtype=np.int32), 1., verbose=False, **kwargs)
		except exc:
			errors += 1
	report('argument errors (including malformed Rate tuples)', errors == 9, f'{errors}/9')

	data = lk.simulate_occupancy(np.zeros((3, 3), dtype=np.int32), 10., hop=lambda l, o, d: 1., decay=lambda l, x: 1.,
						verbose=False)
	report('no moves left: the run stops with only the initial point', len(data.tlist) == 1 and data.tmax == 10.)


def rejection_checks():
	hop, decay, donation = make_rates(2, (1, 0, 1))
	init = np.random.default_rng(1).integers(0, 4, size=(6, 5)).astype(np.int32)
	for statistics in ('distinguishable', 'indistinguishable'):
		runs = []
		for ti, si in ((None, None), (.37, None), (None, 7), (.2, 13)):
			random.seed(42)
			data = None
			for data in lk.simulate_occupancy_generator(init, 4., hop=lk.Rate(hop, max_rate=10.), decay=(decay, 0, 1.),
											   donation=(donation, 1, 2.),
											   statistics=statistics, method='rejection', max_occ=5, m_fun=lambda n: n % 3,
											   track_n=True, save_final_state=True, time_interval=ti, step_interval=si,
											   verbose=False):
				pass
			runs.append(data)
		ref = runs[0]
		same = all(np.array_equal(d.tlist, ref.tlist) and np.array_equal(d.mlist, ref.mlist) and
				   np.array_equal(d.particle_data.mlist, ref.particle_data.mlist) and
				   np.array_equal(d.final_state, ref.final_state) and d.tmax == 4. for d in runs)
		report(f'rejection, {statistics}: same seed, different intervals: identical trajectories', same,
			   f'{len(ref.tlist)} m points')
		pd = ref.particle_data
		ok = (np.all(np.diff(ref.tlist) > 0) and np.all(np.diff(ref.mlist) != 0) and ref.mlist[-1] == np.sum(ref.final_state % 3)
			  and pd.mlist[-1] == ref.final_state.sum() and pd.mlist[0] == init.sum() and np.all(np.abs(np.diff(pd.mlist)) == 1)
			  and ref.final_state.max() <= 5 and ref.final_state.min() >= 0)
		report(f'rejection, {statistics}: bookkeeping and cap', bool(ok))

	# forbidden moves never reach the rate function: full destinations, obc padding, empty origins, full donation sites
	bad = []
	def hop_guard(lat, o, d):
		dest = tuple(a + b for a, b in zip(o, d))
		if lat[o] == 0 or lat[dest] >= 3 or not all(1 <= x <= 4 for x in dest):
			bad.append(('hop', o, d))
		return 1.
	def decay_guard(lat, x):
		if lat[x] == 0:
			bad.append(('decay', x))
		return .5
	def donation_guard(lat, x):
		if lat[x] >= 3:
			bad.append(('donation', x))
		return .5
	init = np.random.default_rng(2).integers(0, 4, size=(6, 6)).astype(np.int32)
	for statistics in ('distinguishable', 'indistinguishable'):
		random.seed(5)
		lk.simulate_occupancy(init, 5., hop=(hop_guard, 1, 1.), decay=(decay_guard, 0, .5), donation=(donation_guard, 0, .5),
					 obc=True, statistics=statistics, method='rejection', max_occ=3, verbose=False)
	report('rejection: forbidden moves are rejected without calling the rate functions', not bad, str(bad[:2]))

	errors = []
	base = dict(method='rejection', verbose=False)
	for name, kwargs in [('rate above maximum', dict(hop=lk.Rate(lambda l, o, d: 2., max_rate=1.))),
						 ('decay above maximum', dict(decay=(lambda l, x: .3, 0, .2))),
						 ('missing hop max_rate', dict(hop=lambda l, o, d: 1.)),
						 ('missing donation max_rate', dict(donation=(lambda l, x: 1., 0))),
						 ('max of wrong length', dict(hop=lk.Rate(lambda l, o, d: 1., max_rate=(1., 1.)))),
						 ('zero maximum', dict(hop=lk.Rate(lambda l, o, d: 1., max_rate=0.))),
						 ('bosonic', dict(hop=lk.Rate(lambda l, o, d: 1., max_rate=1.), statistics='bosonic')),
						 ('unknown method', dict(method='metropolis'))]:
		try:
			random.seed(0)
			lk.simulate_occupancy(np.full((4, 4), 2, dtype=np.int32), 5., **{**base, **kwargs})
			errors.append(name)
		except ValueError:
			pass
	report('rejection: argument and maximum-rate errors are raised', not errors, f'not raised: {errors}' if errors else '')

	# rounding: a rate equal to its maximum up to the last digit is accepted
	random.seed(0)
	lk.simulate_occupancy(np.full((4, 4), 2, dtype=np.int32), 2., hop=lk.Rate(lambda l, o, d: .1 + .2, max_rate=.3),
				 method='rejection', verbose=False)
	report('rejection: a rate within rounding of its maximum is accepted', True)


def init_checks():
	rng = np.random.default_rng(0)
	ok = True
	a = rok.init_occupancy_lattice((10, 12), 1.7, filling='exact', rng=rng)
	ok &= a.shape == (10, 12) and a.sum() == round(1.7*120) and a.dtype == np.int32
	b = rok.init_occupancy_lattice((10, 12), 2., clump=3, max_occ=6, filling='exact', rng=rng)
	ok &= b.sum() == 3*round(2.*120/3) and np.all(b % 3 == 0) and b.max() <= 6
	c = rok.init_occupancy_lattice((5, 6), 1., obc=True, boundary_val=4, filling='exact', rng=rng)
	ok &= c.shape == (7, 8) and np.all(c[0] == 4) and np.all(c[:, -1] == 4) and c[1:-1, 1:-1].sum() == 30
	d = rok.init_occupancy_lattice((50, 50), 1.9, max_occ=2, filling='exact', rng=rng)
	ok &= d.max() <= 2 and d.sum() == round(1.9*2500)
	try:
		rok.init_occupancy_lattice((4, 4), 2.5, max_occ=2, filling='exact')
		ok = False
	except ValueError:
		pass
	mask = np.zeros((6, 7), dtype=bool)
	mask[1:-1, 1:-1] = True
	default = np.arange(42).reshape(6, 7) % 5
	e = rok.init_occupancy_lattice_from_mask(mask, 2., default=default, filling='exact', rng=rng)
	ok &= np.array_equal(e[~mask], default[~mask]) and e[mask].sum() == 40
	f = rok.init_occupancy_lattice_from_mask(mask, 1., default=7, clump=2, filling='exact', rng=rng)
	ok &= np.all(f[~mask] == 7) and np.all(f[mask] % 2 == 0) and f[mask].sum() == 20
	# without max_occ, occupations are multinomial: the variance per site is close to the mean (Poisson-like)
	g = rok.init_occupancy_lattice((200, 200), 1.5, filling='exact', rng=rng)
	ok &= abs(g.var() - 1.5) < .05
	report("initializers, filling='exact': totals, clumps, max_occ, obc padding, masks with array defaults", bool(ok))


def numba_checks():
	@nb.njit
	def hop(lat, o, d):		# reads the destination's neighbors (through the ghost layers), location dependent
		a, b = o[0] + d[0], o[1] + d[1]
		s = int(lat[a + 1, b]) + int(lat[a - 1, b]) + int(lat[a, b + 1]) + int(lat[a, b - 1])
		return (.2 + .1*((o[0] + 2*o[1]) % 3))*(1. if s < 6 else .3)
	@nb.njit
	def decay(lat, x):
		return .3 if lat[x] > 1 else .1
	@nb.njit
	def donation(lat, x):
		return .4 if lat[x[0] + 1, x[1]] == 0 else .05
	@nb.njit
	def m_mod3(n):
		return n % 3
	rates = dict(hop=(hop, 1, .5), decay=(decay, 0, .3), donation=(donation, 1, .4))
	for method, statistics, init in (
			('rejection', 'distinguishable', np.zeros((7, 6), dtype=np.int32)),		# empty: the carrier array grows
			('rejection', 'indistinguishable', np.random.default_rng(1).integers(0, 4, size=(7, 6)).astype(np.int32)),
			('gillespie_tree', 'bosonic', np.zeros((7, 6), dtype=np.int32)),
			('gillespie_tree', 'distinguishable', np.random.default_rng(1).integers(0, 4, size=(7, 6)).astype(np.int32))):
		runs = []
		for ti, si in ((None, None), (.37, None), (None, 7), (.2, 13)):
			random.seed(42)
			data = None
			for data in lk.simulate_occupancy_generator(init, 60., statistics=statistics, method=method, engine='numba',
											   max_occ=5, m_fun=m_mod3, track_n=True, save_final_state=True,
											   time_interval=ti, step_interval=si, verbose=False, record='memory', **rates):
				pass
			runs.append(data)
		ref = runs[0]
		same = all(np.array_equal(d.tlist, ref.tlist) and np.array_equal(d.mlist, ref.mlist) and
				   np.array_equal(d.particle_data.mlist, ref.particle_data.mlist) and
				   np.array_equal(d.final_state, ref.final_state) and d.tmax == 60. for d in runs)
		report(f'numba {method}, {statistics}: same seed, different intervals: identical trajectories', same,
			   f'{len(ref.tlist)} m points, {len(ref.particle_data.tlist)} N points')
		pd = ref.particle_data
		ok = (np.all(np.diff(ref.tlist) > 0) and np.all(np.diff(ref.mlist) != 0) and ref.mlist[-1] == np.sum(ref.final_state % 3)
			  and pd.mlist[-1] == ref.final_state.sum() and pd.mlist[0] == init.sum() and np.all(np.abs(np.diff(pd.mlist)) == 1)
			  and ref.final_state.max() <= 5 and ref.final_state.min() >= 0)
		report(f'numba {method}, {statistics}: bookkeeping and cap', bool(ok))

	# a record that grows several times, in RAM and on disk, gives the same trajectory
	init = np.random.default_rng(3).integers(0, 3, size=(30, 30)).astype(np.int32)
	for method, tmax in (('rejection', 800.), ('gillespie_tree', 800.)):
		results = []
		for record in ('memory', 'disk'):
			random.seed(7)
			results.append(lk.simulate_occupancy(init, tmax, statistics="maxwell", method=method, record=record, verbose=False,
										m_fun=m_mod3, track_n=True, **rates))
		a, b = results
		report(f'numba {method}: record growth, in memory and on disk', len(a.tlist) > 4*2**16 and
			   np.array_equal(a.tlist, b.tlist) and np.array_equal(a.mlist, b.mlist) and
			   np.array_equal(a.particle_data.mlist, b.particle_data.mlist), f'{len(a.tlist)} m points')

	# forbidden moves never reach the rate functions (a guard returns nan, which would raise)
	@nb.njit
	def hop_guard(lat, o, d):
		a, b = o[0] + d[0], o[1] + d[1]
		bad = lat[o] == 0 or lat[a, b] >= 3 or a < 1 or a > 4 or b < 1 or b > 4
		return np.nan if bad else 1.
	@nb.njit
	def decay_guard(lat, x):
		return np.nan if lat[x] == 0 else .5
	@nb.njit
	def donation_guard(lat, x):
		return np.nan if lat[x] >= 3 else .5
	init = np.random.default_rng(2).integers(0, 4, size=(6, 6)).astype(np.int32)
	ok = True
	for method, statistics in (('rejection', 'distinguishable'), ('rejection', 'indistinguishable'),
							   ('gillespie_tree', 'bosonic'), ('gillespie_tree', 'indistinguishable')):
		try:
			random.seed(5)
			lk.simulate_occupancy(init, 5., hop=(hop_guard, 1, 1.), decay=(decay_guard, 0, .5), donation=(donation_guard, 0, .5),
						 obc=True, statistics=statistics, method=method, engine='numba', max_occ=3, verbose=False)
		except ValueError:
			ok = False
	report('numba engines: forbidden moves never call the rate functions', ok)

	@nb.njit
	def too_fast(lat, o, d):
		return 2.
	@nb.njit
	def negative(lat, x):
		return -1.
	@nb.njit
	def float_m(n):
		return n/2
	errors = []
	init = np.full((4, 4), 2, dtype=np.int32)
	for name, kwargs, exc in [('above maximum', dict(hop=(too_fast, 1, 1.)), ValueError),
							  ('negative', dict(decay=(negative, 0, 1.)), ValueError),
							  ('float m_fun', dict(hop=(too_fast, 1, 3.), m_fun=float_m), TypeError),
							  ('plain function with engine numba', dict(hop=(lambda l, o, d: 1., 1, 1.)), ValueError)]:
		try:
			random.seed(0)
			lk.simulate_occupancy(init, 5., method='rejection', engine='numba', verbose=False, **kwargs)
			errors.append(name)
		except exc:
			pass
	@nb.njit
	def nan_later(lat, x):		# valid at first, invalid once a site holds 3: raised from inside the loop
		return np.nan if lat[x] >= 3 else .5
	for name, kwargs in [('rejection_free negative', dict(hop=too_fast, decay=negative)),
						 ('rejection_free nan during the run', dict(hop=too_fast, donation=(nan_later, 0)))]:
		try:
			random.seed(0)
			lk.simulate_occupancy(np.ones((4, 4), dtype=np.int32), 50., engine='numba', verbose=False, **kwargs)
			errors.append(name)
		except ValueError:
			pass
	random.seed(0)
	lk.simulate_occupancy(init, 1., hop=(too_fast, 1, 3.), method='rejection', engine='python', verbose=False)	# jitted, in Python
	report('numba engines: errors (above maximum, invalid rates, float m_fun, engine choice); jitted functions run '
		   'in the Python engine', not errors, f'not raised: {errors}' if errors else '')


def rejection_state_checks():
	r"""Both rejection engines, with their state checked against the lattice at every checkpoint (every few moves)."""
	@nb.njit
	def hop(lat, o, d):
		a, b = o[0] + d[0], o[1] + d[1]
		s = int(lat[a + 1, b]) + int(lat[a - 1, b]) + int(lat[a, b + 1]) + int(lat[a, b - 1]) + int(lat[a + 1, b + 1])
		return .3 + .1*(s % 4)
	@nb.njit
	def decay(lat, x):
		return .2 + .1*(lat[x[0] - 1, x[1]] > 0)
	@nb.njit
	def donation(lat, x):
		return .3
	@nb.njit
	def m_mod3(n):
		return n % 3
	rok._VERIFY_STATE = True
	failed = []
	try:
		for engine in ('python', 'numba'):
			for statistics in ('distinguishable', 'indistinguishable'):
				for shape, obc in (((2, 3), False), ((3, 5), False), ((7, 6), False), ((6, 7), True)):
					init = np.random.default_rng(len(failed)).integers(0, 4, size=shape).astype(np.int32)
					random.seed(11)
					try:
						for _ in lk.simulate_occupancy_generator(init, 30., hop=(hop, 1, .7), decay=(decay, 0, .3),
														donation=(donation, 0, .3), statistics=statistics, max_occ=5,
														m_fun=m_mod3, obc=obc, method='rejection', engine=engine,
														step_interval=3, verbose=False):
							pass
					except AssertionError as e:
						failed.append(f'{engine} {statistics} {shape} obc={obc}: {e}')
	finally:
		rok._VERIFY_STATE = False
	report('rejection engines (Python and numba): ghost copies, occupation mirror, carriers, m and N stay in sync with '
		   'the lattice', not failed, failed[0] if failed else '')


if __name__ == '__main__':
	t_start = time.perf_counter()
	stencil_checks()
	degree_check_checks()
	bookkeeping_checks()
	rejection_checks()
	init_checks()
	numba_checks()
	numba_stencil_checks()
	rejection_state_checks()
	for name, sim, skip in (('rejection_free', engine_sim, set()), ('rejection', rejection_sim, {'bosonic'}),
							('rejection, numba', numba_sim, {'bosonic'}), ('rejection_free, numba', numba_rf_sim, set())):
		print(f'----- statistical checks, method={name!r}', flush=True)
		co.SIM, co.SKIP_STATISTICS = sim, skip
		co.exact_checks(400 if QUICK else 2000)
		co.physics_checks(300 if QUICK else 1500)
	failures = co.failures
	print(f'\n{"all ok" if not failures else f"{len(failures)} FAILED"} in {time.perf_counter() - t_start:.0f} s')
	sys.exit(1 if failures else 0)
