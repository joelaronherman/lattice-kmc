r"""
Checks the user-facing API of lattice_kmc (api.py): Rate handling and the degree for binary models, method and engine
names and their errors, degree 0, that random.seed reproduces BKL runs, and the routing between the modules: binary
models through the occupancy engines and back (same trajectories), the automatic choice, m_fun and track_n, and the
exact m(t) of independent flips with every method.
"""
import io, os, sys, random, contextlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import numba as nb
import lattice_kmc as lk

ok = True
def check(label, cond, detail=''):
	global ok
	ok &= bool(cond)
	print(('PASS ' if cond else 'FAIL ') + label + (f'   ({detail})' if detail else ''), flush=True)

def raises(label, f, exc=ValueError, contains=''):
	try:
		with contextlib.redirect_stdout(io.StringIO()):
			f()
	except exc as e:
		check(label, contains in str(e), '' if contains in str(e) else f'message: {e}')
		return
	except Exception as e:
		check(label, False, f'raised {type(e).__name__}: {e}')
		return
	check(label, False, 'did not raise')

_SIMULATE = ('simulate_binary', 'simulate_binary_generator', 'simulate_occupancy', 'simulate_occupancy_generator')
def quiet(f):
	r"""Runs f, capturing what it prints; the simulate functions it calls default to verbose=True (they are quiet by
	default), so that the messages naming the algorithm can be checked."""
	saved = {name: getattr(lk, name) for name in _SIMULATE}
	for name, fun in saved.items():
		setattr(lk, name, (lambda fun: lambda *a, **k: fun(*a, **{'verbose': True, **k}))(fun))
	try:
		with contextlib.redirect_stdout(io.StringIO()) as out:
			result = f()
	finally:
		for name, fun in saved.items():
			setattr(lk, name, fun)
	return result, out.getvalue()

def same(a, b):
	return np.array_equal(a.tlist, b.tlist) and np.array_equal(a.mlist, b.mlist)

def fa(lat, loc):			# 2d FA-like, nearest neighbors
	i, j = loc
	n = lat[i-1, j] + lat[i+1, j] + lat[i, j-1] + lat[i, j+1]
	return float(n >= 1)*(.3 if lat[i, j] else 1.)
def diagonal(lat, loc):		# reads a diagonal neighbor: needs degree 2
	i, j = loc
	return 1. + lat[i+1, j+1]
init = lk.init_bin_lattice((16, 16), .5)

# ---- binary: rate and degree
raises('binary: rate is required', lambda: lk.simulate_binary(init, None, 1.), contains='rate is required')
raises('binary: conflicting degrees raise', lambda: lk.simulate_binary(init, (diagonal, 2), 1., neighbor_degree=1),
	   contains='differ')
raises('binary: degree 1 too small for a diagonal rate (bkl check)',
	   lambda: lk.simulate_binary(init, diagonal, 1., method='bkl'), contains='degree 1')
for label, args, kw in (('Rate(fun, 2)', (lk.Rate(diagonal, 2),), {}), ('tuple (fun, 2)', ((diagonal, 2),), {}),
						('fun + neighbor_degree=2', (diagonal,), dict(neighbor_degree=2)),
						('(fun, 2) + neighbor_degree=2', ((diagonal, 2),), dict(neighbor_degree=2))):
	try:
		quiet(lambda: lk.simulate_binary(init, *args, 1., method='bkl', **kw))
		check(f'binary: degree 2 from {label}', True)
	except Exception as e:
		check(f'binary: degree 2 from {label}', False, repr(e))
raises('binary rejection: max_rate must be a number or a pair', lambda: lk.simulate_binary(init, (fa, 1, (1., 2., 3.)), 1.,
	   method='rejection'), contains='or a pair')
raises('binary: degree above the dimension', lambda: lk.simulate_binary(init, (fa, 3), 1.), contains='between 0')

# ---- binary: methods and engines
raises('binary: unknown method', lambda: lk.simulate_binary(init, fa, 1., method='fast'), contains='method must be')
raises('binary: unknown engine', lambda: lk.simulate_binary(init, fa, 1., engine='cuda'), contains='engine must be')
raises('binary: queue has no numba engine', lambda: lk.simulate_binary(init, fa, 1., method='queue', engine='numba'),
	   contains='no compiled engine')
for method in ('bkl', 'queue', 'rejection_free', None):
	d, out = quiet(lambda: lk.simulate_binary(init, fa, 2., method=method))
	expect = 'queue' if method == 'queue' else 'BKL'
	check(f'binary: method={method!r} runs ({expect} in output)', expect in out and len(d.tlist) > 10)
d, out = quiet(lambda: lk.simulate_binary(init, fa, 2., method='bkl', engine='python'))
check("binary: method='bkl' ignores engine", 'BKL' in out)

# ---- binary: random.seed reproduces every algorithm (BKL seeds numba's generator from random)
for method in ('bkl', 'queue'):
	runs = []
	for s in (1, 1, 2):
		random.seed(s)
		runs.append(lk.simulate_binary(init, fa, 3., method=method, verbose=False))
	check(f'binary {method}: random.seed reproduces, other seeds differ', same(runs[0], runs[1]) and not same(runs[0], runs[2]))

# ---- binary: degree 0 (independent flips at rates a: 0 -> 1 and b: 1 -> 0), exact <m(t)>/n
a_rate, b_rate = .7, .3
def independent(lat, loc):
	return b_rate if lat[loc] else a_rate
big = np.zeros((120, 120), dtype=np.int32)
p_inf = a_rate/(a_rate + b_rate)
for method in ('bkl', 'queue'):
	random.seed(4)
	d = lk.simulate_binary(big, (independent, 0), 3., method=method, verbose=False)
	ts = np.array([.5, 1., 2., 3.])
	idx = np.searchsorted(d.tlist, ts, side='right') - 1
	p = np.asarray(d.mlist)[idx]/d.n
	exact = p_inf*(1 - np.exp(-(a_rate + b_rate)*ts))
	z = np.abs(p - exact)/np.sqrt(exact*(1 - exact)/d.n)
	check(f'binary {method}, degree 0: m(t) matches independent flips', np.all(z < 5), f'|z| max {z.max():.1f}')
def reads_neighbor(lat, loc):
	return 1. + lat[loc[0] + 1, loc[1]]
raises('binary: degree 0 too small for a neighbor-dependent rate (bkl check)',
	   lambda: lk.simulate_binary(init, (reads_neighbor, 0), 1., method='bkl'), contains='degree 0')

# ---- occupancy: method names and the default degree
@nb.njit
def hop(lat, o, d):
	return 1. if lat[o] > lat[o[0] + d[0], o[1] + d[1]] else .2
@nb.njit
def decay(lat, x):
	return .1
occ_init = np.random.default_rng(0).integers(0, 3, size=(8, 8)).astype(np.int32)
runs = {}
for method in (None, 'rejection_free', 'gillespie_tree'):
	random.seed(8)
	runs[method] = lk.simulate_occupancy(occ_init, 5., hop=hop, decay=(decay, 0), method=method, verbose=False)
check("occupancy: None, 'rejection_free' and 'gillespie_tree' run the same tree (same trajectory)",
	  same(runs[None], runs['rejection_free']) and same(runs[None], runs['gillespie_tree']))
random.seed(8)
explicit = lk.simulate_occupancy(occ_init, 5., hop=(hop, 1), decay=(decay, 0), verbose=False)
check('occupancy: Rate degree None means 1', same(runs[None], explicit))
raises('occupancy: unknown method', lambda: lk.simulate_occupancy(occ_init, 1., hop=hop, method='queue_tree'),
	   contains='method must be')
raises('occupancy: unknown engine', lambda: lk.simulate_occupancy(occ_init, 1., hop=hop, engine='gpu'),
	   contains='engine must be')
raises('occupancy: rejection needs max_rate', lambda: lk.simulate_occupancy(occ_init, 1., hop=hop, method='rejection'),
	   contains='max_rate')

# ---- routing between the modules (step 4)
def runs_same(f, g, seed=3):
	random.seed(seed); a = f()
	random.seed(seed); b = g()
	return same(a, b)
@nb.njit
def jdec(lat, loc):			# 1 -> 0, nearest neighbors
	i, j = loc
	return .3 + .1*(lat[i-1, j] + lat[i+1, j])
@nb.njit
def jdon(lat, loc):			# 0 -> 1
	i, j = loc
	return .5 + .2*(lat[i, j-1] + lat[i, j+1])
@nb.njit
def jflip(lat, loc):
	return jdec(lat, loc) if lat[loc] else jdon(lat, loc)
def pdec(lat, loc):
	i, j = loc
	return .3 + .1*(lat[i-1, j] + lat[i+1, j])
def pdon(lat, loc):
	i, j = loc
	return .5 + .2*(lat[i, j-1] + lat[i, j+1])
def pflip(lat, loc):
	return pdec(lat, loc) if lat[loc] else pdon(lat, loc)
b_init = lk.init_bin_lattice((12, 10), .4)
for method in ('bkl', 'queue'):
	check(f"occupancy method={method!r} on a binary model == simulate_binary {method} (same trajectory)",
		  runs_same(lambda: lk.simulate_binary(b_init, pflip, 3., method=method, verbose=False),
					lambda: lk.simulate_occupancy(b_init, 3., decay=pdec, donation=pdon, max_occ=1, method=method,
												  verbose=False)))
for engine, flip in (('python', pflip), ('numba', jflip)):
	check(f"binary method='gillespie_tree' ({engine}) == occupancy gillespie_tree with decay = donation = rate",
		  runs_same(lambda: lk.simulate_binary(b_init, flip, 3., method='gillespie_tree', engine=engine, verbose=False),
					lambda: lk.simulate_occupancy(b_init, 3., decay=flip, donation=flip, max_occ=1,
												  method='gillespie_tree', engine=engine, verbose=False)))
	check(f"binary method='rejection' ({engine}) == occupancy rejection with decay = donation = rate",
		  runs_same(lambda: lk.simulate_binary(b_init, (flip, 1, 2.), 3., method='rejection', engine=engine, verbose=False),
					lambda: lk.simulate_occupancy(b_init, 3., decay=(flip, 1, 2.), donation=(flip, 1, 2.), max_occ=1,
												  method='rejection', statistics='site', engine=engine, verbose=False)))
raises("binary method='rejection' needs max_rate", lambda: lk.simulate_binary(b_init, pflip, 1., method='rejection'),
	   contains='bound on the rate')
raises("occupancy method='bkl' with hops raises", lambda: lk.simulate_occupancy(b_init, 1., hop=lambda l, o, d: 1.,
	   decay=pdec, max_occ=1, method='bkl'), contains='binary models only')
raises("occupancy method='queue' with max_occ=2 raises", lambda: lk.simulate_occupancy(b_init, 1., decay=pdec,
	   max_occ=2, method='queue'), contains='binary models only')

# selection: a location-dependent rate fails BKL's check: jitted -> compiled tree, Python -> queue
@nb.njit
def jdisorder(lat, loc):
	return (1. + .5*(loc[0] % 2))*(.3 if lat[loc] else .7)
def pdisorder(lat, loc):
	return (1. + .5*(loc[0] % 2))*(.3 if lat[loc] else .7)
for label, fun, kw, expect in (('jitted', jdisorder, {}, 'Gillespie tree'), ('Python', pdisorder, {}, 'queue'),
							   ("jitted, engine='python'", jdisorder, dict(engine='python'), 'queue')):
	for method in (None, 'rejection_free'):
		_, out = quiet(lambda: lk.simulate_binary(b_init, fun, 1., method=method, **kw))
		check(f'binary method={method!r}, {label} rate failing the BKL check: runs the {expect}', 'Running the ' + expect in out)
raises("binary, Python rate failing the BKL check with engine='numba': no algorithm left",
	   lambda: lk.simulate_binary(b_init, pdisorder, 1., engine='numba'), contains='leaves only BKL')
@nb.njit
def jself(lat, loc):
	return 1. + lat[loc]
_, out = quiet(lambda: lk.simulate_binary(lk.init_bin_lattice((4, 4, 4, 4), .5), (jself, 2), .1))		# K = 33
check('binary, K > 31 with a jitted rate: runs the Gillespie tree', 'Running the Gillespie tree' in out)
_, out = quiet(lambda: lk.simulate_occupancy(b_init, 1., decay=pdec, donation=pdon, max_occ=1))
check('occupancy, binary model with method None: runs BKL', 'Running BKL' in out)
_, out = quiet(lambda: lk.simulate_occupancy(b_init, 1., decay=jdisorder, donation=jdisorder, max_occ=1))
check('occupancy, binary model failing the BKL check with jitted rates: runs the Gillespie tree',
	  'Running the Gillespie tree' in out)
_, out = quiet(lambda: lk.simulate_occupancy(b_init, 1., decay=pdisorder, donation=pdisorder, max_occ=1))
check('occupancy, binary model failing the BKL check with Python rates: runs the queue', 'Running the queue' in out)
check("occupancy, binary model, auto tree == explicit 'gillespie_tree' (same trajectory)",
	  runs_same(lambda: lk.simulate_occupancy(b_init, 3., decay=jdisorder, donation=jdisorder, max_occ=1, verbose=False),
				lambda: lk.simulate_occupancy(b_init, 3., decay=jdisorder, donation=jdisorder, max_occ=1,
											  method='gillespie_tree', verbose=False)))

# m_fun and track_n through the binary engines
random.seed(2); base = lk.simulate_occupancy(b_init, 3., decay=pdec, donation=pdon, max_occ=1, method='bkl',
											 save_final_state=True, verbose=False)
random.seed(2); empty = lk.simulate_occupancy(b_init, 3., decay=pdec, donation=pdon, max_occ=1, method='bkl',
											  m_fun=lambda n: 1 - n, track_n=True, save_final_state=True, verbose=False)
check('m_fun counting empty sites: m = sites - N, same times, particle_data is N',
	  np.array_equal(empty.tlist, base.tlist) and np.array_equal(empty.mlist, base.n - base.mlist)
	  and same(empty.particle_data, base) and np.array_equal(empty.final_state, base.final_state))
const = lk.simulate_occupancy(b_init, 3., decay=pdec, donation=pdon, max_occ=1, method='queue', m_fun=lambda n: 2,
							  verbose=False)
check(f'constant m_fun: a single point, m = 2 x sites ({const.mlist.tolist()})', const.mlist.tolist() == [2*const.n])

# a binary model on the occupancy engines runs with m = N (no separate N record); m_fun and track_n map the output
for route, kw in (('auto tree', {}), ("'gillespie_tree'", dict(method='gillespie_tree')),
				  ("'rejection'", dict(method='rejection')), ("'bkl'", dict(method='bkl'))):
	rates = dict(decay=jdec, donation=jdon) if route == "'bkl'" else \
		dict(decay=(jdisorder, 1, 1.5), donation=(jdisorder, 1, 1.5)) if 'rej' in route else \
		dict(decay=jdisorder, donation=jdisorder)
	random.seed(4); plain = lk.simulate_occupancy(b_init, 2., max_occ=1, verbose=False, **rates, **kw)
	random.seed(4); both = lk.simulate_occupancy(b_init, 2., max_occ=1, track_n=True, verbose=False, **rates, **kw)
	random.seed(4); emp = lk.simulate_occupancy(b_init, 2., max_occ=1, m_fun=lambda n: 1 - n, track_n=True,
												engine='numba' if route != "'bkl'" else 'auto', verbose=False,
												**rates, **kw)
	check(f'binary model, {route}, track_n with m_fun=bool: particle_data is N and shares the arrays of m',
		  same(both, plain) and same(both.particle_data, plain) and both.particle_data.mlist is both.mlist
		  and both.particle_data.tlist is both.tlist)
	check(f'binary model, {route}, Python m_fun = 1 - n (engine numba on the occupancy engines): m = sites - N',
		  same(emp.particle_data, plain) and np.array_equal(emp.mlist, plain.n - plain.mlist)
		  and emp.tlist is emp.particle_data.tlist)

# exact m(t) of independent flips, for every method of both functions
@nb.njit
def jindependent(lat, loc):
	return .3 if lat[loc] else .7
@nb.njit
def jdec0(lat, loc):
	return .3
@nb.njit
def jdon0(lat, loc):
	return .7
ts = np.array([.5, 1., 2., 3.])
exact = p_inf*(1 - np.exp(-(a_rate + b_rate)*ts))
def z_of(d):
	idx = np.searchsorted(d.tlist, ts, side='right') - 1
	p = np.asarray(d.mlist)[idx]/d.n
	return np.max(np.abs(p - exact)/np.sqrt(exact*(1 - exact)/d.n))
for method, engine in (('gillespie_tree', 'python'), ('gillespie_tree', 'numba'), ('rejection', 'python'),
					   ('rejection', 'numba')):
	random.seed(6)
	d = lk.simulate_binary(big, (jindependent if engine == 'numba' else independent, 0, 1.), 3., method=method,
						   engine=engine, verbose=False)
	check(f'binary {method} ({engine}), degree 0: m(t) matches independent flips', z_of(d) < 5, f'|z| max {z_of(d):.1f}')
for method in (None, 'bkl', 'queue', 'gillespie_tree', 'rejection'):
	random.seed(7)
	d = lk.simulate_occupancy(big, 3., decay=(jdec0, 0, .3), donation=(jdon0, 0, .7), max_occ=1, method=method,
							  verbose=False)
	check(f'occupancy, binary model, method={method!r}: m(t) matches independent flips', z_of(d) < 5,
		  f'|z| max {z_of(d):.1f}')

# ---- the automatic choice of method=None with bounds on every rate (step 5) ----
import warnings
from lattice_kmc import binary as lk_binary
from lattice_kmc._common import _unravel_tuple
def first_choice(gen_fun):
	r"""The 'Running ...' line printed before the first yield of a generator run."""
	def go():
		g = gen_fun()
		next(g)
		g.close()
	_, out = quiet(go)
	lines = [l for l in out.splitlines() if l.startswith('Running')]
	return lines[0] if lines else out
@nb.njit
def j27(lat, loc):			# K = 27 (3d, degree 3): BKL's table is prohibitive
	i, j, k = loc
	s = 0
	for a in (-1, 0, 1):
		for b in (-1, 0, 1):
			for c in (-1, 0, 1):
				s += lat[i+a, j+b, k+c]
	return .9 + .1*(s > 13)
def p27(lat, loc):
	i, j, k = loc
	return .9 + .1*(int(lat[i-1:i+2, j-1:j+2, k-1:k+2].sum()) > 13)
init27 = lk.init_bin_lattice((30, 30, 30), .5)
line = first_choice(lambda: lk.simulate_binary_generator(init27, (j27, 3, 1.), 40., time_interval=1e-3))
check('auto, binary K = 27, jitted, acceptance ~1, ~10^6 flips: compiled rejection', 'Running rejection (numba)' in line,
	  line)
check('auto: the compiled binary rejection loop is then detected as compiled',
	  lk.api._compiled_with(lk_binary._rejection_loop, [j27, j27, _unravel_tuple(3)], [j27, j27]))
line = first_choice(lambda: lk.simulate_binary_generator(init27, (j27, 3, 100.), 40., time_interval=1e-3))
check('auto, binary K = 27, bound 100x the rates: the Gillespie tree', 'Running the Gillespie tree' in line, line)
line = first_choice(lambda: lk.simulate_binary_generator(init27, (p27, 3, 1.), .3, time_interval=1e-3))
check('auto, binary K = 27, Python rate, short run: Python rejection', 'Running rejection (python)' in line, line)
line = first_choice(lambda: lk.simulate_binary_generator(init27, (j27, 3, 1.), 40., method='rejection_free',
														 time_interval=1e-3))
check("'rejection_free' with a bound never runs rejection", 'rejection' not in line, line)
random.seed(31); auto = lk.simulate_binary(init27, (j27, 3, 1.), 10., verbose=False)
random.seed(31); explicit = lk.simulate_binary(init27, (j27, 3, 1.), 10., method='rejection', engine='numba', verbose=False)
check('auto run on compiled rejection == explicit rejection (same trajectory)', same(auto, explicit))

@nb.njit
def ohop(lat, o, d):
	i, j = o
	return .6 + .2*(lat[i, j+1] > 0)
@nb.njit
def odec(lat, loc):
	i, j = loc
	return .3 + .1*(lat[i-1, j] > 0)
@nb.njit
def odon(lat, loc):
	i, j = loc
	return .2
oinit = lk.init_occupancy_lattice((60, 60), 1.)
rates = dict(hop=(ohop, 1, .8), decay=(odec, 1, .4), donation=(odon, 1, .2))
line = first_choice(lambda: lk.simulate_occupancy_generator(oinit, 1e-3, time_interval=1e-4, **rates))
check('auto, occupancy, very short run: a Python engine (no compile)', '(python)' in line, line)
line = first_choice(lambda: lk.simulate_occupancy_generator(oinit, 50., time_interval=1e-3, **rates))
check('auto, occupancy, acceptance ~.8, long run: compiled rejection', 'Running rejection (numba)' in line, line)
slow = dict(hop=(ohop, 1, 80.), decay=(odec, 1, 40.), donation=(odon, 1, 20.))
line = first_choice(lambda: lk.simulate_occupancy_generator(oinit, 50., time_interval=1e-3, **slow))
check('auto, occupancy, acceptance ~.01, long run: the compiled Gillespie tree',
	  'Running the Gillespie tree (numba)' in line, line)
line = first_choice(lambda: lk.simulate_occupancy_generator(oinit, 50., time_interval=1e-3, hop=(ohop, 1), decay=odec,
															donation=(odon, 1, .2)))
check('auto, occupancy, a rate without a bound: no sampling, the Gillespie tree', 'rejection' not in line, line)

with warnings.catch_warnings(record=True) as caught:
	warnings.simplefilter('always')
	quiet(lambda: lk.simulate_binary(init27, (j27, 3, 100.), 1e-3, method='rejection'))
	quiet(lambda: lk.simulate_occupancy(oinit, 1e-3, method='rejection', **slow))
	low = [w for w in caught if 'probably faster' in str(w.message)]
	check("explicit 'rejection' with low acceptance warns (binary and occupancy)", len(low) == 2, f'{len(low)} warnings')
	caught.clear()
	quiet(lambda: lk.simulate_binary(init27, (j27, 3, 100.), 1e-3, method='rejection', check_rates=False))
	quiet(lambda: lk.simulate_binary(init27, (j27, 3, 1.), 1e-3, method='rejection'))
	check("no warning with check_rates=False, or with a good acceptance",
		  not [w for w in caught if 'probably faster' in str(w.message)])

print('ALL PASS' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
