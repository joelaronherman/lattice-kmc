r"""
Checks the binary rejection engines (binary.py, "rejection core"; method='rejection' of simulate_binary, and of
simulate_occupancy for binary models), Python and numba.

1. Exact master equation: on tiny lattices, <m(t)> from many runs against expm of the generator matrix. The generator
   uses rate functions that wrap indices explicitly, while the engines run versions that rely on the ghost layers, so
   the ghost layers are checked too. Cases: periodic 2d, a ring whose rate wraps with lattice.shape, obc with nonzero
   padding, quenched disorder, pair bounds, and the occupancy route with separate decay and donation (and with only one).
2. Bookkeeping: the same seed gives the same trajectory whatever the checkpoints and step limits (and the record grows
   in between); final_state agrees with m; the ghost copies always agree with their sites; a function is only ever
   called at sites in its own state.
3. Errors: a rate above its bound (naming the function and the bound), negative and nan rates, malformed bounds,
   engine='numba' with a Python rate function; a rate within rounding of its bound is accepted.

Usage: python tests/check_binary_rejection.py [--quick]
"""
import os, sys, random, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import numba as nb
from scipy.linalg import expm
import lattice_kmc as lk

QUICK = '--quick' in sys.argv
Z_FAIL = 5.
ok = True
def check(label, cond, detail=''):
	global ok
	ok &= bool(cond)
	print(('PASS ' if cond else 'FAIL ') + label + (f'   ({detail})' if detail else ''), flush=True)

def raises(label, f, contains=''):
	try:
		f()
	except ValueError as e:
		check(label, contains in str(e), '' if contains in str(e) else f'message: {e}')
		return
	except Exception as e:
		check(label, False, f'raised {type(e).__name__}: {e}')
		return
	check(label, False, 'did not raise')


# ---- 1. exact master equation ---- #
def exact_mean_m(shape, obc, padding, rate_of, init, ts):
	r"""
	<m(t)> and sd(m(t)) from the generator over all states of the dynamical sites. rate_of(lat, loc) is the flip rate
	with explicit wrapping, evaluated on the real (periodic) or padded (obc) lattice; 'padding' is the padded lattice
	whose interior is overwritten (obc only).
	"""
	inner = tuple(s - 2 for s in shape) if obc else shape
	locs = list(np.ndindex(inner))
	off = 1 if obc else 0
	n = len(locs)
	S = 2**n
	def lattice_of(state):
		lat = padding.copy() if obc else np.zeros(shape, dtype=np.int32)
		for k, loc in enumerate(locs):
			lat[tuple(x + off for x in loc)] = (state >> k) & 1
		return lat
	Q = np.zeros((S, S))
	for s in range(S):
		lat = lattice_of(s)
		for k, loc in enumerate(locs):
			r = rate_of(lat, tuple(x + off for x in loc))
			Q[s, s ^ (1 << k)] += r
			Q[s, s] -= r
	s0 = sum(int(init[tuple(x + off for x in loc)]) << k for k, loc in enumerate(locs))
	m_of = np.array([bin(s).count('1') for s in range(S)])
	means, sds = [], []
	for t in ts:
		p = expm(Q*t)[s0]
		mean = p @ m_of
		means.append(mean)
		sds.append(math.sqrt(max(p @ m_of**2 - mean**2, 0.)))
	return np.array(means), np.array(sds)

def sampled_m(run, ts, n_runs):
	r"""m at times ts from n_runs runs of run() (a SimData each)."""
	out = np.empty((n_runs, len(ts)))
	for r in range(n_runs):
		d = run()
		idx = np.searchsorted(d.tlist, ts, side='right') - 1
		out[r] = np.asarray(d.mlist)[idx]
	return out

def compare(label, shape, obc, init, rate_of, run, ts, n_runs):
	means, sds = exact_mean_m(shape, obc, init, rate_of, init, ts)
	samples = sampled_m(run, ts, n_runs)
	z = (samples.mean(axis=0) - means)/np.maximum(sds/math.sqrt(n_runs), 1e-12)
	zmax = float(np.max(np.abs(z)))
	check(f'{label}: <m(t)> matches the master equation', zmax < Z_FAIL, f'max |z| = {zmax:.2f} over {len(ts)} times, '
		  f'{n_runs} runs')

ts = np.array([.3, .8, 1.5, 3.])
N_NUMBA = 1000 if QUICK else 4000
N_PYTHON = 200 if QUICK else 800

# (a) periodic 3x3, interacting, FA-like: the engine reads i+1, j+1 through the ghost layers, the exact one wraps
def phys_fa(lat, loc):
	i, j = loc
	L0, L1 = lat.shape
	s = lat[(i+1) % L0, j] + lat[(i-1) % L0, j] + lat[i, (j+1) % L1] + lat[i, (j-1) % L1]
	return (.3 + .4*s) if lat[loc] else .5*(.2 + .3*s)
@nb.njit
def j_fa(lat, loc):
	i, j = loc
	s = lat[i+1, j] + lat[i-1, j] + lat[i, j+1] + lat[i, j-1]
	return (.3 + .4*s) if lat[loc] else .5*(.2 + .3*s)
def p_fa(lat, loc):
	i, j = loc
	s = lat[i+1, j] + lat[i-1, j] + lat[i, j+1] + lat[i, j-1]
	return (.3 + .4*s) if lat[loc] else .5*(.2 + .3*s)
init_a = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.int32)
for f, engine, n_runs in ((j_fa, 'numba', N_NUMBA), (p_fa, 'python', N_PYTHON)):
	for bound in (2., (.7, 1.9)):		# a scalar, and a tight pair (max at 0: .5*(.2+1.2) = .7, at 1: .3+1.6 = 1.9)
		random.seed(11)
		compare(f'periodic 3x3, interacting, max_rate {bound} ({engine})', (3, 3), False, init_a, phys_fa,
				lambda: lk.simulate_binary(init_a, (f, 1, bound), 3., method='rejection', engine=engine, verbose=False),
				ts, n_runs)

# (b) a ring of 6 whose rate wraps with lattice.shape (which is not the physical shape: ghosts must agree)
def phys_ring(lat, loc):
	(i,) = loc
	L = lat.shape[0]
	left, right = lat[(i-1) % L], lat[(i+1) % L]
	return (.2 + left + .5*right) if lat[loc] else (.1 + .3*left*right + .2*right)
@nb.njit
def j_ring(lat, loc):
	(i,) = loc
	L = lat.shape[0]
	left, right = lat[(i-1) % L], lat[(i+1) % L]
	return (.2 + left + .5*right) if lat[loc] else (.1 + .3*left*right + .2*right)
init_b = np.array([1, 1, 0, 0, 1, 0], dtype=np.int32)
random.seed(12)
compare('ring of 6, rate wrapping with lattice.shape (numba)', (6,), False, init_b, phys_ring,
		lambda: lk.simulate_binary(init_b, (j_ring, 1, (.6, 1.7)), 3., method='rejection', verbose=False), ts, N_NUMBA)

# (c) obc with padding 1 on the left and 0 on the right
def phys_obc(lat, loc):
	(i,) = loc
	return (.4 + .6*lat[i-1]) if lat[loc] else (.3*lat[i-1] + .5*lat[i+1] + .05)
@nb.njit
def j_obc(lat, loc):
	(i,) = loc
	return (.4 + .6*lat[i-1]) if lat[loc] else (.3*lat[i-1] + .5*lat[i+1] + .05)
def p_obc(lat, loc):
	(i,) = loc
	return (.4 + .6*lat[i-1]) if lat[loc] else (.3*lat[i-1] + .5*lat[i+1] + .05)
init_c = np.array([1, 0, 1, 0, 0, 1, 0], dtype=np.int32)
for f, engine, n_runs in ((j_obc, 'numba', N_NUMBA), (p_obc, 'python', N_PYTHON)):
	random.seed(13)
	compare(f'obc, 5 sites, padding (1, 0) ({engine})', (7,), True, init_c, phys_obc,
			lambda: lk.simulate_binary(init_c, (f, 1, (.9, 1.)), 3., obc=True, method='rejection', engine=engine,
									   verbose=False), ts, n_runs)

# (d) quenched disorder (rejection reads the location): rates differ along the ring
def phys_dis(lat, loc):
	(i,) = loc
	return (.2 + .15*i) if lat[loc] else (.6 - .08*i)*(1 + lat[(i+1) % lat.shape[0]])
@nb.njit
def j_dis(lat, loc):
	(i,) = loc
	return (.2 + .15*i) if lat[loc] else (.6 - .08*i)*(1 + lat[i+1])
init_d = np.array([0, 1, 0, 1, 1], dtype=np.int32)
random.seed(14)
compare('ring of 5, quenched disorder (numba)', (5,), False, init_d, phys_dis,
		lambda: lk.simulate_binary(init_d, (j_dis, 1, (1.2, .8)), 3., method='rejection', verbose=False), ts, N_NUMBA)

# (e) the occupancy route: decay and donation as separate functions with a pair of bounds (and each alone)
@nb.njit
def j_decay(lat, loc):
	i, j = loc
	return .3 + .5*(lat[i+1, j] + lat[i, j-1])
@nb.njit
def j_donation(lat, loc):
	i, j = loc
	return .2 + .4*lat[i-1, j]*lat[i, j+1]
def phys_route(decay_on, donation_on):
	def rate(lat, loc):
		i, j = loc
		L0, L1 = lat.shape
		if lat[loc]:
			return (.3 + .5*(lat[(i+1) % L0, j] + lat[i, (j-1) % L1])) if decay_on else 0.
		return (.2 + .4*lat[(i-1) % L0, j]*lat[i, (j+1) % L1]) if donation_on else 0.
	return rate
init_e = np.array([[1, 0, 1], [0, 0, 1], [1, 0, 0]], dtype=np.int32)
pair = (.6, 1.3)		# (donation bound, decay bound)
for label, kw, flags in (('decay and donation', dict(decay=(j_decay, 1, pair), donation=(j_donation, 1, pair)), (1, 1)),
						 ('decay only', dict(decay=(j_decay, 1, pair)), (1, 0)),
						 ('donation only', dict(donation=(j_donation, 1, .6)), (0, 1))):
	random.seed(15)
	compare(f'simulate_occupancy, binary model, {label}, rejection (numba)', (3, 3), False, init_e, phys_route(*flags),
			lambda: lk.simulate_occupancy(init_e, 3., max_occ=1, method='rejection', verbose=False, **kw), ts, N_NUMBA)


# ---- 2. bookkeeping ---- #
def same(a, b):
	return np.array_equal(a.tlist, b.tlist) and np.array_equal(a.mlist, b.mlist)

big = lk.init_bin_lattice((250, 200), .3)		# about 8*10^4 flips by t = 4: the record (2^16) grows
for f, engine in ((j_fa, 'numba'), (p_fa, 'python')):
	runs = []
	for kw in (dict(), dict(time_interval=.37), dict(step_interval=777), dict(time_interval=.5, step_interval=5000)):
		random.seed(21)
		runs.append(list(lk.simulate_binary_generator(big, (f, 1, (.7, 1.9)), 4., method='rejection', engine=engine,
													  save_final_state=True, verbose=False, **kw)))
	final = [r[-1] for r in runs]
	check(f'{engine}: same seed, different checkpoints and step limits: identical trajectories',
		  all(same(final[0], d) for d in final[1:]), f'{len(final[0].tlist)} points')
	check(f'{engine}: final_state agrees with m at every checkpoint',
		  all(int(d.final_state.sum()) == int(d.mlist[-1]) for r in runs for d in r))
	check(f'{engine}: m changes by one at every flip', bool(np.all(np.abs(np.diff(final[0].mlist)) == 1)))

for obc in (False, True):
	shape = (6, 5)
	init = lk.init_bin_lattice(shape, .4)
	if obc:
		init[0, :], init[-1, :], init[:, 0], init[:, -1] = 1, 0, 1, 0
	bad = []
	def watched(lat, loc):
		r"""Checks the ghost copies (periodic) or that the padding never changes (obc), at every call."""
		if obc:
			if not (np.all(lat[0, 1:-1] == 1) and np.all(lat[-1, 1:] == 0) and np.all(lat[1:, -1] == 0)):
				bad.append(('padding', loc))
		else:
			L0, L1 = shape
			if not (np.array_equal(lat[L0], lat[0]) and np.array_equal(lat[L0 + 1], lat[L0 - 1])
					and np.array_equal(lat[:, L1], lat[:, 0]) and np.array_equal(lat[:, L1 + 1], lat[:, L1 - 1])):
				bad.append(('ghosts', loc))
		return .5 + .2*lat[loc]
	random.seed(22)
	lk.simulate_binary(init, (watched, 1, .7), 30., obc=obc, method='rejection', check_rates=False, verbose=False)
	check(f"python, {'obc: the padding never changes' if obc else 'periodic: ghost copies always agree with their sites'}",
		  not bad, str(bad[:2]))

calls = []
def don_watch(lat, loc):
	calls.append(int(lat[loc]))
	return .4
def dec_watch(lat, loc):
	calls.append(2 + int(lat[loc]))
	return .3
random.seed(23)
lk.simulate_occupancy(lk.init_bin_lattice((8, 8), .5), 5., decay=(dec_watch, 1, (.4, .3)),
					  donation=(don_watch, 1, (.4, .3)), max_occ=1, method='rejection', verbose=False)
check('occupancy route: donation only called at empty sites, decay only at occupied ones',
	  set(calls) == {0, 3}, f'{len(calls)} calls, kinds {sorted(set(calls))}')


# ---- 3. errors ---- #
init = lk.init_bin_lattice((6, 6), .5)
@nb.njit
def j_fast1(lat, loc):
	return 2. if lat[loc] else .1
@nb.njit
def j_fast0(lat, loc):
	return .1 if lat[loc] else 2.
@nb.njit
def j_negative(lat, loc):
	return -1. if lat[loc] else .5
@nb.njit
def j_nan(lat, loc):
	return np.nan if lat[loc] else .5
for engine in ('numba', 'python'):
	raises(f'{engine}: a rate above its bound at a 1 raises, naming the bound', lambda: lk.simulate_binary(
		init, (j_fast1, 1, (3., 1.)), 5., method='rejection', engine=engine, verbose=False), contains='above its bound 1.0')
	raises(f'{engine}: a rate above its bound at a 0 raises, naming the bound', lambda: lk.simulate_binary(
		init, (j_fast0, 1, (1., 3.)), 5., method='rejection', engine=engine, verbose=False), contains='above its bound 1.0')
	raises(f'{engine}: a negative rate raises', lambda: lk.simulate_binary(
		init, (j_negative, 1, 1.), 5., method='rejection', engine=engine, verbose=False), contains='non-negative')
	raises(f'{engine}: a nan rate raises', lambda: lk.simulate_binary(
		init, (j_nan, 1, 1.), 5., method='rejection', engine=engine, verbose=False), contains='non-negative')
	raises(f'{engine}: occupancy route names decay', lambda: lk.simulate_occupancy(
		init, 5., decay=(j_fast1, 1, 1.), donation=(j_fast1, 1, 1.), max_occ=1, method='rejection', engine=engine,
		verbose=False), contains='of decay returned 2.0')
	raises(f'{engine}: occupancy route names donation', lambda: lk.simulate_occupancy(
		init, 5., decay=(j_fast0, 1, 1.), donation=(j_fast0, 1, 1.), max_occ=1, method='rejection', engine=engine,
		verbose=False), contains='of donation returned 2.0')
	@nb.njit
	def j_edge(lat, loc):
		return 1. + 1e-13
	lk.simulate_binary(init, (j_edge, 1, 1.), 1., method='rejection', engine=engine, verbose=False)
	check(f'{engine}: a rate within rounding of its bound is accepted', True)
raises('binary: a bound of 3 entries raises', lambda: lk.simulate_binary(init, (j_fa, 1, (1., 1., 1.)), 1.,
	   method='rejection'), contains='or a pair')
raises('binary: a zero entry raises', lambda: lk.simulate_binary(init, (j_fa, 1, (0., 1.)), 1., method='rejection'),
	   contains='first entry')
raises('occupancy: decay reads the second entry', lambda: lk.simulate_occupancy(init, 1., decay=(j_decay, 1, (1., -1.)),
	   max_occ=1, method='rejection'), contains='second entry of the max_rate of decay')
raises('occupancy: a pair for a non-binary decay is checked the same way', lambda: lk.simulate_occupancy(
	init, 1., decay=(j_decay, 1, (1., math.inf)), max_occ=3, method='rejection'), contains='second entry')
raises("engine='numba' with a Python rate function raises", lambda: lk.simulate_binary(
	init, (p_fa, 1, 2.), 1., method='rejection', engine='numba'), contains='jitted')

print('ALL PASS' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
