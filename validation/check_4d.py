r"""
Checks the engines on 4-dimensional lattices (the other checks use 1 to 3 dimensions):
1. Binary, every algorithm (BKL, the queue, the Gillespie tree in Python and numba, rejection in Python and numba)
   against the exact master equation: periodic 2x2x2x2 (every site is on an edge, its two neighbors along an axis are
   the same site, and BKL's rate check samples it through ghost layers), and obc with interior 3x2x1x2. The rate reads
   the 8 nearest neighbors through get_neighbors / get_neighbors_numba.
2. Occupancy, exact bookkeeping on 4d lattices (with the rate functions of check_occupancy_engine.py, which read exactly
   their degree): after every move, the cached rates and trees of the Gillespie tree (Python and numba) match a full
   recomputation, and the ghost copies, occupation mirror, carriers, m and N of the rejection engines (Python and
   numba) match the lattice. Periodic shapes with axes of length 2 and 3 (shorter than twice the ghost depth, so a site
   has three positions along them) and obc.
Usage: python validation/check_4d.py [--quick]
"""
import os, sys, math, random, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import numba as nb
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import expm_multiply
import lattice_kmc as lk
from lattice_kmc import occupancy as rok
from check_occupancy_engine import make_jit_rates, verify_run, weights

QUICK = '--quick' in sys.argv
Z_FAIL = 5.
ok = True
def check(label, cond, detail=''):
	global ok
	ok &= bool(cond)
	print(('PASS ' if cond else 'FAIL ') + label + (f'   ({detail})' if detail else ''), flush=True)


# ---- 1. binary: every algorithm against the master equation ---- #
def exact_mean_m(shape, obc, init, rate_of, ts):
	r"""<m(t)> and sd(m(t)) over all states of the dynamical sites (sparse generator, expm_multiply). rate_of(lat, loc)
	wraps indices explicitly (periodic) or reads the padding (obc)."""
	inner = tuple(s - 2 for s in shape) if obc else shape
	off = 1 if obc else 0
	locs = [tuple(x + off for x in loc) for loc in np.ndindex(inner)]
	S = 2**len(locs)
	Q = lil_matrix((S, S))
	for s in range(S):
		lat = init.copy()
		for k, loc in enumerate(locs):
			lat[loc] = (s >> k) & 1
		out = 0.
		for k, loc in enumerate(locs):
			r = rate_of(lat, loc)
			Q[s, s ^ (1 << k)] = r
			out += r
		Q[s, s] = -out
	s0 = sum(int(init[loc]) << k for k, loc in enumerate(locs))
	p0 = np.zeros(S)
	p0[s0] = 1.
	P = expm_multiply(Q.T.tocsr(), p0, start=ts[0], stop=ts[-1], num=len(ts), endpoint=True)	# rows at ts (evenly spaced)
	m_of = np.array([bin(s).count('1') for s in range(S)])
	means = P @ m_of
	sds = np.sqrt(np.maximum(P @ m_of**2 - means**2, 0.))
	return means, sds

def sampled_m(run, ts, n_runs):
	out = np.empty((n_runs, len(ts)))
	for r in range(n_runs):
		d = run()
		idx = np.searchsorted(d.tlist, ts, side='right') - 1
		out[r] = np.asarray(d.mlist)[idx]
	return out

# FA-like rate on the 8 nearest neighbors; bounds (.45 at sites in state 0, 1. in state 1) at s = 8
def rate_of_s(s, state):
	return (.2 + .1*s) if state else .5*(.1 + .1*s)
@nb.njit
def j_rate(lat, loc):
	s = 0
	for x in lk.get_neighbors_numba(loc, 1):
		s += lat[x]
	return (.2 + .1*s) if lat[loc] else .5*(.1 + .1*s)
def p_rate(lat, loc):
	s = sum(int(lat[x]) for x in lk.get_neighbors(loc))
	return rate_of_s(s, lat[loc])
def periodic_rate(lat, loc):		# explicit wrapping on the real lattice
	s = 0
	for a in range(4):
		for d in (1, -1):
			x = list(loc)
			x[a] = (x[a] + d) % lat.shape[a]
			s += int(lat[tuple(x)])
	return rate_of_s(s, lat[loc])

ts = np.linspace(0., 2., 5)[1:]		# 0.5, 1, 1.5, 2
N_NUMBA = 1500 if QUICK else 5000
N_PYTHON = 300 if QUICK else 1000
bounds = (.45, 1.)
rng = np.random.default_rng(4)
init_p = rng.integers(0, 2, size=(2, 2, 2, 2)).astype(np.int32)	# periodic: every site on an edge, neighbors coincide
inner_o = (3, 2, 1, 2)											# obc: an axis of 1 and of 2 sites inside the padding
init_o = rng.integers(0, 2, size=tuple(s + 2 for s in inner_o)).astype(np.int32)	# nonzero padding, read, never changed
methods = [('bkl', 'auto', j_rate, N_NUMBA), ('queue', 'python', p_rate, N_PYTHON),
		   ('gillespie_tree', 'python', p_rate, N_PYTHON), ('gillespie_tree', 'numba', j_rate, N_NUMBA),
		   ('rejection', 'python', p_rate, N_PYTHON), ('rejection', 'numba', j_rate, N_NUMBA)]
for obc, init, rate_of in ((False, init_p, periodic_rate), (True, init_o, p_rate)):
	t0 = time.perf_counter()
	means, sds = exact_mean_m(init.shape, obc, init, rate_of, ts)
	print(f'      master equation for {init.shape} obc={obc}: {2**(init.size if not obc else math.prod(inner_o))} states, '
		  f'{time.perf_counter() - t0:.1f} s', flush=True)
	for method, engine, f, n_runs in methods:
		random.seed(21)
		t0 = time.perf_counter()
		# the tree's degree check costs ~0.2 s per run in 4d (it perturbs 5^4 sites per sampled move): checked once here
		check_rates = method != 'gillespie_tree'
		samples = sampled_m(lambda: lk.simulate_binary(init, (f, 1, bounds), ts[-1], obc=obc, method=method,
													   engine=engine, verbose=False, check_rates=check_rates),
							ts, n_runs)
		z = (samples.mean(axis=0) - means)/np.maximum(sds/math.sqrt(n_runs), 1e-12)
		zmax = float(np.max(np.abs(z)))
		check(f'binary 4d {"obc" if obc else "periodic"} {method} ({engine}): <m(t)> matches the master equation',
			  zmax < Z_FAIL, f'max |z| = {zmax:.2f}, {n_runs} runs, {time.perf_counter() - t0:.1f} s')

# the tree's degree check passes in 4d
d = lk.simulate_binary(init_p, (j_rate, 1), 1., method='gillespie_tree', engine='numba', verbose=False)
check('binary 4d gillespie_tree with its degree check: runs', len(d) >= 1)

# a 4d run through the automatic choice (BKL for K = 9) and BKL's own tabulation check
d = lk.simulate_binary(lk.init_bin_lattice((4, 3, 5, 2), .5), (j_rate, 1, bounds), 5., verbose=False)
check(f'binary 4d method=None runs: {d.algorithm_log}', len(d) > 1)


# ---- 2. occupancy: exact bookkeeping after every move ---- #
cases = [((2, 3, 2, 3), False, (1, 0, 1)), ((2, 3, 2, 3), False, (2, 1, 0)), ((3, 2, 3, 2), False, (1, 1, 1)),
		 ((4, 5, 3, 4), True, (1, 0, 1)), ((4, 3, 5, 3), True, (2, 2, 1))]
stats = ['distinguishable', 'indistinguishable', 'bosonic']

# (a) the Python tree: its cached rates and trees after every move (verify=True)
failed, moves = [], 0
t0 = time.perf_counter()
for j, (shape, obc, degrees) in enumerate(cases):
	init = np.random.default_rng(j).integers(0, 4, size=shape).astype(np.int32)
	try:
		moves += verify_run(init, degrees, stats[j % 3], 3, obc, 40 if QUICK else 120, j)
	except AssertionError as e:
		failed.append(f'{shape} obc={obc} degrees={degrees}: {e}')
check(f'occupancy 4d, Python tree: cached rates and trees match a full recomputation after every move '
	  f'({len(cases)} cases, {moves} points, {time.perf_counter() - t0:.0f} s)', not failed, failed[0] if failed else '')

# (b) the numba tree and both rejection engines, with _VERIFY_STATE at every move (step_interval=1)
def bound(dim, degree, salt, extra, scale, base):
	r"""A bound on the rates of make_rates: x is at most the sum of the weights (times 'extra') plus the site and
	direction terms."""
	x = extra*sum(w for _, w in weights(dim, degree, salt)) + .2 + .3
	return base + scale*x
failed, moves = [], 0
t0 = time.perf_counter()
rok._VERIFY_STATE = True
try:
	for j, (shape, obc, degrees) in enumerate(cases):
		hop, decay, donation = make_jit_rates(4, degrees)
		maxima = (bound(4, degrees[0], 1, 3*1.5, .2, .1), bound(4, degrees[1], 2, 3, .1, .2), bound(4, degrees[2], 3, 3, .05, .3))
		statistics = stats[j % 2]		# rejection has no bosonic statistics
		for method, engine in (('gillespie_tree', 'numba'), ('rejection', 'numba'), ('rejection', 'python')):
			init = np.random.default_rng(j).integers(0, 4, size=shape).astype(np.int32)
			random.seed(j)
			rates = {name: (f, degree, maximum) for name, f, degree, maximum
					 in zip(('hop', 'decay', 'donation'), (hop, decay, donation), degrees, maxima)}
			n = 0
			try:
				with warnings.catch_warnings():
					warnings.simplefilter('ignore', RuntimeWarning)		# low acceptance
					for data in lk.simulate_occupancy_generator(init, math.inf, **rates, statistics=statistics,
																max_occ=3, obc=obc, track_n=True, method=method,
																engine=engine, step_interval=1, verbose=False):
						n += 1
						if n == (60 if QUICK else 200):
							break
			except AssertionError as e:
				failed.append(f'{method} ({engine}) {shape} obc={obc} degrees={degrees}: {e}')
			moves += n
finally:
	rok._VERIFY_STATE = False
check(f'occupancy 4d, numba tree and rejection (Python, numba): state in sync with the lattice after every move '
	  f'({len(cases)} cases x 3 engines, {moves} moves, {time.perf_counter() - t0:.0f} s)', not failed,
	  failed[0] if failed else '')

print('ALL PASS' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
