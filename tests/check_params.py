r"""
Checks 'params' (parameters of the rate functions, passed by name; see "rate function parameters" in _common.py):
1. Every algorithm and engine gives the same trajectory (same seed) with a parameter passed in params as with the same
   value fixed in the rate function: binary (bkl, queue, gillespie_tree, rejection; Python and numba; method=None) and
   occupancy (rejection and the Gillespie tree, Python and numba, all three move types).
2. A new value of a parameter compiles nothing: the rate function and the compiled loops keep their signatures.
3. Defaults: arguments params does not name keep their defaults; tabulate_rates takes params.
4. Errors: a key no rate function takes, a required argument missing, params that is not a dict.
Usage: python tests/check_params.py
"""
import sys, os, math, random, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import numba as nb
import lattice_kmc as lk
from lattice_kmc import occupancy as occ_mod, binary as bin_mod

ok = True
def check(label, cond):
	global ok
	ok &= bool(cond)
	print(('PASS ' if cond else 'FAIL ') + label, flush=True)

def same(a, b):
	return (a.n == b.n and a.tmax == b.tmax and np.array_equal(a.tlist, b.tlist) and np.array_equal(a.mlist, b.mlist)
			and getattr(a, 'algorithm_log', None) == getattr(b, 'algorithm_log', None))

def run(seed, f, *args, **kwargs):
	random.seed(seed)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		return f(*args, **kwargs)

# ---- binary: a Glauber-like rate with parameters (beta, h), and the same rate with them fixed ----
BETA, H = 0.7, 0.3
@nb.njit
def glauber_p(lattice, loc, beta, h=0.):
	n = 0
	for x in lk.get_neighbors_numba(loc, 1):
		n += lattice[x]
	s = 2*lattice[loc] - 1
	return 1./(1. + math.exp(beta*(2*s*(2*n - 4) + 2*s*h)))
@nb.njit
def glauber_fixed(lattice, loc):
	n = 0
	for x in lk.get_neighbors_numba(loc, 1):
		n += lattice[x]
	s = 2*lattice[loc] - 1
	return 1./(1. + math.exp(BETA*(2*s*(2*n - 4) + 2*s*H)))
glauber_py_p, glauber_py_fixed = glauber_p.py_func, glauber_fixed.py_func
params = {'beta': BETA, 'h': H}

init = lk.init_bin_lattice((12, 12), p=0.5)
cases = [('bkl', 'auto'), ('queue', 'python'), ('gillespie_tree', 'python'), ('gillespie_tree', 'numba'),
		 ('rejection', 'python'), ('rejection', 'numba'), ('rejection_free', 'auto'), (None, 'python'), (None, 'numba')]
for method, engine in cases:
	for jit in (True, False):
		if engine == 'numba' and not jit:
			continue
		fp, ff = (glauber_p, glauber_fixed) if jit else (glauber_py_p, glauber_py_fixed)
		a = run(1, lk.simulate_binary, init, (fp, 1, 1.), 3., method=method, engine=engine, verbose=False, params=params)
		b = run(1, lk.simulate_binary, init, (ff, 1, 1.), 3., method=method, engine=engine, verbose=False)
		check(f'binary {method}/{engine} {"jitted" if jit else "python"}: same trajectory ({len(a)} points, '
			  f'{a.algorithm_log[-1][1]})', same(a, b) and len(a) > 50)

# no compiling for a new value: the rate function and the loops keep their signatures
for method, loop in (('gillespie_tree', occ_mod._rejection_free_loop), ('rejection', bin_mod._rejection_loop)):
	run(2, lk.simulate_binary, init, (glauber_p, 1, 1.), 1., method=method, engine='numba', verbose=False, params=params)
	n_fun, n_loop = len(glauber_p.signatures), len(loop.signatures)
	for beta in (0.2, 1.1, 2.5):
		run(2, lk.simulate_binary, init, (glauber_p, 1, 1.), 1., method=method, engine='numba', verbose=False,
			params={'beta': beta, 'h': H})
	check(f'binary {method}: three new values of beta compile nothing (rate function {n_fun} signatures, loop '
		  f'{n_loop})', len(glauber_p.signatures) == n_fun and len(loop.signatures) == n_loop)

# defaults: h is left out, so it is 0 (the trailing default); tabulate_rates takes params
@nb.njit
def glauber_h0(lattice, loc):
	return glauber_p(lattice, loc, BETA, 0.)
a = run(3, lk.simulate_binary, init, (glauber_p, 1, 1.), 3., method='gillespie_tree', engine='numba', verbose=False,
		params={'beta': BETA})
b = run(3, lk.simulate_binary, init, (glauber_h0, 1, 1.), 3., method='gillespie_tree', engine='numba', verbose=False)
check('a parameter params does not name keeps its default', same(a, b))
t1, t2 = lk.tabulate_rates(glauber_p, 2, 1, params=params), lk.tabulate_rates(glauber_fixed, 2, 1)
check('tabulate_rates with params equals the fixed rate', all(np.array_equal(x, y) for x, y in zip(t1, t2)))
a = run(4, lk.simulate_binary, init, (glauber_p, 1), 3., method='bkl', verbose=False, params=params, rate_table=t1)
b = run(4, lk.simulate_binary, init, (glauber_fixed, 1), 3., method='bkl', verbose=False)
check('  and runs BKL as rate_table', same(a, b))

# ---- occupancy: hop, decay and donation with parameters ----
@nb.njit
def hop_p(lattice, origin, direction, j):
	dest = (origin[0] + direction[0], origin[1] + direction[1])
	return j/(1. + lattice[dest])
@nb.njit
def decay_p(lattice, loc, g, j=0.):			# j is shared with hop
	return g*(1. + j*lattice[loc])
@nb.njit
def donation_p(lattice, loc, mu):
	return mu
@nb.njit
def hop_f(lattice, origin, direction):
	dest = (origin[0] + direction[0], origin[1] + direction[1])
	return 0.9/(1. + lattice[dest])
@nb.njit
def decay_f(lattice, loc):
	return 0.05*(1. + 0.9*lattice[loc])
@nb.njit
def donation_f(lattice, loc):
	return 0.02
oparams = {'j': 0.9, 'g': 0.05, 'mu': 0.02}
oinit = lk.init_occupancy_lattice((10, 10), f=1.5, max_occ=6)
for method in ('rejection', 'gillespie_tree', None):
	for engine in ('python', 'numba'):
		kw = dict(max_occ=6, statistics='distinguishable', method=method, engine=engine, verbose=False, track_n=True)
		a = run(5, lk.simulate_occupancy, oinit, 4., hop=(hop_p, 1, 0.9), decay=(decay_p, 0, 1.), donation=(donation_p, 0, 0.02),
				params=oparams, **kw)
		b = run(5, lk.simulate_occupancy, oinit, 4., hop=(hop_f, 1, 0.9), decay=(decay_f, 0, 1.), donation=(donation_f, 0, 0.02),
				**kw)
		check(f'occupancy {method}/{engine}: same trajectory ({len(a)} points), same N(t)',
			  same(a, b) and same(a.particle_data, b.particle_data) and len(a) > 50)
n_loop = len(occ_mod._rejection_free_loop.signatures)
run(6, lk.simulate_occupancy, oinit, 1., hop=(hop_p, 1), decay=(decay_p, 0), donation=(donation_p, 0), max_occ=6,
	method='gillespie_tree', engine='numba', verbose=False, params={'j': 2.0, 'g': 0.5, 'mu': 0.1})
check('occupancy tree: new values compile nothing', len(occ_mod._rejection_free_loop.signatures) == n_loop)

# ---- errors ----
def error(f, *args, **kwargs):
	try:
		f(*args, **kwargs)
	except (ValueError, TypeError) as e:
		return f'{type(e).__name__}: {e}'
	return None
e = error(lk.simulate_binary, init, (glauber_p, 1), 1., verbose=False, params={'beta': 1., 'hh': 0.})
check(f'a key no rate function takes: {e}', e and "['hh']" in e)
e = error(lk.simulate_binary, init, (glauber_p, 1), 1., verbose=False, params={'h': 0.})
check(f'a required argument missing: {e}', e and "'beta'" in e)
e = error(lk.simulate_binary, init, (glauber_p, 1), 1., verbose=False, params=[('beta', 1.)])
check(f'params not a dict: {e}', e and e.startswith('TypeError'))
e = error(lk.simulate_occupancy, oinit, 1., hop=(hop_p, 1), decay=(decay_f, 0), max_occ=6, verbose=False,
		  params={'j': 1., 'g': 1.})
check(f'occupancy: g is taken by no rate function here: {e}', e and "['g']" in e)

print('ALL PASS' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
