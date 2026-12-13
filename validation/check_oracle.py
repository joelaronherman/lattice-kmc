r"""
Checks the brute-force multiple-occupancy oracle (kmc_oracle.py), the reference for the faster engines.

1. Unit checks: ghost layers, bookkeeping of m and N, argument errors.
2. Exact master equation: on tiny lattices (with a finite max_occ), <m(t)> and <N(t)> from many oracle runs against
   expm of the generator matrix. The generator is built here from the specification, independently of the oracle's
   event enumeration (statistics factors, engine-enforced zeros, boundaries). One case per statistics preset, plus an
   obc case with nonzero padding, and cases whose rates read neighbors of the destination.
3. Known physics on larger lattices (no cap on occupations):
	- distinguishable random walkers with a bath, from a tall stack: <m(t)>, <N(t)> and the final mean profile are exact
	  (independent particles: lattice Green's function times survival, plus Poisson donations)
	- bosonic, U = 0, with a bath: d<N>/dt = lambda*V - (mu - lambda)<N> exactly (hops conserve N)
	- Bose-Hubbard with rates J*exp(-beta*dE/2): the stationary distribution is exp(-beta(E - mu N)) over Fock states,
	  a product over sites, so the single-site marginal is exp(-beta(U n(n-1)/2 - mu n)) normalized
	- indistinguishable (constant-rate zero-range process) with a bath: geometric single-site distribution (lambda/mu)^n

Statistical comparisons report z = (sample mean - exact)/(standard error) and fail if any |z| > Z_FAIL.
Usage: python validation/check_oracle.py [--quick]
"""
import itertools
import math
import os
import sys
import time

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests'))	# kmc_oracle
import kmc_oracle as ko

Z_FAIL = 4.5
QUICK = '--quick' in sys.argv
failures = []


def oracle_sim(init, tmax, degrees=(0, 0, 0), max_rates=None, **kwargs):
	r"""
	The simulation under test. Other engines replace SIM. The oracle ignores the degrees (hop, decay, donation) and the
	maximum rates (hop, decay, donation; the hop maximum a number or one per direction), which each case declares for the
	engines that need them.

	"""
	return ko.simulate_oracle(init, tmax, **kwargs)

SIM = oracle_sim
SIM_NAME = 'oracle'
SKIP_STATISTICS = set()		# statistics the simulation under test does not support: their cases are skipped


def skipped(name, statistics):
	if ko.STATISTICS[statistics] in SKIP_STATISTICS:
		print(f'skip  {name} ({statistics} statistics not supported)', flush=True)
		return True
	return False


def report(name, ok, detail=''):
	print(f'{"ok  " if ok else "FAIL"}  {name}' + (f'   ({detail})' if detail else ''), flush=True)
	if not ok:
		failures.append(name)


def zscore_report(name, sample_mean, sample_sem, exact):
	sem = np.maximum(np.asarray(sample_sem, dtype=float), 1e-12)
	z = (np.asarray(sample_mean) - np.asarray(exact))/sem
	worst = float(np.max(np.abs(z)))
	report(name, worst <= Z_FAIL, f'max |z| = {worst:.2f} over {z.size} comparisons')


def wrap(loc, offset, shape):
	return tuple((l + o) % s for l, o, s in zip(loc, offset, shape))


def nn_offsets(dim):
	return ko.directions(dim)


# ================================================================ 1. unit checks
def unit_checks():
	rng = np.random.default_rng(1)
	ok = True
	for shape in [(2,), (3,), (5,), (2, 3), (4, 2, 3)]:
		lat = rng.integers(0, 9, size=shape).astype(np.int32)
		ext = ko.ghost_extend(lat)
		for loc in np.ndindex(shape):
			for off in itertools.product(range(-2, 3), repeat=len(shape)):
				raw = tuple(l + o for l, o in zip(loc, off))		# negative indices allowed, as in a rate function
				if ext[raw] != lat[wrap(loc, off, shape)]:
					ok = False
				if ext[tuple(x % s for x, s in zip(raw, ext.shape))] != lat[wrap(loc, off, shape)]:
					ok = False
	report('ghost layers read periodic neighbors up to distance 2 (raw and wrapped indices)', ok)

	# bookkeeping on a random run with every move type
	init = rng.integers(0, 4, size=(4, 5)).astype(np.int32)
	data = ko.simulate_oracle(init, 3., hop_rate=lambda l, o, d: 1., decay_rate=lambda l, x: .5,
							  donation_rate=lambda l, x: .5, statistics='bosonic', max_occ=6,
							  m_fun=lambda n: n % 3, track_n=True, save_final_state=True, rng=2)
	t, m = data.tlist, data.mlist
	pd = data.particle_data
	ok = (np.all(np.diff(t) > 0) and np.all(np.diff(m) != 0) and m[-1] == np.sum(data.final_state % 3)
		  and pd.mlist[-1] == data.final_state.sum() and pd.mlist[0] == init.sum() and np.all(np.abs(np.diff(pd.mlist)) == 1)
		  and data.final_state.max() <= 6 and data.final_state.min() >= 0 and np.array_equal(init, init))
	report('bookkeeping: m recorded only on change, final m and N match the final state, cap respected', bool(ok),
		   f'{len(t)} m points, {len(pd.tlist)} N points')

	# obc: padding never changes and hops never enter it
	init = np.zeros((6,), dtype=np.int32)
	init[0], init[-1] = 5, 7
	init[1:-1] = 2
	data = ko.simulate_oracle(init, 5., hop_rate=lambda l, o, d: 1., statistics='distinguishable', obc=True,
							  track_n=True, save_final_state=True, rng=3)
	report('obc: no particles enter or leave through the padding', int(data.final_state.sum()) == 8 and
		   len(data.particle_data.tlist) == 1)

	errors = 0
	for kwargs, exc in [(dict(m_fun=lambda n: n/2), TypeError),
						(dict(hop_rate=lambda l, o, d: -1.), ValueError),
						(dict(statistics='fermionic'), ValueError),
						(dict(max_occ=1), ValueError)]:
		try:
			ko.simulate_oracle(np.full((3,), 2, dtype=np.int32), 1., **kwargs)
		except exc:
			errors += 1
	report('argument errors: non-integer m_fun, negative rate, unknown statistics, occupation above max_occ', errors == 4)

	data = ko.simulate_oracle(np.zeros((3, 3), dtype=np.int32), 10., hop_rate=lambda l, o, d: 1.,
							  decay_rate=lambda l, x: 1., rng=4)
	report('no moves left: the run stops with only the initial point', len(data.tlist) == 1 and data.tmax == 10.)


# ================================================================ 2. exact master equation
SPEC_FACTORS = {	# from the specification table: (hop(n_o, n_d), decay(n), donation(n))
	'distinguishable': (lambda no, nd: no, lambda n: n, lambda n: 1),
	'indistinguishable': (lambda no, nd: 1, lambda n: 1, lambda n: 1),
	'bosonic': (lambda no, nd: no*(nd + 1), lambda n: n, lambda n: n + 1),
}

def exact_averages(template, obc, max_occ, statistics, hop, decay, donate, m_fun, times):
	r"""<m(t)> and <N(t)> from the master equation. Rate functions get a plain lattice (they wrap with lattice.shape)."""
	shape = template.shape
	dim = len(shape)
	if obc:
		dyn = [tuple(int(x) + 1 for x in loc) for loc in np.ndindex(tuple(s - 2 for s in shape))]
	else:
		dyn = [tuple(int(x) for x in loc) for loc in np.ndindex(shape)]
	dyn_set = set(dyn)
	hop_f, decay_f, donate_f = SPEC_FACTORS[statistics]
	states = list(itertools.product(range(max_occ + 1), repeat=len(dyn)))
	index = {s: i for i, s in enumerate(states)}
	Q = np.zeros((len(states), len(states)))

	def lattice_of(state):
		lat = template.copy()
		for loc, n in zip(dyn, state):
			lat[loc] = n
		return lat

	for s in states:
		lat = lattice_of(s)
		lat.flags.writeable = False
		a = index[s]
		for k, loc in enumerate(dyn):
			n = s[k]
			if n > 0 and hop is not None:
				for axis in range(dim):
					for sign in (1, -1):
						direction = tuple(sign if i == axis else 0 for i in range(dim))
						dest = tuple(l + o for l, o in zip(loc, direction))
						if obc:
							if dest not in dyn_set:
								continue
						else:
							dest = tuple(x % L for x, L in zip(dest, shape))
						kd = dyn.index(dest)
						if s[kd] >= max_occ:
							continue
						rate = hop_f(n, s[kd])*hop(lat, loc, direction)
						t2 = list(s)
						t2[k] -= 1
						t2[kd] += 1
						Q[a, index[tuple(t2)]] += rate
			if n > 0 and decay is not None:
				t2 = list(s)
				t2[k] -= 1
				Q[a, index[tuple(t2)]] += decay_f(n)*decay(lat, loc)
			if n < max_occ and donate is not None:
				t2 = list(s)
				t2[k] += 1
				Q[a, index[tuple(t2)]] += donate_f(n)*donate(lat, loc)
		Q[a, a] = -Q[a].sum()

	p0 = np.zeros(len(states))
	p0[index[tuple(int(template[loc]) for loc in dyn)]] = 1.
	m_vals = np.array([sum(m_fun(n) for n in s) for s in states], dtype=float)
	n_vals = np.array([sum(s) for s in states], dtype=float)
	m_avg, n_avg = [], []
	for t in times:
		p = p0 @ expm(Q*t)
		m_avg.append(p @ m_vals)
		n_avg.append(p @ n_vals)
	return np.array(m_avg), np.array(n_avg), len(states)


def sample_averages(init, obc, max_occ, statistics, hop, decay, donate, m_fun, times, runs, seed, degrees, max_rates):
	rng = np.random.default_rng(seed)
	M = np.empty((runs, len(times)))
	N = np.empty((runs, len(times)))
	for r in range(runs):
		data = SIM(init, times[-1] + 1e-9, hop_rate=hop, decay_rate=decay, donation_rate=donate, degrees=degrees, max_rates=max_rates,
				   statistics=statistics, max_occ=max_occ, m_fun=m_fun, obc=obc, track_n=True, rng=rng)
		M[r] = ko.value_at(data.tlist, data.mlist, times)
		N[r] = ko.value_at(data.particle_data.tlist, data.particle_data.mlist, times)
	sem = lambda X: X.std(axis=0, ddof=1)/math.sqrt(runs)
	return M.mean(axis=0), sem(M), N.mean(axis=0), sem(N)


def exact_case(name, init, obc, max_occ, statistics, hop, decay, donate, m_fun, tmax, runs, seed, degrees=(0, 0, 0),
			   max_rates=None):
	if skipped(f'exact [{name}]', statistics):
		return
	times = np.linspace(0, tmax, 9)[1:]
	t0 = time.perf_counter()
	m_ex, n_ex, n_states = exact_averages(init, obc, max_occ, statistics, hop, decay, donate, m_fun, times)
	m_s, m_sem, n_s, n_sem = sample_averages(init, obc, max_occ, statistics, hop, decay, donate, m_fun, times, runs, seed, degrees,
											 max_rates)
	zscore_report(f'exact [{name}] <m(t)> ({n_states} states, {runs} runs, {time.perf_counter()-t0:.0f} s)', m_s, m_sem, m_ex)
	zscore_report(f'exact [{name}] <N(t)>', n_s, n_sem, n_ex)


def exact_checks(runs):
	# A. bosonic Bose-Hubbard on a ring of 3 with a bath, tall stack initially
	# (rate functions are written so that numba can compile them: no generators, dicts or calls to Python helpers)
	U, mu, beta, J, gamma = 1., .3, 1., 1., .7
	def bh_hop(lat, o, d):
		dest = ((o[0] + d[0]) % lat.shape[0],)
		return J*math.exp(-beta*U*(int(lat[dest]) - int(lat[o]) + 1)/2)
	bh_donate = lambda lat, x: gamma*math.exp(-beta*(U*int(lat[x]) - mu)/2)
	bh_decay = lambda lat, x: gamma*math.exp(-beta*(mu - U*(int(lat[x]) - 1))/2)
	exact_case('bosonic, Bose-Hubbard, ring of 3, max_occ 3', np.array([3, 0, 0], dtype=np.int32), False, 3,
			   'bosonic', bh_hop, bh_decay, bh_donate, bool, 3., runs, 10)

	# B. distinguishable, 2x2 periodic (both directions of an axis reach the same neighbor), anisotropic hops
	exact_case('distinguishable, 2x2, anisotropic', np.array([[2, 0], [0, 0]], dtype=np.int32), False, 2,
			   'distinguishable', lambda lat, o, d: .6 if d[0] else .3, lambda lat, x: .4, lambda lat, x: .3,
			   bool, 3., runs, 11, max_rates=((.6, .6, .3, .3), .5, .45))

	# C. indistinguishable, obc with nonzero padding: the legacy bosonic-diffusion rule (r = 1, reads the neighbors of
	# the destination), site-dependent decays, donations suppressed by occupied neighbors; m = occupation & 1
	p_decay = (0., .2, .9, .5)		# by site
	def bos_diff(lat, o, d):
		x = o[0] + d[0]
		v1, v2 = int(lat[o]), int(lat[(x,)])
		if v1 <= v2:
			return 0.
		if v2:
			return 1.
		occupied = int(lat[(x + 1,)] > 0) + int(lat[(x - 1,)] > 0)
		return 1. if occupied - (1 if v1 == 1 else 0) >= 1 else 0.
	def donate_c(lat, x):
		return .1 if (lat[(x[0] - 1,)] > 0 or lat[(x[0] + 1,)] > 0) else .25
	exact_case('indistinguishable, obc, bos_diff rule, padding 2|1', np.array([2, 0, 3, 0, 1], dtype=np.int32), True, 3,
			   'indistinguishable', bos_diff, lambda lat, x: p_decay[x[0]], donate_c, lambda n: n & 1, 4., runs, 12, (1, 0, 1),
			   max_rates=(1., 1., .3))

	# D. bosonic, 2x2 periodic, rates reading neighbors of the destination and of the site; m = total occupation
	def hop_d(lat, o, d):
		L0, L1 = lat.shape[0], lat.shape[1]
		a, b = (o[0] + d[0]) % L0, (o[1] + d[1]) % L1
		s = (int(lat[(a + 1) % L0, b]) + int(lat[(a - 1) % L0, b]) + int(lat[a, (b + 1) % L1])
			 + int(lat[a, (b - 1) % L1]))
		return 1./(1. + s)
	def donate_d(lat, x):
		L0, L1 = lat.shape[0], lat.shape[1]
		a, b = x
		s = (int(lat[(a + 1) % L0, b] > 0) + int(lat[(a - 1) % L0, b] > 0) + int(lat[a, (b + 1) % L1] > 0)
			 + int(lat[a, (b - 1) % L1] > 0))
		return .3*(1 + s)
	exact_case('bosonic, 2x2, neighbor-dependent rates', np.array([[1, 0], [0, 2]], dtype=np.int32), False, 2,
			   'bosonic', hop_d, lambda lat, x: .5, donate_d, lambda n: n, 3., runs, 13, (1, 0, 1))
	# D'. the same rates, distinguishable, on a 3x2 periodic lattice (supported by every engine: checks the ghost layers)
	exact_case('distinguishable, 3x2, neighbor-dependent rates', np.array([[1, 0], [0, 2], [0, 0]], dtype=np.int32),
			   False, 2, 'distinguishable', hop_d, lambda lat, x: .5, donate_d, bool, 3., runs, 18, (1, 0, 1),
			   max_rates=(1., .6, 1.5))

	# E. hops only (N conserved), m = sum of n^2, which measures clustering and so the hop statistics factors directly
	half, square = lambda lat, o, d: .5, lambda n: n*n
	for k, statistics in enumerate(('distinguishable', 'indistinguishable', 'bosonic')):
		exact_case(f'{statistics}, hops only, ring of 4, m = n^2', np.array([3, 0, 0, 0], dtype=np.int32), False, 3,
				   statistics, half, None, None, square, 2., runs, 14 + k,
				   max_rates=(.8, None, None))


# ================================================================ 3. known physics
def ring_green(L, D, t):
	r"""P(x, t) for a continuous-time random walk on a ring of L sites, hopping at rate D in each direction."""
	q = 2*np.pi*np.arange(L)/L
	x = np.arange(L)
	return (np.cos(np.outer(x, q))*np.exp(-2*D*t*(1 - np.cos(q)))).sum(axis=1)/L


def physics_checks(runs):
	# E. distinguishable random walkers from a tall stack, with a bath
	L, N0, D, lam, mu, tmax = 9, 12, .5, .2, .5, 2.
	init = np.zeros(L, dtype=np.int32)
	init[0] = N0
	times = np.linspace(0, tmax, 9)[1:]
	m_ex, n_ex = [], []
	for t in times:
		P = ring_green(L, D, t)
		surv, donated = math.exp(-mu*t), lam/mu*(1 - math.exp(-mu*t))
		m_ex.append(np.sum(1 - (1 - surv*P)**N0*math.exp(-donated)))
		n_ex.append(N0*surv + L*donated)
	rng = np.random.default_rng(20)
	M, Nn, prof = [], [], []
	t0 = time.perf_counter()
	hop_e, decay_e, donation_e = lambda l, o, d: D, lambda l, x: mu, lambda l, x: lam	# once: engines may compile them
	for r in range(runs):
		data = SIM(init, tmax, hop_rate=hop_e, decay_rate=decay_e, max_rates=(1.5*D, 2*mu, 1.3*lam),
								  donation_rate=donation_e, statistics='maxwell', track_n=True,
								  save_final_state=True, rng=rng)
		M.append(ko.value_at(data.tlist, data.mlist, times))
		Nn.append(ko.value_at(data.particle_data.tlist, data.particle_data.mlist, times))
		prof.append(data.final_state)
	M, Nn, prof = np.array(M), np.array(Nn), np.array(prof)
	sem = lambda X: X.std(axis=0, ddof=1)/math.sqrt(runs)
	label = f'random walkers, stack of {N0} on a ring of {L}, {runs} runs, {time.perf_counter()-t0:.0f} s'
	zscore_report(f'physics [{label}] <m(t)>', M.mean(0), sem(M), m_ex)
	zscore_report('physics [random walkers] <N(t)>', Nn.mean(0), sem(Nn), n_ex)
	prof_ex = N0*math.exp(-mu*tmax)*ring_green(L, D, tmax) + lam/mu*(1 - math.exp(-mu*tmax))
	zscore_report('physics [random walkers] final mean occupation profile', prof.mean(0), sem(prof), prof_ex)

	# F. free bosons (U = 0) with a bath: <N(t)> exact
	if skipped('physics [free bosons]', 'bosonic'):
		return stationary_checks(runs)
	L, N0, J, lam, mu, tmax = 6, 8, .5, .3, 1., 3.
	init = np.zeros(L, dtype=np.int32)
	init[0] = N0
	times = np.linspace(0, tmax, 9)[1:]
	n_eq = L*lam/(mu - lam)
	n_ex = n_eq + (N0 - n_eq)*np.exp(-(mu - lam)*times)
	rng = np.random.default_rng(21)
	Nn = []
	t0 = time.perf_counter()
	hop_f, decay_f, donation_f = lambda l, o, d: J, lambda l, x: mu, lambda l, x: lam
	for r in range(runs):
		data = SIM(init, tmax, hop_rate=hop_f, decay_rate=decay_f,
								  donation_rate=donation_f, statistics='bosonic', track_n=True, rng=rng)
		Nn.append(ko.value_at(data.particle_data.tlist, data.particle_data.mlist, times))
	Nn = np.array(Nn)
	zscore_report(f'physics [free bosons, stack of {N0}, {runs} runs, {time.perf_counter()-t0:.0f} s] <N(t)>',
				  Nn.mean(0), sem(Nn), n_ex)

	stationary_checks(runs)


def stationary_checks(runs):
	# G, H. stationary single-site distributions
	def stationary(name, statistics, hop, decay, donate, weights, L, tmax, runs, seed, max_rates=None):
		if skipped(f'physics [{name}]', statistics):
			return
		rng = np.random.default_rng(seed)
		t0 = time.perf_counter()
		samples = np.concatenate([SIM(np.zeros(L, dtype=np.int32), tmax, hop_rate=hop, decay_rate=decay,
													 donation_rate=donate, statistics=statistics, save_final_state=True, max_rates=max_rates,
													 rng=rng).final_state for _ in range(runs)])
		K = len(weights)
		p_ex = np.array(weights)/np.sum(weights)
		p_s = np.array([np.mean(samples == k) for k in range(K)])
		zscore_report(f'physics [{name}, {runs} runs, {time.perf_counter()-t0:.0f} s] stationary P(n), n < {K}',
					  p_s, np.sqrt(p_ex*(1 - p_ex)/len(samples)), p_ex)

	U, mu, beta, J, gamma = 1., .5, 1., 1., 1.
	def bh_hop(lat, o, d):
		dest = ((o[0] + d[0]) % lat.shape[0],)
		return J*math.exp(-beta*U*(int(lat[dest]) - int(lat[o]) + 1)/2)
	stationary('Bose-Hubbard U=1 mu=.5', 'bosonic', bh_hop,
			   lambda lat, x: gamma*math.exp(-beta*(mu - U*(int(lat[x]) - 1))/2),
			   lambda lat, x: gamma*math.exp(-beta*(U*int(lat[x]) - mu)/2),
			   [math.exp(-beta*(U*n*(n - 1)/2 - mu*n)) for n in range(6)], 6, 12., runs//3, 22)
	lam, mu = .4, 1.
	stationary('zero-range process with bath', 'site', lambda lat, o, d: .7, lambda lat, x: mu, lambda lat, x: lam,
			   [(lam/mu)**n for n in range(6)], 6, 15., runs//3, 23, max_rates=(1., 1.5, .5))


if __name__ == '__main__':
	t_start = time.perf_counter()
	unit_checks()
	exact_checks(400 if QUICK else 2000)
	physics_checks(300 if QUICK else 1500)
	print(f'\n{"all ok" if not failures else f"{len(failures)} FAILED"} in {time.perf_counter() - t_start:.0f} s')
	sys.exit(1 if failures else 0)
