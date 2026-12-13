r"""
Checks _sample_acceptance_rate (api.py), the estimate of the fraction of proposals method='rejection' accepts, without
running the dynamics.

1. Against the engines: the Python rejection engines run with rate functions wrapped to record rate/bound at every
   call. Without forbidden proposals (no cap on occupations), every proposal makes exactly one call, so the mean of
   rate/bound over the first calls is the acceptance of the engine itself (on lattices large enough that these
   proposals barely change them; the estimate is of the initial lattice). Cases: binary (one bound, a pair, decay or
   donation only, through simulate_binary and simulate_occupancy), occupancy with hops, decays and donations
   (distinguishable and indistinguishable), obc.
2. Exhaustive: with a cap on occupations (proposals into full sites are rejected without a call), the estimate against
   the exact ratio over every eligible site, with the statistics factors of the oracle (kmc_oracle.factors).
3. The random module left untouched, and None on lattices too small to sample.
"""
import os, sys, random, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import lattice_kmc as lk
from lattice_kmc import api
from lattice_kmc._common import Rate
import kmc_oracle

Z_FAIL = 5.
ok = True
def check(label, cond, detail=''):
	global ok
	ok &= bool(cond)
	print(('PASS ' if cond else 'FAIL ') + label + (f'   ({detail})' if detail else ''), flush=True)

N_CALLS = 6000			# engine proposals recorded
N_SAMPLES = 6000		# sites sampled by the estimate

class Stop(Exception):
	pass

def recorder(fun, bound_of):
	r"""Wraps a rate function to record rate/bound at each call, stopping the run after N_CALLS calls."""
	ratios = []
	def wrapped(lat, *args):
		r = float(fun(lat, *args))
		ratios.append(r/bound_of(lat, *args))
		if len(ratios) >= N_CALLS:
			raise Stop
		return r
	return wrapped, ratios

def compare(label, estimate, ratios):
	ratios = np.asarray(ratios)
	measured = ratios.mean()
	se = math.sqrt(ratios.var()/len(ratios) + estimate*(1 - estimate)/N_SAMPLES + 1e-12)
	z = (estimate - measured)/se
	check(f'{label}: estimate matches the engine', abs(z) < Z_FAIL,
		  f'estimated {estimate:.3f}, engine {measured:.3f}, z = {z:.2f}')


# ---- 1. against the engines ---- #
def fa3(lat, loc):
	i, j, k = loc
	s = lat[i-1, j, k] + lat[i+1, j, k] + lat[i, j-1, k] + lat[i, j+1, k] + lat[i, j, k-1] + lat[i, j, k+1]
	return (.9 if s < 3 else .2) if lat[loc] else .3*(.1 + .15*s)

binit = lk.init_bin_lattice((60, 60, 60), .3)		# large: the recorded proposals barely change it
for bound in (1., (.3, .9), (.5, 2.)):
	b0, b1 = (bound, bound) if np.ndim(bound) == 0 else bound
	wrapped, ratios = recorder(fa3, lambda lat, loc: b1 if lat[loc] else b0)
	random.seed(1)
	try:
		lk.simulate_binary(binit, (wrapped, 1, bound), 100., method='rejection', engine='python', verbose=False)
	except Stop:
		pass
	flip = Rate(fa3, 1, bound)
	est = api._sample_acceptance_rate(np.array(binit, dtype=np.int32), None, flip, flip, 'indistinguishable', 1,
									  N_SAMPLES)
	compare(f'simulate_binary, max_rate {bound}', est, ratios)

def dec3(lat, loc):
	i, j, k = loc
	return .2 + .3*lat[i+1, j, k] + .1*lat[i, j-1, k]
def don3(lat, loc):
	i, j, k = loc
	return .05 + .4*lat[i-1, j, k]*lat[i, j, k+1]
for label, use_dec, use_don, pair in (('decay and donation', True, True, (.6, .7)), ('decay only', True, False, (1., .7)),
									  ('donation only', False, True, (.6, 1.))):
	ratios = []
	kw = {}
	if use_dec:
		w, r_dec = recorder(dec3, lambda lat, loc: pair[1])
		kw['decay'] = (w, 1, pair)
	if use_don:
		w2, r_don = recorder(don3, lambda lat, loc: pair[0])
		kw['donation'] = (w2, 1, pair)
	random.seed(2)
	try:
		lk.simulate_occupancy(binit, 100., max_occ=1, method='rejection', engine='python', verbose=False, **kw)
	except Stop:
		pass
	ratios = (r_dec if use_dec else []) + (r_don if use_don else [])
	est = api._sample_acceptance_rate(np.array(binit, dtype=np.int32), None,
									  Rate(dec3, 1, pair) if use_dec else None, Rate(don3, 1, pair) if use_don else None,
									  'indistinguishable', 1, N_SAMPLES)
	compare(f'simulate_occupancy, binary model, {label}', est, ratios)

def hop2(lat, o, d):
	i, j = o
	di, dj = d
	return .3 + .4*(lat[i+di+1, j+dj] > 0) + .2*(d == (0, 1))
def dec2(lat, loc):
	i, j = loc
	return .1 + .5*(lat[i, j+1] > 1)
def don2(lat, loc):
	i, j = loc
	return .2 + .3*(lat[i-1, j] == 0)
oinit = lk.init_occupancy_lattice((200, 200), .8)
for statistics in ('distinguishable', 'indistinguishable'):
	hop_max = [1.2]*4
	r_hop = []
	def hop_bound(lat, o, d):
		return 1.2
	wh, r_hop = recorder(hop2, hop_bound)
	wd, r_dec = recorder(dec2, lambda lat, loc: .8)
	wn, r_don = recorder(don2, lambda lat, loc: .6)
	random.seed(3)
	try:
		lk.simulate_occupancy(oinit, 100., hop=(wh, 1, 1.2), decay=(wd, 1, .8), donation=(wn, 1, .6),
							  statistics=statistics, method='rejection', engine='python', verbose=False)
	except Stop:
		pass
	# the first wrapper to reach N_CALLS stops the run: all three lists cover the same proposals
	est = api._sample_acceptance_rate(np.array(oinit, dtype=np.int32), Rate(hop2, 1, 1.2), Rate(dec2, 1, .8),
									  Rate(don2, 1, .6), statistics, np.iinfo(np.int32).max, N_SAMPLES)
	compare(f'simulate_occupancy, hops, decays and donations, {statistics}', est, r_hop + r_dec + r_don)

# obc: a padded binary lattice (padding 1 on one side)
pinit = lk.init_bin_lattice((300, 300), .4)
pinit[0, :] = 1
pinit[-1, :] = 0
def fa2(lat, loc):
	i, j = loc
	s = lat[i-1, j] + lat[i+1, j] + lat[i, j-1] + lat[i, j+1]
	return (.8 if s else .1) if lat[loc] else .2*s
wrapped, ratios = recorder(fa2, lambda lat, loc: 1. if lat[loc] else .8)
random.seed(4)
try:
	lk.simulate_binary(pinit, (wrapped, 1, (.8, 1.)), 100., obc=True, method='rejection', engine='python', verbose=False)
except Stop:
	pass
flip = Rate(fa2, 1, (.8, 1.))
compare('simulate_binary, obc', api._sample_acceptance_rate(np.array(pinit, dtype=np.int32), None, flip, flip,
															'indistinguishable', 1, N_SAMPLES), ratios)


# ---- 2. exhaustive, with a cap on occupations ---- #
cinit = np.random.default_rng(5).integers(0, 3, size=(14, 13)).astype(np.int32)
for statistics in ('distinguishable', 'indistinguishable'):
	max_occ = 2
	hop_max, dec_max, don_max = [1.2]*4, .8, .6
	dirs = lk.hop_directions(2)
	rate_sum = bound_sum = 0.
	per_site_rate, per_site_bound = [], []
	m = api._SAMPLE_MARGIN
	for loc in np.ndindex(cinit.shape):
		if not all(m <= x < L - m for x, L in zip(loc, cinit.shape)):
			continue
		n = int(cinit[loc])
		r = b = 0.
		carriers = n if statistics == 'distinguishable' else int(n > 0)
		b += carriers*(sum(hop_max) + dec_max) + don_max
		for d in dirs:
			dest = tuple(x + e for x, e in zip(loc, d))
			n_d = int(cinit[dest])
			if n > 0 and n_d < max_occ:
				r += kmc_oracle.factors(statistics, n, n_d)[0]*hop2(cinit, loc, d)
		if n > 0:
			r += kmc_oracle.factors(statistics, n, 0)[1]*dec2(cinit, loc)
		if n < max_occ:
			r += kmc_oracle.factors(statistics, n, 0)[2]*don2(cinit, loc)
		per_site_rate.append(r)
		per_site_bound.append(b)
	exact = sum(per_site_rate)/sum(per_site_bound)
	est = api._sample_acceptance_rate(cinit, Rate(hop2, 1, 1.2), Rate(dec2, 1, .8), Rate(don2, 1, .6), statistics,
									  max_occ, 20000)
	ratio_sd = np.std(np.array(per_site_rate) - exact*np.array(per_site_bound))/np.mean(per_site_bound)
	z = (est - exact)/(ratio_sd/math.sqrt(20000))
	check(f'max_occ 2, {statistics}: estimate matches the exact ratio over the eligible sites', abs(z) < Z_FAIL,
		  f'estimated {est:.4f}, exact {exact:.4f}, z = {z:.2f}')


# ---- 3. other properties ---- #
state = random.getstate()
est = api._sample_acceptance_rate(np.array(binit, dtype=np.int32), None, Rate(fa3, 1, 1.), Rate(fa3, 1, 1.),
								  'indistinguishable', 1, 1000)
check('the random module is left untouched', random.getstate() == state)
small = lk.init_bin_lattice((4, 30), .5)
check('an axis of 4 sites: None', api._sample_acceptance_rate(np.array(small, dtype=np.int32), None, Rate(fa3, 1, 1.),
														   Rate(fa3, 1, 1.), 'indistinguishable', 1) is None)

print('ALL PASS' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
