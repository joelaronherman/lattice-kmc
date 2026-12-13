r"""
Brute-force reference ("oracle") for the multiple-occupancy kinetic Monte Carlo engines: Kawasaki hops between nearest
neighbors, decays to a bath, and donations from a bath, on a hypercubic lattice of occupation numbers.

It recomputes every rate of every event at every step and draws the next event directly (Gillespie's direct method), so
it is slow, O(number of sites) rate_fun calls per event. Its only job is to be obviously correct, as the reference the
faster engines are checked against. Do not optimize it.

Conventions (shared with the engines):

	Rate functions, each optional (None disables that move type):
		hop_rate(lattice, origin, direction)	a particle hops from 'origin' to origin + direction, where direction is a
												tuple with a single +1 or -1 entry
		decay_rate(lattice, loc)				a particle at loc leaves to the bath
		donation_rate(lattice, loc)				the bath adds a particle at loc
	They return the base rate of the move, which the engine multiplies by the statistics factor below. They are only
	called for moves the engine allows: never for moves out of an empty site, into a site at max_occ, or (obc) into the
	boundary padding. 'origin' and 'loc' are tuples of Python ints, in the coordinates of the real lattice.

	'lattice' is a read-only int32 array. With periodic boundary conditions, it is extended by two ghost layers on each
	side of every axis, appended at the end of the axis: along an axis of length L, the extended axis holds the sites
	0..L-1, then copies of 0, 1, L-2, L-1. So loc + 1 and loc + 2 read the periodic neighbors past the high edge, and
	loc - 1, loc - 2 reach the copies of L-1, L-2 through negative indexing. Wrapping indices with lattice.shape gives the
	same values. With obc, 'lattice' is the padded lattice itself (padding included, one layer thick, never changed).

	Statistics factors (n_o = occupation of the origin, n_d of the destination, n of the site):
		'distinguishable' (alias 'maxwell'):	hop n_o,			decay n,	donation 1
		'indistinguishable' (alias 'site'):		hop 1,				decay 1,	donation 1
		'bosonic':								hop n_o*(n_d+1),	decay n,	donation n+1

	m = sum over dynamical sites of m_fun(occupation), which must be an integer. A point (t, m) is recorded only when m
	changes. With track_n, the total particle number N is recorded at every bath event (in .particle_data, a separate
	SimData with the same n and tmax).

"""
import operator
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lattice_kmc import simdata as sd

STATISTICS = {'distinguishable': 'distinguishable', 'maxwell': 'distinguishable',
			  'indistinguishable': 'indistinguishable', 'site': 'indistinguishable',
			  'bosonic': 'bosonic'}
_INT32_MAX = int(np.iinfo(np.int32).max)


def ghost_extend(lattice):
	r"""The lattice extended by two periodic ghost layers per side of every axis (see the module docstring)."""
	return np.ascontiguousarray(lattice[np.ix_(*[np.r_[0:L, 0, 1, L-2, L-1] for L in lattice.shape])])


def directions(dim):
	r"""The 2*dim nearest-neighbor hop directions: +e_0, -e_0, +e_1, -e_1, ..."""
	out = []
	for k in range(dim):
		for s in (1, -1):
			out.append(tuple(s if i == k else 0 for i in range(dim)))
	return out


def factors(statistics, n_o, n_d):
	r"""(hop, decay, donation) statistics factors; n_d is only used for hops (pass anything for bath moves)."""
	if statistics == 'distinguishable':
		return n_o, n_o, 1
	if statistics == 'indistinguishable':
		return 1, 1, 1
	return n_o*(n_d + 1), n_o, n_o + 1		# bosonic


def _checked(rate, what):
	rate = float(rate)
	if not (rate >= 0. and np.isfinite(rate)):
		raise ValueError(f'{what} returned {rate}; rates must be finite and non-negative')
	return rate


def simulate_oracle(initial_state, tmax, hop_rate=None, decay_rate=None, donation_rate=None,
					statistics='distinguishable', max_occ=None, m_fun=bool, obc=False, track_n=False,
					save_final_state=False, rng=None):
	r"""
	Runs the brute-force simulation up to tmax and returns a simdata.SimData (see the module docstring). initial_state is
	copied. rng is a numpy Generator, or a seed.

	"""
	if statistics not in STATISTICS:
		raise ValueError(f'statistics must be one of {sorted(STATISTICS)}, not {statistics!r}')
	statistics = STATISTICS[statistics]
	max_occ = _INT32_MAX if max_occ is None else int(max_occ)
	rng = np.random.default_rng(rng)

	lattice = np.array(initial_state, dtype=np.int32, order='C')
	shape = lattice.shape
	dim = len(shape)
	if obc and min(shape) < 3:
		raise ValueError('with obc, initial_state must be at least 3 sites wide in every dimension (including padding)')
	if not obc and min(shape) < 2:
		raise ValueError('with periodic boundaries, every dimension must be at least 2 sites long')
	if lattice.min() < 0 or lattice.max() > max_occ:
		raise ValueError('occupations must be between 0 and max_occ')

	if obc:
		dynamic = [tuple(int(x) + 1 for x in loc) for loc in np.ndindex(tuple(s - 2 for s in shape))]
		interior = tuple(slice(1, -1) for _ in shape)
	else:
		dynamic = [tuple(int(x) for x in loc) for loc in np.ndindex(shape)]
		interior = tuple(slice(None) for _ in shape)
	is_dynamic = np.zeros(shape, dtype=bool)
	is_dynamic[interior] = True
	dirs = directions(dim)

	def destination(loc, direction):
		r"""The destination of a hop, or None if it is not a dynamical site."""
		dest = tuple(l + o for l, o in zip(loc, direction))
		if obc:
			return dest if is_dynamic[dest] else None
		return tuple(x % s for x, s in zip(dest, shape))

	def enumerate_events():
		r"""All events with a positive rate, as (rates, events); events are ('hop', origin, dest, direction) or ('bath', loc, +-1)."""
		view = lattice.copy() if obc else ghost_extend(lattice)
		view.flags.writeable = False
		rates, events = [], []
		for loc in dynamic:
			n = int(lattice[loc])
			if hop_rate is not None and n > 0:
				for direction in dirs:
					dest = destination(loc, direction)
					if dest is None or lattice[dest] >= max_occ:
						continue
					f = factors(statistics, n, int(lattice[dest]))[0]
					r = f*_checked(hop_rate(view, loc, direction), 'hop_rate')
					if r > 0.:
						rates.append(r)
						events.append(('hop', loc, dest, direction))
			if decay_rate is not None and n > 0:
				r = factors(statistics, n, 0)[1]*_checked(decay_rate(view, loc), 'decay_rate')
				if r > 0.:
					rates.append(r)
					events.append(('bath', loc, -1))
			if donation_rate is not None and n < max_occ:
				r = factors(statistics, n, 0)[2]*_checked(donation_rate(view, loc), 'donation_rate')
				if r > 0.:
					rates.append(r)
					events.append(('bath', loc, 1))
		return np.array(rates, dtype=np.float64), events

	def m_of(n):
		return operator.index(m_fun(int(n)))		# raises TypeError unless m_fun returns an integer (or bool)

	m = sum(m_of(lattice[loc]) for loc in dynamic)
	N = sum(int(lattice[loc]) for loc in dynamic)
	tlist, mlist = [0.], [m]
	ntlist, nlist = [0.], [N]

	t = 0.
	while True:
		rates, events = enumerate_events()
		total = rates.sum() if len(rates) else 0.
		if total == 0.:
			break
		t += rng.exponential(1./total)
		if t >= tmax:
			break
		cumulative = np.cumsum(rates)
		i = int(np.searchsorted(cumulative, rng.random()*cumulative[-1], side='right'))
		event = events[min(i, len(events) - 1)]

		if event[0] == 'hop':
			_, origin, dest, _ = event
			before = m_of(lattice[origin]) + m_of(lattice[dest])
			lattice[origin] -= 1
			lattice[dest] += 1
			dm = m_of(lattice[origin]) + m_of(lattice[dest]) - before
		else:
			_, loc, delta = event
			before = m_of(lattice[loc])
			lattice[loc] += delta
			dm = m_of(lattice[loc]) - before
			N += delta
			ntlist.append(t)
			nlist.append(N)
		if dm:
			m += dm
			tlist.append(t)
			mlist.append(m)

	n_sites = len(dynamic)
	data = sd.SimData(n_sites, tmax, tlist, mlist)
	if track_n:
		data.particle_data = sd.SimData(n_sites, tmax, ntlist, nlist)
	if save_final_state:
		data.final_state = lattice[interior].copy()
	return data


def value_at(tlist, mlist, times):
	r"""Step interpolation: the recorded value at each of 'times' (the last point at or before it)."""
	return np.asarray(mlist)[np.searchsorted(tlist, times, side='right') - 1]
