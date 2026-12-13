r"""
Engine switching with method=None and collections of methods (see "engine switching" in lattice_kmc/api.py).

1. Bookkeeping: with the thresholds patched so that the run switches at every decision point (every few
   microseconds of work), runs stay consistent: times sorted, N of particle_data equal to the final lattice, obc padding
   untouched, m_fun mapping of binary models, every candidate used, user checkpoints at the requested times.
2. Exactness of the handoffs: each piece of a forced-switching run, from one engine start to the next, is exactly the
   run of that algorithm named explicitly from the state it was handed, with the same seed (see below).
3. Natural decisions: a run that does not switch is identical to its algorithm named explicitly; algorithm_log is set;
   BKL and the queue keep their pending events, so checkpoints do not change their trajectories.
4. Collections of methods: only listed algorithms run; those that cannot run the model warn; none left, an unknown name
   or an empty collection raise.

"""
import os
import random
import sys
import time
import numpy as np
import numba as nb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lattice_kmc as lk
import lattice_kmc.api as api

failures = 0
def check(name, ok, detail=''):
	global failures
	print(('PASS ' if ok else 'FAIL ') + name + (f'  ({detail})' if detail else ''))
	failures += not ok

def forced(f, budget=2e-5):
	r"""Runs f with the thresholds patched so that every decision point switches, after 'budget' seconds of work."""
	saved = api._SWITCH_SPEEDUP, api._SWITCH_PAYBACK, api._FIRST_BUDGET, api._MAX_BUDGET
	api._SWITCH_SPEEDUP, api._SWITCH_PAYBACK, api._FIRST_BUDGET, api._MAX_BUDGET = 0., -np.inf, budget, budget
	try:
		return f()
	finally:
		api._SWITCH_SPEEDUP, api._SWITCH_PAYBACK, api._FIRST_BUDGET, api._MAX_BUDGET = saved

@nb.njit
def flip(lat, loc):
	i, j = loc
	s = lat[i-1, j] + lat[i+1, j] + lat[i, j-1] + lat[i, j+1]
	return (1. if s < 4 else .02) if lat[loc] else .3*(s > 0) + .01
@nb.njit
def hop(lat, o, d):
	i, j = o
	return .5 + .3*(lat[i, j+1] > 0)
@nb.njit
def dec(lat, loc):
	i, j = loc
	return .1 + .2*(lat[i+1, j] > 1)
@nb.njit
def don(lat, loc):
	i, j = loc
	return .05 + .1*(lat[i-1, j] == 0)
@nb.njit
def bdec(lat, loc):
	i, j = loc
	return .2 + .5*(lat[i+1, j] == 0)
@nb.njit
def bdon(lat, loc):
	i, j = loc
	return .1 + .2*lat[i, j-1]

# ---- 1. bookkeeping ----
print('----- bookkeeping under forced switching')
binit = lk.init_bin_lattice((12, 10), .5, obc=True, boundary_val=1, rng=np.random.default_rng(2)).astype(np.int32)
random.seed(3)
d = forced(lambda: lk.simulate_occupancy(binit, 30., decay=(bdec, 1, .7), donation=(bdon, 1, (.3, .7)), max_occ=1, obc=True,
										 track_n=True, m_fun=lambda n: 2*n - 1, save_final_state=True, verbose=False))
algs = {a for _, a in d.algorithm_log}
check('binary (simulate_occupancy, obc): every candidate runs', len(algs) == 3, sorted(algs))
N = int(d.particle_data.mlist[-1])
check('binary: N record == final lattice', N == int(d.final_state.sum()), f'{N} vs {int(d.final_state.sum())}')
check('binary: m_fun mapping (m = 2N - n)', int(d.mlist[-1]) == 2*N - d.n)
check('binary: times sorted', bool(np.all(np.diff(d.tlist) >= 0)))
check('binary: obc padding of the input untouched', bool((binit[0] == 1).all()))

oinit = lk.init_occupancy_lattice((7, 6), .8, max_occ=3, rng=np.random.default_rng(0))
random.seed(4)
datas = forced(lambda: list(lk.simulate_occupancy_generator(oinit, 4., hop=(hop, 1, .8), decay=(dec, 1, .3),
															donation=(don, 1, .15), max_occ=3, track_n=True,
															save_final_state=True, time_interval=.5, verbose=False)))
d = datas[-1]
check('occupancy: user checkpoints at the requested times', [x.tmax for x in datas] == [.5*k for k in range(1, 9)],
	  [x.tmax for x in datas])
check('occupancy: switches between rejection and the tree', len({a for _, a in d.algorithm_log}) == 2,
	  f'{len(d.algorithm_log)} starts')
check('occupancy: N record == final lattice', int(d.particle_data.mlist[-1]) == int(d.final_state.sum()))
check('occupancy: times sorted', bool(np.all(np.diff(d.tlist) >= 0)))
random.seed(5)
steps = forced(lambda: list(lk.simulate_occupancy_generator(oinit, 4., hop=(hop, 1, .8), decay=(dec, 1, .3),
															donation=(don, 1, .15), max_occ=3, step_interval=50,
															verbose=False)))
moves = [len(x.tlist) for x in steps]
check('occupancy: step_interval checkpoints come every 50 moves of any algorithm',
	  all(b - a <= 50 for a, b in zip([1] + moves, moves)) and len(steps) > 2, moves[:6])

# ---- 2. exactness: handoffs ----
print('----- handoffs: each engine continues as an explicit run of it from the state it was handed')
# Every start of an engine is recorded (the state and time it is handed, and a seed for random, set just before it
# starts). Each piece of the run, from one start to the next (or tmax), must then be the run of that algorithm named
# explicitly, from that state, with that seed: the same moves at the same times (shifted by the start time), no move
# lost before the next start, and the same state handed on. The engines' agreement with each other in distribution is
# checked elsewhere (validate_kmc.py, check_occupancy_engine.py).
starts = []
MAX_STARTS = 30		# after this many starts, the usual thresholds return (a tiny budget can switch at every move)
class _Spy(api._Candidate):
	def __init__(self, *args):
		super().__init__(*args)
		start = self.start
		def spy(state, t, drive, first):
			seed = 1000 + len(starts)
			starts.append((t, self.name, np.array(state, copy=True), seed))
			if len(starts) >= MAX_STARTS:
				api._SWITCH_SPEEDUP, api._SWITCH_PAYBACK = 1.3, 2.
			random.seed(seed)
			return start(state, t, drive, first)
		self.start = spy

METHODS = {'BKL': ('bkl', 'auto'), 'rejection (python)': ('rejection', 'python'),
		   'rejection (numba)': ('rejection', 'numba'), 'the Gillespie tree (numba)': ('gillespie_tree', 'numba'),
		   'the Gillespie tree (python)': ('gillespie_tree', 'python'), 'the queue': ('queue', 'auto')}

def handoffs(name, run, explicit, tmax, budget):
	r"""run(): the method=None run; explicit(state, tmax, method, engine): the explicit run (SimData with final_state)."""
	starts.clear()
	saved = api._Candidate
	api._Candidate = _Spy
	try:
		d = forced(run, budget)
	finally:
		api._Candidate = saved
	tl, ml = np.asarray(d.tlist), np.asarray(d.mlist)
	used = sorted({s[1] for s in starts})
	bad = []
	for k, (t0, alg, state, seed) in enumerate(starts):
		t1 = starts[k + 1][0] if k + 1 < len(starts) else tmax
		method, engine = METHODS[alg]
		piece = (tl > t0) & (tl <= t1)
		random.seed(seed)
		e = explicit(state, tmax - t0, method, engine)
		et, em = np.asarray(e.tlist)[1:] + t0, np.asarray(e.mlist)[1:]
		n = int(piece.sum())
		if len(et) < n or not np.allclose(et[:n], tl[piece], rtol=0., atol=1e-9) or not np.array_equal(em[:n], ml[piece]):
			bad.append(f'{alg} from t = {t0:.4g}: moves differ'); continue
		if len(et) > n and et[n] <= t1 + 1e-9:
			bad.append(f'{alg} from t = {t0:.4g}: a move before the next start is lost'); continue
		if k + 1 < len(starts):		# the state handed on: the explicit run to the next start (records skip moves that
			random.seed(seed)		# leave m unchanged, such as most hops, so the run stops just past it)
			e = explicit(state, t1 - t0 + 1e-12, method, engine)
			handed = starts[k + 1][2]		# with obc, the padded lattice (final_state is its interior)
			if handed.shape != e.final_state.shape:
				handed = handed[tuple(slice(1, -1) for _ in handed.shape)]
			if not np.array_equal(e.final_state, handed):
				bad.append(f'{alg} from t = {t0:.4g}: the state handed on differs')
	check(f'{name}: {len(starts)} starts ({", ".join(used)}), each continues exactly', not bad and len(used) > 1,
		  '; '.join(bad[:3]))

b10 = lk.init_bin_lattice((10, 10), .9, rng=np.random.default_rng(0))
for engine in ('auto', 'numba'):
	handoffs(f'simulate_binary, engine {engine}',
			 lambda: lk.simulate_binary(b10, (flip, 1, (.31, 1.)), 20., engine=engine, check_rates=False, verbose=False),
			 lambda state, tm, method, eng: lk.simulate_binary(state, (flip, 1, (.31, 1.)), tm, method=method, engine=eng,
															   check_rates=False, save_final_state=True, verbose=False),
			 20., 3e-6)
pflip = flip.py_func		# a Python rate function: the queue is the rejection-free alternative to BKL
handoffs('simulate_binary, Python rate function (the queue)',
		 lambda: lk.simulate_binary(b10, (pflip, 1, (.31, 1.)), 20., check_rates=False, verbose=False),
		 lambda state, tm, method, eng: lk.simulate_binary(state, (pflip, 1, (.31, 1.)), tm, method=method, engine=eng,
														   check_rates=False, save_final_state=True, verbose=False),
		 20., 3e-6)
handoffs('simulate_binary, Python rate function, {rejection, gillespie_tree} (the Python tree)',
		 lambda: lk.simulate_binary(b10, (pflip, 1, (.31, 1.)), 5., method={'rejection', 'gillespie_tree'},
									check_rates=False, verbose=False),
		 lambda state, tm, method, eng: lk.simulate_binary(state, (pflip, 1, (.31, 1.)), tm, method=method, engine=eng,
														   check_rates=False, save_final_state=True, verbose=False),
		 5., 1e-4)
bobc = lk.init_bin_lattice((12, 10), .5, obc=True, boundary_val=1, rng=np.random.default_rng(2)).astype(np.int32)
bargs = dict(decay=(bdec, 1, .7), donation=(bdon, 1, (.3, .7)), max_occ=1, obc=True, m_fun=lambda n: 2*n - 1,
			 check_rates=False, verbose=False)
handoffs('simulate_occupancy, binary, obc',
		 lambda: lk.simulate_occupancy(bobc, 20., **bargs),
		 lambda state, tm, method, eng: lk.simulate_occupancy(state, tm, method=method, engine=eng, save_final_state=True,
															  **bargs),
		 20., 3e-6)
pargs = dict(bargs, decay=(bdec.py_func, 1, .7), donation=(bdon.py_func, 1, (.3, .7)))
handoffs('simulate_occupancy, binary, obc, Python rate functions (the queue)',
		 lambda: lk.simulate_occupancy(bobc, 20., **pargs),
		 lambda state, tm, method, eng: lk.simulate_occupancy(state, tm, method=method, engine=eng, save_final_state=True,
															  **pargs),
		 20., 3e-6)
oobc = np.pad(lk.init_occupancy_lattice((7, 6), .8, max_occ=3, rng=np.random.default_rng(1)), 1).astype(np.int32)
for engine, obc, init in (('numba', False, oinit), ('python', False, oinit), ('numba', True, oobc)):
	oargs = dict(hop=(hop, 1, .8), decay=(dec, 1, .3), donation=(don, 1, .15), max_occ=3, obc=obc, engine=engine,
				 check_rates=False, verbose=False)
	handoffs(f'simulate_occupancy, engine {engine}, obc {obc}',
			 lambda: lk.simulate_occupancy(init, 3., **oargs),
			 lambda state, tm, method, eng: lk.simulate_occupancy(state, tm, method=method, save_final_state=True,
																  **oargs),
			 3., 2e-5 if engine == 'numba' else 1e-4)

# ---- 3. natural decisions ----
print('----- natural decisions')
random.seed(31); auto = lk.simulate_occupancy(oinit, 3., hop=(hop, 1, .8), decay=(dec, 1, .3), donation=(don, 1, .15),
											  max_occ=3, verbose=False)
check('algorithm_log is set', hasattr(auto, 'algorithm_log') and auto.algorithm_log[0][0] == 0., auto.algorithm_log)
if len(auto.algorithm_log) == 1:
	method, engine = auto.algorithm_log[0][1].replace('the Gillespie tree', 'gillespie_tree').rstrip(')').split(' (')
	random.seed(31); explicit = lk.simulate_occupancy(oinit, 3., hop=(hop, 1, .8), decay=(dec, 1, .3),
													  donation=(don, 1, .15), max_occ=3, method=method, engine=engine,
													  verbose=False)
	check('a run that does not switch == its algorithm named explicitly',
		  np.array_equal(auto.tlist, explicit.tlist) and np.array_equal(auto.mlist, explicit.mlist))

def bkl_run(**kw):
	random.seed(41)
	return list(lk.simulate_binary_generator(b10, (flip, 1), 20., method='bkl', check_rates=False, verbose=False, **kw))[-1]
plain = bkl_run()
paused = [bkl_run(time_interval=.37), bkl_run(step_interval=7), bkl_run(time_interval=.1, step_interval=3)]
check('BKL keeps its pending flip: the trajectory does not depend on time_interval or step_interval',
	  all(np.array_equal(plain.tlist, x.tlist) and np.array_equal(plain.mlist, x.mlist) for x in paused))
def queue_run(**kw):
	random.seed(42)
	return list(lk.simulate_binary_generator(b10, (pflip, 1), 20., method='queue', check_rates=False, verbose=False,
											 **kw))[-1]
plain = queue_run()
paused = [queue_run(time_interval=.37), queue_run(step_interval=7), queue_run(time_interval=.1, step_interval=3)]
check('the queue keeps its events: the trajectory does not depend on time_interval or step_interval',
	  all(np.array_equal(plain.tlist, x.tlist) and np.array_equal(plain.mlist, x.mlist) for x in paused))

# ---- 4. collections of methods ----
print('----- collections of methods')
import warnings
def attempt(f):
	r"""(the algorithms run, or the error; the warnings)"""
	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter('always')
		try:
			d = f()
			out = sorted({a for _, a in d.algorithm_log}) if hasattr(d, 'algorithm_log') else 'static'
		except ValueError as e:
			out = str(e)
	return out, [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
B = lambda method, rate=(flip, 1, (.31, 1.)), **kw: (lambda: lk.simulate_binary(b10, rate, 3., method=method,
																					 verbose=False, **kw))
out, ws = attempt(B(['rejection', 'queue']))
check('binary, list: only the listed algorithms run', set(out) <= {'rejection (python)', 'rejection (numba)', 'the queue'}
	  and not ws, (out, ws))
out, ws = attempt(B({'rejection', 'queue'}, (pflip, 1, (.31, 1.))))
check('binary, set: accepted', isinstance(out, list), out)
out, ws = attempt(B(('rejection', 'bkl'), (flip, 1)))
check("binary, tuple: 'rejection' without a max_rate warns, BKL runs", out == ['BKL'] and len(ws) == 1 and
	  "'rejection'" in ws[0], (out, ws))
out, ws = attempt(B(['queue'], engine='numba'))
check("binary: no listed algorithm can run: raises (after warning)", 'none of the methods listed' in out and len(ws) == 1,
	  (out, ws))
out, ws = attempt(B(['quee']))
check('an unknown name raises', 'not \'quee\'' in out and not ws, out)
out, ws = attempt(B([]))
check('an empty collection raises', 'empty' in out, out)
random.seed(8); a = lk.simulate_binary(b10, (pflip, 1), 3., method=['gillespie_tree'], verbose=False)
random.seed(8); e = lk.simulate_binary(b10, (pflip, 1), 3., method='gillespie_tree', engine='python', verbose=False)
check("binary, ['gillespie_tree'] with a Python rate: the Python tree, as named",
	  np.array_equal(a.tlist, e.tlist) and np.array_equal(a.mlist, e.mlist))
O = lambda method, **kw: (lambda: lk.simulate_occupancy(oinit, 2., hop=(hop, 1, .8), decay=(dec, 1, .3), max_occ=3,
														method=method, verbose=False, **kw))
out, ws = attempt(O(['bkl', 'queue']))
check('occupancy: bkl and queue cannot run a model with hops: two warnings, then raises',
	  'none of the methods listed' in out and len(ws) == 2, (out, ws))
out, ws = attempt(O(['bkl', 'rejection']))
check('occupancy: [bkl, rejection] warns about bkl and runs rejection', len(ws) == 1 and "'bkl'" in ws[0] and
	  out in (['rejection (numba)'], ['rejection (python)']), (out, ws))
out, ws = attempt(O(['rejection', 'gillespie_tree'], statistics='bosonic'))
check('occupancy, bosonic: rejection warned about, the tree runs', len(ws) == 1 and "'rejection'" in ws[0], (out, ws))
out, ws = attempt(O(['rejection', 'gillespie_tree']))
check('occupancy: [rejection, gillespie_tree] runs as method=None', isinstance(out, list) and not ws, (out, ws))

print()
print('ALL PASS' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
