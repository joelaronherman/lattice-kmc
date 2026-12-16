# lattice_kmc

Kinetic Monte Carlo simulation of lattice models: continuous-time Markov chains on hypercubic lattices, in any
dimension, with periodic or open boundaries. Two kinds of models are simulated:

- **Binary** lattices of 0s and 1s with single-site flips: kinetically constrained models, Glauber and other Ising-like
  dynamics, bootstrap percolation, contact processes, ...
- Lattices of **occupation numbers**, whose particles hop between neighboring sites, decay to a bath and are donated
  by it, with distinguishable, indistinguishable or bosonic statistics.

The rates of a model are given by rate functions of the local configuration, written in Python or compiled with numba.
The package provides several algorithms — rejection-free (BKL, a priority queue, a Gillespie sum tree) and rejection —
and by default picks the fastest for the model and switches between them as the dynamics evolves. Runs are recorded
as m(t), the time of every move and the value of an observable after it, in `simdata.SimData` objects, which merge
over runs, compress, plot, and store in databases keyed by the model's parameters.

## Quick start

```python
import math
import numba
import lattice_kmc as lk

def glauber(beta, h):
    r"""Glauber dynamics of the nearest-neighbor Ising model (J = 1) in a field h."""
    def rate_fun(lattice, loc):
        d = len(loc)
        n = sum(lattice[x] for x in lk.get_neighbors(loc))        # occupied nearest neighbors
        dE = 2*(2*lattice[loc] - 1)*(2*(n - d) + h)                # energy change of flipping loc
        return 1/(1 + math.exp(beta*dE))
    return rate_fun

init = lk.init_bin_lattice((64, 64, 64), p=0.8)                   # random state, 80% ones
data = lk.simulate_binary(init, glauber(1.0, -2.5), tmax=100.)     # a SimData: m(t) at every flip
data.plot_to_fig()
data.add_to_simdata('ising', {'beta': 1.0, 'h': -2.5, 'L': 64})    # stored in ising.simdata.npz
```

A rate function takes the lattice and a site's multi-index and returns that site's flip rate. It may read the site and
its neighbors up to a degree (1 = nearest neighbors, 2 adds diagonal neighbors, ...), and need not wrap indices at the
edges: the simulation handles periodic (default) and open (`obc=True`) boundaries itself.

An occupation-number model, with numba-jitted rate functions (compiled engines, many times faster) and bounds on the
rates (which make rejection algorithms available):

```python
@numba.njit
def hop(lattice, origin, direction):          # a particle hops from origin to origin + direction
    return 1.0

@numba.njit
def decay(lattice, loc):                      # a particle leaves to the bath, slower when its neighbors are occupied
    s = 0
    for x in lk.get_neighbors_numba(loc, 1):  # iterate through nearest neighbors
        s += lattice[x] > 0
    return 0.1/(1 + s)

init = lk.init_occupancy_lattice((100, 100), f=2.0, max_occ=10)    # 2 particles per site on average
data = lk.simulate_occupancy(init, 50., hop=(hop, 0, 1.0), decay=(decay, 1, 0.1), max_occ=10,
                             statistics='distinguishable', track_n=True)
data.particle_data.plot_to_fig()                                    # N(t); data itself holds m(t), the occupied sites
```

Each move type is a `Rate(fun, degree, max_rate)`, a tuple of those arguments, or a bare function: `degree` is what
the rejection-free algorithms need (how far the rate looks), `max_rate` what rejection needs (a bound on the rate).
Given both, every algorithm can run the model, and the default `method=None` chooses among them.

## The simulate functions

The package has two entry points, each with a generator version that yields the data so far at time or step intervals
(`simulate_binary_generator`, `simulate_occupancy_generator`), for live plotting or long runs:

- **`simulate_binary(initial_state, rate, tmax, ...)`** — single-site flips on a lattice of 0s and 1s. The rate
  function `rate(lattice, loc)` gives the flip rate of the site at `loc`; `max_rate` may be one bound, or a pair
  (bound at sites in state 0, bound at sites in state 1).
- **`simulate_occupancy(initial_state, tmax, hop=, decay=, donation=, statistics=, max_occ=, ...)`** — integer
  occupations with three move types: `hop(lattice, origin, direction)` moves a particle to a nearest neighbor
  (`direction` is one of `hop_directions(dim)`), `decay(lattice, loc)` removes one to the bath, `donation(lattice, loc)`
  adds one. The rate functions give base rates, which `statistics` scales with the occupations: `'distinguishable'`
  (each particle moves on its own: hops and decays ×n), `'indistinguishable'` (one rate per move, whatever the
  occupations) or `'bosonic'` (stimulated factors, as in the Bose–Hubbard model). The recorded quantity is
  m = Σ `m_fun(n)` over the sites (by default the number of occupied sites); `track_n=True` also records the particle
  number N as `.particle_data`. A model without hops and with `max_occ=1` is binary, and runs on the binary algorithms.

Both return a `simdata.SimData` holding m after every move that changes it. The docstrings of
`simulate_binary_generator` and `simulate_occupancy_generator` describe every parameter in detail.

## Algorithms

| `method` | How it works | Needs | Cost |
|---|---|---|---|
| `'bkl'` (binary) | Bortz–Kalos–Lebowitz (n-fold way): the rate of every local configuration is tabulated once (`tabulate_rates`), and sites are grouped into classes of equal rate | rates that depend only on the states of the K ≤ 31 sites within the degree, (but not on the lattice coordinates themselves) | ~0.13 µs per flip, any rate function; tabulating takes 2^K rate calls |
| `'queue'` (binary) | every site's next flip time sits in a priority queue; rates are recomputed after each flip | the degree | about K Python rate calls per flip; allows position-dependent rates (disorder) and any K |
| `'gillespie_tree'` | the rates of all moves are cached in a sum tree, and only those within the declared degrees are recomputed after a move | the degrees | compiled: ~0.3 µs per move plus ~0.01 µs per recomputed rate |
| `'rejection'` | moves are proposed at their maximum rates and accepted with probability rate/max_rate | `max_rate` for every move type | compiled: ~0.06–0.1 µs per proposal, so best when most proposals are accepted |
| `'rejection_free'` | the fastest rejection-free algorithm for the model | | |
| `None` (default) | the fastest algorithm, revised during the run (see below) | | |

The Gillespie tree and rejection each have a Python engine, which runs any rate function, and a compiled engine
(`engine='numba'`), which needs `@numba.njit` rate functions and is many times faster; `engine='auto'` (the default)
uses the compiled engine whenever the functions are jitted. BKL runs compiled with any rate function, since it only
calls it to tabulate; the queue runs in Python. A compiled engine is compiled once per combination of rate functions in
a Python session (about a second); BKL's core is compiled once and cached on disk. A rate function given neither a
degree nor a bound runs with degree 1.

**Automatic choice.** With `method=None`, the run starts with the algorithm estimated to be the cheapest. When every
rate has a bound, rejection is a candidate: its acceptance is estimated from the rates at 1000 random sites, which with
the exact proposal rate gives the expected numbers of proposals and moves, and each candidate's cost (including the
time to compile an engine not yet compiled for these functions). During the run, the choice is revised at decision
points (after 0.01 s of work, then twice as much each time, up to 0.1 s): from the measured acceptance and costs, the
run switches between rejection and the rejection-free algorithms when another is at least 1.3× cheaper and the saving
repays its start-up cost twice over. This follows the acceptance as the dynamics slows down or speeds up, at a cost
under 1% when no switch happens. Switches happen at stopping times of the process, so the dynamics stay exact.

**Choosing among some algorithms.** `method` may also be a list, tuple, set or frozenset of names, e.g.
`method={'rejection', 'queue'}`: the run chooses and switches among those only. Listed algorithms that cannot run the
model (rejection without bounds, BKL with K > 31 or rates that depend on the position, ...) are left out with a
`RuntimeWarning`; the run raises only if none can run it.

**Which algorithm ran** is recorded in every result as `algorithm_log`, a list of (start time, algorithm), e.g.
`[(0.0, 'rejection (numba)'), (13.6, 'the Gillespie tree (numba)')]`.

## Parameters and sweeps

Rate functions may take parameters after their fixed arguments, passed by name in `params`. Each rate function receives
the ones its signature names, in its order (`fun(lattice, loc, *values)`), and the ones `params` leaves out keep their
defaults. For jitted rate functions this is what makes sweeps fast: numba compiles the rate functions and the engines
once per set of parameter *types*, so new values run straight away (keep the types fixed, e.g. `1.0` rather than `1`).

```python
@numba.njit
def glauber(lattice, loc, beta, h=0.):
    n = 0
    for x in lk.get_neighbors_numba(loc, 1):
        n += lattice[x]
    s = 2*lattice[loc] - 1                                     # spin of the site
    d = len(loc)
    return 1/(1 + math.exp(beta*2*s*(2*(n - d) + h)))          # 2*s*(...) is the energy change of the flip

for beta in (0.2, 0.4, 0.6):                                   # compiled once, for the first value
    data = lk.simulate_binary(init, (glauber, 1, 1.0), 100., params={'beta': beta, 'h': -0.5})
    data.add_to_simdata('ising_sweep', {'beta': beta, 'h': -0.5})
```

In `simulate_occupancy`, one `params` dict serves hop, decay and donation, each taking the parameters it names. A key
that no rate function takes raises a `ValueError`, as does a parameter without a default that `params` does not give.
Python rate functions take parameters the same way.

## Other features

- **Checks.** Before BKL, the rate function is spot-checked against its table at random sites; before the Gillespie
  tree, each rate function is checked to depend only on the sites within its degree; rejection raises if a rate
  exceeds its bound, and an explicit `method='rejection'` warns when it would accept few proposals. `check_rates=False`
  skips them. With `method=None`, a failed BKL check selects another algorithm.
- **Reusing rate tables.** Pass `rate_table=tabulate_rates(rate_fun, dim, neighbor_degree)` to `simulate_binary` to run
  the same model repeatedly without tabulating each time. A sweep over a parameter of the rate function needs a new
  table at each value (`tabulate_rates(rate_fun, dim, neighbor_degree, params=...)`).
- **Large runs.** The record of every move takes 16 bytes. With `record='auto'` (the default), it moves from RAM to
  memory-mapped temporary files once it would take a quarter of the available memory, so runs can outgrow RAM;
  `record='memory'` or `'disk'` force either, and `record_dir` sets the location. The trajectory is the same either way.
- **Final states.** With `save_final_state=True`, each result carries the lattice as `.final_state`, which can start the
  next run.
- **Reproducibility.** `random.seed` reproduces runs of every algorithm and engine (the compiled engines seed numba's
  generator from Python's), and checkpoints (`time_interval`, `step_interval`) do not change a trajectory. With
  `method=None` and bounds, a run that switches algorithms is reproducible only in distribution, since the timing of
  the switches depends on the machine: name the method and engine for identical trajectories.
- **Lattices and helpers.** `init_bin_lattice` and `init_occupancy_lattice` (random states, with optional open-boundary
  padding) and their `_from_mask` versions (random only where a mask is set, given values elsewhere). Sites are
  independent. `init_occupancy_lattice` can place particles in clumps, and its `filling` argument selects a given mean
  occupation (`'mean'`, the default), a given fluence, of which saturated sites lose a part (`'fluence'`), or a fixed
  total number of particles (`'exact'`). Rate functions can use `get_neighbors` and `bin_to_spin` in Python, and
  `get_neighbors_numba` and `bin_to_spin_numba` when jitted (`get_neighbors_numba(loc, degree)` with a constant degree
  costs the same as indexing the neighbors by hand).

## `simdata`

[`simdata`](https://github.com/joelaronherman/lattice-kmc/blob/main/lattice_kmc/simdata.py) (`lattice_kmc.simdata`) holds and stores the results. `SimData` holds the time of every
recorded move and the value of m after it (`tlist`, `mlist`), the number of sites `n` and the simulated time `tmax`.
Runs of the same model are combined with `merge_data` (n and m add up over runs, so m/n is the ensemble average) and
can be thinned with `compress`. Compressed data is read as linear between its points (`SimData.interpolation`), and
`merge_data` reads each run accordingly, so mixing compressed and complete runs does not bias the average. Databases
(`<name>.simdata.npz`) store runs under named parameter keys: `SimData.add_to_simdata` adds or merges a run, and
`get_data` / `get_data_set` / `list_keys` read them back. The format is lossless and compact (byte-shuffled deltas,
compressed), and records each run's interpolation.

## Package layout

| Module | Contents |
|---|---|
| [`api.py`](https://github.com/joelaronherman/lattice-kmc/blob/main/lattice_kmc/api.py) | `simulate_binary`, `simulate_occupancy` and their generators: validation, the automatic choice and engine switching |
| [`binary.py`](https://github.com/joelaronherman/lattice-kmc/blob/main/lattice_kmc/binary.py) | the binary engines (BKL, the queue, rejection), `tabulate_rates`, `init_bin_lattice` |
| [`occupancy.py`](https://github.com/joelaronherman/lattice-kmc/blob/main/lattice_kmc/occupancy.py) | the occupancy engines (Gillespie tree, rejection), `init_occupancy_lattice`, `hop_directions` |
| [`_common.py`](https://github.com/joelaronherman/lattice-kmc/blob/main/lattice_kmc/_common.py) | `Rate`, the flip record, and helpers shared by the engines |
| [`_numba_tools.py`](https://github.com/joelaronherman/lattice-kmc/blob/main/lattice_kmc/_numba_tools.py) | `get_neighbors_numba`, `bin_to_spin_numba` |
| [`simdata.py`](https://github.com/joelaronherman/lattice-kmc/blob/main/lattice_kmc/simdata.py) | `SimData` and its databases |

## Requirements

Python 3.10 or later, with `numpy` and `numba`. `matplotlib` is needed only to plot `SimData` (it is imported by the
plotting functions, not by the package). `psutil` is optional: when
installed, it is used to measure the available memory for the flip record (otherwise the operating system is queried
directly).

## Installation

```
pip install lattice-kmc
```

or, from a clone of this repository, `pip install .` (`pip install -e ".[test]"` for development). Then
`import lattice_kmc`.

## Tests

`tests/` holds the fast checks, run by `pytest` (about a minute, plus numba's compilation; `scipy` is needed, and is
installed by the `test` extra above). They check the API, the parameters of the rate functions, the algorithm switching
and the rejection engines, several against exact master equations, the random initial states, and the `simdata`
databases. GitHub runs them on every push, on Windows, macOS and Linux and Python 3.10 to 3.14
(`.github/workflows/tests.yml`).

`validation/` holds longer statistical validations, run before a release: `python validation/run_all.py` (several
minutes). They compare a brute-force multiple-occupancy oracle with exact master equations and known physics, the
occupancy engines with the oracle, and every algorithm with the master equation on 4-dimensional lattices.

## Credits

lattice_kmc was written by Joel Herman with Claude (Anthropic), working together in Claude Code.

Joel Herman designed the algorithms: the BKL algorithm with its rate classes, the event queue, rejection sampling, and
the multiple-occupancy engines with their move types and particle statistics. He also set the package's scope and
conventions.

Claude wrote most of the code and contributed substantially to every algorithm. It proposed the Gillespie tree, and
designed the automatic choice of algorithm with switching mid-run and the `.simdata.npz` file format. It also wrote the
test and validation suites.

## License

MIT; see [LICENSE](https://github.com/joelaronherman/lattice-kmc/blob/main/LICENSE).
