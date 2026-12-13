r"""
Kinetic Monte Carlo simulation of lattice models: binary lattices (single-site flips, simulate_binary) and lattices of
occupation numbers (hops, decays to a bath and donations from it, simulate_occupancy), with rejection-free algorithms
(BKL, the queue, the Gillespie tree) and rejection, in Python and compiled (numba) engines. By default (method=None),
a run chooses the fastest algorithm and revises the choice as it goes (see simulate_binary_generator). The runs are
recorded in simdata.SimData objects (see the simdata module, lattice_kmc.simdata, which also stores them in databases).
README.md, in this package's folder, gives an overview with examples.

"""
from .api import (simulate_binary, simulate_binary_generator, simulate_occupancy, simulate_occupancy_generator,
				  get_neighbors, bin_to_spin)
from .binary import tabulate_rates, init_bin_lattice, init_bin_lattice_from_mask
from .occupancy import init_occupancy_lattice, init_occupancy_lattice_from_mask, hop_directions
from ._common import Rate
from ._numba_tools import get_neighbors_numba, bin_to_spin_numba
from . import simdata

__all__ = ['simulate_binary', 'simulate_binary_generator', 'simulate_occupancy', 'simulate_occupancy_generator', 'Rate',
		   'tabulate_rates', 'init_bin_lattice', 'init_bin_lattice_from_mask', 'init_occupancy_lattice',
		   'init_occupancy_lattice_from_mask', 'hop_directions', 'get_neighbors', 'bin_to_spin', 'get_neighbors_numba',
		   'bin_to_spin_numba', 'simdata']
