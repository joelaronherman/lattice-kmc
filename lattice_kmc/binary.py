r"""
The engines for binary lattice models (continuous time Markov chains on a hypercubic lattice of 0s and 1s, where the
transitions are single-site flips at rates set by a rate function of the local configuration): BKL and the queue, both
rejection-free, and rejection (Python and compiled). The user-facing functions are in api.py (simulate_binary,
simulate_binary_generator); this module also holds tabulate_rates and the initializers init_bin_lattice and
init_bin_lattice_from_mask.

"""
import numpy as np
import random
from array import array
import heapq
import math
import time
from itertools import product as itprod
import numba as nb

import numpy.typing as npt
from typing import Any, Callable, Optional, Union
from ._common import _nb_seed, _unravel_tuple, _python_unravel, _write_site, _segment, _unbind, _bind_params, Rate

# ----- Classification Database Methods ----- #
r"""
A Classification Database is a collection of data structures for tracking a classification of
a large, fixed number of elements into a small, finite number of classes. Each database element
has a unique integer id (site_idx). It is assumed that the user is maintaining a table indexed
by site_idx containing the classifications of every element. The purpose of the classification
database is to also have reversed pointers, so one can easily access a list of all elements in
a certain class, with O(1) (amortized) reclassification times and O(1) uniform sampling within a class.

In addition to the user-maintained 'table', the Classification Database consists of the arrays
(positions, pool, offs, caps, sizes, state). All classes share one 'pool' array, in which each
class owns a contiguous region, so memory is O(number of elements), independent of the number of classes.

table (user maintained):    array indexed by site_idx storing class_val for each element

pool:                       int32 array holding, for each class, an (unordered) list of the site_idx of its
							elements, in the region pool[offs[c] : offs[c] + caps[c]]. Its length is fixed
							at creation (see _pool_size) and it is never replaced, which keeps the compiled
							loops that use it fast.
offs:                       int64 array indexed by class_val: start of the class region in 'pool'
caps:                       int64 array indexed by class_val: capacity of the class region
sizes:                      int64 array indexed by class_val: number of elements in the class
positions:                  int32 array indexed by site_idx storing the position of each element within its
							class region (relative to offs), or -1 for elements that are not classified
							(the non-dynamical boundary sites under open boundary conditions)
state:                      int64 array [top, compactions, relocations, extensions]. 'top' is the start of
							the free space at the end of the pool; the rest are diagnostic counters.

At all points in time, the Classification Database preserves the relation
pool[offs[table[site_idx]] + positions[site_idx]] == site_idx,
with each classified site_idx appearing exactly once in the class regions.

pool and positions are int32, which halves their memory (they are by far the largest arrays), and limits the
database to _MAX_ELEMENTS elements. offs, caps and sizes are int64, since the pool may be longer than that.

When an element is added to a full class:
	1. if the class region ends at 'top', it grows in place into the free space;
	2. otherwise the class is relocated to 'top' with double capacity (its old region is abandoned);
	3. if the free space is too small for either, the pool is compacted in place, giving every class
	   capacity max(_POOL_MIN_CAP, 2*size). The pool length guarantees that compaction always fits.
Positions are relative to the class start, so relocation and compaction never change them.

"""
_MAX_ELEMENTS = np.iinfo(np.int32).max		# site ids and positions must fit in pool and positions (int32)
_POOL_MIN_CAP = 16		# minimum capacity of a class region after compaction
_POOL_FACTOR = 2.		# pool length is _POOL_FACTOR * (2*n_elements + num_classes*_POOL_MIN_CAP); must be >= 1

def _pool_size(n_elements: int, num_classes: int) -> int:
	r"""
	Length of the pool for a classification database. After a compaction, the classes use at most
	2*n_elements + num_classes*_POOL_MIN_CAP entries, so any length at least that large is valid. The default
	factor of 2 leaves at least half of the pool free after each compaction, so compactions stay rare.

	"""
	if _POOL_FACTOR < 1:
		raise ValueError('_POOL_FACTOR must be at least 1')
	return int(_POOL_FACTOR*(2*n_elements + num_classes*_POOL_MIN_CAP))


_compact_signature = nb.int64(
	nb.int32[::1],       # pool
	nb.int64[::1],       # offs
	nb.int64[::1],       # caps
	nb.int64[::1],       # sizes
	nb.int64           # min_cap
)
@nb.njit(_compact_signature, cache=True)
def _compact(pool, offs, caps, sizes, min_cap):
	r"""
	Lays out all classes again, in place and in their current offset order, with capacity max(min_cap, 2*size).
	Returns the new 'top'. Two passes avoid overwriting data that has not been moved yet:
	pass 1 packs the classes down tightly (each destination at or below its source, copied forwards), and
	pass 2 spreads them up to their final offsets (each destination at or above its source, last class first,
	copied backwards).

	"""
	C = len(offs)
	order = np.argsort(offs)
	packed = np.empty(C, dtype=np.int64)

	dst = 0
	for i in range(C):
		c = order[i]
		src = offs[c]
		for j in range(sizes[c]):
			pool[dst + j] = pool[src + j]
		packed[c] = dst
		dst += sizes[c]

	top = 0
	for i in range(C):
		c = order[i]
		offs[c] = top
		caps[c] = max(min_cap, 2*sizes[c])
		top += caps[c]

	for i in range(C - 1, -1, -1):
		c = order[i]
		src = packed[c]
		dst = offs[c]
		if dst != src:
			for j in range(sizes[c] - 1, -1, -1):
				pool[dst + j] = pool[src + j]
	return top


_make_room_signature = nb.void(
	nb.int32[::1],       # pool
	nb.int64[::1],       # offs
	nb.int64[::1],       # caps
	nb.int64[::1],       # sizes
	nb.int64[::1],       # state
	nb.int32           # class_val
)
@nb.njit(_make_room_signature, cache=True)
def _make_room(pool, offs, caps, sizes, state, class_val):
	r"""
	Makes room for one more element in a full class: grows it in place if it is the last class before the free space,
	otherwise relocates it to the free space with double capacity, or compacts the pool if neither fits.
	Deliberately not inlined: it runs rarely, and keeping it out of the hot loop keeps that loop small.

	"""
	P = len(pool)
	top = state[0]
	cap = caps[class_val]
	if offs[class_val] + cap == top and top + cap <= P:		# last class before the free space: grow in place
		caps[class_val] = 2*cap
		state[0] = top + cap
		state[3] += 1
	elif top + 2*cap <= P:									# relocate to the free space
		src = offs[class_val]
		for j in range(sizes[class_val]):
			pool[top + j] = pool[src + j]
		offs[class_val] = top
		caps[class_val] = 2*cap
		state[0] = top + 2*cap
		state[2] += 1
	else:													# compact (always leaves room in every class)
		state[0] = _compact(pool, offs, caps, sizes, _POOL_MIN_CAP)
		state[1] += 1


_add_to_CDatabase_signature = nb.void(
	nb.int32[::1],       # positions
	nb.int32[::1],       # pool
	nb.int64[::1],       # offs
	nb.int64[::1],       # caps
	nb.int64[::1],       # sizes
	nb.int64[::1],       # state
	nb.int64,          # site_idx
	nb.int32           # new_class
)
@nb.njit(_add_to_CDatabase_signature, cache=True)
def _add_to_CDatabase(positions, pool, offs, caps, sizes, state, site_idx: int, new_class: int):
	r"""
	Adds an element to the classification database specified by (positions, pool, offs, caps, sizes, state),
	growing, relocating or compacting as needed (see the notes above).

	"""
	size = sizes[new_class]
	if size == caps[new_class]:
		_make_room(pool, offs, caps, sizes, state, new_class)
	positions[site_idx] = size
	pool[offs[new_class] + size] = site_idx
	sizes[new_class] = size + 1


_reclassify_signature = nb.void(
	nb.int32[::1],       # positions
	nb.int32[::1],       # pool
	nb.int64[::1],       # offs
	nb.int64[::1],       # caps
	nb.int64[::1],       # sizes
	nb.int64[::1],       # state
	nb.int64,          # site_idx
	nb.int32,          # old_class
	nb.int32           # new_class
)
@nb.njit(_reclassify_signature, cache=True)
def _reclassify(positions, pool, offs, caps, sizes, state, site_idx: int, old_class: int, new_class: int):
	r"""
	Changes the classification of an element specified by 'site_idx' from 'old_class' to 'new_class'.
	This method is not 'safe', and does not check that the provided 'old_class' is correct.
	Unclassified elements (positions == -1) are ignored.

	"""
	old_pos = positions[site_idx]

	if old_class == new_class or old_pos < 0:
		return

	o = offs[old_class]
	if not pool[o + old_pos] == site_idx:
		print("Element ", site_idx, " was not found in class ", old_class, ".")
		raise AssertionError("Database tracking corruption dedected.")
	last_site_idx = pool[o + sizes[old_class] - 1]

	# 1. Swap last element of old class into the vacated spot
	pool[o + old_pos] = last_site_idx
	positions[last_site_idx] = old_pos
	sizes[old_class] -= 1

	# 2. Append site to the new class
	_add_to_CDatabase(positions, pool, offs, caps, sizes, state, site_idx, new_class)


_get_random_from_class_signature = nb.int64(
	nb.int32[::1],       # pool
	nb.int64[::1],       # offs
	nb.int64[::1],       # sizes
	nb.int32           # class_val
)
@nb.njit(_get_random_from_class_signature, cache=True, inline="always")
def _get_random_from_class(pool, offs, sizes, class_val: int):
	r"""
	Returns the element id for a random element of the specified class.

	"""
	class_size = sizes[class_val]
	if class_size == 0:
		return np.int64(-1)
	return pool[offs[class_val] + np.random.randint(0, class_size)]


# ---- internal adjacency functions ---- #
def _neighbor_offsets(dim, degree):
	r"""The offsets of the neighbors of a site up to adjacency degree 'degree' (the site excluded), by degree."""
	return [o for k in range(1, degree + 1) for o in itprod((-1, 0, 1), repeat=dim) if sum(map(abs, o)) == k]


#  methods for models in which knowledge of nearest neighbors (organized by adjacency degree) is relevant
def _create_neighbor_templates(dim):
	r"""
	Relative multi-index offsets of the neighbors of a site, for every adjacency degree from 0 (the site itself) to dim,
	concatenated into plain arrays for fast access in compiled loops.

	The negated template is used when a site flips: the neighbor at offset -v sees the site at offset +v, so iterating
	over the negated template of a degree visits the neighbors in the order of the bits that encode the flipped site in
	their bitmaps.

	Returns
	-------
	template:			int64 array of shape (3**dim, dim). Within each degree, offsets are in itertools.product order,
						which fixes the order of the neighbor bits in the lattice bitmaps.
	neg_template:		int64 array of shape (3**dim, dim), equal to -template
	template_starts:	int64 array of length dim + 2; degree k occupies rows template_starts[k] : template_starts[k+1]

	"""
	degree_buckets = [[] for _ in range(dim + 1)]

	for relloc in itprod((-1, 0, 1), repeat=dim):
		manhattan_dist = sum(map(abs, relloc))
		degree_buckets[manhattan_dist].append(relloc)

	template_starts = np.cumsum([0] + [len(bucket) for bucket in degree_buckets]).astype(np.int64)
	template = np.array([relloc for bucket in degree_buckets for relloc in bucket], dtype=np.int64).reshape(-1, dim)
	return template, np.ascontiguousarray(-template), template_starts

def _create_flat_neighbor_templates(strides):
	r"""
	Flat (raveled) versions of _create_neighbor_templates for a lattice with the given strides (in elements).

	Returns
	-------
	flat_template:		int64 array of length 3**dim, the flat offsets in the same order as _create_neighbor_templates
	neg_flat_template:	int64 array equal to -flat_template
	template_starts:	same as _create_neighbor_templates (repeated for convenience)

	"""
	template, _, template_starts = _create_neighbor_templates(len(strides))
	flat_template = np.ascontiguousarray(template @ np.asarray(strides, dtype=np.int64))
	return flat_template, np.ascontiguousarray(-flat_template), template_starts

@nb.njit(cache=True, inline="always")
def _nb_unravel(flat_index, strides, mi_out):
	dim = len(strides)
	remainder = flat_index
	for d in range(dim):
		mi_out[d] = remainder // strides[d]
		remainder = remainder % strides[d]

@nb.njit(cache=True, inline="always")
def _get_raveled_neighbors_pbc(flat_index: int, shape, strides, neighbor_template, flat_neighbor_workspace, mi_workspace):
	r"""
	Assumes flat_neighbor_workspace is some pre-allocated array in memory of the form np.ndarray(3**dim - 1, dtype=np.intp),
	which is always larger than the number of neighbors of any degree. This means no memory allocation need occur in the loop.
	"""
	num_neighbors, dim = neighbor_template.shape
	flat_neighbors = flat_neighbor_workspace[:num_neighbors]
	_nb_unravel(flat_index, strides, mi_workspace)
	for n in range(num_neighbors):
		flat_neighbor = 0
		for d in range(dim):
			flat_neighbor += ((mi_workspace[d] + neighbor_template[n,d])%shape[d])*strides[d]
		flat_neighbors[n] = flat_neighbor
	return flat_neighbors

@nb.njit(cache=True, inline="always")
def _get_raveled_neighbors_obc(flat_index: int, strides, flat_neighbor_template, flat_neighbor_workspace):
	r"""
	Assumes flat_neighbor_workspace is some pre-allocated array in memory of the form np.ndarray(3**dim - 1, dtype=np.intp),
	which is always larger than the number of neighbors of any degree. This means no memory allocation need occur in the loop.
	"""
	num_neighbors = len(flat_neighbor_template)
	flat_neighbors = flat_neighbor_workspace[:num_neighbors]
	for n in range(num_neighbors):
		flat_neighbors[n] = flat_index + flat_neighbor_template[n]
	return flat_neighbors


# - numba miscellaneous utility functions - #
@nb.njit(cache=True, inline="always")
def _numba_choices_walkthrough(weights, total_weight: Optional[float] = None):
	r"""
	numba-compatible version of Random.choices which takes an optional total weight argument.
	Instead of performing a binary search on the cumulative weights, this method does a linear walkthrough.
	This scales as n instead of log(n), but is superior for short lists (<100 elments).

	"""
	l = len(weights)
	if total_weight is None:
		total_weight = np.sum(weights)
	v = np.random.random() * total_weight
	cum_sum = 0.
	for i in range(l-1):
		cum_sum += weights[i]
		if v < cum_sum:
			return np.int32(i)
	for i in range(l - 1, -1, -1):
		if weights[i] > 0.:
			return np.int32(i)
	return np.int32(l - 1)

# ---- class selection ---- #
r"""
BKL picks the class of the next flip with probability proportional to its total rate (class size * rate). Two methods
give the same choice for the same random number, up to floating-point rounding:

walk:		_numba_choices_walkthrough adds up class rates from the first class until the running sum passes the random
			number. The total rate is np.sum(class_rates). Both cost O(C) per flip, for C classes.
sum tree:	a binary tree whose leaves are the class rates and whose every other node is the sum of its two children,
			so the root is the total rate. Selection descends from the root, going left if the random number is below
			the left child's sum, else subtracting that sum and going right: log2(C) steps. Changing a class rate
			updates its leaf and recomputes the nodes above it: log2(C) steps. Each parent is recomputed exactly as
			left + right, so the tree is always the same function of the current class rates (no accumulated rounding).

The walk is faster for few classes, the tree for many (from _SUM_TREE_MIN_CLASSES, measured). The choice is made once
per simulation, so a given seed always reproduces the same trajectory. The two methods add up rates in different
orders, so their flip times differ in the last digits, and (very rarely) a random number within rounding of a boundary
between classes picks the neighboring class.

The tree is a flat float64 array of length 2P, where P is the smallest power of 2 >= C: node 1 is the root, node i has
children 2i and 2i+1, and the leaves are tree[P : P + C] (spare leaves, and tree[0], hold 0). When the walk is used,
'tree' is a placeholder array of length 2, which is never read.

"""
_SUM_TREE_MIN_CLASSES = 256		# use the sum tree from this many rate classes (crossover measured on an Intel Core Ultra 5)

def _sum_tree_length(num_classes: int) -> int:
	r"""Length 2P of the sum tree array for num_classes leaves"""
	P = 1
	while P < num_classes:
		P *= 2
	return 2*P

@nb.njit(cache=True)
def _build_sum_tree(tree, class_rates):
	r"""Fills the sum tree from the class rates."""
	P = len(tree)//2
	tree[:] = 0.
	for c in range(len(class_rates)):
		tree[P + c] = class_rates[c]
	for node in range(P - 1, 0, -1):
		tree[node] = tree[2*node] + tree[2*node + 1]

@nb.njit(cache=True, inline="always")
def _sum_tree_set(tree, class_val, rate):
	r"""Sets the leaf of class_val to 'rate', and recomputes the sums on its path to the root."""
	node = len(tree)//2 + class_val
	tree[node] = rate
	node //= 2
	while node >= 1:
		tree[node] = tree[2*node] + tree[2*node + 1]
		node //= 2

@nb.njit(cache=True, inline="always")
def _sum_tree_choice(tree, num_classes):
	r"""
	Sum tree counterpart of _numba_choices_walkthrough: returns a class with probability proportional to its rate.
	Draws one random number, like the walk.

	"""
	P = len(tree)//2
	v = np.random.random() * tree[1]
	node = 1
	while node < P:
		left_sum = tree[2*node]
		if v < left_sum:
			node = 2*node
		else:
			v -= left_sum
			node = 2*node + 1
	class_val = node - P
	# Rounding can carry v past the last class with a positive rate, onto a zero-rate leaf (or a spare one): take the
	# nearest class below with a positive rate, or above if there is none (like the fallback of the walk).
	if class_val >= num_classes or tree[node] <= 0.:
		c = min(class_val, num_classes - 1)
		while c >= 0 and tree[P + c] <= 0.:
			c -= 1
		if c < 0:
			c = min(class_val, num_classes - 1)
			while tree[P + c] <= 0.:
				c += 1
		class_val = c
	return np.int32(class_val)

# -- initialization functions -- #
def init_bin_lattice(
		shape: tuple[int, ...],
		p: float,
		obc: bool = False,
		boundary_val: int = 0,
		dtype: npt.DTypeLike = np.int8,
		rng: Optional[np.random.Generator] = None
	) -> npt.NDArray[np.integer[Any]]:
	r"""
	Creates a binary lattice (0 and 1) where each site has an independent probability 'p' of being initialized as 1.

	Parameters
	----------
	shape:          tuple[int, ...]
					Shape of the lattice to be initialized (excluding boundary buffers for open boundary conditions)
	p:              float
					the probability that any given lattice site will be initialized as 1
	obc:            bool, default is False
					'Open Boundary Conditions'. If True, then a buffer is added around the lattice and populated with 'boundary_val'.
	boundary_val:   int, 0 or 1, default is 0
					Value to pad the boundary of the lattice with if obc == True
	dtype:          np.dtype, default is numpy.int8
					data type for the returned numpy.ndarray
	rng:            numpy.random.Generator, optional
					The user can pass a random number generator to be used inside 'init_bin_lattice'. If none is passed, numpy.random.default_rng() is used.
	
	Returns
	-------
	numpy.typing.NDArray[dtype]
	A populated binary array with random 1s and 0s. If obc == True, then the shape of the returned array will be 2 larger than
	'shape' in each dimension to account for padding. If obc == False, the shape of the returned array matches 'shape'.
	
	"""
	if rng is None:
		rng = np.random.default_rng()
	if obc:
		padded_shape = tuple([s+2 for s in shape])
		interior_slice = tuple([slice(1,-1) for _ in shape])
		out = np.full(padded_shape, bool(boundary_val), dtype=dtype)
		out[interior_slice] = (rng.random(math.prod(shape)) < p).astype(dtype, copy=False).reshape(shape)
		return out
	return (rng.random(math.prod(shape)) < p).astype(dtype, copy=False).reshape(shape)

def init_bin_lattice_from_mask(
		mask: npt.ArrayLike,
		p: float,
		default_val: Union[int, npt.ArrayLike] = 0,
		dtype: npt.DTypeLike = np.int8,
		rng: Optional[np.random.Generator] = None
	) -> npt.NDArray[np.integer[Any]]:
	r"""
	Flexible version of init_bin_lattice: randomizes the sites where mask is True as init_bin_lattice does, and gives
	every other site its value from 'default_val'.

	Parameters
	----------
	mask:			boolean array: where to randomize. Its shape is the shape of the returned lattice (with obc, include
					the padding in the mask, as False).
	p:				float
					the probability that a randomized site is 1
	default_val:	0 or 1, or an array of 0s and 1s of the same shape as mask, default is 0
					The values of the sites outside the mask (where mask is True, an array's values are ignored). An array
					allows boundaries or backgrounds that are not uniform. Values are taken as booleans: nonzero is 1.
	dtype:			np.dtype, default is numpy.int8
					data type of the returned array
	rng:			numpy.random.Generator, optional. Default is numpy.random.default_rng().

	Returns
	-------
	numpy.ndarray of the shape of mask

	"""
	if rng is None:
		rng = np.random.default_rng()
	bool_mask = np.asarray(mask, dtype=bool)
	default_val = np.asarray(default_val)
	if default_val.ndim and default_val.shape != bool_mask.shape:
		raise ValueError(f'default_val must be 0, 1 or an array of the shape of mask {bool_mask.shape}, not '
						 f'{default_val.shape}')
	out = np.empty(bool_mask.shape, dtype=dtype)
	out[...] = default_val.astype(bool)
	num_random = np.count_nonzero(bool_mask)
	if num_random > 0:
		out[bool_mask] = (rng.random(num_random) < p).astype(dtype)
	return out


# --- SIMULATION FUNCTIONS ----
# Cost model for choosing an algorithm automatically (method=None), in units of t_rf, the measured time of one rate_fun call.
# Tabulating the rates for BKL costs about 2^K (t_rf + _TABLE_COST_PER_CONFIG), where K is the number of sites a rate
# depends on, and the queue algorithm costs about _QUEUE_COST_PER_RATE * K * t_rf per flip (a flip recomputes K rates).
# BKL's own cost per flip is about 100 times smaller than the queue's, and is neglected. Measured on an Intel Core Ultra 5.
_AUTO_BKL_MAX_K = 15				# up to this K, tabulating takes at most about a second: always use BKL
_TABLE_COST_PER_CONFIG = 0.5e-6		# seconds per configuration, on top of the rate_fun call
_QUEUE_COST_PER_RATE = 1.2			# queue time per flip, in units of K*t_rf
_NUM_RATE_SAMPLES = 256				# sites sampled to estimate the flip rate, and to check the rate table

def tabulate_rates(
		rate_fun: Callable[[npt.NDArray[np.integer[Any]], tuple[int, ...]], float],
		dim: int,
		neighbor_degree: int = 1,
		params: Optional[dict[str, Any]] = None
	) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]:
	r"""
	Tabulates rate_fun for BKL: evaluates it at the center of a test lattice in every one of the 2^K configurations of
	the site and its neighbors up to 'neighbor_degree' (K as in simulate_binary_generator), and groups the configurations into
	classes of equal rate. simulate_binary and simulate_binary_generator call this themselves; call it directly to build
	the table once and pass it to several simulations with the same rates through their 'rate_table' argument, where tabulating would
	otherwise be repeated: repeated runs, or a sweep over initial states (e.g. the initial density). The table depends on
	everything rate_fun computes the rate from, so a sweep over a model parameter of rate_fun needs a new table at each
	value (pass the parameter in 'params', as in simulate_binary_generator, and the same params to the simulation).

		table = tabulate_rates(rate_fun, 3, neighbor_degree=2)
		for p in (.1, .2, .3):
			data = simulate_binary(init_bin_lattice(shape, p), (rate_fun, 2), tmax, rate_table=table)

	The configurations are visited in Gray code order (each differs from the previous one in a single site), so that
	only one site of the test lattice changes between rate_fun calls. Classes are then numbered in order of their first
	configuration (in the order of the configuration index), as if the configurations had been visited in that order.

	Parameters
	----------
	rate_fun:			Callable[[numpy.ndarray, tuple[int, ...]], float]
						As in simulate_binary_generator. It is called with an int32 test lattice of shape (3,)*dim.
	dim:				int
						Lattice dimension
	neighbor_degree:	int, default is 1
						Highest adjacency degree of the neighbors that rate_fun depends on, as in simulate_binary_generator
	params:				dict, optional
						Parameters of rate_fun, by name, as in simulate_binary_generator

	Returns
	-------
	rate_table:	(rate_class_lookup, rate_lookup)
				rate_class_lookup:	int32 array of length 2^K: the rate class of each local configuration. Bit 0 of the
									configuration index is the site itself, followed by its neighbors in order of degree.
				rate_lookup:		float64 array: the rate of each class

	Raises
	------
	ValueError:	if K > 31, or a key of params is not an argument of rate_fun

	"""
	rate_fun = _bind_params({'rate_fun': (Rate(rate_fun), 2)}, params)['rate_fun'].fun
	K = _num_relevant_sites(dim, neighbor_degree)
	if K > 31:
		raise ValueError(f'dim = {dim} and neighbor_degree = {neighbor_degree} give K = {K} sites that a rate depends on, '
						 f'but the rate table supports at most 31 (all neighbors up to 3d, nearest neighbors up to 15d)')

	loc = (1,)*dim		# the site at the center of the 3^dim test lattice
	template, _, template_starts = _create_neighbor_templates(dim)
	# site_of_bit[k]: the test lattice site of bit k of a configuration (the site itself, then each degree in order)
	site_of_bit = [tuple([1 + int(x) for x in offset]) for offset in template[:template_starts[neighbor_degree+1]]]
	test_lattice = np.zeros((3,)*dim, dtype=np.int32)

	# Visit the configurations in Gray code order: the i-th is i ^ (i >> 1), and going from the (i-1)-th to the i-th flips
	# the lowest set bit of i. rate_fun's classes are first numbered in order of appearance.
	gray_class = np.empty(2**K, dtype=np.int32)		# class of each configuration, in this first numbering
	class_of_rate = dict()
	rates = []
	config = 0
	for i in range(2**K):
		if i > 0:
			bit = (i & -i).bit_length() - 1
			config ^= 1 << bit
			test_lattice[site_of_bit[bit]] ^= 1
		rate = rate_fun(test_lattice, loc)
		c = class_of_rate.get(rate)
		if c is None:
			c = class_of_rate[rate] = len(rates)
			rates.append(rate)
		gray_class[config] = c

	# Renumber the classes in order of their first configuration index (the numbering of a visit in binary order)
	_, first_config = np.unique(gray_class, return_index=True)	# first configuration of each class
	order = np.argsort(first_config)				# order[new class] = old class
	new_class = np.empty(len(rates), dtype=np.int32)
	new_class[order] = np.arange(len(rates), dtype=np.int32)
	return new_class[gray_class], np.array(rates, dtype=np.float64)[order]

# -------- algorithm selection helpers -------- #
def _num_relevant_sites(dim: int, neighbor_degree: int) -> int:
	r"""Number of sites within adjacency degree 'neighbor_degree' of a site, including the site itself (K)"""
	return sum([math.comb(dim, deg)*2**deg for deg in range(neighbor_degree + 1)])

def _validate_rate_table(rate_table, K):
	r"""Checks a user-supplied (rate_class_lookup, rate_lookup) for K relevant sites; returns them as int32 and float64."""
	try:
		rate_class_lookup, rate_lookup = rate_table
	except (TypeError, ValueError):
		raise ValueError('rate_table must be a pair (rate_class_lookup, rate_lookup), as returned by tabulate_rates') from None
	rate_class_lookup = np.ascontiguousarray(rate_class_lookup)
	rate_lookup = np.ascontiguousarray(rate_lookup, dtype=np.float64)
	if rate_class_lookup.ndim != 1 or rate_lookup.ndim != 1 or len(rate_lookup) == 0:
		raise ValueError('rate_class_lookup and rate_lookup must be non-empty 1d arrays')
	if K > 31 or len(rate_class_lookup) != 2**K:
		raise ValueError(f'rate_table has {len(rate_class_lookup)} configurations, but the rates depend on K = {K} sites '
						 f'({"more than BKL supports" if K > 31 else f"2^K = {2**K} configurations"}): it was tabulated '
						 f'for another dimension or neighbor_degree')
	if not np.issubdtype(rate_class_lookup.dtype, np.integer):
		raise ValueError('rate_class_lookup must be an integer array')
	if rate_class_lookup.min() < 0 or rate_class_lookup.max() >= len(rate_lookup):
		raise ValueError(f'rate_class_lookup holds classes outside 0 to {len(rate_lookup) - 1}, the classes of rate_lookup')
	return rate_class_lookup.astype(np.int32), rate_lookup

def _rate_lattice(lattice, obc):
	r"""
	The array on which _sample_rates and _check_rate_table evaluate a rate function: with periodic boundaries, 'lattice'
	extended by one ghost layer at the end of each axis (copies of the first and last layers, as in the queue), so that
	loc + 1 and loc - 1 read the periodic neighbors of any site; with obc, 'lattice' itself, whose padding plays that
	role. Read-only. (See _sample_sites for why the ghost layers are needed.)

	"""
	if obc:
		ext = lattice.view()
	else:
		ext = np.ascontiguousarray(lattice[np.ix_(*[np.r_[0:L, 0, L - 1] for L in lattice.shape])])
	ext.flags.writeable = False
	return ext

def _sample_sites(shape, obc, rng, n=_NUM_RATE_SAMPLES):
	r"""
	Random multi-indices of dynamical sites of a lattice of shape 'shape' (with obc, the padded shape), at which
	_sample_rates and _check_rate_table evaluate a rate function, on the array of _rate_lattice.

	Along an axis of at least 3 sites, the sites are at least one step from the edges, so that every neighbor is inside
	the lattice itself, not in a ghost layer. This matters for rate functions that read their neighbors with slices,
	which BKL allows (it only evaluates them at the center of a test lattice): lattice[i-1:i+2] at i = 0 is
	lattice[-1:2], an empty slice, not a wrap around the lattice. Along a shorter axis (periodic, 2 sites), every site is
	on an edge, so any site is sampled, and the ghost layers give it its periodic neighbors (by indexing; slices there
	would still fail).

	"""
	shape = np.array(shape)
	low = np.where(shape >= 3, 1, 0)			# with obc every axis has at least 3 sites (padding included)
	high = np.where(shape >= 3, shape - 1, shape)
	return [tuple([int(x) for x in loc]) for loc in rng.integers(low, high, size=(n, len(shape)))]

def _sample_rates(rate_fun, lattice, obc):
	r"""Mean rate of a sample of sites of 'lattice', and the mean time of one rate_fun call (seconds)."""
	view = _rate_lattice(lattice, obc)
	locs = _sample_sites(lattice.shape, obc, np.random.default_rng(0))
	t0 = time.perf_counter()
	total = 0.
	for loc in locs:
		total += float(rate_fun(view, loc))
	return total/len(locs), (time.perf_counter() - t0)/len(locs)

def _check_rate_table(rate_fun, lattice, neighbor_degree, obc, rate_class_lookup, rate_lookup):
	r"""
	Compares rate_fun with the rate table at random sites of a copy of 'lattice' with randomized dynamical sites.
	Returns None if they all agree (to a relative tolerance of 1e-9), else (loc, rate, tabulated rate) of a mismatch.

	"""
	rng = np.random.default_rng(0)
	shape = lattice.shape
	random_lattice = lattice.copy()
	interior = tuple(slice(1, -1) for _ in shape) if obc else tuple(slice(None) for _ in shape)
	random_lattice[interior] = rng.integers(0, 2, size=random_lattice[interior].shape)
	view = _rate_lattice(random_lattice, obc)

	template, _, template_starts = _create_neighbor_templates(len(shape))
	offsets = [tuple([int(x) for x in o]) for o in template[:template_starts[neighbor_degree+1]]]
	for loc in _sample_sites(shape, obc, rng):
		config = 0
		for bit, offset in enumerate(offsets):	# bit order of tabulate_rates: the site itself, then each degree in order
			n = tuple([(l + o) % s for l, o, s in zip(loc, offset, shape)])
			config |= int(random_lattice[n]) << bit
		tabulated = float(rate_lookup[rate_class_lookup[config]])
		rate = float(rate_fun(view, loc))
		if not (rate == tabulated or math.isclose(rate, tabulated, rel_tol=1e-9)):
			return loc, rate, tabulated
	return None

# -------- queue core -------- #
def _queue_generator(lattice, rate_fun, tmax, neighbor_degree, obc, save_final_state, time_interval, step_interval,
					 verbose, max_heap_factor, record, t_start=0., drive=None):
	r"""
	The queue algorithm (see simulate_binary_generator). 'lattice' is a C-contiguous int32 array of 0s and 1s, which is modified
	with obc.

	Every site with a nonzero rate holds one active event (its next flip time) in a priority queue. When an event fires,
	the site flips, and the rates of the site and of its neighbors (up to 'neighbor_degree') are recomputed with rate_fun.
	The flipped site always gets a new event. A neighbor gets a new event only if its rate changed: exponential waiting
	times are memoryless, so a pending event drawn with an unchanged rate is still a correct sample. Events at or after tmax
	can never fire, so they are not queued: a site whose rate is 0, or whose next flip falls after tmax, has no event (its
	rate is still tracked, so it is redrawn if its rate changes). Replaced events are not removed from the queue (Python's
	heapq cannot remove them efficiently); they are recognized as stale and skipped when popped, and purged whenever the
	queue exceeds max_heap_factor times the number of sites.

	A paused queue keeps its events, so its trajectory does not depend on where it stops. 'drive' and t_start: as in
	_rejection_generator; the queue reports the total rate of its sites (kept up to date as rates change).

	"""
	if time_interval is None or time_interval <= 0.:
		time_interval = tmax
	if step_interval is None or step_interval <= 0:
		step_interval = np.inf

	shape = lattice.shape
	dim = len(shape)
	interior = tuple(slice(1, -1) for _ in shape) if obc else tuple(slice(None) for _ in shape)
	n_sites = lattice[interior].size	# number of dynamical sites

	if obc:
		ext = lattice
		def sync_ghosts(loc):
			pass
	else:
		# With periodic boundary conditions, rate_fun sees an extended lattice with two ghost layers appended along each axis:
		# index s holds a copy of index 0, and s+1 a copy of s-1 (which index -1 also reaches). Every site within one step
		# of a real site along each axis then has its periodic value, whether or not rate_fun wraps indices itself (and if
		# it wraps them with lattice.shape, it still reads the same values). 'lattice' becomes a view of the real sites.
		ext = np.ascontiguousarray(lattice[np.ix_(*[np.r_[0:L, 0, L-1] for L in shape])])
		lattice = ext[tuple(slice(0, L) for L in shape)]
		def sync_ghosts(loc):
			r"""Copies the value of the real site at loc to its ghost copies, if it has any."""
			alternatives = []
			edge = False
			for l, L in zip(loc, shape):
				a = [l]
				if l == 0:
					a.append(L)
					edge = True
				if l == L - 1:
					a.append(L + 1)
					edge = True
				alternatives.append(a)
			if edge:
				v = ext[loc]
				for ghost in itprod(*alternatives):
					ext[ghost] = v

	lattice_view = ext.view()			# read-only view passed to rate_fun
	lattice_view.flags.writeable = False

	# offsets of all neighbors whose rates may change when a site flips
	offsets = _neighbor_offsets(dim, neighbor_degree)
	if obc:
		dynamic = np.zeros(shape, dtype=bool)	# True on the interior (dynamical) sites
		dynamic[interior] = True
		def affected_sites(loc):
			# loc is interior, so its neighbors are all in range; the boundary sites among them are not dynamical
			neighbors = [tuple([l+o for l, o in zip(loc, offset)]) for offset in offsets]
			return [n for n in neighbors if dynamic[n]]
	else:
		def affected_sites(loc):
			return [tuple([(l+o) % s for l, o, s in zip(loc, offset, shape)]) for offset in offsets]

	def rate_at(loc):
		rate = float(rate_fun(lattice_view, loc))
		if not rate >= 0:
			raise ValueError(f'rate_fun returned {rate} at {loc}; rates must be non-negative')
		return rate

	rates = np.zeros(shape, dtype=np.float64)		# current rate of each site (0 on the boundary, if obc)
	events = np.full(shape, None, dtype=object)		# active (time, loc) queue entry of each site, None if it has none before tmax
	expovariate = random.expovariate
	heappush, heappop = heapq.heappush, heapq.heappop
	max_heap = max(int(max_heap_factor*n_sites), n_sites + 2*(len(offsets) + 1))

	def schedule(loc, t, rate):
		r"""Draws the next event of the site at loc and records it in 'events'. Returns it, or None if it is not before tmax."""
		if rate > 0:
			t_next = t + expovariate(rate)
			if t_next < tmax:
				entry = (t_next, loc)
				events[loc] = entry
				return entry
		events[loc] = None
		return None

	if verbose:
		print('Initializing queue...', end='')
	offset = (1,)*dim if obc else (0,)*dim
	q = []
	for interior_loc in np.ndindex(lattice[interior].shape):
		loc = tuple([i + o for i, o in zip(interior_loc, offset)])
		rate = rate_at(loc)
		rates[loc] = rate
		entry = schedule(loc, t_start, rate)
		if entry is not None:
			q.append(entry)
	heapq.heapify(q)
	total_rate = float(rates.sum())		# kept up to date as rates change, for the driver
	if verbose:
		print(' done.')
		if verbose == -1:
			print('Running simulation', end='')

	m = int(np.sum(lattice[interior], dtype=np.int64))
	append = record.append
	if record.count == 0:
		append(t_start, m)

	last_checkpoint = t_start
	control = None
	if drive is not None:
		drive.get_state = lambda: lattice.copy()	# with obc, 'lattice' is the padded array; else the real sites
		drive.t, drive.carriers, drive.total_rate = t_start, m, total_rate
		control = yield None
	while last_checkpoint < tmax:
		next_checkpoint, step_limit, user = _segment(control, last_checkpoint, time_interval, step_interval, tmax)
		steps = 0
		step_limited = False

		while True:
			# discard stale entries at the top, then stop at the checkpoint (every queued event is before tmax)
			while q and events[q[0][1]] is not q[0]:
				heappop(q)
			if not q or q[0][0] >= next_checkpoint:
				break
			t, loc = heappop(q)

			# flip lattice[loc] and update m
			lattice[loc] ^= 1
			sync_ghosts(loc)
			m += 2*int(lattice[loc]) - 1
			append(t, m)

			# the flipped site always needs a new event (its old one has just been used)
			rate = rate_at(loc)
			total_rate += rate - rates[loc]
			rates[loc] = rate
			entry = schedule(loc, t, rate)
			if entry is not None:
				heappush(q, entry)

			# a neighbor needs a new event only if its rate changed
			for n in affected_sites(loc):
				rate = rate_at(n)
				if rate == rates[n]:
					continue
				total_rate += rate - rates[n]
				rates[n] = rate
				entry = schedule(n, t, rate)
				if entry is not None:
					heappush(q, entry)

			# purge stale events, in place
			if len(q) > max_heap:
				q[:] = [e for e in q if events[e[1]] is e]
				heapq.heapify(q)

			steps += 1
			if steps >= step_limit:
				step_limited = True
				break

		last_checkpoint = float(record.tlist[record.count - 1]) if step_limited else next_checkpoint

		if drive is not None:
			drive.t, drive.carriers, drive.total_rate = last_checkpoint, m, total_rate
			drive.moves += steps
		if not user:
			control = yield None
			continue
		record.flush()
		data = record.simdata(int(n_sites), last_checkpoint)
		if save_final_state:
			data.final_state = lattice[interior].copy()
		control = yield data

# -------- rejection core -------- #
r"""
The rejection engines (method='rejection'): flips are proposed at the bounds of the rates, and accepted with probability
rate/bound. The bound depends on the state of the site: max0 for sites in state 0 (their rate function fun0), max1 for
sites in state 1 (fun1). simulate_binary passes its rate function as both, with max_rate as both bounds or as the pair
(max0, max1); simulate_occupancy runs a binary model with fun0 = donation and fun1 = decay.

The dynamical sites are numbered 0..n_sites-1 in index order (of the interior, with obc), and kept in one permutation
'perm' with the sites in state 1 first: perm[:N1] in state 1, perm[N1:] in state 0, and pos[i] the position of site i in
perm. The total proposal rate is R = N1*max1 + (n_sites - N1)*max0. Each proposal comes after an exponential time of
rate R; one random number picks its block and the site within it, and a second accepts it with probability rate/bound.
A flip swaps the site with the site at the boundary of its block and moves the boundary, in O(1). So no proposal is
ever wasted on a site whose move has no rate, and both blocks are proposed at their own bounds.

The rate functions see the lattice of the queue (see _queue_generator): with periodic boundaries, extended by one ghost
layer at the end of each axis (copies of the first and last layers); with obc, the padded lattice. No tables of sites
are kept: the multi-index of a site is computed from its number (_unravel_tuple, one division per axis), and a flip
writes the site and, if it is on an edge of a periodic lattice, its ghost copies, found from its coordinates
(_write_site). So the setup is the extended lattice and the permutation, built in one compiled pass (_partition).

The compiled loop is compiled again for each new combination of rate functions (and each lattice dimension, through
_unravel_tuple), and returns to Python at each checkpoint, at the step limit, when the record is full (Python grows it
and calls again with the pending proposal time, so the trajectory does not depend on where the loop stops), and when a
rate is invalid or above its bound (Python raises the error). Random numbers come from numba's generator, seeded from
Python's random module, and in the Python engine from the random module itself, so random.seed reproduces both.

"""
_REJ_CHECKPOINT, _REJ_STEPS, _REJ_RECORD, _REJ_BAD_RATE, _REJ_ABOVE_MAX = range(5)
_REJ_TOLERANCE = 1e-12		# relative excess of a rate over its bound that is forgiven as rounding

@nb.njit(cache=True)
def _no_flip(lattice, loc):
	return 0.

@nb.njit(cache=True)
def _partition(state):
	r"""perm (the sites in state 1, then those in state 0, each in index order), pos (its inverse) and N1."""
	n = len(state)
	N1 = 0
	for i in range(n):
		if state[i]:
			N1 += 1
	perm = np.empty(n, dtype=np.int64)
	pos = np.empty(n, dtype=np.int64)
	j1, j0 = 0, N1
	for i in range(n):
		if state[i]:
			perm[j1] = i
			pos[i] = j1
			j1 += 1
		else:
			perm[j0] = i
			pos[i] = j0
			j0 += 1
	return perm, pos, N1

def _python_on_edge(dims):
	r"""A Python function loc -> whether loc is on an edge of a periodic lattice of shape dims (has ghost copies)."""
	if len(dims) == 2:
		L0, L1 = dims[0] - 1, dims[1] - 1
		return lambda loc: loc[0] == 0 or loc[0] == L0 or loc[1] == 0 or loc[1] == L1
	if len(dims) == 3:
		L0, L1, L2 = dims[0] - 1, dims[1] - 1, dims[2] - 1
		def on_edge3(loc):
			a, b, c = loc
			return a == 0 or a == L0 or b == 0 or b == L1 or c == 0 or c == L2
		return on_edge3
	lasts = [L - 1 for L in dims]
	return lambda loc: any(x == 0 or x == last for x, last in zip(loc, lasts))

def _rejection_setup(lattice, obc):
	r"""
	ext (the array the rate functions see), the shape of the dynamical lattice (dims), the strides of ext in elements,
	the coordinate offset of the dynamical sites in ext (1 with obc), and perm, pos, N1 (see "rejection core").

	"""
	shape = lattice.shape
	if obc:
		ext = np.array(lattice, dtype=np.int32, order='C')
		interior = tuple(slice(1, -1) for _ in shape)
		state = ext[interior].reshape(-1)
		dims = tuple(s - 2 for s in shape)
		offset = 1
	else:
		ext = np.ascontiguousarray(lattice[np.ix_(*[np.r_[0:L, 0, L-1] for L in shape])], dtype=np.int32)
		state = np.ascontiguousarray(lattice, dtype=np.int32).reshape(-1)
		dims = tuple(shape)
		offset = 0
	ext_strides = np.array([s//ext.itemsize for s in ext.strides], dtype=np.int64)
	perm, pos, N1 = _partition(state)
	return ext, np.array(dims, dtype=np.int64), ext_strides, offset, perm, pos, N1

@nb.njit
def _rejection_loop(ext_ro, ext_flat, dims, ext_strides, offset, obc, perm, pos, N1, fun0, fun1, fargs, max0, max1,
					unravel, t_now, t_next, t_move, next_checkpoint, max_steps, tlist, mlist, count, info, alt, n_alt):
	n_sites = len(perm)
	tolerance = 1. + _REJ_TOLERANCE
	steps = 0
	proposals = 0
	status = _REJ_CHECKPOINT
	while True:
		if count == len(tlist):
			status = _REJ_RECORD
			break
		total1 = N1*max1
		R = total1 + (n_sites - N1)*max0
		if np.isnan(t_next):
			t_next = t_now + np.random.exponential(1./R) if R > 0. else np.inf
		if t_next >= next_checkpoint:
			status = _REJ_CHECKPOINT
			break
		t_now = t_next
		t_next = np.nan
		proposals += 1

		v = np.random.random()*R
		if v < total1:
			j = min(int(v/max1), N1 - 1)
			i = perm[j]
			rate = fun1(ext_ro, unravel(i, dims, offset), *fargs[1])
			bound = max1
		else:
			j = N1 + min(int((v - total1)/max0), n_sites - N1 - 1)
			i = perm[j]
			rate = fun0(ext_ro, unravel(i, dims, offset), *fargs[0])
			bound = max0
		if not (rate >= 0. and rate < np.inf):
			info[0], info[1] = rate, i
			status = _REJ_BAD_RATE
			break
		if rate > bound*tolerance:
			info[0], info[1] = rate, i
			status = _REJ_ABOVE_MAX
			break
		if np.random.random()*bound >= rate:
			continue

		# the flip: swap i with the site at the boundary of the blocks, and move the boundary
		if j < N1:
			N1 -= 1
			value = 0
		else:
			value = 1
		other = perm[N1]
		perm[j] = other
		pos[other] = j
		perm[N1] = i
		pos[i] = N1
		if value == 1:
			N1 += 1
		_write_site(ext_flat, i, dims, ext_strides, obc, 1, value, alt, n_alt)
		tlist[count] = t_now
		mlist[count] = N1
		count += 1
		t_move = t_now
		steps += 1
		if steps >= max_steps:
			status = _REJ_STEPS
			break
	return status, t_now, t_next, t_move, N1, count, steps, proposals

def _rejection_generator(lattice, fun0, fun1, max0, max1, names, compiled, tmax, obc, save_final_state, time_interval,
						 step_interval, verbose, record, t_start=0., drive=None):
	r"""
	The rejection algorithm (see "rejection core"). 'lattice' is a C-contiguous int32 array of 0s and 1s; fun0 or fun1
	may be None (no flips from that state, with bound 0), and 'names' are the descriptions of fun0 and fun1 in error
	messages. 'compiled' runs the compiled loop, which needs jitted rate functions.

	With 'drive' (a _Drive), the engine is driven (see "engine switching" in api.py): it starts at time t_start,
	continuing 'record' if it holds data, yields None once set up, and then runs the segments the driver sends.

	"""
	if time_interval is None or time_interval <= 0.:
		time_interval = tmax
	if step_interval is None or step_interval <= 0:
		step_interval = np.iinfo(np.int64).max
	if fun0 is None:
		fun0, max0 = (_no_flip if compiled else None), 0.
	if fun1 is None:
		fun1, max1 = (_no_flip if compiled else None), 0.
	max0, max1 = float(max0), float(max1)

	ext, dims, ext_strides, offset, perm, pos, N1 = _rejection_setup(lattice, obc)
	n_sites = len(perm)
	interior = tuple(slice(1, -1) for _ in dims) if obc else tuple(slice(0, int(L)) for L in dims)
	ext_flat = ext.reshape(-1)
	ext_ro = ext.view()
	ext_ro.flags.writeable = False
	alt = np.empty((len(dims), 3), dtype=np.int64)
	n_alt = np.empty(len(dims), dtype=np.int64)
	if record.count == 0:
		record.append(t_start, N1)
	if verbose == -1:
		print('Running simulation', end='')

	dims_py = [int(L) for L in dims]
	loc_of = _python_unravel(dims_py, offset)

	def error(status, rate, i):
		what, bound = (names[1], max1) if pos[i] < N1 else (names[0], max0)
		if status == _REJ_BAD_RATE:
			return ValueError(f'{what} returned {rate} at {loc_of(i)}; rates must be finite and non-negative')
		return ValueError(f'{what} returned {rate} at {loc_of(i)}, above its bound {bound} (max_rate)')

	if compiled:
		(fun0, args0), (fun1, args1) = _unbind(fun0), _unbind(fun1)
		fargs = (args0, args1)		# the parameters of the rate functions (see "rate function parameters" in _common.py)
		unravel = _unravel_tuple(len(dims))
		info = np.zeros(2)
		_nb_seed(random.getrandbits(32))
	else:
		rand, expovariate = random.random, random.expovariate
		tolerance = 1. + _REJ_TOLERANCE
		perm, pos = array('q', perm.tobytes()), array('q', pos.tobytes())		# faster to index than numpy, in Python
		on_edge = (lambda loc: False) if obc else _python_on_edge(dims_py)
		def write(loc, value):
			r"""Writes value at loc in ext and, if loc is on an edge of a periodic lattice, at its ghost copies."""
			ext[loc] = value
			if on_edge(loc):
				alternatives = []
				for x, L in zip(loc, dims_py):
					alternatives.append([x] + ([L] if x == 0 else []) + ([L + 1] if x == L - 1 else []))
				for copy in itprod(*alternatives):
					ext[copy] = value

	t_now, t_next, t_move = t_start, math.nan, t_start
	last_checkpoint = t_start
	control = None
	if drive is not None:
		drive.get_state = lambda: ext.copy() if obc else ext[interior].copy()
		drive.t, drive.carriers = t_start, N1
		control = yield None
	while last_checkpoint < tmax:
		next_checkpoint, budget, user = _segment(control, last_checkpoint, time_interval, step_interval, tmax)
		proposals = 0
		if compiled:
			steps_left = budget
			while True:
				status, t_now, t_next, t_move, N1, count, steps, done = _rejection_loop(
					ext_ro, ext_flat, dims, ext_strides, offset, obc, perm, pos, N1, fun0, fun1, fargs, max0, max1, unravel,
					t_now, t_next, t_move, next_checkpoint, steps_left, record.tlist, record.mlist, record.count, info,
					alt, n_alt)
				record.count = count
				steps_left -= steps
				proposals += done
				if status == _REJ_RECORD:
					record.grow()
				elif status in (_REJ_BAD_RATE, _REJ_ABOVE_MAX):
					raise error(status, info[0], int(info[1]))
				else:
					break
			step_limited = status == _REJ_STEPS
			steps = budget - steps_left
		else:
			steps = 0
			step_limited = False
			append = record.append
			while True:
				total1 = N1*max1
				R = total1 + (n_sites - N1)*max0
				if t_next != t_next:		# nan: draw the next proposal
					t_next = t_now + expovariate(R) if R > 0. else math.inf
				if t_next >= next_checkpoint:
					break
				t_now = t_next
				t_next = math.nan
				proposals += 1

				v = rand()*R
				if v < total1:
					j = min(int(v/max1), N1 - 1)
					i = perm[j]
					loc = loc_of(i)
					rate = fun1(ext_ro, loc)
					bound = max1
				else:
					j = N1 + min(int((v - total1)/max0), n_sites - N1 - 1)
					i = perm[j]
					loc = loc_of(i)
					rate = fun0(ext_ro, loc)
					bound = max0
				rate = float(rate)
				if not (0. <= rate < math.inf):
					raise error(_REJ_BAD_RATE, rate, i)
				if rate > bound*tolerance:
					raise error(_REJ_ABOVE_MAX, rate, i)
				if rand()*bound >= rate:
					continue

				if j < N1:
					N1 -= 1
					value = 0
				else:
					value = 1
				other = perm[N1]
				perm[j] = other
				pos[other] = j
				perm[N1] = i
				pos[i] = N1
				if value:
					N1 += 1
				write(loc, value)
				append(t_now, N1)
				t_move = t_now
				steps += 1
				if steps >= budget:
					step_limited = True
					break
		last_checkpoint = t_move if step_limited else next_checkpoint

		if drive is not None:
			drive.t, drive.carriers = last_checkpoint, N1
			drive.moves += steps
			drive.proposals += proposals
		if not user:
			control = yield None
			continue
		record.flush()
		data = record.simdata(n_sites, last_checkpoint)
		if save_final_state:
			data.final_state = ext[interior].copy()
		control = yield data

# -------- bkl core -------- #
def _bkl_generator(lattice_nd, rate_class_lookup, rate_lookup, tmax, neighbor_degree, obc, save_final_state, time_interval,
				   step_interval, verbose, record, t_start=0., drive=None):
	r"""
	The BKL algorithm (see simulate_binary_generator), given the rate tables from tabulate_rates. 'lattice_nd' is a
	C-contiguous int32 array of 0s and 1s, owned by the simulation: BKL works in place in a flat view of it, which packs neighbor
	information into its bits. Its random numbers come from numba's generator, seeded here from Python's random module,
	so random.seed reproduces its runs. 'drive' and t_start: as in _rejection_generator.

	"""
	if time_interval == None or time_interval <= 0.:
		time_interval = tmax
	if step_interval == None or step_interval <= 0:
		step_interval = np.iinfo(np.intp).max
	_nb_seed(random.getrandbits(32))

	shape = lattice_nd.shape
	strides = np.array(lattice_nd.strides, dtype=np.intp) // lattice_nd.itemsize
	d = len(shape)

	n = math.prod(tuple([s-2 for s in shape])) if obc else math.prod(shape)

	if verbose:
		print('Generating rate database...', end='')

	if not (lattice_nd.flags.c_contiguous and lattice_nd.dtype == np.int32):
		raise AssertionError('_bkl_generator needs a C-contiguous int32 lattice')
	lattice = lattice_nd.reshape(-1)		# a view: no second copy of the lattice
	if len(lattice) > _MAX_ELEMENTS:
		raise ValueError(f'BKL supports lattices of at most {_MAX_ELEMENTS} sites (including the padding, if obc), '
						 f'not {len(lattice)}')
	boundary_mask = _generate_flattened_boundary_mask(shape)

	neighbor_template, neg_template, template_starts = _create_neighbor_templates(d)
	flat_template, neg_flat_template, _ = _create_flat_neighbor_templates(strides)

	flat_neighbor_workspace = np.empty(3**d - 1, dtype=np.intp)     # buffer for storing lists of flat neighbor indices
	mi_workspace = np.empty(d, dtype=np.intp)                       # buffer for storing a multi-index

	# In addition to calculating 'm' and populating the classification database,
	# '_initialize_bkl' also packs neighbor info and the boundary mask into 'lattice'.
	positions, pool, offs, caps, class_sizes, db_state, m = _initialize_bkl(
						lattice, np.array(shape, dtype=np.intp), strides, boundary_mask, neighbor_template, flat_template, template_starts,
						rate_class_lookup, len(rate_lookup), _pool_size(n, len(rate_lookup)),
						flat_neighbor_workspace, mi_workspace, neighbor_degree, obc)

	# a speed-up for flips at the edge sites of periodic lattices with nearest-neighbor rates (see _edge_neighbor_table)
	row_of, edge_table = _edge_neighbor_table(boundary_mask, shape, neg_template, template_starts, neighbor_degree, obc)
	del boundary_mask  # as this has now been packed into 'lattice', the boundary_mask is no longer needed

	if verbose:
		print(' done.')
		if verbose == -1:
			print('Running simulation', end='')

	# Initial data point
	if record.count == 0:
		record.append(t_start, m)

	last_checkpoint = t_start
	class_rates = class_sizes * rate_lookup
	use_tree = len(rate_lookup) >= _SUM_TREE_MIN_CLASSES		# class selection method (see "class selection")
	tree = np.zeros(_sum_tree_length(len(rate_lookup)) if use_tree else 2, dtype=np.float64)

	bin_lattice = np.empty(len(lattice), dtype=np.int8)
	def state():
		r"""The 0s and 1s of the lattice, in the shape of lattice_nd (with obc, including the padding)."""
		bin_lattice[:] = lattice & 1
		return bin_lattice.reshape(shape)

	big = np.iinfo(np.int64).max
	user_max_count = big if step_interval > big - record.count else record.count + step_interval
	# The pending flip: the inner loop draws the time of the next flip after each one, and returns it when it stops (at
	# a checkpoint, after max_count flips, or with the record full); the next call starts from it. So the trajectory
	# does not depend on where the run stops, and a run paused at checkpoints is the same run (for its first call, nan:
	# the inner loop draws the first flip time from t_start).
	pending_t = np.nan
	control = None
	if drive is not None:
		drive.get_state = lambda: state().astype(np.int32)
		drive.t, drive.carriers, drive.total_rate = t_start, int(m), float(np.sum(class_rates))
		control = yield None
	while last_checkpoint < tmax:
		next_checkpoint, budget, user = _segment(control, last_checkpoint, time_interval, step_interval, tmax)
		start_count = record.count
		if control is None:		# the user's checkpoints: steps left over at a checkpoint carry over to the next
			max_count = user_max_count
			user_max_count = big if step_interval > big - user_max_count else user_max_count + step_interval
		else:
			max_count = big if budget > big - start_count else start_count + budget

		while True:
			count, t = _bkl_inner_loop(lattice, np.array(shape, dtype=np.intp), strides, rate_lookup, rate_class_lookup,
									neg_template, neg_flat_template, template_starts, neighbor_degree, obc,
									record.tlist, record.mlist, record.count, class_rates, last_checkpoint, next_checkpoint,
									max_count, positions, pool, offs, caps, class_sizes, db_state, flat_neighbor_workspace,
									mi_workspace, tree, use_tree, pending_t, row_of, edge_table)
			record.count = count
			pending_t = t
			if count == record.capacity and count < max_count and t <= next_checkpoint:
				# stopped only because the record is full: grow it, and resume with the flip at t (see "flip record")
				record.grow()
			else:
				break

		if count == max_count:
			last_checkpoint = float(record.tlist[count - 1])
		else:
			last_checkpoint = next_checkpoint

		if drive is not None:
			drive.t, drive.carriers = last_checkpoint, int(record.mlist[count - 1])
			drive.moves += count - start_count
			drive.total_rate = float(np.sum(class_rates))
		if not user:
			control = yield None
			continue
		record.flush()
		data = record.simdata(n, last_checkpoint)
		if save_final_state:
			clean_spins = state()
			if obc:
				data.final_state = clean_spins[tuple(slice(1,-1) for _ in shape)].copy()
			else:
				data.final_state = clean_spins.copy()
		control = yield data

# -------- bkl compiled functions -------- #
_initialize_bkl_signature = nb.types.Tuple((
	nb.int32[::1],       # positions
	nb.int32[::1],       # pool
	nb.int64[::1],       # offs
	nb.int64[::1],       # caps
	nb.int64[::1],       # class_sizes
	nb.int64[::1],       # db_state
	nb.int64           # m scalar
))(
	nb.int32[:],                            # lattice
	nb.int64[:],                            # shape
	nb.int64[:],                            # strides
	nb.bool_[:],                            # boundary_mask
	nb.int64[:, ::1],                       # neighbor_template
	nb.int64[::1],                          # flat_template
	nb.int64[::1],                          # template_starts
	nb.int32[:],                            # rate_class_lookup
	nb.int64,                               # num_classes
	nb.int64,                               # pool_size
	nb.int64[:],                            # flat_neighbor_workspace
	nb.int64[:],                            # mi_workspace
	nb.int64,                               # neighbor_degree
	nb.bool_                                # obc
)
@nb.njit(_initialize_bkl_signature, cache=True)
def _initialize_bkl(lattice, shape, strides, boundary_mask, neighbor_template, flat_template, template_starts,
					rate_class_lookup, num_classes, pool_size, flat_neighbor_workspace, mi_workspace, neighbor_degree, obc):

	n_sites = len(lattice)
	d = len(shape)

	MASK_BIT = np.int32(1 << 31)
	BITMAP_BITS = np.int32(0x7FFFFFFF)

	# initialize classification database structures (filled in below, once the class sizes are known)
	positions = np.empty(n_sites, dtype=np.int32)
	pool = np.empty(pool_size, dtype=np.int32)
	offs = np.zeros(num_classes, dtype=np.int64)
	caps = np.zeros(num_classes, dtype=np.int64)
	class_sizes = np.zeros(num_classes, dtype=np.int64)
	db_state = np.zeros(4, dtype=np.int64)		# top, compactions, relocations, extensions

	# loads into each lattice site's more significant bits a bitmap that encodes information about that site's neighbors.
	for loc in range(n_sites):
		lattice[loc] &= 1  # delete all extraneous bits in lattice other than the onsite state
		b = np.int32(0)
		if boundary_mask[loc]:
			lattice[loc] |= MASK_BIT  # encode the boundary mask into the most significant digit of the lattice
			if obc:
				positions[loc] = -1
				continue
			else:
				shift = 1
				for deg in range(1, neighbor_degree + 1):
					neighbors = _get_raveled_neighbors_pbc(loc, shape, strides, neighbor_template[template_starts[deg]:template_starts[deg+1]],
															flat_neighbor_workspace, mi_workspace)
					for i in range(len(neighbors)):
						b += (lattice[neighbors[i]] & 1) << shift
						shift += 1
		else:
			shift = 1
			for deg in range(1, neighbor_degree + 1):
				neighbors = _get_raveled_neighbors_obc(loc, strides, flat_template[template_starts[deg]:template_starts[deg+1]],
														flat_neighbor_workspace)
				for i in range(len(neighbors)):
					b += (lattice[neighbors[i]] & 1) << shift
					shift += 1
		lattice[loc] |= (b & BITMAP_BITS)  # use bits 1-30 to encode the states of neighbors
		positions[loc] = 0
		class_sizes[rate_class_lookup[lattice[loc] & BITMAP_BITS]] += 1

	# lay out the class regions with room to double, then add every classified site in index order
	top = 0
	for c in range(num_classes):
		offs[c] = top
		caps[c] = max(_POOL_MIN_CAP, 2*class_sizes[c])
		top += caps[c]
	db_state[0] = top
	class_sizes[:] = 0
	for loc in range(n_sites):
		if positions[loc] == 0:
			_add_to_CDatabase(positions, pool, offs, caps, class_sizes, db_state, loc, rate_class_lookup[lattice[loc] & BITMAP_BITS])

	# Compute initial m value
	m = np.int64(0)
	for i in range(n_sites):
		if not obc or not (lattice[i] & MASK_BIT):
			m += (lattice[i] & 1)

	return positions, pool, offs, caps, class_sizes, db_state, m


_bkl_inner_loop_signature = nb.types.Tuple((
	nb.int64,								# count
	nb.float64								# t: time of the next flip, not yet done
))(
	nb.int32[:],                            # lattice
	nb.int64[:],                            # shape
	nb.int64[:],                            # strides
	nb.float64[:],                          # rate_lookup
	nb.int32[:],                            # rate_class_lookup
	nb.int64[:, ::1],                       # neg_template
	nb.int64[::1],                          # neg_flat_template
	nb.int64[::1],                          # template_starts
	nb.int64,                               # neighbor_degree
	nb.bool_,                               # obc
	nb.float64[:],                          # tlist
	nb.int64[:],                            # mlist
	nb.int64,                               # count
	nb.float64[:],                          # class_rates
	nb.float64,                             # last_checkpoint
	nb.float64,                             # next_checkpoint
	nb.int64,                               # max_count
	nb.int32[::1],                            # positions
	nb.int32[::1],                            # pool
	nb.int64[::1],                            # offs
	nb.int64[::1],                            # caps
	nb.int64[::1],                            # class_sizes
	nb.int64[::1],                            # db_state
	nb.int64[:],                            # flat_neighbor_workspace
	nb.int64[:],                            # mi_workspace
	nb.float64[::1],                        # tree
	nb.bool_,                               # use_tree
	nb.float64,                             # pending_t
	nb.int32[::1],                          # row_of (see _edge_neighbor_table)
	nb.int64[:, ::1]                        # edge_table (see _edge_neighbor_table)
)
@nb.njit(_bkl_inner_loop_signature, cache=True)
def _bkl_inner_loop(lattice, shape, strides, rate_lookup, rate_class_lookup,
					neg_template, neg_flat_template, template_starts, neighbor_degree, obc,
					tlist, mlist, count, class_rates, last_checkpoint, next_checkpoint,
					max_count, positions, pool, offs, caps, class_sizes, db_state, flat_neighbor_workspace, mi_workspace,
					tree, use_tree, pending_t, row_of, edge_table):
	r"""
	Runs BKL flips, recording each in tlist and mlist (from index count), until the next flip would come after
	next_checkpoint, count reaches max_count, or the record is full (count == len(tlist)). Returns count and the time t
	of the next flip, which has not been done. The first flip time is drawn from last_checkpoint, unless pending_t is a
	number: the t returned by the previous call, which continues as if it had not stopped (see "pending flip").

	"""
	MASK_BIT = np.int32(1 << 31)
	BITMAP_BITS = np.int32(0x7FFFFFFF)

	if use_tree:
		_build_sum_tree(tree, class_rates)
		total_rate = tree[1]
	else:
		total_rate = np.sum(class_rates)
	if np.isnan(pending_t):
		t = last_checkpoint + np.random.exponential(1.0 / total_rate)
	else:
		t = pending_t
	m = mlist[count-1]
	capacity = len(tlist)

	while t <= next_checkpoint and count < max_count and count < capacity:
		# Select a random rate class (see "class selection")
		if use_tree:
			rc = _sum_tree_choice(tree, len(class_rates))
		else:
			rc = _numba_choices_walkthrough(class_rates, total_weight = total_rate)
		# Select a random location in that rate class
		loc = _get_random_from_class(pool, offs, class_sizes, rc)

		# Calculate magnetization update and record next data point
		dm = 1 - 2 * (lattice[loc] & 1)
		m += dm
		tlist[count] = t
		mlist[count] = m
		count += 1

		# Flip current site
		old_class = rate_class_lookup[lattice[loc] & BITMAP_BITS]
		lattice[loc] ^= 1
		new_class = rate_class_lookup[lattice[loc] & BITMAP_BITS]
		if old_class != new_class:
			_reclassify(positions, pool, offs, caps, class_sizes, db_state, loc, old_class, new_class)
			class_rates[old_class] = class_sizes[old_class] * rate_lookup[old_class]
			class_rates[new_class] = class_sizes[new_class] * rate_lookup[new_class]
			if use_tree:
				_sum_tree_set(tree, old_class, class_rates[old_class])
				_sum_tree_set(tree, new_class, class_rates[new_class])

		# Update neighbors' configuration bitmaps
		shift = 1
		for deg in range(1, neighbor_degree + 1):
			# The sites whose bitmaps encode loc: at its offsets in the flat lattice for an interior site, wrapped around
			# the lattice for an edge site (periodic only: with obc, the edge sites are the padding, which never flips)
			if (lattice[loc] & MASK_BIT) and neighbor_degree == 1:
				# speed-up (see _edge_neighbor_table): the wrapped neighbors of an edge site, read from a table
				neighbors = edge_table[row_of[loc], template_starts[deg] - 1:template_starts[deg+1] - 1]
			elif (lattice[loc] & MASK_BIT):
				# the wrapped neighbors of an edge site, computed from its coordinates
				neighbors = _get_raveled_neighbors_pbc(loc, shape, strides, neg_template[template_starts[deg]:template_starts[deg+1]],
														flat_neighbor_workspace, mi_workspace)
			else:
				neighbors = _get_raveled_neighbors_obc(loc, strides, neg_flat_template[template_starts[deg]:template_starts[deg+1]],
														flat_neighbor_workspace)
			neighbor_count = len(neighbors)
			for i in range(neighbor_count):
				neighbor = neighbors[i]
				if not obc or not (lattice[neighbor] & MASK_BIT):
					old_class = rate_class_lookup[lattice[neighbor] & BITMAP_BITS]
					lattice[neighbor] ^= (1 << shift)
					new_class = rate_class_lookup[lattice[neighbor] & BITMAP_BITS]
					if old_class != new_class:
						_reclassify(positions, pool, offs, caps, class_sizes, db_state, neighbor, old_class, new_class)
						class_rates[old_class] = class_sizes[old_class] * rate_lookup[old_class]
						class_rates[new_class] = class_sizes[new_class] * rate_lookup[new_class]
						if use_tree:
							_sum_tree_set(tree, old_class, class_rates[old_class])
							_sum_tree_set(tree, new_class, class_rates[new_class])
				shift += 1

		if use_tree:
			total_rate = tree[1]
		else:
			total_rate = np.sum(class_rates)
		if total_rate == 0.:
			t += np.inf
		else:
			t += np.random.exponential(1.0 / total_rate)

	return count, t

def _edge_neighbor_table(boundary_mask, shape, neg_template, template_starts, neighbor_degree, obc):
	r"""
	A speed-up of BKL for periodic lattices with nearest-neighbor rates (neighbor_degree 1); nothing else uses it.

	When a site flips, BKL updates the neighbor bitmaps of the sites around it. For a site in the interior of the array,
	those sites are at fixed offsets in the flat lattice. For a site on an edge (boundary_mask), they wrap around the
	lattice, and _get_raveled_neighbors_pbc computes them from the site's coordinates: one division per axis, then a
	modulo and a multiplication per axis and neighbor. In 4 dimensions most sites of a modest lattice are on an edge
	(68% of 8^4), and that computation made BKL ~20% slower than with obc. This function computes the wrapped neighbors
	of every edge site once, so the inner loop reads them instead: edge_table[row_of[loc]] lists the neighbors of edge
	site loc. The rows are the edge sites in flat order; the order does not matter, since row_of finds each one.

	Only for neighbor_degree 1: with more neighbors (e.g. degree 2 in 3d, 18 per site), the table gets large enough
	(about 1.3 MB for 40^3) that reading it was slower than computing the neighbors, so the inner loop computes them.

	Returns
	-------
	row_of:		int32 array, one entry per site: the row of edge_table of each edge site (-1 at the other sites, which
				never read it)
	edge_table:	int64 array of shape (edge sites, 2*dim): the flat indices of the neighbors of each edge site, in the
				order of the negated template (the order of the bits that encode the site in its neighbors' bitmaps)

	Otherwise (obc, where the edge sites are the padding and never flip, or neighbor_degree > 1), both are placeholders.

	"""
	if obc or neighbor_degree != 1:
		return np.full(1, -1, dtype=np.int32), np.zeros((1, 1), dtype=np.int64)
	edge_sites = np.flatnonzero(boundary_mask)
	row_of = np.full(len(boundary_mask), -1, dtype=np.int32)
	row_of[edge_sites] = np.arange(len(edge_sites), dtype=np.int32)
	offsets = neg_template[template_starts[1]:template_starts[2]]						# (2*dim, dim): the nearest neighbors
	dims = np.array(shape, dtype=np.int64)
	coords = np.array(np.unravel_index(edge_sites, shape), dtype=np.int64)				# (dim, edge sites)
	wrapped = (coords[:, :, None] + offsets.T[:, None, :]) % dims[:, None, None]		# (dim, edge sites, 2*dim)
	edge_table = np.ascontiguousarray(np.ravel_multi_index(tuple(wrapped), shape), dtype=np.int64)
	return row_of, edge_table

def _generate_flattened_boundary_mask(shape):
	mask_nd = np.ones(shape, np.bool_)
	interior_slice = tuple([slice(1,-1) for _ in shape])
	interior_shape = tuple([s-2 for s in shape])
	mask_nd[interior_slice] = np.zeros(interior_shape, np.bool_)
	return mask_nd.flatten()
