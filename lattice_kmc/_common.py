r"""
Internals shared by the binary and occupancy engines: the flip record, the Rate of a move type, lattice geometry, and
helpers of the compiled engines (seeding, detecting jitted functions, location tuples, sum trees).

"""
import functools
import inspect
import os
import sys
import shutil
import tempfile
import warnings
from itertools import product as itprod
from collections.abc import Mapping
from typing import Any, Callable, NamedTuple, Optional, Sequence, Union

import numpy as np
import numba as nb

from . import simdata as sd


# ---- flip record ---- #
r"""
The flip record holds the time and the value of m after every flip (tlist and mlist, float64 and int64), from which every
yielded SimData takes its lists (as views, without copying). It grows by doubling, from Python: the BKL inner loop stops
when the record is full and returns the time of its next flip, which the generator passes back after growing the record,
so stopping to grow changes nothing (the trajectory is the same as with an unlimited record).

The record is kept in RAM, or in temporary files mapped into memory (numpy.memmap), whose pages the operating system
writes to disk and can drop from RAM whenever it needs the memory. The lists of a SimData from a run on disk are views of
those files: they work like any array, and the files are deleted once nothing refers to them anymore (on POSIX systems
they are unlinked at once; on Windows they are deleted when their last handle closes).

record = 'memory':	always in RAM
record = 'disk':	always on disk
record = 'auto':	in RAM, until growing it would take more than _RECORD_RAM_FRACTION of the memory available at that
					moment (and at least _RECORD_MIN_DISK_BYTES). It then moves to disk. If the disk has too little space for
					it, it stays in RAM with a warning, and the move is tried again at the next growth.

The files are created in record_dir, or by default in the temporary directory of tempfile.gettempdir() (set by the TMPDIR,
TEMP or TMP environment variables). On Linux, if that directory is a tmpfs (held in RAM), /var/tmp is used instead.

"""
_RECORD_INITIAL_CAPACITY = 2**16	# flips
_RECORD_RAM_FRACTION = 0.25			# 'auto' moves the record to disk when it would exceed this fraction of the available memory
_RECORD_MIN_DISK_BYTES = 2**30		# ... but never while it is smaller than this
_RECORD_DISK_MARGIN = 2**26			# free disk space to leave when growing a record on disk (bytes)
_RECORD_COPY_CHUNK = 2**22			# elements copied at a time when moving the record to a new file (bounds the RAM used)
_RECORD_BYTES_PER_FLIP = 16			# float64 time + int64 m

def _available_memory() -> Optional[int]:
	r"""
	Memory available to this process (bytes), or None if it cannot be determined: the system's available memory (from
	psutil if installed, else from the operating system), capped on Linux by the cgroup memory limit, if any (as set by
	Slurm or containers, which psutil does not see).

	"""
	available = None
	try:
		import psutil
		available = int(psutil.virtual_memory().available)
	except Exception:
		try:
			if sys.platform == 'win32':
				import ctypes
				class MEMORYSTATUSEX(ctypes.Structure):
					_fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
								('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
								('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
								('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
								('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
				status = MEMORYSTATUSEX()
				status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
				if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
					available = int(status.ullAvailPhys)
			elif os.path.exists('/proc/meminfo'):
				with open('/proc/meminfo') as f:
					for line in f:
						if line.startswith('MemAvailable:'):
							available = int(line.split()[1])*1024
							break
		except Exception:
			available = None
	if sys.platform.startswith('linux'):
		limit = _cgroup_memory_left()
		if limit is not None:
			available = limit if available is None else min(available, limit)
	return available

def _cgroup_memory_left() -> Optional[int]:
	r"""Memory left under the Linux cgroup limit of this process (bytes), or None if there is no limit or it is unknown."""
	pairs = (('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'),							# cgroup v2
			 ('/sys/fs/cgroup/memory/memory.limit_in_bytes', '/sys/fs/cgroup/memory/memory.usage_in_bytes'))	# cgroup v1
	for limit_path, usage_path in pairs:
		try:
			with open(limit_path) as f:
				limit = f.read().strip()
			with open(usage_path) as f:
				usage = int(f.read().strip())
		except (OSError, ValueError):
			continue
		if limit == 'max' or int(limit) >= 2**60:		# no limit (v1 reports a huge number)
			return None
		return max(int(limit) - usage, 0)
	return None

def _is_tmpfs(path: str) -> bool:
	r"""Whether 'path' is on a RAM-backed file system (Linux tmpfs or ramfs)."""
	try:
		path = os.path.realpath(path)
		best, fstype = '', None
		with open('/proc/mounts') as f:
			for line in f:
				fields = line.split()
				mount = fields[1].replace('\\040', ' ')
				if (path == mount or path.startswith(mount.rstrip('/') + '/')) and len(mount) > len(best):
					best, fstype = mount, fields[2]
		return fstype in ('tmpfs', 'ramfs')
	except OSError:
		return False

def _default_record_dir() -> str:
	r"""tempfile.gettempdir(), or /var/tmp on Linux if the former is a tmpfs (held in RAM) and /var/tmp is not."""
	directory = tempfile.gettempdir()
	if sys.platform.startswith('linux') and _is_tmpfs(directory) and os.path.isdir('/var/tmp') and not _is_tmpfs('/var/tmp'):
		return '/var/tmp'
	return directory

def _free_disk_space(directory: str) -> int:
	return shutil.disk_usage(directory).free

class _FlipRecord:
	r"""The flip record of a simulation (see "flip record"): tlist, mlist (plain arrays) and count."""
	def __init__(self, mode: str, directory: Optional[str], verbose):
		self.mode = mode
		self.directory = directory
		self.verbose = verbose
		self.count = 0
		self.on_disk = False
		self._memmaps = ()			# the numpy.memmap objects behind tlist and mlist, when on disk (for flush)
		self._warned = False
		if mode == 'disk':
			self._move_to_disk(_RECORD_INITIAL_CAPACITY, required=True)
		else:
			self.tlist = np.empty(_RECORD_INITIAL_CAPACITY, dtype=np.float64)
			self.mlist = np.empty(_RECORD_INITIAL_CAPACITY, dtype=np.int64)

	@property
	def capacity(self) -> int:
		return len(self.tlist)

	def append(self, t: float, m: int) -> None:
		if self.count == self.capacity:
			self.grow()
		self.tlist[self.count] = t
		self.mlist[self.count] = m
		self.count += 1

	def grow(self) -> None:
		r"""Doubles the capacity, moving the record to disk if the mode says so (see "flip record")."""
		new_capacity = 2*self.capacity
		new_bytes = new_capacity*_RECORD_BYTES_PER_FLIP
		if not self.on_disk and self.mode == 'auto' and new_bytes >= _RECORD_MIN_DISK_BYTES:
			available = _available_memory()
			if available is not None and new_bytes > _RECORD_RAM_FRACTION*available:
				if self._move_to_disk(new_capacity, required=False):
					return
		if self.on_disk:
			self._move_to_disk(new_capacity, required=True)
		else:
			tlist = np.empty(new_capacity, dtype=np.float64)
			mlist = np.empty(new_capacity, dtype=np.int64)
			tlist[:self.count] = self.tlist[:self.count]
			mlist[:self.count] = self.mlist[:self.count]
			self.tlist, self.mlist = tlist, mlist

	def _move_to_disk(self, capacity: int, required: bool) -> bool:
		r"""
		Moves the record into new temporary files with the given capacity. If the disk has too little space, raises an
		OSError if 'required', else warns (once) and returns False, leaving the record as it is.

		"""
		if self.directory is None:
			self.directory = _default_record_dir()
		nbytes = capacity*_RECORD_BYTES_PER_FLIP
		free = _free_disk_space(self.directory)
		if nbytes + _RECORD_DISK_MARGIN > free:
			message = (f'the flip record needs {nbytes/2**30:.3g} GiB in {self.directory}, which has {free/2**30:.3g} GiB free; '
					   f'choose another directory with record_dir (or the TMPDIR environment variable)')
			if required:
				raise OSError(message)
			if not self._warned:
				warnings.warn(message + '. The record stays in memory for now.', RuntimeWarning, stacklevel=4)
				self._warned = True
			return False
		memmaps = []
		for dtype in (np.float64, np.int64):
			f = tempfile.TemporaryFile(dir=self.directory, prefix='kmc_record_')
			with f:		# the memory map keeps its own handle to the file, which is deleted once that closes too
				memmaps.append(np.memmap(f, dtype=dtype, mode='w+', shape=(capacity,)))
		tlist, mlist = np.asarray(memmaps[0]), np.asarray(memmaps[1])		# plain array views of the maps
		for start in range(0, self.count, _RECORD_COPY_CHUNK):
			stop = min(start + _RECORD_COPY_CHUNK, self.count)
			tlist[start:stop] = self.tlist[start:stop]
			mlist[start:stop] = self.mlist[start:stop]
		if self.verbose and not self.on_disk:
			_console.message(f'Flip record ({self.count*_RECORD_BYTES_PER_FLIP/2**30:.3g} GiB) moved to disk, in {self.directory}')
		self.tlist, self.mlist, self._memmaps = tlist, mlist, tuple(memmaps)
		self.on_disk = True
		return True

	def flush(self) -> None:
		r"""Writes the pages of a record on disk that changed, so that the operating system can drop them from RAM."""
		for mm in self._memmaps:
			mm.flush()

	def simdata(self, n: int, tmax: float) -> sd.SimData:
		return sd.SimData(n, tmax=tmax, tlist=self.tlist[:self.count], mlist=self.mlist[:self.count])


# ---- console output ---- #
class _Console:
	r"""
	Everything a verbose run prints, so that messages and the progress bar of simulate_binary / simulate_occupancy do
	not split each other: the bar stays on the last line, below the messages.

	The last line is the "status line". It shows a task in progress (begin, e.g. 'Tabulating rates...'), else the
	progress bar (progress), else nothing, and is redrawn in place with a carriage return. A message first clears the
	status line, prints on its own line, and draws the status line again below it.

	"""
	def __init__(self):
		self.task = None		# the task in progress, shown on the status line until done()
		self.bar = None			# the progress bar, shown when there is no task
		self.shown = ''			# what the status line shows now

	def _draw(self, text):
		if self.shown:			# blank out the old status line (a shorter text would not cover it)
			sys.stdout.write('\r' + ' '*len(self.shown) + '\r')
		sys.stdout.write(text)
		sys.stdout.flush()
		self.shown = text

	def _status(self):
		return self.task if self.task is not None else (self.bar or '')

	def message(self, text):
		r"""Prints text on its own line, above the status line."""
		self._draw('')
		print(text, flush=True)
		self._draw(self._status())

	def begin(self, task):
		r"""Shows a task in progress on the status line, e.g. 'Tabulating rates...'."""
		self.task = task
		self._draw(task)

	def done(self, suffix=' done.'):
		r"""Prints the task with suffix as a message, and the status line goes back to the progress bar."""
		task, self.task = self.task, None
		self.message((task or '') + suffix)

	def progress(self, bar):
		r"""Shows the progress bar on the status line."""
		self.bar = bar
		if self.task is None:
			self._draw(bar)

	def finish(self):
		r"""Ends the status line (the bar stays on screen, finished), for the next output to start on a new line."""
		if self.shown:
			sys.stdout.write('\n')
			sys.stdout.flush()
		self.task = self.bar = None
		self.shown = ''

_console = _Console()


# ---- driven engines (see "engine switching" in api.py) ---- #
class _Drive:
	r"""
	What a driven engine reports to the driver of an automatic run, updated at every pause: the time it reached (t),
	its moves (accepted) and, for rejection, its proposals, both counted from its start; 'carriers', the count that sets
	the proposal rate of rejection (the occupied sites of a binary model, else the carriers of the occupancy rejection
	engine); for rejection-free engines, the total rate of their moves; and get_state(), a copy of the lattice in the
	form the engines take (with obc, including the padding).

	"""
	def __init__(self):
		self.t = 0.
		self.moves = 0
		self.proposals = 0
		self.carriers = 0
		self.total_rate = None
		self.get_state = None

def _segment(control, last_checkpoint, time_interval, step_interval, tmax):
	r"""
	The next segment of an engine: (end time, step limit, whether it ends at a checkpoint of the user). Without
	control (an engine that is not driven), the user's checkpoints; else control = (horizon, steps, user) from the
	driver.

	"""
	if control is None:
		return min(last_checkpoint + time_interval, tmax), step_interval, True
	horizon, steps, user = control
	return min(horizon, tmax), steps, user


# ---- move types ---- #
class Rate(NamedTuple):
	r"""
	A move type of the model: its rate function, and what the algorithms need to know about it.

	fun:		the rate function: rate_fun(lattice, loc) for simulate_binary; hop(lattice, origin, direction) or
				decay/donation(lattice, loc) for simulate_occupancy
	degree:		int, optional. Rejection-free algorithms only: the adjacency degree of the sites the rate depends on (for
				hops: around the origin and around the destination). 0 is the site itself, 1 adds its nearest neighbors,
				2 the next-nearest (diagonal) ones, and so on up to the lattice dimension. Default is None: 1 (or, for
				simulate_binary, its neighbor_degree).
	max_rate:	method='rejection' only, and required there: a bound on the base rate (before any statistics factor).
				For hops, either a number or a sequence of 2*dim numbers, one per direction of hop_directions(dim).
				Otherwise, either a number or a pair (bound of flips from 0, bound of flips from 1): for
				simulate_binary, the bounds at sites in state 0 and in state 1; for simulate_occupancy, a donation
				reads the first entry and a decay the second. So one flip Rate serves as a binary rate, or as both the
				decay and the donation of a binary occupancy model.

	The simulate functions also accept a plain function (Rate(fun)) or a tuple of the arguments (Rate(*tuple)) in place
	of a Rate, e.g. hop=(bos_diff, 1, 1.).

	"""
	fun: Callable[..., float]
	degree: Optional[int] = None
	max_rate: Optional[Union[float, Sequence[float]]] = None

RateLike = Union[Rate, Callable[..., float], tuple, None]

def _as_rate(value: RateLike, name: str) -> Optional[Rate]:
	r"""The Rate of a move type given as a Rate, a function, a tuple of Rate's arguments, or None (disabled)."""
	if value is None or isinstance(value, Rate):
		rate = value
	elif callable(value):
		rate = Rate(value)
	elif isinstance(value, tuple):
		try:
			rate = Rate(*value)
		except TypeError:
			raise ValueError(f'{name} must be a Rate, a rate function, a tuple (fun, degree, max_rate) of up to 3 '
							 f'entries, or None, not a tuple of {len(value)}') from None
	else:
		raise ValueError(f'{name} must be a Rate, a rate function, a tuple (fun, degree, max_rate), or None, not {value!r}')
	if rate is not None and not callable(rate.fun):
		raise ValueError(f'the rate function of {name} must be callable, not {rate.fun!r}')
	return rate


# ---- rate function parameters ---- #
r"""
The simulate functions take 'params', a dict of parameters of the rate functions. Each rate function receives those of
its parameters that follow its fixed arguments ((lattice, loc), or (lattice, origin, direction) for hops), by name: the
API binds it to the tuple of their values, in the order of its signature (_Bound), and calls it as
fun(lattice, loc, *args). Python code calls a _Bound like the function itself; the compiled loops take the jitted
function and its tuple separately (_unbind), so that a jitted rate function and the loops are compiled once per set of
parameter types, not once per set of values.

"""
class _Bound:
	r"""A rate function bound to the values of its parameters: calling it calls fun(*fixed_args, *args)."""
	__slots__ = ('fun', 'args')

	def __init__(self, fun: Callable[..., float], args: tuple) -> None:
		self.fun, self.args = fun, args

	def __call__(self, *fixed):
		return self.fun(*fixed, *self.args)

	def __repr__(self) -> str:
		return f'<{getattr(self.fun, "__name__", self.fun)!s} with parameters {self.args}>'

def _unbind(f) -> tuple[Any, tuple]:
	r"""The function and the parameter tuple of a rate function (an empty tuple if it is not bound)."""
	return (f.fun, f.args) if isinstance(f, _Bound) else (f, ())

def _bind_params(rates: dict[str, tuple[Optional['Rate'], int]], params: Optional[Mapping[str, Any]]) -> dict[str, Optional['Rate']]:
	r"""
	Binds the rate functions to their parameters in 'params' (see "rate function parameters").

	Parameters
	----------
	rates:	dict
			name -> (Rate or None, number of fixed arguments of its function)
	params:	Mapping or None
			parameter name -> value

	Returns
	-------
	rates:	dict
			name -> the Rate with its function bound (unchanged if it takes none of the parameters), or None

	Raises
	------
	TypeError:	if params is not a mapping with string keys
	ValueError:	if a parameter is not taken by any rate function, or a rate function that takes some of them needs one
				that params does not give

	"""
	if not params:
		return {name: rate for name, (rate, _) in rates.items()}
	if not isinstance(params, Mapping) or not all(isinstance(k, str) for k in params):
		raise TypeError(f'params must be a dict of parameter names to values, not {params!r}')
	used = set()
	out = {}
	for name, (rate, n_fixed) in rates.items():
		if rate is None or isinstance(rate.fun, _Bound):
			out[name] = rate
			continue
		fun = rate.fun
		try:
			signature = inspect.signature(fun.py_func if _is_jitted(fun) else fun)
		except (TypeError, ValueError):		# no signature (e.g. a builtin): no parameters
			out[name] = rate
			continue
		positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
		extra = []
		for p in list(signature.parameters.values())[n_fixed:]:
			if p.kind not in positional:
				break
			extra.append(p)
		taken = [i for i, p in enumerate(extra) if p.name in params]
		if not taken:
			out[name] = rate
			continue
		args = []
		for p in extra[:taken[-1] + 1]:		# up to the last parameter given: the ones after it keep their defaults
			if p.name in params:
				args.append(params[p.name])
				used.add(p.name)
			elif p.default is not inspect.Parameter.empty:
				args.append(p.default)
			else:
				raise ValueError(f'the rate function of {name} takes the parameter {p.name!r}, which params does not '
								 f'give (params: {sorted(params)})')
		out[name] = rate._replace(fun=_Bound(fun, tuple(args)))
	unused = sorted(set(params) - used)
	if unused:
		raise ValueError(f'params {unused} are not parameters of any rate function (their parameters follow the fixed '
						 f'arguments: (lattice, loc), or (lattice, origin, direction) for hops)')
	return out


# ---- lattice geometry ---- #
def _degree_offsets(dim: int, degree: int) -> list[tuple[int, ...]]:
	r"""Offsets of the sites within adjacency degree 'degree' of a site, the site itself included (sorted)."""
	return sorted(o for o in itprod((-1, 0, 1), repeat=dim) if sum(x != 0 for x in o) <= degree)


# ---- compiled engines ---- #
@nb.njit(cache=True)
def _nb_seed(seed):
	np.random.seed(seed)

def _is_jitted(f) -> bool:
	r"""Whether f is a jitted function (or a jitted rate function bound to its parameters)."""
	if isinstance(f, _Bound):
		f = f.fun
	return isinstance(f, nb.core.registry.CPUDispatcher)

@functools.cache
def _row_tuple(dim):
	r"""
	A jitted function (a, i) -> (a[i, 0], ..., a[i, dim - 1]), with the length fixed at compile time: the tuple for dim
	is the tuple for dim - 1 plus one entry. (numba's to_fixed_tuple does the same, but can cost tens of ns per call
	outside the innermost loop; an explicit tuple costs nothing.) The engines pass it to their compiled loops, which
	numba therefore compiles once per dimension.

	"""
	if dim == 1:
		return nb.njit(inline='always')(lambda a, i: (a[i, 0],))
	shorter = _row_tuple(dim - 1)
	last = dim - 1
	@nb.njit(inline='always')
	def row_tuple(a, i):
		return shorter(a, i) + (a[i, last],)
	return row_tuple

@functools.cache
def _unravel_tuple(dim):
	r"""
	A jitted function (i, dims, offset) -> the multi-index of site i of a lattice of shape dims (C order), plus offset
	in every coordinate, as a tuple fixed at compile time (like _row_tuple): one division per axis, instead of a table of
	coordinates.

	"""
	if dim == 1:
		return nb.njit(inline='always')(lambda i, dims, offset: (i + offset,))
	shorter = _unravel_tuple(dim - 1)
	last = dim - 1
	@nb.njit(inline='always')
	def unravel(i, dims, offset):
		q = i//dims[last]
		return shorter(q, dims, offset) + (i - q*dims[last] + offset,)
	return unravel

@nb.njit(cache=True)
def _write_site(ext_flat, i, dims, ext_strides, obc, depth, value, alt, n_alt):
	r"""
	Writes 'value' at site i in the extended array that the rate functions read, and, with periodic boundaries, at
	every ghost copy of the site. The compiled loops call it after each move, for each site whose value changed.

	The extended array ('ext' in the engines) holds the lattice plus extra layers, so that a rate function can read
	the neighbors of any site with loc + 1 and loc - 1 without wrapping indices itself:
	- with obc, the padding: one fixed layer on every side, so a site with coordinates x is stored at x + 1;
	- with periodic boundaries, 'depth' ghost layers at the end of each axis, copies of the opposite edge. Along an
	  axis of length L, positions 0..L-1 are the sites themselves, then come copies of sites 0..depth-1, then copies
	  of sites L-depth..L-1 (ext = lattice[np.r_[0:L, 0:depth, L-depth:L]] along the axis). Reading x + 1 past the
	  last site lands on the copy of site 0, and reading x - 1 = -1 at site 0 is Python's index of the last position,
	  the copy of site L-1. For example, L = 5 and depth = 2 store the sites [0 1 2 3 4 | 0 1 | 3 4].
	  So site x is stored at x, plus L + x if x < depth (a copy at the end), plus x + 2*depth if x >= L - depth (a
	  copy in the last block); when L < 2*depth, both: the occupancy engines (depth 2) allow L = 2 and 3, where e.g. L = 3
	  stores [0 1 2 | 0 1 | 1 2] and site 1 is at 1, 4 and 5. So along each axis a site has 1 to 3 positions (hence
	  alt's 3 columns), and its copies in ext are every combination of its positions along the axes (a corner site of a
	  2D lattice: 2x2).

	Parameters
	----------
	ext_flat:		the extended array, flattened (a view of it: writing here writes ext)
	i:				the site, as its index in the lattice without padding or ghosts, in C order (0 to prod(dims) - 1)
	dims:			int64 array, the shape of that lattice (without padding or ghosts)
	ext_strides:	int64 array, the strides of the extended array, in elements (not bytes)
	obc:			whether the lattice has open boundaries (padding) instead of periodic ones (ghost layers)
	depth:			the number of ghost layers at the end of each axis on each side (1 for the binary engines, which
					read nearest neighbors only, _GHOST_DEPTH = 2 for the occupancy engines); unused with obc
	value:			the new value of the site
	alt, n_alt:		scratch arrays, of shape (dim, 3) and (dim,), allocated once by the caller (so that no call
					allocates): alt[a, :n_alt[a]] receives the positions of the site along axis a

	"""
	dim = len(dims)
	# 1. The positions of the site along each axis. i is split into its coordinates from the last axis to the first
	# (C order: the last coordinate varies fastest).
	q = i
	for a in range(dim - 1, -1, -1):
		L = dims[a]
		x = q % L		# the coordinate of the site along axis a
		q //= L
		if obc:
			alt[a, 0] = x + 1		# after the padding layer; no copies
			n_alt[a] = 1
			continue
		alt[a, 0] = x				# the site itself
		k = 1
		if x < depth:				# within 'depth' of the start: copied after the last site
			alt[a, k] = L + x
			k += 1
		if x >= L - depth:			# within 'depth' of the end: copied in the last block
			alt[a, k] = x + 2*depth
			k += 1
		n_alt[a] = k
	# 2. Write at every combination of those positions: 'combo' counts through them like a mixed-radix number, whose
	# digit for axis a (base n_alt[a]) picks the position along a; f is the flat index of that copy in ext.
	total = 1
	for a in range(dim):
		total *= n_alt[a]
	for combo in range(total):
		r = combo
		f = 0
		for a in range(dim - 1, -1, -1):
			f += alt[a, r % n_alt[a]]*ext_strides[a]
			r //= n_alt[a]
		ext_flat[f] = value

def _python_unravel(dims, offset):
	r"""A Python function i -> the multi-index of site i of a lattice of shape dims (C order), plus offset."""
	if len(dims) == 1:
		return lambda i: (i + offset,)
	if len(dims) == 2:
		L1 = dims[1]
		def unravel2(i):
			a, b = divmod(i, L1)
			return (a + offset, b + offset)
		return unravel2
	if len(dims) == 3:
		L2, L12 = dims[2], dims[1]*dims[2]
		def unravel3(i):
			a, r = divmod(i, L12)
			b, c = divmod(r, L2)
			return (a + offset, b + offset, c + offset)
		return unravel3
	def unravel(i):
		out = []
		for L in reversed(dims):
			i, x = divmod(i, L)
			out.append(x + offset)
		return tuple(reversed(out))
	return unravel

def _python_ravel(dims, offset):
	r"""A Python function loc -> the number of the site at loc (minus offset in every coordinate) of a lattice of shape dims."""
	if len(dims) == 1:
		return lambda loc: loc[0] - offset
	if len(dims) == 2:
		L1, base = dims[1], offset*(dims[1] + 1)
		return lambda loc: loc[0]*L1 + loc[1] - base
	if len(dims) == 3:
		L2, L12 = dims[2], dims[1]*dims[2]
		base = offset*(L12 + L2 + 1)
		def ravel3(loc):
			a, b, c = loc
			return a*L12 + b*L2 + c - base
		return ravel3
	strides = [1]*len(dims)
	for a in range(len(dims) - 2, -1, -1):
		strides[a] = strides[a + 1]*dims[a + 1]
	base = offset*sum(strides)
	return lambda loc: sum(x*s for x, s in zip(loc, strides)) - base

@nb.njit(cache=True)
def _tree_set(tree, P, i, rate):
	node = P + i
	tree[node] = rate
	node >>= 1
	while node:
		tree[node] = tree[2*node] + tree[2*node + 1]
		node >>= 1

@nb.njit(cache=True)
def _tree_build(tree, P):
	for node in range(P - 1, 0, -1):
		tree[node] = tree[2*node] + tree[2*node + 1]

@nb.njit(cache=True)
def _tree_pick(tree, P, n_sites, v):
	r"""The leaf in which v (between 0 and the total) falls, and the remainder of v within it (see _python_generator)."""
	node = 1
	while node < P:
		left = tree[2*node]
		if v < left:
			node = 2*node
		else:
			v -= left
			node = 2*node + 1
	i = node - P
	if i >= n_sites or tree[node] <= 0.:
		i = min(i, n_sites - 1)
		j = i
		while j >= 0 and tree[P + j] <= 0.:
			j -= 1
		if j < 0:
			j = i
			while tree[P + j] <= 0.:
				j += 1
		i = j
		v = 0.5*tree[P + i]
	return i, v
