r"""
Numba versions of get_neighbors and bin_to_spin, for use inside numba-jitted rate functions (both also work from
Python). Neither needs inlining or compiling of its own: both compile into the rate function that calls them, and are
cached with it when it has cache=True.

"""
from itertools import product as itprod
import numba as nb
from numba import types
from numba.core.errors import TypingError
from numba.extending import overload


@nb.njit(cache=True)
def bin_to_spin_numba(i):
	r"""1 if i is odd, -1 if i is even: bin_to_spin, jitted, for jitted rate functions (also callable from Python)."""
	return 1 if i & 1 else -1


def _offsets(dim, degree):
	r"""The offsets of the neighbors of adjacency degree 'degree', in the order of get_neighbors."""
	return [o for o in itprod((-1, 0, 1), repeat=dim) if sum(map(abs, o)) == degree]

def get_neighbors_numba(loc, degree=1):
	r"""
	The multi-indices of the neighbors of loc of adjacency degree 'degree' (as get_neighbors, without wrapping), as a
	tuple of tuples, for use inside numba-jitted rate functions:

		@numba.njit
		def rate(lattice, loc):
			s = 0
			for n in get_neighbors_numba(loc, 1):
				s += lattice[n]
			...

	degree must be a constant (a literal, or a value numba can treat as one): the number of neighbors fixes the length
	of the tuple, which numba needs at compile time. The offsets are written out when the rate function is compiled,
	so the loop costs the same as indexing the neighbors by hand, and allocates nothing. Called from Python, it
	returns the same tuple.

	"""
	return tuple(tuple(x + o for x, o in zip(loc, off)) for off in _offsets(len(loc), degree))

@overload(get_neighbors_numba)
def _get_neighbors_numba_overload(loc, degree=1):
	if not (isinstance(loc, types.BaseTuple) and all(isinstance(t, types.Integer) for t in loc)):
		raise TypingError(f'get_neighbors_numba: loc must be a tuple of integers, not {loc}')
	if isinstance(degree, types.IntegerLiteral):
		value = degree.literal_value
	elif isinstance(degree, (types.Omitted, int)):
		value = degree.value if isinstance(degree, types.Omitted) else degree
	elif isinstance(degree, types.Integer):
		return lambda loc, degree=1: nb.literally(degree)		# ask numba for the value of degree
	else:
		raise TypingError(f'get_neighbors_numba: degree must be an integer, not {degree}')
	dim = len(loc)
	if not 0 <= value <= dim:
		raise TypingError(f'get_neighbors_numba: degree must be between 0 and the dimension of loc ({dim}), not {value}')
	# generated code: unpack loc, return the tuple of neighbors with the offsets written out
	names = [f'x{a}' for a in range(dim)]
	def coord(a, o):
		return names[a] if o == 0 else f'{names[a]} {"+" if o > 0 else "-"} 1'
	rows = ['(' + ', '.join(coord(a, o) for a, o in enumerate(off)) + (',)' if dim == 1 else ')')
			for off in _offsets(dim, value)]
	src = (f'def impl(loc, degree=1):\n'
		   f'\t{", ".join(names)}{"," if dim == 1 else ""} = loc\n'
		   f'\treturn ({", ".join(rows)}{"," if len(rows) == 1 else ""})\n')
	scope = {}
	exec(src, scope)
	return scope['impl']
