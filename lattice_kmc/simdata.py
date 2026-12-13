r"""
The records of simulation runs and databases of them.

SimData holds a run's m(t): the time of every recorded move and the value of m after it (tlist, mlist), the number of
sites n, the simulated time tmax, and how m behaves between points ('step' for a complete record, 'linear' for
compressed data). Runs of the same model are combined with merge_data (n and m add up, so m/n is the ensemble average,
each run read according to its interpolation) and thinned with compress.

Databases are '<name>.simdata.npz' files of runs keyed by their parameters: SimData.add_to_simdata adds a run (merging it
with any run under the same key), and get_data, get_data_set and list_keys read them back (see the archive format notes
for the file layout).

"""
from __future__ import annotations # allows for type-hints to future-defined classes
import numpy as np
import numpy.typing as npt
import bisect as bi
import random as rand
from typing import Any, Iterable, Callable, Union, Optional, Hashable, NamedTuple
from numbers import Number
from collections.abc import Sequence
from pathlib import Path
import os
import tempfile
from collections import namedtuple
import hashlib
import json
import keyword
import re
import struct
import heapq

# default tolerance when comparing parameter floats for equality
rtol = 1e-05
atol = 1e-08
equal_nan = False

# ----- State of open .simdata.npz databases. Every dictionary is indexed by filename. ----- #
# _open_sim_data_streams holds the authoritative set of keys of each open file. Its values are the packed arrays
# (the output of SimData.prepare_for_zip), or None for a key whose SimData was changed and has not been packed since.
# _open_sim_data caches the SimData objects that have been unpacked, and holds the new SimData of every changed key.
_open_paths = {}                # dict[str, Path]: the full path of each open file
_open_key_format = {}           # dict[str, tuple[str, ...]]
_open_info = {}                 # dict[str, Optional[str]]
_open_namedtuple = {}           # dict[str, type]: the namedtuple type used to present each file's keys
_open_sim_data_streams = {}     # dict[str, dict[tuple, Optional[np.ndarray]]]
_open_sim_data = {}             # dict[str, dict[tuple, SimData]]
_open_changed_keys = {}         # dict[str, set[tuple]]: keys whose SimData changed since they were last packed
_open_key_hashes = {}           # dict[str, dict[tuple, bytes]]: md5 digest of each key's packed array
_open_file_hashes = {}          # dict[str, Optional[bytes]]: md5 digest of each file's contents when last loaded or saved


# --------- Archive format (.simdata.npz) ----------
r"""
A SimData database is saved as a single numpy .npz archive with the extension '.simdata.npz'. The archive holds:

'metadata':     a 1-D uint8 array containing UTF-8 encoded JSON text of the form
                {"format": "simdata", "version": 1, "key_format": [...], "info": str or null, "keys": [...]}
'0', '1', ...:  the packed SimData arrays (the output of SimData.prepare_for_zip), where entry 'i' holds the data
                for metadata["keys"][i].

Keys are tuples whose elements are ints, floats, or nested tuples of these. To store them exactly, each int and float
is written to the JSON as a string of one type letter followed by the 16 hex digits of its 64-bit pattern:
    int:    'i' + int64 two's complement bits, e.g.  42  -> "i000000000000002a",  -1 -> "iffffffffffffffff"
    float:  'f' + float64 IEEE 754 bits,     e.g.  1.0 -> "f3ff0000000000000"
Tuples are written as JSON arrays, and are converted back into tuples when read.

The header of each packed SimData array has a format word (see SimData.prepare_for_zip) recording how the data is
interpolated ('step' or 'linear', see SimData).

"""
ARCHIVE_EXTENSION = '.simdata.npz'
_ARCHIVE_FORMAT_NAME = 'simdata'
_ARCHIVE_FORMAT_VERSION = 1
_ARCHIVE_METADATA_ENTRY = 'metadata'

_INTERPOLATIONS = ('step', 'linear')
_STREAM_FORMAT_VERSION = 1      # version of a packed SimData array, in the high 32 bits of its format word
_STREAM_HEADER_WORDS = 5        # count, n, m0, tmax, format word
_STREAM_FLAG_LINEAR = 1         # format word bit: the data is interpolated linearly
_M_STEP_LIMIT = int(np.iinfo(np.int16).max)     # largest step in m that a packed SimData array can store

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_UINT64_MASK = (1 << 64) - 1
_HEX16_PATTERN = re.compile(r'[0-9a-f]{16}')

def _check_packable(tlist: npt.NDArray[np.float64], mlist: npt.NDArray[np.integer]) -> npt.NDArray[np.int64]:
    r"""
    Checks that data can be stored by SimData.prepare_for_zip. This is the single place where the format's limits are
    checked, so any change to them belongs here.

    Raises
    ------
    ValueError: if tlist[0] != 0, or if any step in m does not fit in an int16.

    Returns
    -------
    m_deltas:   numpy.ndarray
                The steps between adjacent m values (np.diff(mlist)), for reuse by the caller

    """
    if len(tlist) > 0 and tlist[0] != 0.:
        raise ValueError(f"prepare_for_zip requires tlist[0] == 0, but tlist[0] == {tlist[0]}.")
    m_deltas = np.diff(mlist)
    i16 = np.iinfo(np.int16)
    if len(m_deltas) > 0 and (m_deltas.min() < i16.min or m_deltas.max() > i16.max):
        raise ValueError(f"prepare_for_zip requires every step in m to fit in an int16 ([{i16.min}, {i16.max}]).")
    return m_deltas

class ArchiveMetadata(NamedTuple):
    r"""
    The decoded contents of the 'metadata' entry of a .simdata.npz archive.

    key_format: tuple[str, ...]
                The ordered names of the elements of each key
    info:       str or None
                A description of the model used to generate the data
    keys:       list[tuple]
                The keys of the archive, where keys[i] is the key of the archive entry named str(i)
    version:    int
                The archive format version (see _ARCHIVE_FORMAT_VERSION)

    """
    key_format: tuple[str, ...]
    info: Optional[str]
    keys: list[tuple]
    version: int = _ARCHIVE_FORMAT_VERSION

def _encode_archive_key(key: int | float | tuple) -> str | list:
    r"""
    Converts a key (or one element of a key) into the exact JSON-compatible form described in the archive format notes.
    bool values are stored as ints, and numpy integer and float scalars are stored as their Python equivalents.

    Raises
    ------
    TypeError:      if the key contains anything other than ints, floats, and (nested) tuples of these
    OverflowError:  if the key contains an int outside the int64 range

    """
    if isinstance(key, tuple):
        return [_encode_archive_key(k) for k in key]
    if isinstance(key, (int, np.integer)):
        key = int(key)
        if not _INT64_MIN <= key <= _INT64_MAX:
            raise OverflowError(f"The key value {key} does not fit in an int64.")
        return 'i' + format(key & _UINT64_MASK, '016x')
    if isinstance(key, (float, np.floating)):
        bits = struct.unpack('<Q', struct.pack('<d', float(key)))[0]
        return 'f' + format(bits, '016x')
    raise TypeError(f"Key values must be ints, floats, or nested tuples of these, but got {key!r} of type {type(key).__name__}.")

def _decode_archive_key(encoded: str | list) -> int | float | tuple:
    r"""
    Inverse of _encode_archive_key.

    Raises
    ------
    ValueError: if 'encoded' is not in the format written by _encode_archive_key

    """
    if isinstance(encoded, list):
        return tuple(_decode_archive_key(e) for e in encoded)
    if isinstance(encoded, str) and len(encoded) == 17 and _HEX16_PATTERN.fullmatch(encoded, 1):
        bits = int(encoded[1:], 16)
        if encoded[0] == 'i':
            return bits - (1 << 64) if bits > _INT64_MAX else bits
        if encoded[0] == 'f':
            return struct.unpack('<d', struct.pack('<Q', bits))[0]
    raise ValueError(f"{encoded!r} is not a valid encoded key value.")

def _encode_archive_metadata(key_format: Sequence[str], info: Optional[str], keys: Sequence[tuple]) -> npt.NDArray[np.uint8]:
    r"""
    Builds the 'metadata' entry of a .simdata.npz archive.

    Parameters
    ----------
    key_format: Sequence[str]
                The ordered names of the elements of each key
    info:       str or None
                A description of the model used to generate the data
    keys:       Sequence[tuple]
                The keys of the archive, in the same order as the archive entries '0', '1', ...

    Returns
    -------
    metadata:   numpy.ndarray[numpy.uint8], 1-D
                UTF-8 encoded JSON text

    Raises
    ------
    TypeError:  if key_format is not a sequence of strings, info is not a string or None, or a key is not a valid key
    ValueError: if a key does not have one element per name in key_format

    """
    key_format = tuple(key_format)
    if not all(isinstance(name, str) for name in key_format):
        raise TypeError(f"key_format must contain only strings, but got {key_format!r}.")
    if info is not None and not isinstance(info, str):
        raise TypeError(f"info must be a string or None, but got {type(info).__name__}.")
    for key in keys:
        if not isinstance(key, tuple) or len(key) != len(key_format):
            raise ValueError(f"The key {key!r} does not match the key_format {key_format!r}.")

    metadata = {
        'format': _ARCHIVE_FORMAT_NAME,
        'version': _ARCHIVE_FORMAT_VERSION,
        'key_format': list(key_format),
        'info': info,
        'keys': [_encode_archive_key(key) for key in keys],
    }
    return np.frombuffer(json.dumps(metadata, ensure_ascii=False).encode('utf-8'), dtype=np.uint8).copy()

def _decode_archive_metadata(metadata: npt.NDArray[np.uint8]) -> ArchiveMetadata:
    r"""
    Inverse of _encode_archive_metadata.

    Raises
    ------
    ValueError: if the metadata is not valid simdata archive metadata, or was written by a newer version of simdata.py

    """
    try:
        d = json.loads(np.asarray(metadata, dtype=np.uint8).tobytes().decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError("The archive metadata is not valid JSON text.") from e

    if not isinstance(d, dict) or d.get('format') != _ARCHIVE_FORMAT_NAME:
        raise ValueError("This archive is not a SimData database (its metadata does not have \"format\": \"simdata\").")
    version = d.get('version')
    if not isinstance(version, int):
        raise ValueError(f"The archive metadata has an invalid version: {version!r}.")
    if version != _ARCHIVE_FORMAT_VERSION:
        raise ValueError(f"This archive uses format version {version}, but this simdata.py reads version {_ARCHIVE_FORMAT_VERSION}.")

    key_format = d.get('key_format')
    info = d.get('info')
    encoded_keys = d.get('keys')
    if not isinstance(key_format, list) or not all(isinstance(name, str) for name in key_format):
        raise ValueError(f"The archive metadata has an invalid key_format: {key_format!r}.")
    if info is not None and not isinstance(info, str):
        raise ValueError(f"The archive metadata has an invalid info entry: {info!r}.")
    if not isinstance(encoded_keys, list):
        raise ValueError("The archive metadata has an invalid keys entry.")

    keys = [_decode_archive_key(k) for k in encoded_keys]
    for key in keys:
        if not isinstance(key, tuple) or len(key) != len(key_format):
            raise ValueError(f"The archive key {key!r} does not match the key_format {tuple(key_format)!r}.")
    return ArchiveMetadata(key_format=tuple(key_format), info=info, keys=keys, version=version)


# --------- Data I/O (.simdata.npz) ----------
r"""
Opening a file reads every packed array into _open_sim_data_streams and closes the file again. A key's SimData object is
only unpacked (into _open_sim_data) the first time it is requested. Functions that change a key's data store the new
SimData object in _open_sim_data and mark the key as changed. Changed keys are packed when the file is saved.

Each key's packed array is hashed when it is loaded or packed. The hash of the whole file is computed from the metadata
and the key hashes, in order. A save is skipped, returning False, when that hash matches the one from the last load or
save, which means the file would be written with exactly the same contents.

"""
def _archive_path(filename: str, path_str: Optional[str] = None) -> Path:
    r"""
    Returns the full path of the database 'filename' in the folder 'path_str' (the current working directory if None).

    """
    return (Path(path_str) if path_str else Path.cwd()).resolve() / (filename + ARCHIVE_EXTENSION)

def _hash_stream(stream: npt.NDArray[np.uint8]) -> bytes:
    r"""
    Returns the md5 digest of a packed SimData array.

    """
    return hashlib.md5(np.ascontiguousarray(stream)).digest()

def _make_key_type(filename: str, key_format: Sequence[str]) -> type:
    r"""
    Returns the namedtuple type used to present the keys of the database 'filename'.

    """
    # name the key type after the file, so printed keys show which model they belong to. namedtuple requires a valid,
    # non-keyword Python identifier, so fall back to a generic name for filenames such as '40x40x40_periodic_Sth=3'.
    typename = filename if filename.isidentifier() and not keyword.iskeyword(filename) else 'SimDataKey'
    return namedtuple(typename, key_format)

def _register_open_file(filename: str, path: Path, key_format: tuple[str, ...], info: Optional[str]) -> None:
    r"""
    Creates the (empty) entries of 'filename' in every dictionary of open file state.

    """
    _open_paths[filename] = path
    _open_key_format[filename] = tuple(key_format)
    _open_info[filename] = info
    _open_namedtuple[filename] = _make_key_type(filename, key_format)
    _open_sim_data_streams[filename] = {}
    _open_sim_data[filename] = {}
    _open_changed_keys[filename] = set()
    _open_key_hashes[filename] = {}
    _open_file_hashes[filename] = None

def _check_open(filename: str) -> None:
    r"""
    Raises a KeyError if 'filename' is not an open database.

    """
    if filename not in _open_paths:
        raise KeyError(f"No database named {filename!r} is open.")

def _open_file(filename: str, path_str: Optional[str] = None) -> None:
    r"""
    Opens the database 'filename' from the folder 'path_str', reading all of its packed arrays into
    _open_sim_data_streams. Does nothing if the database is already open, provided path_str is None or names the
    folder it was opened from.

    Parameters
    ----------
    filename:   str
                The name of the database (without the '.simdata.npz' extension)
    path_str:   str, optional, default is None, which reverts to the current working directory.
                The folder containing the file

    Raises
    ------
    FileNotFoundError:  if the file does not exist
    ValueError:         if a database with the same name is already open from a different folder,
                        or if the file is not a valid SimData database

    """
    if filename in _open_paths:
        if path_str is not None and _open_paths[filename] != _archive_path(filename, path_str):
            raise ValueError(f"A database named {filename!r} is already open from {_open_paths[filename]}. Close it before opening {_archive_path(filename, path_str)}.")
        return
    path = _archive_path(filename, path_str)

    with np.load(path, allow_pickle=False) as archive:
        entries = set(archive.files)
        if _ARCHIVE_METADATA_ENTRY not in entries:
            raise ValueError(f"{path} is not a SimData database (it has no '{_ARCHIVE_METADATA_ENTRY}' entry).")
        metadata = _decode_archive_metadata(archive[_ARCHIVE_METADATA_ENTRY])

        expected = {_ARCHIVE_METADATA_ENTRY} | {str(i) for i in range(len(metadata.keys))}
        if entries != expected:
            raise ValueError(f"The entries of {path} do not match its metadata. Missing: {sorted(expected - entries)}. Unexpected: {sorted(entries - expected)}.")

        streams = {}
        for i, key in enumerate(metadata.keys):
            if key in streams:
                raise ValueError(f"The key {key!r} appears more than once in {path}.")
            stream = archive[str(i)]
            if stream.dtype != np.uint8 or stream.ndim != 2 or stream.shape[0] != 8:
                raise ValueError(f"Entry '{i}' of {path} is not a packed SimData array (expected uint8 of shape (8, N), got {stream.dtype} of shape {stream.shape}).")
            streams[key] = stream

    _register_open_file(filename, path, metadata.key_format, metadata.info)
    _open_sim_data_streams[filename] = streams
    _open_key_hashes[filename] = {key: _hash_stream(stream) for key, stream in streams.items()}
    _open_file_hashes[filename] = _file_state(filename)[0]

def _create_file(filename: str, key_format: Sequence[str], info: Optional[str] = None, path_str: Optional[str] = None) -> None:
    r"""
    Opens a new, empty database 'filename' in the folder 'path_str'. Nothing is written until the database is saved.

    Raises
    ------
    FileExistsError:    if the file already exists
    ValueError:         if a database with the same name is already open

    """
    path = _archive_path(filename, path_str)
    if filename in _open_paths:
        raise ValueError(f"A database named {filename!r} is already open from {_open_paths[filename]}.")
    if path.exists():
        raise FileExistsError(f"{path} already exists.")
    _register_open_file(filename, path, tuple(key_format), info)

def _get_open_sim_data(filename: str, key: tuple) -> SimData:
    r"""
    Returns the SimData object of 'key' in the open database 'filename', unpacking it first if this is its first use.

    Raises
    ------
    KeyError:   if the database is not open, or does not contain 'key'

    """
    _check_open(filename)
    sim_data = _open_sim_data[filename]
    if key not in sim_data:
        sim_data[key] = extract_SimData(_open_sim_data_streams[filename][key])
    return sim_data[key]

def _set_open_sim_data(filename: str, key: tuple, sd: SimData) -> None:
    r"""
    Sets the SimData object of 'key' (new or existing) in the open database 'filename', and marks the key as changed.

    """
    _check_open(filename)
    _open_sim_data[filename][key] = sd
    _open_sim_data_streams[filename][key] = None    # packed again when the file is saved
    _open_key_hashes[filename].pop(key, None)
    _open_changed_keys[filename].add(key)

def _find_open_entries(sd: SimData) -> list[tuple[str, tuple]]:
    r"""
    Returns (filename, key) for every entry of an open database that holds this exact SimData object.

    """
    return [(filename, key) for filename, sim_data in _open_sim_data.items() for key, obj in sim_data.items() if obj is sd]

def _remove_open_key(filename: str, key: tuple) -> None:
    r"""
    Removes 'key' and its data from the open database 'filename'.

    Raises
    ------
    KeyError:   if the database is not open, or does not contain 'key'

    """
    _check_open(filename)
    del _open_sim_data_streams[filename][key]
    _open_sim_data[filename].pop(key, None)
    _open_key_hashes[filename].pop(key, None)
    _open_changed_keys[filename].discard(key)

def _pack_changed_keys(filename: str) -> None:
    r"""
    Packs the SimData object of every changed key of the open database 'filename', updating its packed array and hash.

    """
    changed = _open_changed_keys[filename]
    for key in list(changed):
        stream = _open_sim_data[filename][key].prepare_for_zip()
        _open_sim_data_streams[filename][key] = stream
        _open_key_hashes[filename][key] = _hash_stream(stream)
        changed.discard(key)

def _file_state(filename: str) -> tuple[bytes, npt.NDArray[np.uint8]]:
    r"""
    Returns the hash of the current contents of the open database 'filename', together with its encoded metadata.
    Every key must be packed (see _pack_changed_keys).

    """
    keys = list(_open_sim_data_streams[filename])
    metadata = _encode_archive_metadata(_open_key_format[filename], _open_info[filename], keys)
    h = hashlib.md5(metadata)
    key_hashes = _open_key_hashes[filename]
    for key in keys:
        h.update(key_hashes[key])
    return h.digest(), metadata

def save_data(filename: str) -> bool:
    r"""
    Save an open database, committing any changes to its '.simdata.npz' file. The file is first written to a temporary
    file in the same folder, which then replaces the original, so the original is never left half-written.

    Parameters
    ----------
    filename:   str
                The name of the open database (without the '.simdata.npz' extension)

    Raises
    ------
    KeyError:   if no database named 'filename' is open

    Returns
    -------
    success:    bool
                True if the file was written, False if the file already held exactly this data.

    """
    _check_open(filename)
    _pack_changed_keys(filename)
    new_hash, metadata = _file_state(filename)
    path = _open_paths[filename]
    if new_hash == _open_file_hashes[filename] and path.exists():
        return False

    arrays = {_ARCHIVE_METADATA_ENTRY: metadata}
    for i, stream in enumerate(_open_sim_data_streams[filename].values()):
        arrays[str(i)] = stream
    _atomic_write(path, lambda f: np.savez_compressed(f, **arrays))
    _open_file_hashes[filename] = new_hash  # only record the new hash once the write has succeeded
    return True

def close(filename: str, save: bool = False) -> bool:
    r"""
    Close an open database, freeing all memory associated with it.

    Parameters
    ----------
    filename:   str
                The name of the open database (without the '.simdata.npz' extension)
    save:       bool, default is False
                If True, save the database before closing it. If the save fails, the database stays open.

    Returns
    -------
    success:    bool
                True if the file was written while saving, False otherwise (including if the database was not open).

    """
    if filename not in _open_paths:
        return False
    success = save_data(filename) if save else False
    for state in (_open_paths, _open_key_format, _open_info, _open_namedtuple, _open_sim_data_streams,
                  _open_sim_data, _open_changed_keys, _open_key_hashes, _open_file_hashes):
        del state[filename]
    return success

def close_all(save: bool = False) -> list[str]:
    r"""
    Close all open databases.

    Parameters
    ----------
    save:   bool, default is False
            If True, each database is saved before it is closed.

    Returns
    -------
    flist:  list[str]
            The names of all databases that were closed. A leading asterisk is added if the file was written while saving.

    """
    return ['*'*int(close(filename, save=save)) + filename for filename in list(_open_paths)]

# ----- key lookup ----- #
def convert_to_key(filename: str, d: Sequence | dict = {}, **kwargs) -> tuple:
    r"""
    Take a dict or Sequence matching the key_format of an open database, and convert it to a correctly ordered tuple.

    Parameters
    ----------
    filename:   str
                The name of the open database
    d:          Union[Sequence, dict]
                The key, specified either by name (dict) or in key_format order (Sequence).
    kwargs:     optional keyword arguments
                Any key elements not included in 'd' can be added here as keyword arguments.

    Raises
    ------
    ValueError: if the provided 'd' and 'kwargs' values do not specify every element of the key_format.

    Returns
    -------
    key:        tuple
                The key values in key_format order.

    """
    _check_open(filename)
    fields = _open_key_format[filename]
    if not isinstance(d, dict):
        d = {k: v for k, v in zip(fields, d)}
    d = {**d, **kwargs}
    try:
        return tuple([d[name] for name in fields])
    except KeyError:
        raise ValueError(f"The provided arguments do not match the key_format {fields}.")

def _matching_keys(filename: str, strict: bool = False, **specifiers: Hashable) -> list[tuple]:
    r"""
    Returns the keys of the open database 'filename' that match all specifiers (see get_data_set).

    """
    fields = _open_key_format[filename]
    unknown = [name for name in specifiers if name not in fields]
    if unknown:
        raise ValueError(f"{unknown} are not part of the key_format {fields}.")

    def value_matches(stored, value) -> bool:
        if not same_structure(stored, value):
            return False
        return stored == value or (not strict and recursive_allclose(stored, value, rtol=rtol, atol=atol, equal_nan=equal_nan))

    matches = []
    for key in _open_sim_data_streams[filename]:
        nt = _open_namedtuple[filename](*key)
        match = True
        for name, value in specifiers.items():
            stored = getattr(nt, name)
            if same_structure(stored, value):
                match = value_matches(stored, value)
            elif hasattr(value, '__iter__') or hasattr(value, '__getitem__'):
                match = any(value_matches(stored, v) for v in value)    # 'value' is a collection of allowed values
            else:
                match = False
            if not match:
                break
        if match:
            matches.append(key)
    return matches

def _find_key(filename: str, key: Optional[Sequence | dict], strict: bool, **kwargs) -> tuple:
    r"""
    Returns the key of the open database 'filename' specified by 'key' and 'kwargs' (see get_data).

    Raises
    ------
    KeyError:   if no key matches
    ValueError: if the provided fields do not uniquely specify a single key

    """
    if key is None:
        key = {}
    try:
        full_key = convert_to_key(filename, key, **kwargs)
    except ValueError:
        # not every field was given: accept the key if exactly one entry matches the fields that were given
        if isinstance(key, dict):
            matches = _matching_keys(filename, strict=strict, **{**key, **kwargs})
            if len(matches) == 1:
                return matches[0]
        raise ValueError("The provided fields do not uniquely specify a single entry in the data set.")

    streams = _open_sim_data_streams[filename]
    if full_key in streams:
        return full_key
    if not strict:
        for k in streams:
            if recursive_allclose(k, full_key, rtol=rtol, atol=atol, equal_nan=equal_nan):
                return k
    raise KeyError(full_key)

# ----- reading data ----- #
def get_data(filename: str, key: Optional[Sequence | dict] = None, path_str: Optional[str] = None, strict: bool = False, **kwargs) -> SimData:
    r"""
    Get the data stored in a database under a particular key. Opens the database if it is not already open.

    Parameters
    ----------
    filename:   str
                The name of the database (without the '.simdata.npz' extension)
    key:        Union[Sequence, dict], optional
                The key, specified either by name (dict) or in key_format order (Sequence). If it is a dict (or omitted)
                and does not name every field, the data is returned if exactly one key matches the named fields.
    path_str:   str, optional, default is None, which reverts to the current working directory.
                The folder containing the file. To use the folder of the running script, pass Path(__file__).parent.
    strict:     bool, default is False
                If False, keys whose float values are within numerical tolerance of the requested key are also
                accepted. This can help account for floating point rounding issues.
    **kwargs    additional fields of the desired key

    Raises
    ------
    FileNotFoundError:  if the database does not exist
    KeyError:           if no key matches
    ValueError:         if the provided fields do not uniquely specify a single entry

    Returns
    -------
    sd:     SimData
            The SimData object stored under the key

    """
    _open_file(filename, path_str)
    return _get_open_sim_data(filename, _find_key(filename, key, strict, **kwargs))

def get_data_set(filename: str, path_str: Optional[str] = None, strict: bool = False, **specifiers: Hashable) -> dict[NamedTuple, SimData]:
    r"""
    Get all data in a database whose keys match the given specifiers. Opens the database if it is not already open.

    Parameters
    ----------
    filename:   str
                The name of the database (without the '.simdata.npz' extension)
    path_str:   str, optional, default is None, which reverts to the current working directory.
                The folder containing the file. To use the folder of the running script, pass Path(__file__).parent.
    strict:     bool, default is False
                If False, float values within numerical tolerance of a specifier are also accepted.
    specifiers: Hashable
                Keyword arguments whose names must be drawn from the key_format of this database.
                Each value must either have the same structure as that key field, or be a collection of such values
                (in which case a key matches if its field matches any of them).

    Raises
    ------
    FileNotFoundError:  if the database does not exist
    ValueError:         if a specifier is not part of the key_format

    Returns
    -------
    data_set:   dict[NamedTuple, SimData]
                The matching SimData objects, under their keys (as namedtuples), in database order.

    """
    _open_file(filename, path_str)
    key_type = _open_namedtuple[filename]
    return {key_type(*key): _get_open_sim_data(filename, key) for key in _matching_keys(filename, strict=strict, **specifiers)}

def list_keys(filename: str, path_str: Optional[str] = None) -> list[dict]:
    r"""
    Returns the keys of a database, each as a dictionary from field name to value. Opens the database if needed.

    """
    _open_file(filename, path_str)
    key_type = _open_namedtuple[filename]
    return [key_type(*key)._asdict() for key in _open_sim_data_streams[filename]]

def key_format(filename: str, path_str: Optional[str] = None) -> tuple[str, ...]:
    r"""
    Returns the ordered names of the fields of each key of a database. Opens the database if needed.

    """
    _open_file(filename, path_str)
    return _open_key_format[filename]

def info(filename: str, path_str: Optional[str] = None) -> Optional[str]:
    r"""
    Returns the info string of a database, which describes the model used to generate the data, or None if it has none.
    Opens the database if needed.

    """
    _open_file(filename, path_str)
    return _open_info[filename]

# ----- changing data ----- #
def set_info(filename: str, info_str: Optional[str], path_str: Optional[str] = None, save: bool = True) -> None:
    r"""
    Set the info string of a database, which describes the model used to generate the data.

    Parameters
    ----------
    filename:   str
                The name of the database (without the '.simdata.npz' extension)
    info_str:   str or None
                The new info string
    path_str:   str, optional, default is None, which reverts to the current working directory.
                The folder containing the file
    save:       bool, default is True
                Save the database, committing all changes

    """
    if info_str is not None and not isinstance(info_str, str):
        raise TypeError(f"info_str must be a string or None, but got {type(info_str).__name__}.")
    _open_file(filename, path_str)
    _open_info[filename] = info_str
    if save:
        save_data(filename)

def del_key(filename: str, key: Optional[Sequence | dict] = None, path_str: Optional[str] = None, strict: bool = False, save: bool = True, **kwargs) -> SimData:
    r"""
    Delete and return the data stored in a database under a particular key. The key is found as in get_data.

    Parameters
    ----------
    filename:   str
                The name of the database (without the '.simdata.npz' extension)
    key:        Union[Sequence, dict], optional
                The key, as in get_data
    path_str:   str, optional, default is None, which reverts to the current working directory.
                The folder containing the file
    strict:     bool, default is False
                If False, keys whose float values are within numerical tolerance of the requested key are also accepted.
    save:       bool, default is True
                Save the database, committing all changes
    **kwargs    additional fields of the key

    Raises
    ------
    KeyError:   if no key matches
    ValueError: if the provided fields do not uniquely specify a single entry

    Returns
    -------
    sd:     SimData
            The deleted SimData object

    """
    _open_file(filename, path_str)
    found = _find_key(filename, key, strict, **kwargs)
    sd = _get_open_sim_data(filename, found)
    _remove_open_key(filename, found)
    if save:
        save_data(filename)
    return sd

def sort_keys(filename: str, path_str: Optional[str] = None, save: bool = True) -> list[NamedTuple]:
    r"""
    Sort the keys of a database, so that they are stored (and listed) in sorted order.

    Parameters
    ----------
    filename:   str
                The name of the database (without the '.simdata.npz' extension)
    path_str:   str, optional, default is None, which reverts to the current working directory.
                The folder containing the file
    save:       bool, default is True
                Save the database, committing all changes

    Returns
    -------
    keys:   list[NamedTuple]
            The keys of the database, in their new order

    """
    _open_file(filename, path_str)
    streams = _open_sim_data_streams[filename]
    _open_sim_data_streams[filename] = {key: streams[key] for key in sorted(streams)}
    if save:
        save_data(filename)
    key_type = _open_namedtuple[filename]
    return [key_type(*key) for key in _open_sim_data_streams[filename]]

def add_key_spec(filename: str, key_format: Sequence[str] | str, value: Callable[[NamedTuple], Any], path_str: Optional[str] = None, save: bool = True) -> None:
    r"""
    Add a new field to every key of a database.

    Parameters
    ----------
    filename:   str
                The name of the database (without the '.simdata.npz' extension)
    key_format: Union[Sequence[str], str]
                Either the name of the new field, which is added at the end of the key_format, or the complete new
                key_format, which must be the current key_format with exactly one new name inserted somewhere.
    value:      Callable[NamedTuple, Any]
                A function which, when called on a current key (as a namedtuple), returns the value of the new field.
                Values must be ints, floats, or nested tuples of these.
    path_str:   str, optional, default is None, which reverts to the current working directory.
                The folder containing the file
    save:       bool, default is True
                Save the database, committing all changes

    Raises
    ------
    ValueError: if key_format is not the current key_format with exactly one new name
    TypeError:  if 'value' returns something that cannot be stored in a key

    """
    _open_file(filename, path_str)
    old_format = _open_key_format[filename]
    if isinstance(key_format, str):
        new_format = old_format + (key_format,)
    else:
        new_format = tuple(key_format)
    new_names = [name for name in new_format if name not in old_format]
    if len(new_names) != 1 or len(new_format) != len(old_format) + 1 or tuple(n for n in new_format if n != new_names[0]) != old_format:
        raise ValueError(f"The new key_format must be the current key_format {old_format} with exactly one new name inserted, but got {new_format}.")
    new_name = new_names[0]

    # compute every new key before changing anything, so a failing 'value' leaves the database untouched
    old_type = _open_namedtuple[filename]
    new_type = _make_key_type(filename, new_format)
    renamed = {}
    for key in _open_sim_data_streams[filename]:
        fields = old_type(*key)._asdict()
        fields[new_name] = value(old_type(*key))
        _encode_archive_key(fields[new_name])   # raises a TypeError now, rather than when saving
        renamed[key] = tuple(new_type(**fields))

    _open_sim_data_streams[filename] = {renamed[k]: s for k, s in _open_sim_data_streams[filename].items()}
    _open_sim_data[filename] = {renamed[k]: s for k, s in _open_sim_data[filename].items()}
    _open_key_hashes[filename] = {renamed[k]: h for k, h in _open_key_hashes[filename].items()}
    _open_changed_keys[filename] = {renamed[k] for k in _open_changed_keys[filename]}
    _open_key_format[filename] = new_format
    _open_namedtuple[filename] = new_type
    if save:
        save_data(filename)

# ------- SimData Class -------
class SimData:
    r"""
    Stores data from simulations in a mergeable and immutable way.
    
    Attributes
    ----------
    n:          int, immutable
                the total number of lattice sites in the simulation(s)
    tmax:       float, immutable
                the largest time to be included in the data
    tlist:      numpy.ndarray[float] (read-only), immutable
                the list of time values of the data
    mlist:      numpy.ndarray[int] (read-only), immutable
                the list of output values of the data
    interpolation:  'step' or 'linear', immutable
                How m behaves between data points. 'step' (the default): m holds its value until the next point, which
                is exact for a complete record of a simulation (a point after every flip). 'linear': m changes linearly
                between points, the best estimate for compressed data, whose points are a subset of the flips (see
                compress). merge_data evaluates each run accordingly.
    finlattice: np.ndarray
                the state of the lattice and the end of the run

    """
    def __init__(self, n: int, tmax: float, tlist: Iterable[float], mlist: Iterable[int], interpolation: str = 'step') -> None:
        if interpolation not in _INTERPOLATIONS:
            raise ValueError(f"interpolation must be 'step' or 'linear', not {interpolation!r}")
        self._n: int = n
        self._tmax: float = tmax
        self._tlist: np.ndarray[np.float64] = np.asarray(tlist, dtype=np.float64)
        self._mlist: np.ndarray[np.int_] = np.asarray(mlist, dtype=np.int_)
        self._tlist.setflags(write=False)
        self._mlist.setflags(write=False)
        self._interpolation: str = interpolation

    @property
    def n(self) -> int:
        return self._n

    @property
    def tmax(self) -> float:
        return self._tmax
    
    @property
    def tlist(self) -> 'np.ndarray[np.float64]':
        return self._tlist

    @property
    def mlist(self) -> 'np.ndarray[np.int_]':
        return self._mlist

    @property
    def interpolation(self) -> str:
        return self._interpolation

    def get_plot_lists(self, t_min: float = -np.inf, t_max: float = np.inf, invert: bool = False) -> tuple['np.ndarray[np.float64]', 'np.ndarray[np.float64]']:
        r"""
        Generates two numpy.ndarrays corresponding to the t and m values that would be plotted. The data is trimmed to a custom range.

        Parameters
        ----------
        t_min : float, optional, default is -np.inf
                The value to trim data to on the left-hand side. If less than the smallest time value, the smallest time value is used.
        t_max : float, optional, default is np.inf
                The value to trim data to on the right-hand side. If greater than the final time value, the final time value is used.
        invert: bool, optional, default is False
                If True, the m data is multiplied by -1.

        Returns
        -------
        tplotlist:  numpy.ndarray[numpy.float_]
                    The list of time values to plot
        mplotlist:  numpy.ndarray[numpy.float_]
                    The list of m values to plot

        """
        t_max = min(t_max, self._tmax)
        t_min = max(t_min, 0)
        # the points strictly inside (t_min, t_max), plus m at t_min and t_max on the straight line between points (the
        # reading of the plot itself; past the last point, m holds its value until tmax)
        i_min = bi.bisect_right(self._tlist, t_min)
        i_max = bi.bisect_left(self._tlist, t_max)
        tplotlist = np.concatenate(([t_min], self._tlist[i_min:i_max], [t_max]))
        ends = np.interp([t_min, t_max], self._tlist, self._mlist)
        mplotlist = np.concatenate(([ends[0]], self._mlist[i_min:i_max], [ends[1]]))/self._n
        if invert:
            mplotlist = -mplotlist

        return tplotlist, mplotlist
    
    def plot_to_fig(self, figure = None, t_min: float = -np.inf, t_max: float = np.inf, label: str = None, invert: bool = False, **kwargs) -> None:
        r"""
        Plots the data stored in this instance of SimData to the figure 'pyplot.figure(figure)', or else the current figure.
        Returns the current figure to its value before the function was called, if at least one figure existed.

        Parameters
        ----------
        figure: pyplot Figure object, int, or str, optional
                The fignum or Figure object to plot data to. If left blank, data is plotted on the current figure.
        t_min : float, optional, default is -np.inf
                The value to trim data to on the left-hand side. If less than the smallest time value, the smallest time value is used.
        t_max : float, optional, default is np.inf
                The value to trim data to on the right-hand side. If greater than the final time value, the final time value is used.
        label : str, optional
                The label to display on a legend for this data series, should one be included on the final plot.
                If left blank, the default is to show the initial filling factor 'f', to two decimal places.
        invert: bool, optional, default is False
                If True, the m data is multiplied by -1.
        kwargs: Additional keyword arguments are passed directly to the matplotlib.pyplot.plot function.

        """
        tplotlist, mplotlist = self.get_plot_lists(t_min=t_min, t_max=t_max, invert=invert)
        # tplotlist, mplotlist = compress(*self.get_plot_lists(t_min=t_min, t_max=t_max, invert=invert), xres=0.1, yres=0.1, rel_res=True)

        # if not label:
        #     label = 'f = {:.2f}'.format(float(self.f))

        import matplotlib.pyplot as plt     # imported here, so the package does not need matplotlib unless it plots
        current_fig = None if not plt.get_fignums() else plt.gcf() # record the current figure to return to after the method is complete
        # newFigure = False
        # set newFigure, and switch to the specified figure (if specified)
        if figure:
            # if type(figure) is plt.Figure and not plt.fignum_exists(figure.number):
            #     newFigure = True
            # elif not plt.fignum_exists(figure):
            #     newFigure = True
            plt.figure(figure)

        # plot data
        plt.plot(tplotlist, mplotlist, label=label, **kwargs)

        # reset the current figure
        if current_fig:
            plt.figure(current_fig)
        return

    def add_to_simdata(self, filename: str, key: Sequence | dict, path_str: Optional[str] = None, key_format: Optional[Sequence[str]] = None, strict: bool = False, save: bool = True) -> NamedTuple:
        r"""
        Add this SimData object to a '.simdata.npz' database, merging it with the data already stored under the same key
        (see merge_data). Creates the database if it does not exist.

        Parameters
        ----------
        filename:   str
                    The name of the database (without the '.simdata.npz' extension)
        key:        Union[Sequence, dict]
                    The key to store the data under, specified either by name (dict) or in key_format order (Sequence).
                    Key values must be ints, floats, or nested tuples of these.
        path_str:   str, optional, default is None, which reverts to the current working directory.
                    The folder containing the file. To use the folder of the running script, pass Path(__file__).parent.
        key_format: Sequence[str], optional
                    The ordered names of the fields of each key. Only used when creating a new database, which needs
                    either this argument or a dict 'key' (whose order then sets the key_format).
        strict:     bool, default is False
                    If False, an existing key whose float values are within numerical tolerance of 'key' counts as the
                    same key, and the data is merged into it. This can help account for floating point rounding issues.
        save:       bool, default is True
                    Save the database, committing all changes

        Raises
        ------
        ValueError: if a new database has no key_format, if 'key' does not match the key_format
        TypeError:  if 'key' contains values that cannot be stored

        Returns
        -------
        key:        NamedTuple
                    The key under which the data was stored

        """
        try:
            _open_file(filename, path_str)
            create = False
            fields = _open_key_format[filename]
        except FileNotFoundError:
            create = True
            if key_format is None:
                if not isinstance(key, dict):
                    raise ValueError("A 'key_format' must be provided when creating a new database. This can be done by either explicitly naming a 'key_format' or by passing a dictionary as the 'key'.")
                key_format = tuple(key.keys())
            fields = tuple(key_format)

        # check the key before creating anything, so a bad key never leaves a half-made database open
        if isinstance(key, dict):
            if set(key) != set(fields):
                raise ValueError(f"The key {key} does not match the key_format {fields}.")
            new_key = tuple(key[name] for name in fields)
        else:
            new_key = tuple(key)
            if len(new_key) != len(fields):
                raise ValueError(f"The key {new_key} does not match the key_format {fields}.")
        _encode_archive_key(new_key)    # raises a TypeError now, rather than when saving
        if create:
            _create_file(filename, fields, path_str=path_str)

        streams = _open_sim_data_streams[filename]
        target = new_key if new_key in streams else None
        if target is None and not strict:
            target = next((k for k in streams if recursive_allclose(k, new_key, rtol=rtol, atol=atol, equal_nan=equal_nan)), None)

        if target is None:
            _set_open_sim_data(filename, new_key, self)
            target = new_key
        else:
            _set_open_sim_data(filename, target, merge_data(_get_open_sim_data(filename, target), self))

        if save:
            save_data(filename)
        return _open_namedtuple[filename](*target)

    def compress(self, points_goal: int = 0, tres: float = float('inf'), mres: float = float('inf'), rel_res: bool = False, inplace: bool = False) -> SimData:
        r"""
        Creates a copy of this SimData object with fewer data points (a subset of them), interpolated linearly between
        them. The points are chosen by the module-level compress (an RDP algorithm in which only deviations in m count):
        first until the compressed curve is within mres of every data point and its points are at most tres apart in
        t, then, if points_goal is more than that took, one at a time where the deviation is largest, up to points_goal.
        The user must specify at least one of points_goal, tres, or mres.
        The compressed data keeps the original n and tmax, and is interpolated linearly (see interpolation): its points
        are exact values of m, but between them, a straight line is the best estimate.

        A packed SimData array (as saved in a '.simdata.npz' database) stores steps in m of at most 32767, so the
        compressed data never has larger steps: segments with larger steps are split as well (which can add points
        beyond points_goal).

        If inplace = True, this object's data is replaced by the compressed data instead. If this object is stored in an
        open database (e.g. it was returned by get_data), the database entry now holds the compressed data and is marked
        as changed, so the next save_data writes it. It is not saved automatically.

        Parameters
        ----------
        points_goal:    int, default 0
                        The number of points to keep, once tres and mres are satisfied (if they need fewer). Fewer are
                        kept if the compressed curve passes through every data point with fewer.
        tres:           float, default float('inf')
                        Maximum step in t between adjacent kept points, wherever possible (a gap between adjacent data
                        points cannot be split)
        mres:           float, default float('inf')
                        Maximum deviation in m of the data points from the compressed curve
        rel_res:        bool, default False
                        If true, tres and mres are interpreted as fractions of the t and m ranges of the data (the final
                        time, and max(m) - min(m)).
        inplace:        bool, default is False
                        Replace this object's data with the compressed data (see above), and return this object.

        Raises
        ------
        ValueError: if none of points_goal, tres, or mres is specified; if the data itself has a step in m of more than
                    32767 (so the result cannot be stored); or if inplace is True, this object is stored in an open
                    database, and the compressed data cannot be stored in the file format (see prepare_for_zip). In
                    that case nothing is changed.

        Returns
        -------
        sd:     SimData
                The compressed SimData object (this object, if inplace is True)

        """
        if points_goal == 0 and tres == float('inf') and mres == float('inf'):
            raise ValueError("At least one of the following must be specified: (1) points_goal, (2) tres, or (3) mres.")
        if len(self._mlist) > 1 and int(np.max(np.abs(np.diff(self._mlist)))) > _M_STEP_LIMIT:
            raise ValueError(f'the data has a step in m of more than {_M_STEP_LIMIT}, which cannot be stored')
        new_tlist, new_mlist = compress(self._tlist, self._mlist, points_goal=points_goal, xres=tres, yres=mres,
                                        rel_res=rel_res, max_ystep=_M_STEP_LIMIT)
        compressed = SimData(n=self._n, tmax=self._tmax, tlist=new_tlist, mlist=new_mlist, interpolation='linear')
        if not inplace:
            return compressed

        # check before changing anything, so data that cannot be stored leaves this object and its databases untouched.
        # packing itself is left to save_data, like any other change.
        entries = _find_open_entries(self)
        if entries:
            _check_packable(compressed._tlist, compressed._mlist)
        self._tlist = compressed._tlist     # already read-only
        self._mlist = compressed._mlist
        self._interpolation = 'linear'
        for filename, key in entries:
            _set_open_sim_data(filename, key, self)
        return self

    def prepare_for_zip(self) -> np.ndarray[tuple[int, int], np.dtype[np.uint8]]:
        r"""
        Packs all data of the SimData object into a byte-shuffled uint8 array which is ideal for compressing for storage
        (e.g. with numpy.savez_compressed). Use 'extract_SimData' to recover the SimData object.

        The data is first packed into a single uint64 array, 'uint64_stream', with the following format:
        uint64_stream[0]:           count (equivalent to len(self._tlist) - 1)
        uint64_stream[1]:           n
        uint64_stream[2]:           initial m value at t=0 (an int64 stored bit-for-bit, so negative values are allowed).
        uint64_stream[3]:           tmax
        uint64_stream[4]:           format word: _STREAM_FORMAT_VERSION in the high 32 bits, flags in the low 32 bits
                                    (_STREAM_FLAG_LINEAR if interpolation is 'linear')
        uint64_stream[5:5+count]:   deltas between adjacent uint64 views of the t values
        uint64_stream[5+count:]:    int16-packed deltas between adjacent m values padded with 0s at the end to fill the 64-bit block.

        The t value at index 0 is not stored, and is assumed to be 0.

        'uint64_stream' is then byte-shuffled (see '_byte_shuffle'), so that byte k of every uint64 element is stored
        contiguously. This is lossless, and lets the compressor exploit the near-constant high bytes of the deltas.

        Returns
        -------
        shuffled_stream:    numpy.ndarray[numpy.uint8], shape (8, len(uint64_stream))
                            The byte-shuffled uint64_stream

        Raises
        ------
        ValueError: if tlist[0] != 0, or if any step in m does not fit in an int16.

        """
        count = len(self._mlist) - 1
        m_deltas = _check_packable(self._tlist, self._mlist)

        num_u64_blocks_required = (count + 3) // 4
        h = _STREAM_HEADER_WORDS
        uint64_stream = np.empty(h + count + num_u64_blocks_required, dtype = np.uint64)

        uint64_stream[0] = np.uint64(count)
        uint64_stream[1] = np.uint64(self._n)
        uint64_stream[2:3].view(np.int64)[0] = self._mlist[0]
        uint64_stream[3] = np.array(self._tmax, dtype=np.float64).view(np.uint64)
        flags = _STREAM_FLAG_LINEAR if self.interpolation == 'linear' else 0
        uint64_stream[4] = np.uint64((_STREAM_FORMAT_VERSION << 32) | flags)

        tlist_view = self._tlist.view(np.uint64)
        np.subtract(tlist_view[1:], tlist_view[:-1], out = uint64_stream[h:h + count])

        # slice from the front rather than with [-num_u64_blocks_required:], since [-0:] would select the whole array when count == 0
        int16_view = uint64_stream[h + count:h + count + num_u64_blocks_required].view(np.int16)
        int16_view[:] = 0
        int16_view[:count] = m_deltas

        return _byte_shuffle(uint64_stream)

    def __deepcopy__(self) -> SimData:
        return SimData(n=self._n, tmax=self._tmax, tlist=(self._tlist).copy(), mlist=(self._mlist).copy(),
                       interpolation=self.interpolation)

    def __len__(self) -> int:
        return len(self._tlist)

    def __str__(self) -> str:
        return "<SimData: n=" + str(self._n) + ", "+ str(len(self._tlist)) + " points, tmax=" + f"{self._tmax:#.4g}" + ">"

# ----- SimData functions -----
def extract_SimData(shuffled_stream: npt.NDArray[np.uint8]) -> SimData:
    r"""
    Inverse of SimData.prepare_for_zip. Recovers a SimData object from its byte-shuffled packed form.

    Parameters
    ----------
    shuffled_stream:    numpy.ndarray[numpy.uint8], shape (8, N)
                        The output of SimData.prepare_for_zip

    Returns
    -------
    sd:     SimData
            The unpacked SimData object

    """
    uint64_stream = _byte_unshuffle(shuffled_stream, np.uint64)
    count = int(uint64_stream[0])
    num_u64_blocks = (count + 3) // 4

    h = _STREAM_HEADER_WORDS
    if len(uint64_stream) != h + count + num_u64_blocks:
        raise ValueError(f'packed SimData array of {len(uint64_stream)} words does not match its count ({count})')
    word = int(uint64_stream[4])
    if word >> 32 != _STREAM_FORMAT_VERSION:
        raise ValueError(f'unknown packed SimData format version {word >> 32}')
    interpolation = 'linear' if word & _STREAM_FLAG_LINEAR else 'step'

    n = int(uint64_stream[1])
    tmax = uint64_stream[3].view(np.dtype(np.float64)).item()

    tlist = np.empty(count + 1, np.float64)
    tlist[0] = 0.
    t_view = tlist[1:].view(np.uint64)
    t_view[:] = np.cumsum(uint64_stream[h:h + count])

    mlist = np.empty(count + 1, np.int64)
    mlist[0] = 0
    mlist[1:] = np.cumsum(uint64_stream[h + count:h + count + num_u64_blocks].view(np.int16)[:count], dtype=np.int64)
    mlist += uint64_stream[2:3].view(np.int64)[0]  # read back as int64; adding a uint64 to int64 promotes to float64 in numpy 2

    return SimData(n, tmax, tlist, mlist, interpolation=interpolation)


def plot_data_set(data_set: dict[tuple, SimData] | str, figure = None, t_min: float = -np.inf, t_max: float = np.inf, label_func: Optional[Callable[NamedTuple, str]] = None, invert: bool = False, legend: bool = True, **kwargs) -> None:
    r"""
    Plot all SimData objects from a data set, with the same features as SimData.plot_to_fig.
    If no label function is provided, a default which only includes parameters that vary is used.

    """
    import matplotlib.pyplot as plt     # imported here, so the package does not need matplotlib unless it plots
    if type(data_set) is str:
        data_set = get_data_set(data_set)

    if len(data_set) == 0:
        return
    if not label_func:
        params_list = list(map(lambda key: tuple(key), data_set.keys()))
        params0 = list(params_list[0])
        for params in params_list[1:]:
            params0 = tuple(map(lambda p, p0: p0 if recursive_allclose(p, p0, rtol=rtol, atol=atol, equal_nan=equal_nan) else float('nan'), params, params0))
        unique_nlist = [n for n, p in zip(list(data_set.keys())[0]._asdict().keys(), params0) if type(p) is float and np.isnan(p)]
        label_func = lambda key: ', '.join([n + '={:.2f}'.format(float(getattr(key, n)))  for n in unique_nlist])
    for key, sd in sorted(data_set.items()):
        sd.plot_to_fig(figure = figure, t_min = t_min, t_max = t_max, label = label_func(key), invert = invert, **kwargs)
    if legend:
        if figure:
            current_fig = plt.gcf()
            plt.figure(figure)
            plt.legend()
            plt.figure(current_fig)
        else:
            plt.legend()
    return

def merge_data(*runs: SimData, strict: bool = False) -> SimData:
    r"""
    Merges the data from multiple SimData objects into a single SimData object, truncating the data to match the smallest common time interval.
    The merged n and m are the sums of those of the runs (so m/n is their average), at every time point of any run.

    Each run is evaluated according to its interpolation: 'step' runs hold their value between points (exact for a
    complete record), 'linear' runs (compressed data) are interpolated linearly. If every run is 'step', so is the
    result, and it is exact. Otherwise the result is 'linear', with m rounded to integers: its time points include every
    point of every run, so reading it linearly misplaces at most one flip of the 'step' runs within any one interval.

    Merging adds up the steps of the runs between adjacent time points, so merged compressed runs can have steps in m
    up to the sum of their individual steps. Where a step of a 'linear' result is larger than a packed SimData array
    can store (32767), points are added with m spread evenly between its ends (one at the midpoint, for a step of up to
    twice the limit), each at its time on the straight line, so the result can always be stored. This changes nothing
    about its linear reading but the rounding of m to integers. (A step over no time gives added points at that time.)
    A 'step' result can only have such a step if a run has one; it is split the same way, all at the time of the step,
    which is exact for step data.

    A 'step' result keeps every step of every run as its own point: where runs have points at the same time, the
    result has one point per (nonzero) step there, all at that time, in the order of the runs. So complete records
    merge into a complete record, with steps of exactly +-1, even when flips of different runs coincide (tlist then
    repeats that time; the value at it is the last, after every step). A time at which no run's m changes is kept
    once. Every run must start at the same time (t = 0 for simulation output).

    Parameters
    ----------
    runs :  Iterable
            The SimData objects to combine
    quiet:  bool, optional, default is True
            Whether to suppress warnings. When False, merge data will sometimes trigger a warning when merging data with different initial filling factors.
    
    Returns
    -------
    sd : SimData object with the merged data from runs

    """
    runs = [run for run in runs if run is not None]
    merged_n = sum([sd.n for sd in runs])

    merged_tmax = min([sd.tmax for sd in runs])
    if all(sd.interpolation == 'step' for sd in runs):
        merged_t, merged_m = _merge_steps(runs, merged_tmax)
        return SimData(n = merged_n, tmax = merged_tmax, tlist = merged_t, mlist = merged_m)
    merged_t = np.unique(np.concatenate(list(map(lambda sd: sd.tlist, runs))))
    merged_t = np.append(merged_t[:bi.bisect_left(merged_t, merged_tmax)], merged_tmax)
    merged_m = np.zeros(len(merged_t), dtype=np.float64)
    for sd in runs:
        if sd.interpolation == 'linear':
            merged_m += np.interp(merged_t, sd._tlist, sd._mlist)
        else:
            merged_m += zero_order_hold(merged_t, sd._tlist, sd._mlist)
    merged_t, merged_m = _split_large_steps(merged_t, np.rint(merged_m).astype(np.int64))
    return SimData(n = merged_n, tmax = merged_tmax, tlist = merged_t, mlist = merged_m, interpolation = 'linear')


def _merge_steps(runs: list[SimData], tmax: float) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    r"""
    Merges 'step' runs (see merge_data): every step of every run up to tmax becomes its own point, in time order (and
    in the order of the runs, at equal times). A time with only zero steps is kept once. The result ends at tmax.

    """
    t0 = runs[0]._tlist[0]
    if any(sd._tlist[0] != t0 for sd in runs):
        raise ValueError(f'step runs to merge must start at the same time, not at {[float(sd._tlist[0]) for sd in runs]}')
    times = np.concatenate([sd._tlist[1:bi.bisect_right(sd._tlist, tmax)] for sd in runs])
    steps = np.concatenate([np.diff(sd._mlist[:bi.bisect_right(sd._tlist, tmax)]) for sd in runs]).astype(np.int64)
    order = np.argsort(times, kind='stable')                    # stable: runs keep their order at equal times
    times, steps = times[order], steps[order]
    if len(times):
        starts = np.flatnonzero(np.r_[True, times[1:] != times[:-1]])           # first event of each distinct time
        nonzero_at_time = np.add.reduceat((steps != 0).astype(np.int64), starts)
        group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(times)]))
        first = np.zeros(len(times), dtype=bool)
        first[starts] = True
        keep = (steps != 0) | (first & (nonzero_at_time[group] == 0))
        times, steps = times[keep], steps[keep]
    if len(times) == 0 or times[-1] < tmax:
        times, steps = np.append(times, tmax), np.append(steps, 0)
    t = np.empty(len(times) + 1, np.float64)
    m = np.empty(len(times) + 1, np.int64)
    t[0], t[1:] = t0, times
    m[0] = sum(int(sd._mlist[0]) for sd in runs)
    m[1:] = m[0] + np.cumsum(steps)
    return _split_large_steps(t, m, instantaneous=True)     # only a run with a step over the storage limit has any


def _split_large_steps(t: npt.NDArray[np.float64], m: npt.NDArray[np.int64], instantaneous: bool = False) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    r"""
    Splits every step in m larger than _M_STEP_LIMIT into the fewest parts that fit (parts = ceil(|step| /
    _M_STEP_LIMIT)), adding points with m spread evenly between the step's ends (rounded to integers, so every
    resulting step is at most ceil(|step| / parts) <= _M_STEP_LIMIT). The m values are chosen first, then the time of
    each added point:
    instantaneous=False (linear data): on the straight line between the step's ends, so a step over a time interval of
    zero (or too short to resolve in float64) gives added points that share its time.
    instantaneous=True (step data, where a step happens at once at the time of its second point): at that time.

    """
    if len(m) < 2:
        return t, m
    steps = np.diff(m)
    parts = np.maximum(1, -(-np.abs(steps) // _M_STEP_LIMIT))
    if np.all(parts == 1):
        return t, m
    interval = np.repeat(np.arange(len(steps)), parts)                     # the interval of each new point after t[0]
    j = np.arange(len(interval)) - np.repeat(np.cumsum(parts) - parts, parts) + 1     # 1 .. parts within it
    p = parts[interval]
    d = steps[interval]
    new_m = np.empty(len(interval) + 1, np.int64)
    new_m[0] = m[0]
    new_m[1:] = m[interval] + (d*j + p//2)//p                               # evenly spread, rounded; exact at j == p
    new_t = np.empty(len(interval) + 1, np.float64)
    new_t[0] = t[0]
    t_end = t[interval + 1]
    if instantaneous:
        new_t[1:] = t_end
    else:
        t_start = t[interval]
        fraction = (new_m[1:] - m[interval])/np.where(d == 0, 1, d)       # position of each m along its step
        new_t[1:] = np.where(j == p, t_end, np.minimum(t_start + (t_end - t_start)*fraction, t_end))
    return new_t, new_m


# ----- UTILITY FUNCTIONS -----
def _atomic_write(path: Path, write_fn: Callable[[Any], Any]) -> None:
    r"""
    Writes a file so that it is never left half-written. The contents are first written to a temporary file in the
    same folder, flushed to disk, and only then moved over 'path' in a single step (os.replace). If anything fails
    or is interrupted before that step, the temporary file is removed and any existing file at 'path' is untouched.

    Parameters
    ----------
    path:       pathlib.Path
                The final location of the file
    write_fn:   Callable[[binary file object], Any]
                Called once with the open temporary file. It should write the full contents of the file.

    """
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name + '.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as f:
            write_fn(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.remove(tmp_name)
        except OSError:
            pass
        raise

def _byte_shuffle(a: npt.NDArray) -> npt.NDArray[np.uint8]:
    r"""
    Reorders the bytes of a 1-D numeric array so that byte k of every element is stored contiguously.
    Byte-oriented compressors (such as zlib, used by numpy.savez_compressed) cannot exploit bytes that are nearly
    constant across elements when those bytes are interleaved with noisy ones. After shuffling, such bytes form
    long runs that compress well. The bytes are always laid out in little-endian order, regardless of platform.

    Parameters
    ----------
    a:      1-D numpy.ndarray with a fixed-size numeric dtype

    Returns
    -------
    b:      numpy.ndarray[numpy.uint8], shape (a.itemsize, len(a))
            Row k contains byte k (least significant first) of every element of 'a'.

    """
    a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder('<'))
    return np.ascontiguousarray(a.view(np.uint8).reshape(-1, a.itemsize).T)

def _byte_unshuffle(b: npt.NDArray[np.uint8], dtype: npt.DTypeLike) -> npt.NDArray:
    r"""
    Inverse of _byte_shuffle.

    Parameters
    ----------
    b:      numpy.ndarray[numpy.uint8], shape (itemsize, N)
            The output of _byte_shuffle
    dtype:  numpy dtype
            The dtype of the original array. Its itemsize must equal b.shape[0].

    Returns
    -------
    a:      1-D numpy.ndarray of the given dtype (in native byte order), of length N

    """
    dtype = np.dtype(dtype)
    b = np.asarray(b, dtype=np.uint8)
    if b.ndim != 2 or b.shape[0] != dtype.itemsize:
        raise ValueError(f"Expected a uint8 array of shape ({dtype.itemsize}, N), but got shape {b.shape}.")
    a = np.ascontiguousarray(b.T).view(dtype.newbyteorder('<')).ravel()
    return a.astype(dtype, copy=False)

def recursive_allclose(a, b, rtol: float = 1e-05, atol: float = 1e-08, equal_nan: bool = False) -> bool:
    r"""
    Robust version of numpy.allclose which can work on nested Iterables which cannot be cast to a numpy.ndarray. If 'a' and 'b' have different shapes, returns False.
    The arguments are the same as that of numpy.allclose, except that 'a' and 'b' need not be castable to numpy.ndarray.
    recursive_allclose recursively walks through the structure of both 'a' and 'b', checking elementwise for equality within the specified tolerance.
	
	Parameters
	----------
	a, b:   Any
            The nested lists or objects to compare.
    rtol:   float
            The relative tolerance parameter (see Notes of numpy.allclose).
    atol:   float
            The absolute tolerance parameter (see Notes of numpy.allclose).
    equal_nan:  bool
            Whether to compare NaN's as equal. If True, NaN's in 'a' will be considered equal to NaN's in 'b' in the output array.

    """
    try:
        it = zip(iter(a), iter(b), strict=True)
    except TypeError:
        return np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)
    try:
        for i, j in zip(iter(a), iter(b), strict=True):
            if not recursive_allclose(i, j, rtol=rtol, atol=atol, equal_nan=equal_nan):
                return False
    except ValueError:
        return False
    return True

def same_structure(a, b, strict_numtype: bool = False):
    r"""
    Check whether 'a' and 'b' have the same nested structure, with matching data types (all numbers are taken to match) for each non-iterable within the nested lists (i.e. for each leaf in the tree).
    
    Parameters
    ----------
    a, b:   Any
            the nested lists or objects to compare
    strict_numtype:    bool, optional, default is False
            If False, all numbers are considered the same type. If True, number types are compared explicitly.

    Returns
    -------
    same_structure: bool
                    True if the nested shapes of 'a' and 'b' are an exact match, False otherwise

    """
    try:
        it = zip(iter(a), iter(b), strict=True)
    except TypeError:
        if not strict_numtype and isinstance(a, Number) and isinstance(b, Number):
            return True
        return type(a) is type(b)
    try:
        for i, j in it:
            if not same_structure(i, j):
                return False
    except ValueError:
        return False
    return True

def zero_order_hold(x, xp, yp, left=np.nan):
    r"""
    Interpolates a function by holding at the most recent value.

    Parameters
    ----------
    x : array_like
        The x-coordinates at which to evaluate the interpolated values.
    xp: 1-D sequence of floats
        The x-coordinates of the data points, must be increasing.
    yp: 1-D sequence of float or complex
        The y-coordinates of the data points, same length as xp.
    left: int or float, optional, default is np.nan
        Value to use for any value less that all points in xp

    Returns
    -------
    y : float or complex (corresponding to yp) or ndarray
        The interpolated values, same shape as x.

    Notes
    -----
    #.  Written by DStauffman in July 2020.

    """
    x = np.asanyarray(x)
    xp = np.asanyarray(xp)
    yp = np.asanyarray(yp)
    xmin = xp[0]
    ix = np.searchsorted(xp, x, side='right') - 1
    return np.where(x < xmin, left, yp[ix])

def _rdp_worst(x, y, a, b) -> tuple[float, Optional[int]]:
    r"""
    The worst point of the segment between kept points a < b (see compress): (its error, its index), or (0., None) if
    the segment has no interior points. Ties go to the point nearest the segment's center.
    """
    if b - a < 2:
        return 0., None
    xi, yi = x[a+1:b], y[a+1:b]
    dx = x[b] - x[a]
    if dx > 0:
        err = np.abs(yi - (y[a] + (y[b] - y[a])*((xi - x[a])/dx)))
    else:       # simultaneous points: the line between them is vertical, and covers the y values between its ends
        lo, hi = min(y[a], y[b]), max(y[a], y[b])
        err = np.maximum(np.maximum(lo - yi, yi - hi), 0.)
    e = err.max()
    ties = np.flatnonzero(err == e)
    k = ties[np.argmin(np.abs(ties - (b - a - 2)/2))] if len(ties) > 1 else ties[0]
    return float(e), a + 1 + int(k)


def compress(xp, yp, points_goal: int = 0, xres: float = float('inf'), yres: float = float('inf'), rel_res: bool = False,
             max_ystep: float = float('inf')) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Compresses the data points (xp, yp) to a subset of them, for linear interpolation between the kept points: a
    Ramer-Douglas-Peucker (RDP) algorithm in which only deviations in y count (y is a function of x, so the error of the
    compressed curve at a data point is its vertical distance from the straight line between the kept points around it).

    The first and last points are always kept. Then:
    1.  Tolerances: every segment between adjacent kept points in which a data point deviates by more than yres, which
        spans more than xres in x, or whose ends differ by more than max_ystep in y, is split at its worst point (the
        point that deviates most; if the segment is a straight line, its middle point), until every segment satisfies
        them. A segment without interior points cannot be split, so it remains if the data itself has a larger gap or
        step.
    2.  points_goal: while fewer than points_goal points are kept, the segment with the worst point is split there
        (and its parts as in 1. if they break a tolerance, which can add points beyond points_goal).
        This stops early if every segment is exact (no point deviates, up to rounding: 1e-9 of the largest |y|), as
        more points would add nothing.
    So the tolerances take precedence over points_goal, and the points added for points_goal reduce the largest
    deviation, one point at a time. Ties go to the point nearest the segment's center, so reversing the data in x gives
    the mirrored result.

    Parameters
    ----------
    xp:             1-D sequence
                    The x-coordinates of the data points, non-decreasing.
    yp:             1-D sequence
                    The y-coordinates of the data points, same length as xp (must be integer or float)
    points_goal:    int, default 0
                    The number of points to keep, once the tolerances are satisfied (if they need fewer).
    xres:           float, default float('inf')
                    Maximum step in x between adjacent kept points, wherever possible
    yres:           float, default float('inf')
                    Maximum deviation in y of the data points from the compressed curve (linear between kept points)
    rel_res:        bool, default False
                    If true, xres and yres are interpreted as fractions of the x and y ranges of the data (xp[-1], and
                    max(yp) - min(yp)).
    max_ystep:      float, default float('inf')
                    Maximum step in y between adjacent kept points, wherever possible (SimData.compress passes the
                    largest step that can be stored). Never relative.

    Returns
    -------
    new_xp: numpy.ndarray
            The x-coordinates of the compressed data points, a subset of xp
    new_yp: numpy.ndarray
            The y-coordinates of yp corresponding to new_xp

    Raises
    ------
    ValueError: if none of points_goal, xres and yres is specified

    """
    if points_goal == 0 and xres == float('inf') and yres == float('inf'):
        raise ValueError("At least one of the following must be specified: (1) points_goal, (2) xres, or (3) yres.")
    xp, yp = np.asarray(xp), np.asarray(yp)
    n = len(xp)
    if n <= 2:
        return xp.copy(), yp.copy()
    x = xp.astype(np.float64)
    y = yp.astype(np.float64)
    if rel_res:
        if xres != float('inf'):
            xres *= x[-1]
        if yres != float('inf'):
            yres *= float(y.max() - y.min())

    exact = 1e-9*max(1., float(np.max(np.abs(y))))     # deviations up to this are rounding: the segment is exact
    keep = [0, n - 1]
    heap = []                       # segments that satisfy the tolerances and are not exact: (-error, a, b, worst point)

    def settle(a, b):
        # split the segment a..b until its parts satisfy the tolerances, and queue the parts for points_goal
        stack = [(a, b)]
        while stack:
            a, b = stack.pop()
            e, k = _rdp_worst(x, y, a, b)
            if k is not None and (e > yres or x[b] - x[a] > xres or abs(y[b] - y[a]) > max_ystep):
                if e <= exact:
                    k = (a + b)//2
                keep.append(k)
                stack.append((a, k))
                stack.append((k, b))
            elif e > exact:
                heapq.heappush(heap, (-e, a, b, k))

    # 1. tolerances
    settle(0, n - 1)
    # 2. points_goal, worst segment first. The parts of a split can break a tolerance the segment met (a part's line is
    # different, and its step in y can be larger), so they are settled again.
    while len(keep) < points_goal and heap:
        _, a, b, k = heapq.heappop(heap)
        keep.append(k)
        settle(a, k)
        settle(k, b)
    ilist = np.sort(np.array(keep, dtype=np.intp))
    return np.take(xp, ilist), np.take(yp, ilist)
