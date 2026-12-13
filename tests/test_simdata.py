r"""
The simdata databases: a run stored and read back is unchanged, runs under the same key merge, keys and info are kept,
and a compressed run keeps its interpolation.
"""
import numpy as np
import pytest

from lattice_kmc import simdata as sd


@pytest.fixture(autouse=True)
def closed_files():
    yield
    sd.close_all()


def run(seed, n=100, tmax=10.):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, tmax, 500))
    m = np.cumsum(rng.choice([-1, 1], 500)) + n//2
    return sd.SimData(n, tmax, np.r_[0., t], np.r_[n//2, m])


def test_round_trip(tmp_path):
    a = run(0)
    a.add_to_simdata('db', {'beta': 1.0, 'L': 10}, path_str=str(tmp_path))
    sd.close_all()
    b = sd.get_data('db', {'beta': 1.0, 'L': 10}, path_str=str(tmp_path))
    assert (b.n, b.tmax, b.interpolation) == (a.n, a.tmax, a.interpolation)
    assert np.array_equal(b.tlist, a.tlist) and np.array_equal(b.mlist, a.mlist)
    assert sd.key_format('db', path_str=str(tmp_path)) == ('beta', 'L')


def test_same_key_merges(tmp_path):
    a, b = run(1), run(2)
    for r in (a, b):
        r.add_to_simdata('db', {'beta': 1.0}, path_str=str(tmp_path))
    sd.close_all()
    stored = sd.get_data('db', {'beta': 1.0}, path_str=str(tmp_path))
    merged = sd.merge_data(a, b)
    assert stored.n == a.n + b.n
    assert np.array_equal(stored.tlist, merged.tlist) and np.array_equal(stored.mlist, merged.mlist)


def test_keys_and_info(tmp_path):
    for beta in (0.5, 1.0, 2.0):
        run(int(beta*10)).add_to_simdata('db', {'beta': beta}, path_str=str(tmp_path))
    sd.set_info('db', 'three temperatures', path_str=str(tmp_path))
    sd.close_all()
    assert sorted(k['beta'] for k in sd.list_keys('db', path_str=str(tmp_path))) == [0.5, 1.0, 2.0]
    assert sd.info('db', path_str=str(tmp_path)) == 'three temperatures'
    assert len(sd.get_data_set('db', path_str=str(tmp_path))) == 3


def test_compressed_run_is_linear(tmp_path):
    c = run(3).compress(points_goal=50)
    assert len(c) <= 60 and c.interpolation == 'linear'
    c.add_to_simdata('db', {'beta': 1.0}, path_str=str(tmp_path))
    sd.close_all()
    b = sd.get_data('db', {'beta': 1.0}, path_str=str(tmp_path))
    assert b.interpolation == 'linear' and np.array_equal(b.tlist, c.tlist) and np.array_equal(b.mlist, c.mlist)
