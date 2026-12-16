r"""
The random initial states of init_occupancy_lattice and init_occupancy_lattice_from_mask, for every 'filling', against
the distributions they document. Seeded, so the statistical comparisons are deterministic.
"""
import math

import numpy as np
import pytest

import lattice_kmc as lk

SHAPE = (400, 500)
N = math.prod(SHAPE)


def poisson(lam, n):
    return np.array([math.exp(-lam)*lam**k/math.factorial(k) for k in range(n)])


def assert_distribution(lattice, clump, p):
    r"""The sites hold clump*k particles with probability p[k], within 5 standard errors (and nothing else)."""
    assert np.all(lattice % clump == 0)
    counts = np.bincount(lattice.ravel()//clump, minlength=len(p))
    assert counts[len(p):].sum() == 0
    assert np.all(np.abs(counts/N - p) <= 5*np.sqrt(p*(1 - p)/N) + 1e-12), (counts/N, p)


@pytest.mark.parametrize('filling', ['mean', 'fluence'])
@pytest.mark.parametrize('clump', [1, 3])
def test_no_cap_is_poisson(filling, clump):
    a = lk.init_occupancy_lattice(SHAPE, 1.5, clump=clump, filling=filling, rng=np.random.default_rng(1))
    assert_distribution(a, clump, poisson(1.5/clump, 25))


def test_mean_with_cap_is_binomial():
    # max_occ = 7 has room for 3 clumps of 2
    a = lk.init_occupancy_lattice(SHAPE, 2.4, max_occ=7, clump=2, rng=np.random.default_rng(2))
    p = 2.4/6
    assert_distribution(a, 2, np.array([math.comb(3, k)*p**k*(1 - p)**(3 - k) for k in range(4)]))


@pytest.mark.parametrize('f', [2.4, 20.])        # the fluence may exceed max_occ
def test_fluence_with_cap_reflects(f):
    a = lk.init_occupancy_lattice(SHAPE, f, max_occ=7, clump=2, filling='fluence', rng=np.random.default_rng(3))
    p = poisson(f/2, 3)
    assert_distribution(a, 2, np.append(p, 1 - p.sum()))


def test_exact_total():
    a = lk.init_occupancy_lattice((10, 12), 1.7, filling='exact')
    assert a.sum() == round(1.7*120)
    b = lk.init_occupancy_lattice((10, 12), 2., max_occ=6, clump=3, filling='exact')
    assert b.sum() == 3*round(2*120/3) and b.max() <= 6 and np.all(b % 3 == 0)


def test_total_fluctuates_unless_exact():
    rng = np.random.default_rng(4)
    totals = [lk.init_occupancy_lattice((5, 5), 2., clump=4, rng=rng).sum() for _ in range(4000)]
    assert np.mean(totals) == pytest.approx(50, abs=5*math.sqrt(200/4000))
    assert np.var(totals) == pytest.approx(4*2*25, rel=.15)       # shot noise: clump*f per site


def test_limits():
    assert np.all(lk.init_occupancy_lattice((4, 4), 6., max_occ=6) == 6)
    for filling in ('mean', 'fluence', 'exact'):
        assert np.all(lk.init_occupancy_lattice((4, 4), 0., max_occ=6, filling=filling) == 0)


def test_padding_and_mask():
    a = lk.init_occupancy_lattice((5, 6), 1., obc=True, boundary_val=4, filling='exact')
    assert a.shape == (7, 8) and a[1:-1, 1:-1].sum() == 30
    assert all(np.all(edge == 4) for edge in (a[0], a[-1], a[:, 0], a[:, -1]))
    mask = np.zeros((6, 7), dtype=bool)
    mask[1:-1, 1:-1] = True
    default = np.arange(42).reshape(6, 7) % 5
    for filling in ('mean', 'fluence', 'exact'):
        b = lk.init_occupancy_lattice_from_mask(mask, 2., default=default, max_occ=3, filling=filling)
        assert np.array_equal(b[~mask], default[~mask]) and b[mask].max() <= 3
    assert b[mask].sum() == 40                                    # the last one, 'exact'


@pytest.mark.parametrize('kwargs', [dict(f=-1.), dict(f=float('nan')), dict(f=1., clump=0),
                                    dict(f=1., clump=3, max_occ=2), dict(f=1., filling='other'),
                                    dict(f=2.5, max_occ=2), dict(f=2.5, max_occ=2, filling='exact')])
def test_errors(kwargs):
    with pytest.raises(ValueError):
        lk.init_occupancy_lattice((4, 4), **kwargs)
