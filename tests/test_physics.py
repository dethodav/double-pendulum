import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dp import lyapunov, physics  # noqa: E402

DT = 1.0 / 1200.0


def run(state, seconds, record_every=1):
    state = np.array(state, dtype=float)
    n = int(round(seconds / DT))
    xy = np.empty((n // record_every, 2))
    physics.advance(state, DT, n, record_every, xy)
    return state, xy


@pytest.mark.parametrize("deg", [(120, -10), (179, 0), (90, 90)])
def test_energy_conserved_chaotic(deg):
    s0 = np.array([math.radians(deg[0]), math.radians(deg[1]), 0.0, 0.0])
    e0 = physics.energy(s0)
    s, _ = run(s0, 60.0)
    scale = (physics.M1 + physics.M2) * physics.G * physics.L1  # E can be ~0, so use a fixed scale
    assert abs(physics.energy(s) - e0) / scale < 1e-6


def test_equilibrium_stays_put():
    s, _ = run([0.0, 0.0, 0.0, 0.0], 10.0)
    assert np.allclose(s, 0.0, atol=1e-12)


def test_small_angle_normal_mode():
    # Equal masses and lengths: in-phase mode has theta2 = sqrt(2) theta1 and
    # omega^2 = (g/L)(2 - sqrt(2)).
    a = 1e-3
    w = math.sqrt(physics.G / physics.L1 * (2 - math.sqrt(2)))
    s0 = [a, math.sqrt(2) * a, 0.0, 0.0]
    period = 2 * math.pi / w
    s, _ = run(s0, 3 * period)
    assert s[0] == pytest.approx(a, rel=1e-3)
    assert s[1] == pytest.approx(math.sqrt(2) * a, rel=1e-3)


def test_advance_records_lower_bob():
    s0 = np.array([0.4, -0.3, 0.0, 0.0])
    s, xy = run(s0, 0.5, record_every=4)
    (_, _), (x2, y2) = physics.positions(s)
    assert xy[-1] == pytest.approx([x2, y2])


def test_lyapunov_regular_vs_chaotic():
    args = (lyapunov.T_TOTAL, lyapunov.DT, lyapunov.RENORM_EVERY, lyapunov.D0)
    regular = lyapunov.lyapunov_single(0.1, 0.1, *args)
    chaotic = lyapunov.lyapunov_single(math.radians(120), math.radians(120), *args)
    assert regular < 0.05
    assert chaotic > 0.5


def test_lyapunov_point_symmetry():
    args = (lyapunov.T_TOTAL, lyapunov.DT, lyapunov.RENORM_EVERY, lyapunov.D0)
    for a, b in [(0.3, -0.2), (2.0, 1.0)]:
        l1 = lyapunov.lyapunov_single(a, b, *args)
        l2 = lyapunov.lyapunov_single(-a, -b, *args)
        assert abs(l1 - l2) < 0.15


def test_cached_map_shape_and_structure():
    lam = lyapunov.load_map()
    if lam is None:
        pytest.skip("map not cached yet (run scripts/compute_map.py)")
    n = lyapunov.N
    assert lam.shape == (n, n)
    assert np.array_equal(lam, lam[::-1, ::-1])
    c = n // 2
    assert lam[c - 10:c + 10, c - 10:c + 10].max() < 0.1  # regular centre
    assert np.median(lam) > 0.3                          # mostly chaotic overall


def test_compute_region_matches_single_points():
    lo1, hi1, lo2, hi2 = 0.2, 0.3, -0.5, -0.38
    calls = []
    lam = lyapunov.compute_region(lo1, hi1, lo2, hi2, 5, 4,
                                  partial=lambda a, f: calls.append(f))
    assert lam.shape == (5, 4) and not np.isnan(lam).any()
    assert calls[-1] == 1.0
    t1s = lyapunov.grid_angles(5, lo1, hi1)
    t2s = lyapunov.grid_angles(4, lo2, hi2)
    assert lam[3, 1] == pytest.approx(lyapunov.exponent_at(t1s[3], t2s[1]))


def test_compute_region_can_be_cancelled():
    assert lyapunov.compute_region(0, 1, 0, 1, 50, 50, should_stop=lambda: True) is None
