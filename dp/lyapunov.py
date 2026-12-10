"""Largest Lyapunov exponent over a grid of starting angles (released from rest).

Benettin's method: integrate a reference trajectory and a neighbour that starts
D0 away in state space. Every RENORM_EVERY steps, accumulate ln(d / D0) and pull
the neighbour back to distance D0 along the current separation direction. The
exponent is the accumulated log divided by the total time.
"""
import os

import numpy as np
from numba import njit, prange

from . import physics
from .physics import rk4

N = 800              # grid resolution per axis
T_TOTAL = 100.0      # integration time per pixel (s)
DT = 0.005           # RK4 step (s)
RENORM_EVERY = 20    # renormalise every 0.1 s
D0 = 1e-8            # initial / renormalised separation

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CACHE_PATH = os.path.join(DATA_DIR, f"lyapunov_{N}.npz")


def grid_angles(n=N, lo=-np.pi, hi=np.pi):
    """Pixel-centre angles (radians) for n pixels covering [lo, hi)."""
    return lo + (np.arange(n) + 0.5) * ((hi - lo) / n)


@njit(cache=True, nogil=True)
def lyapunov_single(t1, t2, t_total, dt, renorm_every, d0):
    n_steps = int(round(t_total / dt))
    # Reference trajectory.
    a1, a2, a3, a4 = t1, t2, 0.0, 0.0
    # Neighbour, offset along (1,1,1,1)/2.
    off = 0.5 * d0
    b1, b2, b3, b4 = t1 + off, t2 + off, off, off
    log_sum = 0.0
    for i in range(n_steps):
        a1, a2, a3, a4 = rk4(a1, a2, a3, a4, dt)
        b1, b2, b3, b4 = rk4(b1, b2, b3, b4, dt)
        if (i + 1) % renorm_every == 0:
            e1, e2, e3, e4 = b1 - a1, b2 - a2, b3 - a3, b4 - a4
            d = np.sqrt(e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4)
            if d == 0.0 or not np.isfinite(d):
                break
            log_sum += np.log(d / d0)
            s = d0 / d
            b1, b2, b3, b4 = a1 + e1 * s, a2 + e2 * s, a3 + e3 * s, a4 + e4 * s
    return log_sum / (n_steps * dt)


@njit(cache=True, parallel=True, nogil=True)
def compute_grid(t1s, t2s, row_start, row_end, t_total, dt, renorm_every, d0):
    """Exponents for theta1 = t1s[row_start:row_end] against every theta2 in t2s."""
    n = t2s.shape[0]
    nrows = row_end - row_start
    out = np.empty((nrows, n))
    for k in prange(nrows * n):
        r = k // n
        j = k % n
        out[r, j] = lyapunov_single(t1s[row_start + r], t2s[j],
                                    t_total, dt, renorm_every, d0)
    return out


def exponent_at(t1, t2):
    """Exponent for a single start (radians); a few milliseconds."""
    return lyapunov_single(t1, t2, T_TOTAL, DT, RENORM_EVERY, D0)


def compute_region(t1_lo, t1_hi, t2_lo, t2_hi, n1, n2, partial=None, should_stop=None):
    """Exponents on an n1 x n2 grid over a rectangle of starting angles (radians).

    Computed in chunks of rows. After each chunk, `partial(lam, fraction)` is called with
    the array so far (unfinished pixels are NaN). Returns None if `should_stop()` turns true.
    """
    t1s = grid_angles(n1, t1_lo, t1_hi)
    t2s = grid_angles(n2, t2_lo, t2_hi)
    lam = np.full((n1, n2), np.nan)
    chunk = max(1, 2048 // n2)
    for start in range(0, n1, chunk):
        if should_stop is not None and should_stop():
            return None
        end = min(start + chunk, n1)
        lam[start:end] = compute_grid(t1s, t2s, start, end, T_TOTAL, DT, RENORM_EVERY, D0)
        if partial is not None:
            partial(lam, end / n1)
    return lam


def _params():
    return np.array([N, T_TOTAL, DT, RENORM_EVERY, D0,
                     physics.M1, physics.M2, physics.L1, physics.L2, physics.G])


def compute_map(partial=None, should_stop=None, chunk_rows=4):
    """Compute the full N x N map. lam[i, j] is for theta1[i], theta2[j].

    Uses the point symmetry (t1, t2) -> (-t1, -t2): only the first half of the
    theta1 rows are integrated and the rest are mirrored (index i <-> N-1-i).
    `partial(lam, fraction)` is called after each chunk (unfinished pixels are NaN).
    Returns None if `should_stop()` turns true.
    """
    thetas = grid_angles(N)
    half = N // 2
    lam = np.full((N, N), np.nan)
    for start in range(0, half, chunk_rows):
        if should_stop is not None and should_stop():
            return None
        end = min(start + chunk_rows, half)
        block = compute_grid(thetas, thetas, start, end, T_TOTAL, DT, RENORM_EVERY, D0)
        lam[start:end] = block
        lam[N - end:N - start] = block[::-1, ::-1]
        if partial is not None:
            partial(lam, end / half)
    return lam


def save_map(lam, path=CACHE_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, lam=lam, params=_params())


def load_map(path=CACHE_PATH):
    """Return the cached map, or None if missing or computed with other parameters."""
    if not os.path.exists(path):
        return None
    try:
        with np.load(path) as f:
            if f["params"].shape != _params().shape or not np.allclose(f["params"], _params()):
                return None
            return f["lam"]
    except Exception:
        return None


