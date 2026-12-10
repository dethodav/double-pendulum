"""Double pendulum equations of motion.

State is (theta1, theta2, omega1, omega2). Angles are measured from straight down,
counter-clockwise positive. All functions are numba-compiled so the GUI and the
Lyapunov map share exactly the same integrator.
"""
import numpy as np
from numba import njit

# Fixed physical parameters (SI units).
M1 = 1.0
M2 = 1.0
L1 = 1.0
L2 = 1.0
G = 9.81


@njit(cache=True, fastmath=False)
def derivs(t1, t2, w1, w2):
    """Return (dtheta1, dtheta2, domega1, domega2)."""
    d = t1 - t2
    sd = np.sin(d)
    cd = np.cos(d)
    den = 2.0 * M1 + M2 - M2 * np.cos(2.0 * d)
    a1 = (-G * (2.0 * M1 + M2) * np.sin(t1)
          - M2 * G * np.sin(t1 - 2.0 * t2)
          - 2.0 * sd * M2 * (w2 * w2 * L2 + w1 * w1 * L1 * cd)) / (L1 * den)
    a2 = (2.0 * sd * (w1 * w1 * L1 * (M1 + M2)
                      + G * (M1 + M2) * np.cos(t1)
                      + w2 * w2 * L2 * M2 * cd)) / (L2 * den)
    return w1, w2, a1, a2


@njit(cache=True)
def rk4(t1, t2, w1, w2, dt):
    """One classical Runge-Kutta 4 step on scalar state."""
    k1a, k1b, k1c, k1d = derivs(t1, t2, w1, w2)
    h = 0.5 * dt
    k2a, k2b, k2c, k2d = derivs(t1 + h * k1a, t2 + h * k1b, w1 + h * k1c, w2 + h * k1d)
    k3a, k3b, k3c, k3d = derivs(t1 + h * k2a, t2 + h * k2b, w1 + h * k2c, w2 + h * k2d)
    k4a, k4b, k4c, k4d = derivs(t1 + dt * k3a, t2 + dt * k3b, w1 + dt * k3c, w2 + dt * k3d)
    s = dt / 6.0
    return (t1 + s * (k1a + 2.0 * k2a + 2.0 * k3a + k4a),
            t2 + s * (k1b + 2.0 * k2b + 2.0 * k3b + k4b),
            w1 + s * (k1c + 2.0 * k2c + 2.0 * k3c + k4c),
            w2 + s * (k1d + 2.0 * k2d + 2.0 * k3d + k4d))


@njit(cache=True)
def advance(state, dt, n_steps, record_every, out_xy):
    """Advance `state` (length-4 array, modified in place) by n_steps RK4 steps.

    Every `record_every` steps the lower bob position is written to out_xy
    (shape (n_steps // record_every, 2)). Returns the number of rows written.
    """
    t1, t2, w1, w2 = state[0], state[1], state[2], state[3]
    k = 0
    for i in range(n_steps):
        t1, t2, w1, w2 = rk4(t1, t2, w1, w2, dt)
        if (i + 1) % record_every == 0 and k < out_xy.shape[0]:
            out_xy[k, 0] = L1 * np.sin(t1) + L2 * np.sin(t2)
            out_xy[k, 1] = -L1 * np.cos(t1) - L2 * np.cos(t2)
            k += 1
    state[0], state[1], state[2], state[3] = t1, t2, w1, w2
    return k


def energy(state):
    """Total mechanical energy (kinetic + potential)."""
    t1, t2, w1, w2 = state
    kin = 0.5 * M1 * L1**2 * w1**2 + 0.5 * M2 * (
        L1**2 * w1**2 + L2**2 * w2**2 + 2 * L1 * L2 * w1 * w2 * np.cos(t1 - t2))
    pot = -(M1 + M2) * G * L1 * np.cos(t1) - M2 * G * L2 * np.cos(t2)
    return kin + pot


def positions(state):
    """Return ((x1, y1), (x2, y2)) with the pivot at the origin and y up."""
    t1, t2 = state[0], state[1]
    x1, y1 = L1 * np.sin(t1), -L1 * np.cos(t1)
    return (x1, y1), (x1 + L2 * np.sin(t2), y1 - L2 * np.cos(t2))
