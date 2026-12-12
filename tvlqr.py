import numpy as np

from dynamics import discretize


def tvlqr(x, u, tf, x_scale, umax):
    A, B, _, _ = discretize(x, u, tf)
    dt = tf / len(u)
    Q = np.diag(x_scale**-2)
    R = np.diag(umax**-2) * dt

    K = np.empty((len(u), 2, 16))
    P = 100 * Q
    for k in reversed(range(len(u))):
        Ak, Bk = A[k], B[k]
        K[k] = np.linalg.solve(R + Bk.T @ P @ Bk, Bk.T @ P @ Ak)
        P = dt * Q + Ak.T @ P @ (Ak - Bk @ K[k])
    return K
