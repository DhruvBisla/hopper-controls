import matplotlib.pyplot as plt
import numpy as np

from dynamics import m2, mecc, re, J1t, J2t, J1a, J2a, Jh, eta, mu, g, output
from scvx import plan
from simulator import animate, simulate
from tvlqr import tvlqr


def apex(height=1.48, ell=.17, sigma=0.):
    """Stationary leg and zero total angular momentum."""
    D, L = m2*mu*re, m2*(1-eta)
    kappa = D*ell / (J1t + J2t + Jh/2 + L*ell**2)
    J = Jh + mecc*(1-mu)*re**2 - D*ell*kappa
    x = np.zeros(16)
    x[2], x[6] = height, ell
    x[11], x[13], x[15] = kappa*sigma, sigma, -J*sigma/(J1a + J2a)
    return x


def liftoff(clearance=.01, velocity=(2., 1., 4.8), ell=.14, sigma=0.,
            pitch=np.deg2rad(-5)):
    """Set COM height from the tilted foot geometry."""
    x = apex(height=0., ell=ell, sigma=sigma)
    x[4] = pitch
    x[2] = clearance - float(output(x)[0][3])
    x[8:11] = velocity
    return x


N = 28
x0 = liftoff()
tilt, azimuth = np.deg2rad([8., 10.])
target = np.array([np.sin(tilt)*np.cos(azimuth), np.sin(tilt)*np.sin(azimuth), np.cos(tilt)])
umax = np.array([6., 0.22])
x_scale = np.array([1, 1, 1, 3, .05, .05, .10, 4, 3, 3, 5, 1, .4, 20, 1, 6])


def spin_guess(N, tau=.05):
    u = np.zeros((N, 2))
    u[:max(1, N//5), 1] = tau
    return u


def initial_guess(x0, N, target):
    # First SCvx reference from a ballistic time estimate and a rotor spin-up
    z = float(output(x0)[0][3])
    tf = (x0[10] + np.sqrt(x0[10]**2 + 2*g*z)) / g
    # With e_t initially along +y, positive spin tips n toward -y.
    tau = -.05 if target[1] >= 0 else .05
    u = spin_guess(N, tau)
    times = np.linspace(0, tf, N+1)
    return simulate(x0, times, u)[1], u, tf


def lean_error(x, target):
    n = output(x)[0].full().ravel()[:3]
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(n, target)), n @ target))


def track(x, u, tf, samples=4):
    K = tvlqr(x, u, tf, x_scale, umax)

    def feedback(k, state):
        return np.clip(u[k] - K[k] @ (state - x[k]), -umax, umax)

    start = x[0].copy()
    start[4:6] += np.deg2rad([.25, -.15])
    times = np.linspace(0, tf, len(u)+1)
    times[-1] += .05  # Hold the last input until the foot crosses the ground.
    return [simulate(start, times, control, samples=samples, touchdown=True)
            for control in (u, feedback)]


def run():
    x, u, tf = plan(initial_guess(x0, N, target), target, x_scale, umax, verbose=True)
    print(f'Nominal touchdown at {tf:.5f} s, extension {x[-1, 6]:.4f} m, '
          f'lean error {lean_error(x[-1], target):.2e} deg')
    for name, (t, states, inputs) in zip(('Open loop', 'TVLQR'), track(x, u, tf)):
        if abs(float(output(states[-1])[0][3])) > 1e-6:
            raise RuntimeError('No touchdown within the simulation window')
        print(f'{name} at {t[-1]:.5f} s, lean error {lean_error(states[-1], target):.5f} deg')
    return t, states, inputs


if __name__ == '__main__':
    animation = animate(*run(), target)
    plt.show()
