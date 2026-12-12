import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from dynamics import discretize, linearize
from main import N, x0, x_scale, umax, spin_guess
from simulator import simulate


def gramian(x, u, dt, umax):
    # CT Wc along the nonlinear reference, with normalized inputs.
    Wc = np.zeros((16, 16))
    for xk, uk in zip(x, u):
        def ode(t, z):
            f, A, B = linearize(z[:16], uk)
            AW = A.full() @ z[16:].reshape(16, 16)
            B = B.full() * umax
            return np.r_[f.full().ravel(), (AW + AW.T + B @ B.T).ravel()]

        sol = solve_ivp(ode, (0, dt), np.r_[xk, Wc.ravel()], method='DOP853',
                        rtol=1e-11, atol=1e-13)
        if not sol.success:
            raise RuntimeError(sol.message)
        Wc = sol.y[16:, -1].reshape(16, 16)
    return Wc


def reachability(A, B, dt, umax):
    """L maps sqrt(dt) * delta u / umax to delta x at the final node."""
    Phi = np.eye(len(A[0]))
    blocks = []
    for Ak, Bk in zip(A[::-1], B[::-1]):
        blocks.append(Phi @ Bk * umax / np.sqrt(dt))
        Phi = Phi @ Ak
    return np.hstack(blocks[::-1])


def references(N):
    spin = spin_guess(N)
    both = spin.copy()
    both[:, 0] = -.9*np.cos(2*np.pi*(np.arange(N)+.5)/N)
    return 0*spin, spin, both


def compare(x, u, tf, x_scale, umax):
    dt = tf / len(u)
    Wc = gramian(x, u, dt, umax)
    eigenvalues = np.linalg.eigvalsh(Wc / np.outer(x_scale, x_scale))
    A, B, _, _ = discretize(x, u, tf)
    L = reachability(A, B, dt, umax)
    S = np.linalg.svd(L / x_scale[:, None], compute_uv=False)
    gains = np.sqrt(Wc.diagonal()) / x_scale

    rtol = 1e-7
    print('Rank (continuous, ZOH)', sum(eigenvalues > rtol**2 * eigenvalues[-1]), sum(S > rtol*S[0]))
    print('Scaled ZOH singular values', S)
    print('Scaled state gains, q then v', gains)
    return S[S > rtol*S[0]], gains


def study():
    tf = .48
    times = np.linspace(0, tf, N+1)

    fig, (sv, gain) = plt.subplots(1, 2, figsize=(9, 4.2), layout='constrained')
    labels = ['Unactuated', 'Rotor actuation', 'Rotor and leg actuation']
    colors = ['#4a5866', '#2674b5', '#d56522']
    for i, u in enumerate(references(N)):
        print('\n' + labels[i])
        x = simulate(x0, times, u)[1]
        S, gains = compare(x, u, tf, x_scale, umax)
        sv.semilogy(np.arange(1, len(S)+1) + .09*(i-1), S, 'o-', color=colors[i], label=labels[i], ms=5)
        gain.bar(np.arange(5) + .24*(i-1), gains[3:8], .24, color=colors[i])

    sv.set(title='Reachable state directions', xlabel='Singular value index',
           ylabel='Scaled ZOH singular value', xticks=range(1, 8))
    sv.legend(frameon=False)
    gain.set(title='Coordinate response', ylabel='Scaled continuous-time gain',
             xticks=range(5), xticklabels=['ψ', 'θ', 'φ', 'ℓ', 'γ'])
    for ax in (sv, gain):
        ax.grid(axis='y' if ax is gain else 'both', alpha=.2)
        ax.spines[['right', 'top']].set_visible(False)
    fig.suptitle(f'State controllability over {tf} s of flight')
    return fig


if __name__ == '__main__':
    np.set_printoptions(precision=3, suppress=False)
    study()
    plt.show()
