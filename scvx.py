import cvxpy as cp
import numpy as np

from dynamics import discretize, output
from simulator import simulate

ell_min, ell_max = .09, .31
leg_speed, rotor_speed, body_spin = 1.2, 30., 6.
terminal_scale = np.array([.05, .05, .1])


def plan(guess, target, x_scale, umax, verbose=False):
    # SCvx loop from Malyuta et al. (2022), Fig. 11. N counts ZOH intervals.
    x, u, p = guess
    N = len(u)
    x0 = x[0].copy()
    rate_rows = [11, 12, 14, 15]
    rate_scale = np.array([.25, .25, .5, 1.5])
    rate_weight = .01
    eta, penalty = .6, 1.  # Trust region radius and penalty weight lambda
    if not np.isclose(np.linalg.norm(target), 1.) or target[2] <= 0:
        raise ValueError('Expected an upward unit vector')

    def evaluate(x, u, p):
        # Nonlinear flow (58) and its linearization on each interval
        A, B, F, flow = discretize(x, u, p)
        # y = (n_x, n_y, n_z, z_C, v_Cz), C = dy/dx at each node
        y, C = output(x.T)
        y = y.full().T
        C = np.stack(np.split(C.full(), N+1, axis=1))

        # Scaled dynamics defects (55) and touchdown errors in n_x, n_y and z_C
        defect = (x[1:] - flow) / x_scale
        g_tc = (y[-1, [0, 1, 3]] - np.r_[target[:2], 0]) / terminal_scale
        # s <= 0 requires clearance before touchdown and v_Cz <= -0.1 m/s at contact.
        s = np.r_[-y[:-1, 3], y[-1, 4]+.1]

        # Compute nonlinear augmented cost J_lambda (59)-(60) using ZOH effort
        violation = np.abs(defect).sum() + abs(g_tc).sum() + s.clip(0).sum()
        effort = p * np.sum((u/umax)**2)/N
        rates = x[-1, rate_rows] / rate_scale
        J = effort + rate_weight * (rates @ rates) + penalty * violation
        return J, violation, A, B, F, defect, g_tc, s, C

    ref = evaluate(x, u, p)
    for i in range(60):
        J, violation, A, B, F, defect, g_tc, s, C = ref

        # Build the convex subproblem (54) in increments about (x, u, p)
        dx = cp.Variable(x.shape)
        du = cp.Variable(u.shape)
        dp = cp.Variable()  # Change in flight time, in seconds
        X = x + cp.multiply(x_scale, dx)
        P = p + dp
        # w = P*u_new/umax keeps the effort convex. The normalized input step is (p/P)*du.
        w = P*(u/umax) + p*du

        # Linearized change in flow (56). The affine term r_k cancels in increments.
        dflow = cp.vstack([A[k] @ cp.multiply(x_scale, dx[k])
                           + B[k] @ cp.multiply(umax, du[k]) + F[k]*dp
                           for k in range(N)])
        # Eliminate virtual controls by penalizing the residuals of (54b,d,f)
        nu = defect + dx[1:] - cp.multiply(1/x_scale, dflow)
        dy = C[-1] @ cp.multiply(x_scale, dx[-1])
        nu_tc = g_tc + cp.multiply(1/terminal_scale, dy[[0, 1, 3]])
        dz = cp.sum(cp.multiply(C[:-1, 3, :]*x_scale, dx[:-1]), axis=1)
        nu_s = cp.pos(s + cp.hstack([-dz, dy[4]]))

        # Compute linear augmented cost L_lambda (51) with L1 penalties (47)
        rates = cp.multiply(1/rate_scale, X[-1, rate_rows])
        L = (cp.quad_over_lin(w, P)/N + rate_weight*cp.sum_squares(rates)
             + penalty*(cp.sum(cp.abs(nu)) + cp.norm1(nu_tc) + cp.sum(nu_s)))

        # Enforce the initial state and convex bounds directly (54c,e)
        constraints = [
            X[0] == x0, .15 <= P, P <= 1., cp.abs(w) <= P,
            ell_min <= X[:, 6], X[:, 6] <= ell_max,
            cp.abs(X[:, 14]) <= leg_speed, cp.abs(X[:, 15]) <= body_spin,
            cp.abs(X[:, 13]-X[:, 15]) <= rotor_speed, cp.abs(X[:, 4:6]) <= .5,
            # Scaled trust region (54g). The last node has no ZOH input.
            cp.norm_inf(dx[:-1], axis=1) + cp.norm_inf(du, axis=1) + cp.abs(dp)/p <= eta,
            cp.norm_inf(dx[-1]) + cp.abs(dp)/p <= eta,
        ]
        problem = cp.Problem(cp.Minimize(L), constraints)
        problem.solve(solver='CLARABEL', canon_backend='SCIPY', tol_gap_abs=1e-9, tol_feas=1e-9)
        if problem.status not in ('optimal', 'optimal_inaccurate'):
            raise RuntimeError(problem.status)

        # Stopping test (64) with an additional nonlinear feasibility check
        predicted = J - L.value
        if predicted < 1e-8:
            if violation < 1e-6:
                break
            if penalty >= 100:
                raise RuntimeError(f'SCvx stalled (violation {violation:.2e})')
            penalty *= 10  # Stalled with residual violations. Retry the same reference.
            ref = evaluate(x, u, p)
            continue

        # Recover physical inputs and compare actual to predicted improvement (61)
        trial = X.value, w.value*umax/P.value, P.value
        candidate = evaluate(*trial)
        rho = (J - candidate[0])/predicted
        if verbose:
            print(f'{i:2}  J {J:.7f}   violation {violation:.2e}   '
                  f'pred {predicted:.1e}   rho {rho:.3f}   eta {eta:.2e}')
        # Accept or reject the trial and update the trust region (Fig. 16)
        if rho >= .05:
            x, u, p = trial
            ref = candidate
        if rho < .25:
            eta /= 2
        elif rho >= .9:
            eta = min(2*eta, 2.)
    else:
        raise RuntimeError(f'SCvx did not converge (violation {ref[1]:.2e})')

    # Independent nonlinear rollout from x0, including checks between nodes
    times = np.linspace(0, p, N+1)
    t, states, _ = simulate(x0, times, u, samples=10, touchdown=True)
    y = output(states[-1])[0].full().ravel()
    if (abs(t[-1]-p) > 1e-6 or abs(y[3]) > 1e-6 or y[4] > -.1 + 1e-6
            or np.linalg.norm(y[:3]-target) > 1e-6):
        raise RuntimeError('Nonlinear rollout missed the touchdown conditions')
    tol = 1e-6
    if (np.max(abs(u) - umax) > tol
            or states[:, 6].min() < ell_min - tol or states[:, 6].max() > ell_max + tol
            or abs(states[:, 14]).max() > leg_speed + tol
            or abs(states[:, 15]).max() > body_spin + tol
            or abs(states[:, 13]-states[:, 15]).max() > rotor_speed + tol
            or abs(states[:, 4:6]).max() > .5 + tol):
        raise RuntimeError('Nonlinear rollout exceeded a state or input limit')
    return states[::10], u, p
