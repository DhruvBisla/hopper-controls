import casadi as ca
import numpy as np
import sympy as sm
import sympy.physics.mechanics as me
from scipy.integrate import solve_ivp

# SI units, body mass/inertia separate from hub disk
m1, m2, mecc, mh = 0.50, 0.32, 0.32, 0.08
J1t, J1a, J2t, J2a = 0.0037, 0.0025, 0.0011, 0.00016
re, h, g = 0.085, 0.10, 9.81
Jh = mh * re**2 / 2
M = m1 + m2 + mecc + mh
mu, eta = mecc / M, m2 / M

# x = (q, v), u = (F, tau)
# q = (x_cm, y_cm, z_cm, psi, theta, phi, ell, gamma)
# v = (vx, vy, vz, omega_r, omega_t, sigma, v_ell, omega_n)
def derive():
    q = me.dynamicsymbols('x y z psi theta phi ell gamma')
    v = me.dynamicsymbols('vx vy vz omega_r omega_t sigma v_ell omega_n')
    F, tau = sm.symbols('F tau')
    _, _, _, psi, theta, phi, ell, gamma = q
    vx, vy, vz, wr, wt, sigma, vl, wn = v

    N, A, B = [me.ReferenceFrame(s) for s in 'NAB']
    A.orient_body_fixed(N, (psi, theta, phi), 'ZYX')
    B.orient_axis(A, A.z, -gamma)
    wA = A.ang_vel_in(N)
    kd = [vx - q[0].diff(), vy - q[1].diff(), vz - q[2].diff(),
          wr - wA.dot(A.x), wt - wA.dot(A.y), sigma - wA.dot(A.z),
          vl - ell.diff(), wn - sigma + gamma.diff()]
    A.set_ang_vel(N, wr*A.x + wt*A.y + sigma*A.z)
    B.set_ang_vel(A, (wn - sigma)*A.z)

    G = me.Point('G')
    G.set_vel(N, vx*N.x + vy*N.y + vz*N.z)
    G1 = G.locatenew('G1', -mu*re*A.x + eta*ell*A.z)
    G2 = G1.locatenew('G2', -ell*A.z)
    Pe = G1.locatenew('Pe', re*A.x)
    C = G2.locatenew('C', -h*A.z)
    for P in (G1, G2, Pe, C):
        P.set_vel(N, G.vel(N) + P.pos_from(G).dt(N).subs(ell.diff(), vl))

    body = me.RigidBody('body', G1, B, m1, (me.inertia(B, J1t, J1t, J1a), G1))
    leg = me.RigidBody('leg', G2, B, m2, (me.inertia(B, J2t, J2t, J2a), G2))
    hub = me.RigidBody('hub', G1, A, mh, (me.inertia(A, Jh/2, Jh/2, Jh), G1))
    ecc = me.Particle('ecc', Pe, mecc)
    loads = [(G1, -(m1+mh)*g*N.z + F*A.z), (G2, -m2*g*N.z - F*A.z),
             (Pe, -mecc*g*N.z), (A, tau*A.z), (B, -tau*A.z)]
    kane = me.KanesMethod(N, q_ind=q, u_ind=v, kd_eqs=kd)
    kane.kanes_equations([body, leg, hub, ecc], loads)
    qdot = sm.Matrix([kane.kindiffdict()[qi.diff()] for qi in q]).applyfunc(sm.trigsimp)
    points = sm.Matrix.hstack(*[sm.Matrix(q[:3]) + P.pos_from(G).to_matrix(N)
                                for P in (G1, G2, Pe, C)])

    x, u = ca.SX.sym('x', 16), ca.SX.sym('u', 2)
    trig = dict(sin=ca.sin, cos=ca.cos, tan=ca.tan)

    def convert(mat):
        fn = sm.lambdify(q + v + [F, tau], list(mat.T), modules=[trig], cse=True)
        return ca.reshape(ca.vertcat(*fn(*ca.vertsplit(ca.vertcat(x, u)))), *mat.shape)

    # Translation decouples exactly, keep roundoff out of the three COM equations
    MM = convert(kane.mass_matrix[3:, 3:])
    ff = convert(kane.forcing[3:, :])
    dx = ca.vertcat(convert(qdot), 0, 0, -g, ca.solve(MM, ff))
    Q = convert(N.dcm(A))
    P = convert(points)
    y = ca.vertcat(Q[:, 2], P[2, 3], convert(sm.Matrix([C.vel(N).dot(N.z)])))
    momentum = MM @ x[11:]
    H = Q @ ca.vertcat(momentum[:2], momentum[2] + momentum[4])
    energy = ca.dot(x[11:], momentum)/2 + M*(ca.sumsqr(x[8:11])/2 + g*x[2])
    return (ca.Function('f', [x, u], [dx]),
            ca.Function('linearize', [x, u], [dx, ca.jacobian(dx, x), ca.jacobian(dx, u)]),
            ca.Function('geometry', [x], [P, Q]),
            ca.Function('output', [x], [y, ca.jacobian(y, x)]),
            ca.Function('invariants', [x], [H, energy]))


f, linearize, geometry, output, invariants = derive()


def rhs(x, u):
    return f(x, u).full().ravel()


def discretize(x, u, p):
    """Linearize x' = p f(x,u), then integrate the ZOH variational equations."""
    N = len(u)
    A, B, F, flow = [], [], [], []
    # Restart the nonlinear flow at each reference node (Fig. 15).
    for xk, uk in zip(x, u):
        def ode(s, z):
            dx, fx, fu = linearize(z[:16], uk)
            dx = dx.full().ravel()
            # For x' = p*f, the continuous Jacobians (43a-c) are p*fx, p*fu and f.
            S = z[16:].reshape(16, 19)  # [Phi, B, F] for state, input and final time
            dS = p * fx.full() @ S
            dS[:, 16:18] += p * fu.full()
            dS[:, 18] += dx
            return np.r_[p*dx, dS.ravel()]

        # Integrate from [I, 0, 0] to [A_k, B_k, F_k] under ZOH (S31)-(S32).
        z0 = np.r_[xk, np.eye(16, 19).ravel()]
        sol = solve_ivp(ode, (0, 1/N), z0, method='DOP853', rtol=1e-10, atol=1e-12)
        if not sol.success:
            raise RuntimeError(sol.message)
        z = sol.y[:, -1]
        S = z[16:].reshape(16, 19)
        A.append(S[:, :16])
        B.append(S[:, 16:18])
        F.append(S[:, 18])
        flow.append(z[:16])
    return np.array(A), np.array(B), np.array(F), np.array(flow)
