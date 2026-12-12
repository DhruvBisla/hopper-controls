import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp

from dynamics import geometry, h, output, re, rhs


def simulate(x0, times, control, samples=1, touchdown=False):
    """Hold control[k] or control(k, x) over each time interval."""
    def contact(t, x):
        return float(output(x)[0][3])

    contact.terminal = True
    contact.direction = -1
    ts, xs, us = [times[0]], [x0], []
    for k, end in enumerate(times[1:]):
        uk = control(k, xs[-1]) if callable(control) else control[k]
        sol = solve_ivp(lambda t, x: rhs(x, uk), (ts[-1], end), xs[-1],
                        method='DOP853', rtol=1e-10, atol=1e-12, dense_output=True,
                        events=contact if touchdown else None)
        if not sol.success:
            raise RuntimeError(sol.message)
        t = np.linspace(ts[-1], sol.t[-1], samples+1)[1:]
        ts.extend(t)
        xs.extend(sol.sol(t).T)
        us.extend([uk] * samples)
        if sol.status == 1:
            break
    return np.array(ts), np.array(xs), np.array(us)


def animate(t, x, u, target=None):
    fig = plt.figure(figsize=(14, 6.6), layout='constrained')
    grid = fig.add_gridspec(3, 3, width_ratios=[2, 1, 1])
    scene = fig.add_subplot(grid[:, 0], projection='3d', proj_type='ortho')
    scene.view_init(elev=32, azim=-78)
    xmin, ymin = x[:, :2].min(axis=0) - .20
    xmax, ymax = x[:, :2].max(axis=0) + .20
    height = x[:, 2].max() + .22
    scene.set(xlim=(xmin, xmax), ylim=(ymin, ymax), zlim=(0, height))
    scene.set_box_aspect((xmax-xmin, ymax-ymin, height))
    scene.set_axis_off()
    scene.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin],
               np.zeros(5), color='0.65')
    scene.plot(*x[:, :3].T, ls=':', color='0.65')
    blue, orange, ink = '#2166a1', '#db7124', '#233449'
    leg, = scene.plot([], [], [], 'o-', color=ink, lw=4, ms=5)
    b1, = scene.plot([], [], [], color=blue, lw=4, zorder=3)
    arm, = scene.plot([], [], [], '-o', color=orange, lw=2.5, ms=8, markevery=[1], zorder=4)
    body = [scene.plot([], [], [], color=blue, lw=1.6)[0] for _ in range(6)]
    angle = np.linspace(0, 2*np.pi, 65)
    clock = scene.set_title('')

    poses = [geometry(xk) for xk in x]
    n = np.array([Q.full()[:, 2] for _, Q in poses])
    lean = np.degrees(np.arctan2(n[:, :2], n[:, 2:]))
    inputs = np.vstack([u, u[-1]])
    panels = [('Lean in x (°)', lean[:, 0]), ('Lean in y (°)', lean[:, 1]),
              ('Leg extension (cm)', 100*x[:, 6]), ('Rotor angle γ (°)', np.degrees(x[:, 7])),
              ('Force (N)', inputs[:, 0]), ('Torque (N m)', inputs[:, 1])]
    traces = []
    for j, (title, values) in enumerate(panels):
        ax = fig.add_subplot(grid[j//2, 1+j%2])
        color = blue if j%2 == 0 else orange
        style = 'steps-post' if j >= 4 else 'default'
        ax.plot(t, values, color=color, alpha=.2, drawstyle=style)
        if j < 2 and target is not None:
            ax.axhline(np.degrees(np.arctan2(target[j], target[2])), color=ink, ls='--', lw=1)
        line, = ax.plot([], [], color=color, lw=2, drawstyle=style)
        traces.append((line, values, ax.axvline(0, color='0.7', lw=1)))
        ax.set_title(title, loc='left', fontsize=11)
        ax.set_xlim(0, t[-1])
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        if j >= 4:
            ax.set_xlabel('Time (s)')

    def draw(i):
        P, Q = (a.full() for a in poses[i])
        G1, G2, Pe, C = P.T
        a = angle - x[i, 7]  # Body axes are rotated by -gamma from the rotor.
        rim = G1[:, None] + 1.2*re * Q[:, :2] @ np.array([np.cos(a), np.sin(a)])
        top, bottom = rim + .11*Q[:, 2:], rim - .11*Q[:, 2:]
        body[0].set_data_3d(*top)
        body[1].set_data_3d(*bottom)
        for j, edge in enumerate(body[2:]):
            edge.set_data_3d(*np.column_stack([top[:, 16*j], bottom[:, 16*j]]))
        leg.set_data_3d(*np.column_stack([G2 + h*Q[:, 2], G2, C]))
        b1.set_data_3d(*np.column_stack([G1, rim[:, 0]]))
        arm.set_data_3d(*np.column_stack([G1, Pe]))
        clock.set_text(f'Flight   {t[i]:.3f} s')
        for line, values, cursor in traces:
            line.set_data(t[:i+1], values[:i+1])
            cursor.set_xdata([t[i], t[i]])

    draw(0)
    fig.canvas.draw()
    fig.set_layout_engine('none')
    return FuncAnimation(fig, draw, frames=len(t), interval=60, repeat_delay=1000)
