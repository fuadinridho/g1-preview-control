"""
Preview Control for Biped Walking — Kajita (2003)
==================================================
FIX 1 : Removed virtual-centre step → both feet no longer appear to move
         simultaneously at startup.
FIX 2 : 3-D plot now clearly shows SSP / DSP phases:
           • CoM path coloured by phase
           • ZMP reference drawn on ground plane (coloured by phase)
           • Support-polygon patches drawn at Z=0 for every DSP interval
           • Vertical CoM→ground projection lines sampled every step
           • Phase-transition markers on CoM path

Command interface:
  set_command(vx, vy, omega)
    vx    [m/s]    forward (+) / backward (-)
    vy    [m/s]    left    (+) / right    (-)
    omega [rad/s]  CCW     (+) / CW       (-)
"""

import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation
import argparse


# ══════════════════════════════════════════════════════════════════════════════
class PreviewControl:

    def __init__(self, zc=0.770, g=9.81, dt=0.01,
                 T_step=0.70, T_dsp=0.10, d_hip=0.062, h_sw=0.05,  # Reasonable walking parameters
                 step_x_max=0.20, step_y_max=0.10, step_a_max=0.30):
        self.dt = dt
        self.g  = g
        self.zc = zc

        # ── gait parameters ──────────────────────────────────────────────────
        self.T_step = float(T_step)
        self.T_dsp  = float(T_dsp)
        self.T_ssp  = self.T_step - self.T_dsp
        self.d_hip  = float(d_hip)
        self.h_sw   = float(h_sw)

        self.Np = max(120, int(3.0 * self.T_step / self.dt))

        self._VX_MAX = float(step_x_max)
        self._VY_MAX = float(step_y_max)
        self._VA_MAX = float(step_a_max)

        # ── walking commands ──────────────────────────────────────────────────
        self.cmd_x = 0.0
        self.cmd_y = 0.0
        self.cmd_a = 0.0

        # ── LIP discrete matrices ─────────────────────────────────────────────
        A = np.array([[1, dt, dt**2/2],
                      [0, 1,  dt     ],
                      [0, 0,  1      ]])
        B = np.array([dt**3/6, dt**2/2, dt])
        C = np.array([1.0, 0.0, -zc/g])
        self._A = A;  self._B = B;  self._C = C

        # ── augmented system + DARE ───────────────────────────────────────────
        CA = C @ A;  CB = C @ B
        A_t = np.zeros((4, 4))
        A_t[0, 0] = 1.0;  A_t[0, 1:] = CA;  A_t[1:, 1:] = A
        B_t = np.array([CB, B[0], B[1], B[2]])
        Q   = np.diag([5.0, 0, 0, 0])  # REDUCED for better stability (was 15.0)
        R_v = 1.0e-6
        P   = la.solve_discrete_are(A_t, B_t.reshape(-1, 1), Q,
                                    np.array([[R_v]]))
        M      = R_v + B_t @ P @ B_t
        K      = (B_t @ P @ A_t) / M
        self.Ks = K[0];  self.Kx = K[1:]
        Ac = A_t - np.outer(B_t, K)
        f  = P[:, 0].copy()
        self.G = np.zeros(self.Np)
        for i in range(self.Np):
            self.G[i] = (B_t @ f) / M;  f = Ac.T @ f

        # ── CoM state  (x = [pos, vel, acc]) ─────────────────────────────────
        self._sx = np.zeros(3)
        self._sy = np.zeros(3)
        self._ex = 0.0
        self._ey = 0.0

        # ── foot positions [x, y, z] ─────────────────────────────────────────
        self.lf = np.array([0.0,  self.d_hip, 0.0])
        self.rf = np.array([0.0, -self.d_hip, 0.0])

        # ── standing/settling phase (NEW) ─────────────────────────────────────
        self._standing       = True   # Start in standing mode
        self._settling_time  = 1.5   # Seconds to settle in standing position
        self._standing_timer = 0.0  # Time accumulator for standing phase
        self._startup_complete = False # Flag for completed startup

        # ── phase: neutral stance initially (standing mode) ─────────────────
        self._sp = 0    # 0=standing/neutral, -1=right support, +1=left support

        # ── initial DSP phase after standing ────────────────────────────────
        self._initial_dsp = True  # Start with initial DSP phase after standing
        self._initial_dsp_time = 0.5  # Extended for smooth transition
        self._initial_dsp_timer = 0.0

        # ── footstep queue: each entry [x, y, theta, side] ───────────────────
        self._steps    = []
        self._la_steps = []
        self._la_t     = 0.0
        self._build_steps(20)

        # CoM starts centered
        self._sx[0] = 0.0
        self._sy[0] = 0.0

        # ── ZMP ring buffer ───────────────────────────────────────────────────
        self._px = [];  self._py = []
        self._prime_buf()

        # ── phase / timing state ──────────────────────────────────────────────
        self._t        = 0.0
        self._new_step = True

        self._b0 = self._b1 = self._b2 = None

    # ──────────────────────────────────────────────────────────────────────────
    def set_command(self, vx=0.0, vy=0.0, omega=0.0):
        # Store commands but don't start walking until settling phase is complete
        self.cmd_x = float(np.clip(vx    * self.T_step, -self._VX_MAX, self._VX_MAX))
        self.cmd_y = float(np.clip(vy    * self.T_step, -self._VY_MAX, self._VY_MAX))
        self.cmd_a = float(np.clip(omega * self.T_step, -self._VA_MAX, self._VA_MAX))

        # The queue is initially built while all commands are zero.  Rebuild it
        # when a command is supplied during startup; otherwise the robot would
        # keep stepping in place even when vx/vy/omega are non-zero.
        if self._standing:
            self._build_steps(20)
            self._reprime_buf()
        else:
            if len(self._steps) >= 2:
                del self._steps[2:]
                while len(self._steps) < 20:
                    self._steps.append(self._next_step(self._steps[-1]))
            self._reprime_buf()

    # ──────────────────────────────────────────────────────────────────────────
    def _next_step(self, step):
        sx, sy, theta, side = step
        if side == 0:
            # From neutral standing (0,0,0,0) to first support foot (right)
            # We fix the right foot as our first support
            return [0.0, -self.d_hip, 0.0, -1]

        swing   = -side
        local_x = self.cmd_x
        local_y = swing * 2.0 * self.d_hip + self.cmd_y
        c, s    = np.cos(theta), np.sin(theta)
        wx = c * local_x - s * local_y + sx
        wy = s * local_x + c * local_y + sy
        return [float(wx), float(wy), float(theta + self.cmd_a), int(swing)]

    def _build_steps(self, n):
        self._steps = []
        # Initial neutral stance (ZMP at center of both feet)
        self._steps.append([0.0, 0.0, 0.0, 0])
        for _ in range(n - 1):
            self._steps.append(self._next_step(self._steps[-1]))

    def _pop_push(self, q):
        q.append(self._next_step(q[-1]))
        q.pop(0)

    # ──────────────────────────────────────────────────────────────────────────
    def _zmp(self, t_local, q):
        p0 = np.array(q[0][:2], float)
        p1 = np.array(q[1][:2], float)
        if t_local < self.T_ssp:
            return p0
        a = np.clip((t_local - self.T_ssp) / self.T_dsp, 0.0, 1.0)
        return (1.0 - a) * p0 + a * p1

    def _prime_buf(self):
        self._t = 0.0
        self._reprime_buf()

    def _reprime_buf(self):
        t = self._t
        q = [s[:] for s in self._steps]
        self._px.clear();  self._py.clear()
        for _ in range(self.Np):
            p = self._zmp(t, q)
            self._px.append(float(p[0]));  self._py.append(float(p[1]))
            t += self.dt
            if t >= self.T_step - 1e-9:
                t = 0.0;  self._pop_push(q)
        self._la_steps = [s[:] for s in q]
        self._la_t = t

    def _buf_advance(self):
        self._px.pop(0);  self._py.pop(0)
        p = self._zmp(self._la_t, self._la_steps)
        self._px.append(float(p[0]));  self._py.append(float(p[1]))
        self._la_t += self.dt
        if self._la_t >= self.T_step - 1e-9:
            self._la_t = 0.0;  self._pop_push(self._la_steps)

    # ──────────────────────────────────────────────────────────────────────────
    def _swing_init(self):
        tgt      = self._steps[1][:2]
        self._b0 = (self.rf.copy() if self._sp == +1 else self.lf.copy())
        self._b2 = np.array([tgt[0], tgt[1], 0.0])
        mid      = 0.5 * (self._b0[:2] + self._b2[:2])
        self._b1 = np.array([mid[0], mid[1], 2.0 * self.h_sw])

    def _bezier(self, t):
        """Smooth swing trajectory with zero velocity at both endpoints."""
        t = float(np.clip(t, 0.0, 1.0))

        # Quintic interpolation gives zero velocity and acceleration at
        # lift-off and landing for the horizontal motion.
        blend = 10.0*t**3 - 15.0*t**4 + 6.0*t**5
        xy = self._b0[:2] + blend * (self._b2[:2] - self._b0[:2])

        # Peak is h_sw at t=0.5; dz/dt is zero at t=0 and t=1.
        z = 16.0 * self.h_sw * t**2 * (1.0 - t)**2
        return np.array([xy[0], xy[1], z], dtype=float)

    def _update_feet(self):
        if self._new_step:
            self._swing_init()
            self._new_step = False

        current_side = self._steps[0][3]
        if current_side == 0:
            # Initial neutral stance: both feet on ground at their hip offsets
            self.lf = np.array([0.0,  self.d_hip, 0.0])
            self.rf = np.array([0.0, -self.d_hip, 0.0])
            return

        if self._t < self.T_ssp:
            sw = self._bezier(self._t / self.T_ssp)
        else:
            sw = self._b2.copy()

        if self._sp == +1:
            self.rf     = sw
            self.lf[:2] = self._steps[0][:2];  self.lf[2] = 0.0
        else:
            self.lf     = sw
            self.rf[:2] = self._steps[0][:2];  self.rf[2] = 0.0

    # ──────────────────────────────────────────────────────────────────────────
    def step(self):
        # Handle standing/settling phase
        if self._standing:
            # Keep both feet planted in neutral position during settling
            self._standing_timer += self.dt

            # Keep CoM centered during standing
            self.lf = np.array([0.0,  self.d_hip, 0.0])
            self.rf = np.array([0.0, -self.d_hip, 0.0])

            # Minimal CoM control for balance (no ZMP tracking during standing)
            pz_x = 0.0
            pz_y = 0.0

            # Check if settling time is complete
            if self._standing_timer >= self._settling_time:
                self._standing = False
                self._startup_complete = True
                # Enter initial DSP phase (both feet on ground for stability)
                self._initial_dsp = True
                self._initial_dsp_timer = 0.0
                # Reset time for walking phase
                self._t = 0.0
                self._new_step = True
            else:
                # Still settling - return standing state
                return dict(
                    com_x=0.0, com_y=0.0,
                    zmp_x=0.0, zmp_y=0.0,
                    ref_x=0.0, ref_y=0.0,
                    lf=self.lf.copy(), rf=self.rf.copy(),
                    phase=0,  # Standing = DSP-like
                    theta=0.0,
                    phase_rel=0.0,
                    side=0,   # Neutral standing
                    standing=True
                )

        # ── Initial DSP phase (smooth transition from standing to walking) ─────
        if self._initial_dsp:
            self._initial_dsp_timer += self.dt

            # Keep both feet planted in neutral position during initial DSP
            self.lf = np.array([0.0,  self.d_hip, 0.0])
            self.rf = np.array([0.0, -self.d_hip, 0.0])

            # Minimal CoM control for balance
            pz_x = 0.0
            pz_y = 0.0

            # Check if initial DSP phase is complete
            if self._initial_dsp_timer >= self._initial_dsp_time:
                self._initial_dsp = False
                # Let the normal phase logic handle the first step transition
                # Don't pre-set self._sp - let it sync with steps[0] in normal walking
                self._sp = 0  # Start from neutral, will sync with steps[0] in first walking iteration
                self._t = 0.0
                self._new_step = True
            else:
                # Still in initial DSP - return DSP-like state
                return dict(
                    com_x=0.0, com_y=0.0,
                    zmp_x=0.0, zmp_y=0.0,
                    ref_x=0.0, ref_y=0.0,
                    lf=self.lf.copy(), rf=self.rf.copy(),
                    phase=1,  # DSP
                    theta=0.0,
                    phase_rel=self._initial_dsp_timer / self._initial_dsp_time,
                    side=0,   # Neutral
                    initial_dsp=True
                )

        # Normal walking phase
        self._update_feet()

        pz_x = float(self._C @ self._sx)
        pz_y = float(self._C @ self._sy)
        self._ex += pz_x - self._px[0]
        self._ey += pz_y - self._py[0]

        ff_x = float(self.G @ self._px)
        ff_y = float(self.G @ self._py)
        ux = -self.Ks*self._ex - float(self.Kx @ self._sx) + ff_x
        uy = -self.Ks*self._ey - float(self.Kx @ self._sy) + ff_y
        self._sx = self._A @ self._sx + self._B * ux
        self._sy = self._A @ self._sy + self._B * uy

        self._buf_advance()

        self._t += self.dt
        if self._t >= self.T_step - 1e-9:
            self._t    = 0.0
            self._pop_push(self._steps)
            # Synchronize phase with the current step's side
            new_side = self._steps[0][3]
            if new_side != 0:
                self._sp = new_side
            self._new_step = True

        phase = 0 if self._t >= self.T_ssp else self._sp

        return dict(
            com_x=float(self._sx[0]), com_y=float(self._sy[0]),
            zmp_x=pz_x,               zmp_y=pz_y,
            ref_x=self._px[0],        ref_y=self._py[0],
            lf=self.lf.copy(),        rf=self.rf.copy(),
            phase=phase,
            theta=float(self._steps[0][2]),
            phase_rel=float(self._t / self.T_step),
            # Report neutral support during DSP so downstream single-support
            # feedback is not accidentally active while both feet are planted.
            side=int(phase),
            standing=False
        )

    # ──────────────────────────────────────────────────────────────────────────
    def run(self, t_sim=6.0, cmd_schedule=None):
        sched = sorted(cmd_schedule or [], key=lambda x: x[0])
        si    = 0
        keys  = ('com_x com_y zmp_x zmp_y ref_x ref_y '
                 'lx ly lz rx ry rz phase theta').split()
        hist  = {k: [] for k in keys}
        t = 0.0
        while t < t_sim:
            while si < len(sched) and t >= sched[si][0]:
                _, vx, vy, om = sched[si]
                self.set_command(vx, vy, om)
                si += 1
            r = self.step()
            for k in 'com_x com_y zmp_x zmp_y ref_x ref_y phase theta'.split():
                hist[k].append(r[k])
            for k, i in zip('lx ly lz'.split(), [0, 1, 2]):
                hist[k].append(r['lf'][i])
            for k, i in zip('rx ry rz'.split(), [0, 1, 2]):
                hist[k].append(r['rf'][i])
            t += self.dt
        return hist


# ══════════════════════════════════════════════════════════════════════════════
# Colour maps
# ══════════════════════════════════════════════════════════════════════════════
_PC   = {-1: '#ffdddd', 0: '#eeeeee',  1: '#dde8ff'}   # 2-D shade fill
_PCL  = {-1: 'tomato',  0: 'silver',   1: 'steelblue'} # line colour
_PL   = {-1: 'SSP Right (LFoot swings)',
          0: 'DSP',
          1: 'SSP Left  (RFoot swings)'}
_FACE = {-1: (1.0, 0.5, 0.5, 0.22),   # semi-transparent red  – SSP right
          0: (0.7, 0.7, 0.7, 0.30),   # semi-transparent grey – DSP
          1: (0.4, 0.6, 1.0, 0.22)}   # semi-transparent blue – SSP left


def _shade(ax, ts, phase):
    drawn, n, i = set(), len(phase), 0
    while i < n:
        ph = phase[i];  j = i
        while j < n and phase[j] == ph: j += 1
        lbl = _PL[ph] if ph not in drawn else None
        ax.axvspan(ts[i], ts[min(j, n-1)],
                   color=_PC[ph], alpha=0.55, label=lbl, zorder=0)
        drawn.add(ph);  i = j


def _cmd_lines(ax, sched, ts):
    for t0, *_ in sched:
        if t0 > ts[-1]: continue
        ax.axvline(t0, color='purple', lw=0.9, ls='--', alpha=0.8)


# ── Coloured polyline helpers ─────────────────────────────────────────────────
def _cline3(ax, x, y, z, ph_arr, lw=2.0, alpha=1.0):
    pts  = np.stack([x, y, z], axis=1)
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc   = Line3DCollection(segs,
                            colors=[_PCL[p] for p in ph_arr[:-1]],
                            linewidths=lw, alpha=alpha)
    ax.add_collection3d(lc)


def _cline2(ax, x, y, ph_arr, lw=1.8, alpha=0.9, ls='solid'):
    pts  = np.stack([x, y], axis=1)
    segs = [pts[i:i+2] for i in range(len(pts)-1)]
    lc   = LineCollection(segs,
                          colors=[_PCL[p] for p in ph_arr[:-1]],
                          linewidths=lw, linestyles=ls, alpha=alpha)
    ax.add_collection(lc)


# ── Foot rectangle patch (4 corners, Z=0) ────────────────────────────────────
def _foot_rect(px, py, theta, hw=0.045, hl=0.10):
    corners = np.array([[ hl,  hw], [ hl, -hw],
                        [-hl, -hw], [-hl,  hw]], float)
    c, s = np.cos(theta), np.sin(theta)
    R    = np.array([[c, -s], [s, c]])
    world = (R @ corners.T).T + np.array([px, py])
    return np.column_stack([world, np.zeros(4)])   # shape (4,3)


# ══════════════════════════════════════════════════════════════════════════════
def plot_results(hist, dt=0.01, cmd_schedule=None,
                 save_2d='preview_2d.png',
                 save_3d='preview_3d.png'):

    ts    = np.arange(len(hist['com_x'])) * dt
    phase = hist['phase']
    sched = cmd_schedule or []

    # ── 2-D time-series ───────────────────────────────────────────────────────
    fig, axes = plt.subplots(5, 1, figsize=(16, 16), sharex=True)
    fig.suptitle(
        'Preview Control — ZMP / CoM / Foot Trajectories\n'
        'Blue=SSP Left | Red=SSP Right | Grey=DSP | Purple dashes=command change',
        fontsize=10)

    specs = [
        ('ZMP Y Ref & CoM Y', 'Y (m)',
         [('ref_y', 'r-', 2.0, 'ZMP Y Ref'), ('com_y', 'k-', 1.5, 'CoM Y')]),
        ('ZMP X Ref & CoM X', 'X (m)',
         [('ref_x', 'b-', 2.0, 'ZMP X Ref'), ('com_x', 'k-', 1.5, 'CoM X')]),
        ('Foot Y', 'Y (m)',
         [('ly', 'steelblue', 1.5, 'LFoot Y'), ('ry', 'tomato', 1.5, 'RFoot Y')]),
        ('Foot X', 'X (m)',
         [('lx', 'steelblue', 1.5, 'LFoot X'), ('rx', 'tomato', 1.5, 'RFoot X')]),
        ('Foot Z — Swing Height', 'Z (m)',
         [('lz', 'steelblue', 1.5, 'LFoot Z'), ('rz', 'tomato', 1.5, 'RFoot Z')]),
    ]
    for ax, (title, ylabel, lines) in zip(axes, specs):
        _shade(ax, ts, phase)
        _cmd_lines(ax, sched, ts)
        for key, style, lw, label in lines:
            ax.plot(ts, hist[key], style, lw=lw, label=label, zorder=3)
        ax.set_ylabel(ylabel);  ax.set_title(title)
        ax.legend(loc='upper right', fontsize=8);  ax.grid(True, zorder=1)
    axes[-1].set_xlabel('Time (s)')

    ax0  = axes[0];  ylim = ax0.get_ylim()
    for t0, vx, vy, om in sched:
        if t0 > ts[-1]: continue
        ax0.text(t0 + 0.05, ylim[1] * 0.92,
                 f'vx={vx:+.2f}\nvy={vy:+.2f}\nω={om:+.2f}',
                 fontsize=6, va='top', color='purple', clip_on=True)

    h, l = axes[-1].get_legend_handles_labels()
    ph_h = [hh for hh, ll in zip(h, l) if 'SSP' in ll or ll == 'DSP']
    ph_l = [ll for ll in l             if 'SSP' in ll or ll == 'DSP']
    if ph_h:
        fig.legend(ph_h, ph_l, loc='lower center', ncol=3, fontsize=8,
                   bbox_to_anchor=(0.5, -0.005), framealpha=0.9)
    plt.tight_layout()
    plt.savefig(save_2d, dpi=150, bbox_inches='tight')
    print(f'Saved 2D: {save_2d}')
    plt.close(fig)

    # ══════════════════════════════════════════════════════════════════════════
    # 3-D figure
    # ══════════════════════════════════════════════════════════════════════════
    lx = np.array(hist['lx']); ly = np.array(hist['ly']); lz = np.array(hist['lz'])
    rx = np.array(hist['rx']); ry = np.array(hist['ry']); rz = np.array(hist['rz'])
    cx = np.array(hist['com_x']); cy = np.array(hist['com_y'])
    zx = np.array(hist['ref_x']); zy = np.array(hist['ref_y'])
    cz = np.full_like(cx, 0.22)   # constant CoM height for LIP
    zz = np.zeros_like(zx)        # ZMP on the ground
    ph = np.array(phase, dtype=int)
    th = np.array(hist['theta'])
    n  = len(ph)

    # foot landing indices
    ll_land = np.where((lz[:-1] > 0.002) & (lz[1:] < 0.002))[0]
    rl_land = np.where((rz[:-1] > 0.002) & (rz[1:] < 0.002))[0]

    step_stride = max(1, int(0.35 / dt))
    trans       = np.where(np.diff(ph) != 0)[0]   # phase-transition indices

    # ── figure layout ─────────────────────────────────────────────────────────
    fig3 = plt.figure(figsize=(19, 9))
    fig3.suptitle(
        '3-D Preview Control  —  SSP / DSP Phase Visualisation\n'
        'Line colour = phase  |  Ground patches = foot contact / support polygon  '
        '|  ◆ = phase transition',
        fontsize=10)

    # ════════════════════════════════════════════════════════════════════════
    # LEFT subplot : 3-D perspective
    # ════════════════════════════════════════════════════════════════════════
    ax3 = fig3.add_subplot(121, projection='3d')

    # ① Foot swing arcs — coloured by phase
    _cline3(ax3, lx, ly, lz, ph, lw=2.2)
    _cline3(ax3, rx, ry, rz, ph, lw=2.2)

    # ② CoM trajectory — coloured by phase
    _cline3(ax3, cx, cy, cz, ph, lw=2.0, alpha=0.90)

    # ③ ZMP reference on ground plane — coloured by phase (thinner, dashed feel)
    _cline3(ax3, zx, zy, zz, ph, lw=1.3, alpha=0.65)

    # ④ Vertical CoM → ZMP projection lines (every step_stride frames)
    for i in range(0, n-1, step_stride):
        ax3.plot([cx[i], zx[i]], [cy[i], zy[i]], [cz[i], 0.0],
                 color='gray', lw=0.6, ls=':', alpha=0.45)

    # ⑤ Foot-landing scatter
    ax3.scatter(lx[ll_land], ly[ll_land], lz[ll_land],
                c='steelblue', s=55, marker='v', zorder=5,
                depthshade=False, label='LFoot land')
    ax3.scatter(rx[rl_land], ry[rl_land], rz[rl_land],
                c='tomato', s=55, marker='v', zorder=5,
                depthshade=False, label='RFoot land')

    # ⑥ Ground-plane foot / support-polygon patches  ←  KEY NEW ELEMENT
    #    Walk through phase runs; at each run draw the appropriate patch(es)
    i = 0
    while i < n:
        cur_ph = ph[i];  j = i
        while j < n and ph[j] == cur_ph: j += 1
        mid    = (i + j) // 2          # representative sample index
        theta  = float(th[mid])
        fc     = _FACE[cur_ph]

        lf_mid = np.array([lx[mid], ly[mid]])
        rf_mid = np.array([rx[mid], ry[mid]])

        if cur_ph == 0:   # DSP — draw both foot patches
            for fp in [_foot_rect(*lf_mid, theta),
                       _foot_rect(*rf_mid, theta)]:
                ax3.add_collection3d(
                    Poly3DCollection([fp], alpha=fc[3],
                                     facecolor=fc[:3],
                                     edgecolor='dimgray', linewidth=0.5))
        elif cur_ph == -1:   # SSP right — only right (support) foot
            fp = _foot_rect(*rf_mid, theta)
            ax3.add_collection3d(
                Poly3DCollection([fp], alpha=fc[3],
                                 facecolor=fc[:3],
                                 edgecolor='dimgray', linewidth=0.4))
        else:              # SSP left — only left (support) foot
            fp = _foot_rect(*lf_mid, theta)
            ax3.add_collection3d(
                Poly3DCollection([fp], alpha=fc[3],
                                 facecolor=fc[:3],
                                 edgecolor='dimgray', linewidth=0.4))
        i = j

    # ⑦ Phase-transition diamonds on CoM path
    for ti in trans:
        col = _PCL.get(ph[ti+1], 'gray')
        ax3.scatter([cx[ti]], [cy[ti]], [cz[ti]],
                    c=col, s=35, marker='D', zorder=7,
                    edgecolors='k', linewidths=0.6, depthshade=False)

    # ⑧ Heading arrows
    for i in range(0, n-1, step_stride):
        ax3.quiver(cx[i], cy[i], cz[i],
                   0.025*np.cos(th[i]), 0.025*np.sin(th[i]), 0,
                   color='orange', lw=1.5, arrow_length_ratio=0.4)

    ax3.set_xlabel('X (m)');  ax3.set_ylabel('Y (m)');  ax3.set_zlabel('Z (m)')
    ax3.set_zlim(0, 0.30)
    ax3.view_init(elev=28, azim=-55)
    ax3.set_title('3-D Perspective\n'
                  'Blue=SSP-L  Red=SSP-R  Grey=DSP\n'
                  'Top line=CoM  Bottom line=ZMP ref  Patches=foot contacts',
                  fontsize=8)

    # ════════════════════════════════════════════════════════════════════════
    # RIGHT subplot : top-down
    # ════════════════════════════════════════════════════════════════════════
    ax2 = fig3.add_subplot(122)

    # foot arcs
    _cline2(ax2, lx, ly, ph, lw=1.8)
    _cline2(ax2, rx, ry, ph, lw=1.8)

    # CoM path
    _cline2(ax2, cx, cy, ph, lw=1.6, alpha=0.75)

    # ZMP reference (dashed)
    _cline2(ax2, zx, zy, ph, lw=1.0, alpha=0.60, ls='dashed')

    # foot landing markers
    ax2.scatter(lx[ll_land], ly[ll_land], c='steelblue', s=90, marker='o',
                zorder=5, edgecolors='navy', linewidths=0.5)
    ax2.scatter(rx[rl_land], ry[rl_land], c='tomato',    s=90, marker='o',
                zorder=5, edgecolors='darkred', linewidths=0.5)

    # phase-transition diamonds
    for ti in trans:
        col = _PCL.get(ph[ti+1], 'gray')
        ax2.plot(cx[ti], cy[ti], 'D', ms=5, color=col,
                 markeredgecolor='k', markeredgewidth=0.5, zorder=7)

    # heading arrows
    for i in range(0, n-1, step_stride):
        ax2.annotate('',
                     xy=(cx[i]+0.030*np.cos(th[i]),
                         cy[i]+0.030*np.sin(th[i])),
                     xytext=(cx[i], cy[i]),
                     arrowprops=dict(arrowstyle='->', color='orange', lw=1.5))

    # command change markers
    for t0, vx, vy, om in sched:
        idx = min(int(t0 / dt), n-1)
        ax2.plot(cx[idx], cy[idx], 'P', ms=11, color='purple', zorder=8,
                 markeredgecolor='white', markeredgewidth=0.8)
        ax2.annotate(f'vx={vx:+.2f}\nvy={vy:+.2f}\nω={om:+.2f}',
                     xy=(cx[idx], cy[idx]),
                     xytext=(cx[idx]+0.04, cy[idx]+0.03),
                     fontsize=6, color='purple', clip_on=True,
                     arrowprops=dict(arrowstyle='->', color='purple', lw=0.7))

    ax2.set_aspect('equal');  ax2.grid(True, alpha=0.35)
    ax2.set_xlabel('X (m)');  ax2.set_ylabel('Y (m)')
    ax2.set_title('Top-down — Footprints, ZMP (dashed) & Phase\n'
                  '◆=SSP↔DSP transition  |  ✛=command change', fontsize=8)
    ax2.autoscale()

    # ── shared legend ─────────────────────────────────────────────────────────
    elems = [
        Line2D([0],[0], color='steelblue', lw=2.5, label='SSP Left  (LFoot support)'),
        Line2D([0],[0], color='tomato',    lw=2.5, label='SSP Right (RFoot support)'),
        Line2D([0],[0], color='silver',    lw=2.5, label='DSP (both feet)'),
        Line2D([0],[0], color='steelblue', lw=1.2, ls='--', label='ZMP ref — SSP-L'),
        Line2D([0],[0], color='tomato',    lw=1.2, ls='--', label='ZMP ref — SSP-R'),
        Line2D([0],[0], color='silver',    lw=1.2, ls='--', label='ZMP ref — DSP'),
        Line2D([0],[0], color='orange',    lw=1.5, label='Heading arrow'),
        Line2D([0],[0], color='steelblue', lw=0, marker='o', ms=7,
               markeredgecolor='navy', label='LFoot landing'),
        Line2D([0],[0], color='tomato',    lw=0, marker='o', ms=7,
               markeredgecolor='darkred', label='RFoot landing'),
        Line2D([0],[0], color='gray',      lw=0, marker='D', ms=6,
               markeredgecolor='k', label='Phase transition ◆'),
        Line2D([0],[0], color='purple',    lw=0, marker='P', ms=8,
               label='Command change ✛'),
        mpatches.Patch(facecolor=_FACE[-1][:3], alpha=0.7,
                       edgecolor='gray', label='SSP-R support patch (red)'),
        mpatches.Patch(facecolor=_FACE[1][:3],  alpha=0.7,
                       edgecolor='gray', label='SSP-L support patch (blue)'),
        mpatches.Patch(facecolor=_FACE[0][:3],  alpha=0.7,
                       edgecolor='gray', label='DSP both-feet patch (grey)'),
    ]
    fig3.legend(handles=elems, loc='lower center', ncol=5, fontsize=7.5,
                bbox_to_anchor=(0.5, 0.0), framealpha=0.95)
    plt.tight_layout(rect=[0, 0.09, 1, 1])
    plt.savefig(save_3d, dpi=150, bbox_inches='tight')
    print(f'Saved 3D: {save_3d}')
    plt.close(fig3)


# ══════════════════════════════════════════════════════════════════════════════
class InteractiveAnimator:
    def __init__(self, pc, history_len=600, ankle_z=0.035):
        self.pc = pc
        self.dt = pc.dt
        self.history_len = history_len
        self.ankle_z = ankle_z   # Vertical offset for G1 ankle from sole

        # Simulation state
        self.vx, self.vy, self.omega = 0.0, 0.0, 0.0

        # Data history for 2D plots
        self.keys = ('com_x com_y zmp_x zmp_y ref_x ref_y '
                     'lx ly lz rx ry rz phase theta').split()
        self.hist = {k: [0.0] * history_len for k in self.keys}
        self.ts = np.linspace(-history_len * self.dt, 0, history_len)

        # Setup Figure
        self.fig = plt.figure(figsize=(18, 10))
        self.fig.canvas.manager.set_window_title('Biped Preview Control - Unitree G1')

        # 3D Axis
        self.ax3 = self.fig.add_subplot(121, projection='3d')
        self.ax3.view_init(elev=25, azim=-60)

        # 2D Rolling Axes (stacked on the right)
        # We'll use 3 subplots for Y, X, and Z trajectories
        self.ax_y = self.fig.add_subplot(322)
        self.ax_x = self.fig.add_subplot(324)
        self.ax_z = self.fig.add_subplot(326)
        self.axes_2d = [self.ax_y, self.ax_x, self.ax_z]

        for ax in self.axes_2d:
            ax.grid(True, alpha=0.3)
            ax.set_xlim(self.ts[0], self.ts[-1])

        self.ax_y.set_title("Lateral Trajectories (Y)")
        self.ax_x.set_title("Forward Trajectories (X)")
        self.ax_z.set_title("Foot Heights (Z)")

        # Plot elements (3D)
        self.line_com3, = self.ax3.plot([], [], [], 'k-', lw=1.5, alpha=0.9, label='CoM Path')
        self.line_zmp3, = self.ax3.plot([], [], [], 'r--', lw=1.0, alpha=0.5, label='ZMP Ref')
        
        # Robot Body (Stick-figure)
        self.line_pelvis,   = self.ax3.plot([], [], [], 'k-', lw=3, label='Pelvis')
        self.line_torso,    = self.ax3.plot([], [], [], 'k-', lw=3, label='Torso')
        self.line_lleg,     = self.ax3.plot([], [], [], 'steelblue', lw=2.5, label='Left Leg')
        self.line_rleg,     = self.ax3.plot([], [], [], 'tomato',    lw=2.5, label='Right Leg')
        self.line_com_proj, = self.ax3.plot([], [], [], 'k:', lw=1, alpha=0.5, label='CoM Proj')
        self.head_scat      = self.ax3.scatter([], [], [], c='k', s=80, marker='o')

        # Foot indicators (Soles)
        self.line_lf_sole, = self.ax3.plot([], [], [], 'steelblue', lw=2, alpha=0.8)
        self.line_rf_sole, = self.ax3.plot([], [], [], 'tomato',    lw=2, alpha=0.8)
        self.scat_land     = self.ax3.scatter([], [], [], c='k', s=20)

        # Ground Grid (Dynamic)
        grid_size = 2.0
        gx = np.arange(-grid_size, grid_size + 0.1, 0.5)
        gy = np.arange(-grid_size, grid_size + 0.1, 0.5)
        for x in gx:
            self.ax3.plot([x, x], [gy[0], gy[-1]], [0, 0], color='lightgray', lw=0.5, alpha=0.3, zorder=0)
        for y in gy:
            self.ax3.plot([gx[0], gx[-1]], [y, y], [0, 0], color='lightgray', lw=0.5, alpha=0.3, zorder=0)

        # Plot elements (2D)
        self.line_com_y, = self.ax_y.plot(self.ts, self.hist['com_y'], 'k-', lw=1.2, label='CoM Y')
        self.line_ref_y, = self.ax_y.plot(self.ts, self.hist['ref_y'], 'r--', lw=1.0, label='ZMP Y')

        self.line_com_x, = self.ax_x.plot(self.ts, self.hist['com_x'], 'k-', lw=1.2, label='CoM X')
        self.line_ref_x, = self.ax_x.plot(self.ts, self.hist['ref_x'], 'b--', lw=1.0, label='ZMP X')

        self.line_lz, = self.ax_z.plot(self.ts, self.hist['lz'], 'steelblue', lw=1.5, label='LFoot Z')
        self.line_rz, = self.ax_z.plot(self.ts, self.hist['rz'], 'tomato',    lw=1.5, label='RFoot Z')

        # Text Overlay
        self.txt = self.fig.text(0.02, 0.95, '', family='monospace', verticalalignment='top', fontsize=10,
                                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Event handling
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

        print("\n" + "="*50)
        print("INTERACTIVE MODE ACTIVE")
        print("-" * 50)
        print("  W / S : Forward / Backward (vx)")
        print("  A / D : Left / Right (vy)")
        print("  Q / E : Turn CCW / CW (omega)")
        print("  SPACE : Stop (zero commands)")
        print("  ESC   : Reset CoM to 0,0")
        print("="*50 + "\n")

    def on_key(self, event):
        dv, dw = 0.05, 0.1
        if event.key == 'w': self.vx += dv
        elif event.key == 's': self.vx -= dv
        elif event.key == 'a': self.vy += dv/2
        elif event.key == 'd': self.vy -= dv/2
        elif event.key == 'q': self.omega += dw
        elif event.key == 'e': self.omega -= dw
        elif event.key == ' ':
            self.vx = self.vy = self.omega = 0.0
        elif event.key == 'escape':
            self.pc._sx[:] = 0.0
            self.pc._sy[:] = 0.0
            self.pc._reprime_buf()

        self.vx = np.clip(self.vx, -0.5, 0.5)
        self.vy = np.clip(self.vy, -0.2, 0.2)
        self.omega = np.clip(self.omega, -1.0, 1.0)
        self.pc.set_command(self.vx, self.vy, self.omega)

    def update(self, frame):
        # Step simulation (run multiple steps per frame for visual speed)
        steps_per_frame = 3
        for _ in range(steps_per_frame):
            r = self.pc.step()
            for k in 'com_x com_y zmp_x zmp_y ref_x ref_y phase theta'.split():
                self.hist[k].pop(0)
                self.hist[k].append(r[k])
            flat_feet = [r['lf'][0], r['lf'][1], r['lf'][2],
                         r['rf'][0], r['rf'][1], r['rf'][2]]
            for i, k in enumerate('lx ly lz rx ry rz'.split()):
                self.hist[k].pop(0)
                self.hist[k].append(flat_feet[i])

        tail = 100
        cx, cy = np.array(self.hist['com_x'][-tail:]), np.array(self.hist['com_y'][-tail:])
        zx, zy = np.array(self.hist['ref_x'][-tail:]), np.array(self.hist['ref_y'][-tail:])
        cz = np.full_like(cx, self.pc.zc + self.ankle_z)   # CoM is above ankle
        zz = np.full_like(zx, self.ankle_z)                # ZMP/Ground reference plane

        # Current state for stick figure
        cx_now, cy_now = cx[-1], cy[-1]
        cz_now = cz[-1]
        theta_now = self.hist['theta'][-1]

        self.line_com3.set_data(cx, cy)
        self.line_com3.set_3d_properties(cz)
        self.line_zmp3.set_data(zx, zy)
        self.line_zmp3.set_3d_properties(zz)

        # Robot Body (Stick Figure)
        # Hips (offset from CoM, rotated by current heading)
        c_th, s_th = np.cos(theta_now), np.sin(theta_now)
        lx_hip = cx_now - s_th * self.pc.d_hip
        ly_hip = cy_now + c_th * self.pc.d_hip
        rx_hip = cx_now + s_th * self.pc.d_hip
        ry_hip = cy_now - c_th * self.pc.d_hip
        
        self.line_pelvis.set_data([lx_hip, rx_hip], [ly_hip, ry_hip])
        self.line_pelvis.set_3d_properties([cz_now, cz_now])
        
        self.line_torso.set_data([cx_now, cx_now], [cy_now, cy_now])
        self.line_torso.set_3d_properties([cz_now, cz_now + 0.35])
        
        self.head_scat._offsets3d = ([cx_now], [cy_now], [cz_now + 0.45])

        # CoM Projection to Ground
        self.line_com_proj.set_data([cx_now, cx_now], [cy_now, cy_now])
        self.line_com_proj.set_3d_properties([cz_now, 0])

        # Feet current position
        lx, ly, lz = self.hist['lx'][-1], self.hist['ly'][-1], self.hist['lz'][-1] + self.ankle_z
        rx, ry, rz = self.hist['rx'][-1], self.hist['ry'][-1], self.hist['rz'][-1] + self.ankle_z
        
        # Legs (connecting hips to ankles)
        self.line_lleg.set_data([lx_hip, lx], [ly_hip, ly])
        self.line_lleg.set_3d_properties([cz_now, lz])
        self.line_rleg.set_data([rx_hip, rx], [ry_hip, ry])
        self.line_rleg.set_3d_properties([cz_now, rz])

        # Realistic Foot Soles (17cm x 6cm based on URDF)
        # Ankle is at x=0.0 in local frame, heel is at -0.05, toe at +0.12
        def get_foot_corners(px, py, pz, theta):
            corners_local = np.array([
                [ 0.12,  0.03], [ 0.12, -0.03], 
                [-0.05, -0.03], [-0.05,  0.03], [ 0.12,  0.03]
            ])
            c, s = np.cos(theta), np.sin(theta)
            R = np.array([[c, -s], [s, c]])
            pts = (R @ corners_local.T).T + np.array([px, py])
            return pts[:, 0], pts[:, 1], np.full(5, pz - self.ankle_z)

        lfx, lfy, lfz = get_foot_corners(lx, ly, lz, theta_now)
        rfx, rfy, rfz = get_foot_corners(rx, ry, rz, theta_now)
        
        self.line_lf_sole.set_data(lfx, lfy)
        self.line_lf_sole.set_3d_properties(lfz)
        self.line_rf_sole.set_data(rfx, rfy)
        self.line_rf_sole.set_3d_properties(rfz)

        # Auto-follow camera
        self.ax3.set_xlim(cx[-1]-0.8, cx[-1]+0.8)
        self.ax3.set_ylim(cy[-1]-0.8, cy[-1]+0.8)
        self.ax3.set_zlim(0, 1.0)

        # Update 2D lines
        self.line_com_y.set_ydata(self.hist['com_y'])
        self.line_ref_y.set_ydata(self.hist['ref_y'])
        self.line_com_x.set_ydata(self.hist['com_x'])
        self.line_ref_x.set_ydata(self.hist['ref_x'])
        self.line_lz.set_ydata(self.hist['lz'])
        self.line_rz.set_ydata(self.hist['rz'])

        # Rescale 2D Y-limits if needed
        for ax in self.axes_2d:
            ax.relim()
            ax.autoscale_view()

        # Update text
        self.txt.set_text(
            f"COMMANDS:\n"
            f"  vx:    {self.vx:+.2f} m/s\n"
            f"  vy:    {self.vy:+.2f} m/s\n"
            f"  omega: {self.omega:+.2f} rad/s\n\n"
            f"STATE:\n"
            f"  CoM: ({cx[-1]:.2f}, {cy[-1]:.2f})\n"
            f"  Phase: {self.hist['phase'][-1]}"
        )

        return [self.line_com3, self.line_zmp3, self.line_lf_sole, self.line_rf_sole,
                self.line_pelvis, self.line_torso, self.line_lleg, self.line_rleg,
                self.line_com_proj, self.head_scat, self.line_com_y, self.line_ref_y, 
                self.line_com_x, self.line_ref_x, self.line_lz, self.line_rz, self.txt]


# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--static', action='store_true', help='Run in static mode (generate PNGs)')
    parser.add_argument('--t-sim', type=float, default=12.0, help='Simulation time for static mode')
    args = parser.parse_args()

    pc = PreviewControl(zc=0.720, g=9.81, dt=0.01)

    if not args.static:
        animator = InteractiveAnimator(pc)
        ani = FuncAnimation(animator.fig, animator.update, interval=30, blit=False)
        plt.show()
    else:
        print(f'Ks={pc.Ks:.3f}   Kx={pc.Kx}')
        schedule = [
            (0.0,  0.30,  0.00,  0.00),   # fast forward
            (4.0,  0.30,  0.00,  1.00),   # forward + turn left
            (7.0,  0.30,  0.00,  0.00),   # forward in new heading
            (10.0, 0.00,  0.00,  0.00),   # stop
        ]

        print('\nCommand schedule:')
        for t, vx, vy, om in schedule:
            print(f'  t={t:5.1f}s  vx={vx:+.3f} m/s  '
                  f'vy={vy:+.3f} m/s  ω={om:+.3f} rad/s')

        hist = pc.run(t_sim=args.t_sim, cmd_schedule=schedule)
        plot_results(hist, dt=pc.dt, cmd_schedule=schedule)


if __name__ == '__main__':
    main()
