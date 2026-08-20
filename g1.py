import numpy as np
import genesis as gs

gs.init(backend=gs.cpu)

scene = gs.Scene(
    viewer_options=gs.options.ViewerOptions(
        camera_pos=(3.0, -3.0, 2.5),
        camera_lookat=(0.0, 0.0, 1.0),
        camera_fov=40,
    ),
    rigid_options=gs.options.RigidOptions(
        enable_joint_limit=True,
    ),
    show_viewer=True,
)

scene.add_entity(gs.morphs.Plane())

g1 = scene.add_entity(
    gs.morphs.URDF(
        file='g1_description/g1_23dof.urdf',
        fixed=False,
        pos=(0, 0, 0.77),
    ),
)

scene.build()

# ── Pisahkan floating base (6 DOF) dari motor joints ──────────────────────────
n_total  = g1.n_dofs          # biasanya 29 = 6 (base) + 23 (motor)
n_base   = 6                  # free-floating: 3 translasi + 3 rotasi
n_motors = n_total - n_base   # = 23 untuk g1_23dof

# Index DOF motor saja
motor_dofs = list(range(n_base, n_total))

# ── Gains hanya untuk motor joints ─────────────────────────────────────────────
kp = np.zeros(n_total)
kv = np.zeros(n_total)
kp[n_base:] = 200.0   # position gain
kv[n_base:] = 10.0    # velocity / damping gain

g1.set_dofs_kp(kp)
g1.set_dofs_kv(kv)

# ── Postur berdiri: semua joint = 0, kecuali lutut sedikit ditekuk ─────────────
# Sesuaikan indeks jika urutan joint di URDF kamu berbeda
standing_pose = np.zeros(n_motors)

# Contoh penyesuaian lutut (cek nama joint di URDF untuk index yang tepat)
# left_knee  ≈ indeks 4, right_knee ≈ indeks 10  (tergantung URDF)
# standing_pose[4]  = 0.3   # left knee bend  (radian)
# standing_pose[10] = 0.3   # right knee bend

# ── Set posisi awal sebelum simulasi ───────────────────────────────────────────
g1.set_dofs_position(
    position=standing_pose,
    dofs_idx_local=motor_dofs,
)

# ── Loop utama ─────────────────────────────────────────────────────────────────
while True:
    # Perintahkan PD controller mempertahankan postur di setiap step
    g1.control_dofs_position(
        position=standing_pose,
        dofs_idx_local=motor_dofs,
    )
    scene.step()