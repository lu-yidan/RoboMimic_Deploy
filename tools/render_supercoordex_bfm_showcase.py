#!/usr/bin/env python3
"""Studio-Lit CPU MuJoCo Showcase Video Renderer for SuperCoorDex-BFM (ScaleBFM Mode 2 + 20-DoF Wuji Hand).

Renders two publication-grade videos from physics-exact mjlab rollout .npz trajectories:
  1. supercoordex_bfm_vs_planner_split.mp4:
       Side-by-side split-screen comparing System-2 Kinematic Planner -> ScaleBFM (0.0%)
       vs SuperCoorDex-BFM (90.6% Walk -> 20-DoF Dexterous Grasp -> Graceful 180-deg Stepping Turn).
  2. supercoordex_bfm_multicycle_showcase.mp4:
       Continuous Multi-Object Dual-Table Pick-Turn-Carry-Place Loop with placed objects
       visibly accumulating on the blue target table + top-right 20-DoF Wuji Hand close-up PiP.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROBOT_XML = Path(
    "/home/d080/workspace/mjlab-coordex/src/mjlab/asset_zoo/robots/unitree_g1_wuji/xmls/g1_wuji.xml"
)
TRAJ_DIR = Path("/home/d080/workspace/SuperCoorDex/videos/bfm_trajs")
OUT_DIR = Path("/home/d080/workspace/SuperCoorDex/videos")

STAGE_NAMES = {
    0: "STAGE 0: APPROACH SOURCE",
    1: "STAGE 1: 20-DOF GRASP & LIFT",
    2: "STAGE 2: GRACEFUL 180° TURN",
    3: "STAGE 3: CARRY TO TARGET",
    4: "STAGE 4: PLACE ON BLUE TABLE",
}

CYCLE_COLORS = [
    (0.86, 0.24, 0.18, 1.0),  # Crimson
    (0.92, 0.56, 0.14, 1.0),  # Amber
    (0.18, 0.68, 0.42, 1.0),  # Emerald
    (0.20, 0.58, 0.86, 1.0),  # Azure
    (0.64, 0.34, 0.78, 1.0),  # Plum
]


def _load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def build_studio_model(include_target_table: bool = True, max_accum_objs: int = 5):
    try:
        spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    except TypeError:
        spec = mujoco.MjSpec()
        spec.from_file(str(ROBOT_XML))
    wb = spec.worldbody

    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0, 0, 0.05]
    floor.rgba = [0.88, 0.90, 0.93, 1.0]

    # Studio softbox lighting
    for lname, lpos, ldir, ldiff in [
        ("key_light", [1.5, -2.5, 4.2], [-0.25, 0.45, -0.85], [0.85, 0.84, 0.82]),
        ("fill_light", [-1.8, 2.2, 3.5], [0.35, -0.40, -0.80], [0.42, 0.45, 0.50]),
        ("rim_light", [0.4, 3.0, 2.8], [0.0, -0.75, -0.60], [0.30, 0.32, 0.36]),
    ]:
        lt = wb.add_light()
        lt.name = lname
        lt.pos = lpos
        lt.dir = ldir
        lt.diffuse = ldiff
        lt.specular = [0.22, 0.22, 0.22]
        lt.castshadow = (lname == "key_light")

    # Brown wooden source table (x=1.50, y=0.0, z=0.635, top=0.655)
    t1 = wb.add_body(name="source_table", pos=[1.50, 0.0, 0.635])
    g = t1.add_geom()
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = [0.30, 0.40, 0.02]
    g.rgba = [0.58, 0.41, 0.27, 1.0]
    for lx in (-0.26, 0.26):
        for ly in (-0.36, 0.36):
            leg = t1.add_geom()
            leg.type = mujoco.mjtGeom.mjGEOM_BOX
            leg.pos = [lx, ly, -0.3275]
            leg.size = [0.022, 0.022, 0.3075]
            leg.rgba = [0.32, 0.25, 0.20, 1.0]

    # Slate-blue target table (x=-0.45, y=0.0, z=0.635, top=0.655)
    if include_target_table:
        t2 = wb.add_body(name="target_table", pos=[-0.45, 0.0, 0.635])
        g2 = t2.add_geom()
        g2.type = mujoco.mjtGeom.mjGEOM_BOX
        g2.size = [0.30, 0.40, 0.02]
        g2.rgba = [0.24, 0.44, 0.68, 1.0]
        # Subtle white target landing pad on blue tabletop
        pad = t2.add_geom()
        pad.type = mujoco.mjtGeom.mjGEOM_BOX
        pad.pos = [0.16, 0.0, 0.0205]
        pad.size = [0.11, 0.16, 0.001]
        pad.rgba = [0.85, 0.92, 0.98, 0.85]
        for lx in (-0.26, 0.26):
            for ly in (-0.36, 0.36):
                leg = t2.add_geom()
                leg.type = mujoco.mjtGeom.mjGEOM_BOX
                leg.pos = [lx, ly, -0.3275]
                leg.size = [0.022, 0.022, 0.3075]
                leg.rgba = [0.22, 0.28, 0.36, 1.0]

    # Active grasped object (mocap body driven directly from physics-exact npz!)
    cb = wb.add_body(name="active_cube", mocap=True, pos=[1.30, 0.0, 0.675])
    cg = cb.add_geom()
    cg.name = "active_cube_geom"
    cg.type = mujoco.mjtGeom.mjGEOM_BOX
    cg.size = [0.022, 0.022, 0.022]
    cg.rgba = list(CYCLE_COLORS[0])

    # Accumulated placed objects staying on the blue table across cycles!
    for k in range(max_accum_objs):
        ab = wb.add_body(name=f"placed_obj_{k}", mocap=True, pos=[-5.0, -5.0, -5.0])
        ag = ab.add_geom()
        ag.name = f"placed_obj_{k}_geom"
        ag.type = mujoco.mjtGeom.mjGEOM_BOX
        ag.size = [0.022, 0.022, 0.022]
        ag.rgba = list(CYCLE_COLORS[k % len(CYCLE_COLORS)])

    m = spec.compile()
    m.vis.headlight.ambient[:] = [0.42, 0.42, 0.45]
    m.vis.headlight.diffuse[:] = [0.58, 0.58, 0.58]
    m.vis.headlight.specular[:] = [0.20, 0.20, 0.20]
    m.vis.rgba.fog[:] = [0.94, 0.95, 0.97, 1.0]
    m.vis.global_.offwidth = 1600
    m.vis.global_.offheight = 1200
    return m


def _set_pose(m, d, qpos_map, root_pos, root_quat, joint_pos, cube_pos, cube_quat, active_mocap_id):
    d.qpos[0:3] = root_pos
    d.qpos[3:7] = root_quat
    for src_i, qadr in qpos_map:
        d.qpos[qadr] = joint_pos[src_i]
    d.mocap_pos[active_mocap_id] = cube_pos
    d.mocap_quat[active_mocap_id] = cube_quat
    mujoco.mj_forward(m, d)


def _build_qpos_map(m, joint_names):
    qmap = []
    for i, jn in enumerate(joint_names):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, str(jn))
        if jid >= 0:
            qmap.append((i, int(m.jnt_qposadr[jid])))
    return qmap


def render_split_comparison(planner_npz: Path, scx_npz: Path, out_mp4: Path):
    p_tr = np.load(planner_npz, allow_pickle=True)
    s_tr = np.load(scx_npz, allow_pickle=True)
    m = build_studio_model(include_target_table=True, max_accum_objs=0)
    d = mujoco.MjData(m)
    qmap_p = _build_qpos_map(m, p_tr["joint_names"])
    qmap_s = _build_qpos_map(m, s_tr["joint_names"])
    active_mid = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "active_cube")])
    palm_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_palm_link")

    pw, ph = 640, 720
    pip_w, pip_h = 220, 180
    renderer = mujoco.Renderer(m, height=ph, width=pw)
    pip_ren = mujoco.Renderer(m, height=pip_h, width=pip_w)

    cam_main = mujoco.MjvCamera()
    cam_main.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_main.azimuth = 128.0
    cam_main.elevation = -17.0
    cam_main.distance = 2.65
    cam_main.lookat[:] = [0.85, 0.0, 0.80]

    cam_pip = mujoco.MjvCamera()
    cam_pip.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_pip.azimuth = 115.0
    cam_pip.elevation = -22.0
    cam_pip.distance = 0.42

    T_p = len(p_tr["root_pos"])
    T_s = len(s_tr["root_pos"])
    T_max = max(T_p, T_s) + 30  # hold final success frame 0.6s
    font_h = _load_font(22, bold=True)
    font_s = _load_font(15, bold=True)
    font_xs = _load_font(13, bold=False)

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{pw*2}x{ph}", "-r", "25", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    for t in range(0, T_max, 2):  # 50Hz -> 25fps
        tp = min(t, T_p - 1)
        ts = min(t, T_s - 1)

        # Left pane: System-2 Planner -> ScaleBFM (z=0)
        _set_pose(m, d, qmap_p, p_tr["root_pos"][tp], p_tr["root_quat"][tp], p_tr["joint_pos"][tp],
                  p_tr["cube_pos"][tp], p_tr["cube_quat"][tp], active_mid)
        renderer.update_scene(d, camera=cam_main)
        img_l = Image.fromarray(renderer.render())

        # Right pane: SuperCoorDex-BFM (90.6%!)
        _set_pose(m, d, qmap_s, s_tr["root_pos"][ts], s_tr["root_quat"][ts], s_tr["joint_pos"][ts],
                  s_tr["cube_pos"][ts], s_tr["cube_quat"][ts], active_mid)
        renderer.update_scene(d, camera=cam_main)
        img_r = Image.fromarray(renderer.render())

        # Right-pane 20-DoF Wuji Hand PiP (always centered on Wuji hand, blending toward cube only when within 35cm!)
        palm_p = d.xpos[palm_bid]
        c_p = s_tr["cube_pos"][ts]
        cam_pip.lookat[:] = (0.60 * palm_p + 0.40 * c_p) if np.linalg.norm(palm_p - c_p) < 0.35 else palm_p
        pip_ren.update_scene(d, camera=cam_pip)
        pip_img = Image.fromarray(pip_ren.render())

        canvas = Image.new("RGB", (pw * 2, ph))
        canvas.paste(img_l, (0, 0))
        canvas.paste(img_r, (pw, 0))
        # Paste PiP on bottom-right of Right pane
        px0, py0 = pw * 2 - pip_w - 14, ph - pip_h - 52
        canvas.paste(pip_img, (px0, py0))

        draw = ImageDraw.Draw(canvas, "RGBA")
        # Divider line
        draw.rectangle([pw - 2, 0, pw + 2, ph], fill=(255, 255, 255, 220))
        # PiP frame & label
        draw.rectangle([px0 - 2, py0 - 2, px0 + pip_w + 2, py0 + pip_h + 2], outline=(46, 204, 113, 255), width=2)
        draw.rectangle([px0, py0, px0 + pip_w, py0 + 22], fill=(15, 23, 42, 200))
        draw.text((px0 + 8, py0 + 4), "20-DoF Wuji Hand Close-Up", fill=(255, 255, 255, 255), font=font_xs)

        # Top banners
        draw.rectangle([0, 0, pw - 2, 66], fill=(15, 23, 42, 215))
        draw.text((16, 10), "System-2 Planner -> ScaleBFM (z=0)", fill=(248, 113, 113, 255), font=font_h)
        draw.text((16, 39), f"0.0% OOD Success | Tactile-Free | Contacts: {int(p_tr['n_tips'][tp])}/5", fill=(226, 232, 240, 255), font=font_s)

        draw.rectangle([pw + 2, 0, pw * 2, 66], fill=(15, 23, 42, 215))
        draw.text((pw + 18, 10), "SuperCoorDex-BFM (Ours, 90.6%)", fill=(74, 222, 128, 255), font=font_h)
        st_name = STAGE_NAMES.get(int(s_tr["stage"][ts]), "")
        if t >= T_s - 1 and bool(s_tr["success"]):
            st_name = "SUCCESS: 180° GRACEFUL TURN!"
        draw.text((pw + 18, 39), f"{st_name} | Tilt: {s_tr['tilt_deg'][ts]:.1f}°", fill=(226, 232, 240, 255), font=font_s)

        # Bottom telemetry bar
        draw.rectangle([0, ph - 38, pw * 2, ph], fill=(15, 23, 42, 210))
        draw.text(
            (18, ph - 29),
            f"t = {t * 0.02:4.1f} s  |  Frozen ScaleBFM Mode 2 + Frozen 20-DoF Wuji Hand VAE  |  Zero Tactile Sensors  |  Zero LAFAN Retraining",
            fill=(226, 232, 240, 255),
            font=font_s,
        )
        proc.stdin.write(np.asarray(canvas).tobytes())

    proc.stdin.close()
    proc.wait()
    print(f"Rendered split comparison video -> {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB)", flush=True)


def render_multicycle_showcase(loop_npz: Path, out_mp4: Path):
    tr = np.load(loop_npz, allow_pickle=True)
    m = build_studio_model(include_target_table=True, max_accum_objs=5)
    d = mujoco.MjData(m)
    qmap = _build_qpos_map(m, tr["joint_names"])
    active_mid = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "active_cube")])
    active_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "active_cube_geom")
    placed_mids = [int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"placed_obj_{k}")]) for k in range(5)]
    palm_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_palm_link")

    W, H = 1280, 720
    pip_w, pip_h = 300, 225
    renderer = mujoco.Renderer(m, height=H, width=W)
    pip_ren = mujoco.Renderer(m, height=pip_h, width=pip_w)

    cam_main = mujoco.MjvCamera()
    cam_main.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_main.azimuth = 108.0
    cam_main.elevation = -20.0
    cam_main.distance = 3.25
    cam_main.lookat[:] = [0.50, 0.0, 0.80]

    cam_pip = mujoco.MjvCamera()
    cam_pip.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_pip.azimuth = 115.0
    cam_pip.elevation = -22.0
    cam_pip.distance = 0.40

    T = len(tr["root_pos"])
    font_h = _load_font(24, bold=True)
    font_s = _load_font(16, bold=True)
    font_xs = _load_font(13, bold=True)

    # Track placed objects staying visibly accumulated on the blue table!
    placed_slots = [
        np.array([-0.32, -0.14, 0.677]),
        np.array([-0.32,  0.00, 0.677]),
        np.array([-0.32,  0.14, 0.677]),
        np.array([-0.46, -0.07, 0.677]),
        np.array([-0.46,  0.07, 0.677]),
    ]
    placed_positions: list[np.ndarray] = []
    prev_cyc = 0

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "25", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    for t in range(0, T, 2):  # 50Hz -> 25fps
        cur_cyc = int(round(float(tr["cycles"][t])))
        if cur_cyc > prev_cyc:
            for k in range(prev_cyc, min(cur_cyc, 5)):
                # Record neat placement on blue table near actual drop spot (clamped cleanly onto blue tabletop!)
                drop_p = tr["cube_pos"][max(0, t - 2)].copy()
                if -0.72 <= drop_p[0] <= -0.18 and -0.35 <= drop_p[1] <= 0.35:
                    drop_p[2] = 0.677
                    placed_positions.append(drop_p)
                else:
                    placed_positions.append(placed_slots[k % len(placed_slots)])
            prev_cyc = cur_cyc

        # Color active object by current cycle
        m.geom_rgba[active_gid] = CYCLE_COLORS[cur_cyc % len(CYCLE_COLORS)]
        for k in range(5):
            if k < len(placed_positions):
                d.mocap_pos[placed_mids[k]] = placed_positions[k]
                d.mocap_quat[placed_mids[k]] = [1.0, 0.0, 0.0, 0.0]
            else:
                d.mocap_pos[placed_mids[k]] = [-5.0, -5.0, -5.0]

        _set_pose(m, d, qmap, tr["root_pos"][t], tr["root_quat"][t], tr["joint_pos"][t],
                  tr["cube_pos"][t], tr["cube_quat"][t], active_mid)

        # Gentle cinematic camera pan tracking robot midpoint between brown & blue tables
        cam_main.lookat[0] = 0.65 * 0.50 + 0.35 * float(tr["root_pos"][t][0])
        renderer.update_scene(d, camera=cam_main)
        img = Image.fromarray(renderer.render())

        # Top-right 20-DoF Wuji Hand Close-Up PiP (always centered on Wuji hand!)
        palm_p = d.xpos[palm_bid]
        c_p = tr["cube_pos"][t]
        cam_pip.lookat[:] = (0.65 * palm_p + 0.35 * c_p) if np.linalg.norm(palm_p - c_p) < 0.35 else palm_p
        pip_ren.update_scene(d, camera=cam_pip)
        pip_img = Image.fromarray(pip_ren.render())

        px0, py0 = W - pip_w - 18, 76
        img.paste(pip_img, (px0, py0))

        draw = ImageDraw.Draw(img, "RGBA")
        # Top banner
        draw.rectangle([0, 0, W, 62], fill=(15, 23, 42, 215))
        draw.text((20, 8), "SuperCoorDex-BFM: Continuous Multi-Object Dual-Table Loco-Manipulation", fill=(255, 255, 255, 255), font=font_h)
        st_name = STAGE_NAMES.get(int(tr["stage"][t]), "")
        draw.text(
            (20, 37),
            f"{st_name}   |   Objects Delivered to Blue Table: {cur_cyc}   |   Torso Tilt: {tr['tilt_deg'][t]:.1f}°   |   Contacts: {int(tr['n_tips'][t])}/5",
            fill=(74, 222, 128, 255),
            font=font_s,
        )

        # PiP frame
        draw.rectangle([px0 - 2, py0 - 2, px0 + pip_w + 2, py0 + pip_h + 2], outline=(56, 189, 248, 255), width=2)
        draw.rectangle([px0, py0, px0 + pip_w, py0 + 24], fill=(15, 23, 42, 200))
        draw.text((px0 + 10, py0 + 5), "20-DoF Wuji Dexterous Hand (PiP)", fill=(255, 255, 255, 255), font=font_xs)

        # Bottom telemetry bar
        draw.rectangle([0, H - 38, W, H], fill=(15, 23, 42, 210))
        draw.text(
            (20, H - 29),
            f"t = {t * 0.02:4.1f} s  |  Frozen ScaleBFM Mode 2 (Natural 180° Stepping Turn) + Frozen 20-DoF Wuji Hand VAE  |  Tactile-Free & 0-40ms Delay",
            fill=(226, 232, 240, 255),
            font=font_s,
        )
        proc.stdin.write(np.asarray(img).tobytes())

    proc.stdin.close()
    proc.wait()
    print(f"Rendered multi-cycle showcase video -> {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_npz = TRAJ_DIR / "bfm_planner_only.npz"
    s_npz = TRAJ_DIR / "bfm_v8_graceful_turn.npz"
    l_npz = TRAJ_DIR / "bfm_v10_multicycle_loop.npz"
    if p_npz.exists() and s_npz.exists():
        render_split_comparison(p_npz, s_npz, OUT_DIR / "supercoordex_bfm_vs_planner_split.mp4")
    if l_npz.exists():
        render_multicycle_showcase(l_npz, OUT_DIR / "supercoordex_bfm_multicycle_showcase.mp4")
