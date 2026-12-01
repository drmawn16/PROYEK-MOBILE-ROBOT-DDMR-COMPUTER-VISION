"""
kinect_follow.py - Robot DDMR + Kinect v1
Fitur:
  1. Deteksi Ukuran Fisik Obstacle 3D (Lebar x Tinggi cm & Jarak m) + Bounding Box
  2. Pengecekan Clearance Dinamis Mengikuti Arah Haluan/Lintasan ke Skeleton Target
  3. Gestur Panggil Tepat 1 Tangan (1 Tangan = Goal Locked, 0 atau 2 Tangan = Stop)
  4. Kontrol Haluan Closed-Loop (F / L / R / S) + Safety Distance 80 cm
  5. Evaluasi Performa Sistem Real-Time pada HUD (Akurasi %, Presisi %, Error Jarak & Sudut)
  6. Perekam Video MP4 Bawaan (Tekan [V] untuk Rekam POV Kamera 640x480 & Dashboard 1280x720)

Kontrol Keyboard:
  - [V]     : Mulai / Berhenti Rekam Video MP4
  - [G]     : Ganti Jarak Referensi Kalibrasi (AUTO -> 1.0m -> 1.5m -> 2.0m -> 2.5m -> 3.0m)
  - [F]     : Toggle Fullscreen
  - [Q/ESC] : Berhenti & Keluar
"""
import argparse
from collections import deque
import datetime
import math
import os
import socket
import struct
import sys
import textwrap
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


# =============================================================================
# KONFIGURASI ROBOT & SENSOR (satuan meter & derajat)
# =============================================================================
@dataclass
class Cfg:
    fx: float = 571.26
    fy: float = 571.26
    cx: float = 320.0
    cy: float = 240.0
    cam_height: float = 0.85       # tinggi aktual lensa Kinect ke lantai (meter)
    robot_half_width: float = 0.25 # setengah lebar terluar roda robot (meter)
    side_margin: float = 0.08      # margin aman samping bodi robot (8 cm)
    h_min: float = 0.08            # filter lantai (< 8 cm dianggap lantai)
    h_max: float = 1.70            # batas tinggi obstacle (meter)

    # Ambang jarak keselamatan (kalibrasi depth Kinect v1: 0.80 m - 4.0 m)
    standoff: float = 0.80         # safety distance berhenti di depan manusia (80 cm)
    bumper_stop_dist: float = 0.55 # batas darurat rintangan tepat di depan bumper saat berputar
    max_skel_range: float = 4.00   # batas maksimal deteksi skeleton Kinect v1 (4.0 m)

    # Kontrol Haluan & Trajectory
    align_tol: float = 8.0         # deadband haluan lurus (+-8 deg -> maju F; >8 deg -> koreksi L/R)
    max_bearing: float = 28.0      # batas sudut pandang horizontal Kinect v1 (+-28 derajat)
    person_clear: float = 0.50     # margin bebas di depan manusia
    min_pts: int = 20              # minimal titik 3D untuk dianggap obstacle valid
    blind_frac: float = 0.60       # >60% piksel tengah tak terbaca -> blind zone (< 80 cm)
    confirm_frames: int = 3        # jumlah frame aman berturut-turut sebelum FORWARD
    stride: int = 4                # downsample point cloud (4 -> 160x120)
    num_arcs: int = 9              # jumlah kandidat garis haluan

    # True = Angkat TEPAT 1 tangan -> Jalan otonom; 0 atau 2 tangan -> Stop
    hold_gesture: bool = True


# =============================================================================
# EVALUASI PERFORMA SISTEM REAL-TIME (AKURASI, PRESISI & ERROR)
# =============================================================================
@dataclass
class PerfMetrics:
    has_data: bool
    accuracy_pct: float
    precision_pct: float
    err_dist_cm: float
    err_angle_deg: float
    std_z_cm: float
    ref_dist_m: Optional[float]


class PerformanceMonitor:
    """Menghitung akurasi, presisi (repeatability), dan galat sistem secara real-time."""
    REF_PRESETS = [None, 1.0, 1.5, 2.0, 2.5, 3.0]

    def __init__(self, window: int = 30):
        self.z_hist = deque(maxlen=window)
        self.joint_ratio_hist = deque(maxlen=window)
        self._ref_idx = 0

    @property
    def ref_dist(self) -> Optional[float]:
        return self.REF_PRESETS[self._ref_idx]

    def cycle_ref_dist(self):
        self._ref_idx = (self._ref_idx + 1) % len(self.REF_PRESETS)
        self.z_hist.clear()
        lbl = f"{self.ref_dist:.1f} m" if self.ref_dist is not None else "AUTO"
        print(f"[KALIBRASI] Jarak Referensi Acuan -> {lbl}")

    def update(self, target, obs_info) -> PerfMetrics:
        z_meas = None
        err_angle = 0.0
        joint_ratio = 1.0

        if target is not None:
            z_meas = float(target.z)
            err_angle = abs(float(target.bearing))
            if target.joints is not None:
                valid_j = int(np.isfinite(target.joints[:, 2]).sum())
                joint_ratio = valid_j / 20.0
        elif obs_info.detected and math.isfinite(obs_info.dist_z):
            z_meas = float(obs_info.dist_z)
            err_angle = abs(math.degrees(math.atan2(obs_info.center_x, max(z_meas, 0.1))))

        if z_meas is None:
            return PerfMetrics(False, 0.0, 0.0, 0.0, 0.0, 0.0, self.ref_dist)

        self.z_hist.append(z_meas)
        self.joint_ratio_hist.append(joint_ratio)

        z_arr = np.array(self.z_hist, dtype=np.float64)
        mean_z = max(float(np.mean(z_arr)), 0.30)

        # 1. Hitung Presisi dari simpangan baku residu (detrended agar gerak wajar tidak dianggap noise)
        if len(z_arr) >= 4:
            t = np.arange(len(z_arr), dtype=np.float64)
            slope, intercept = np.polyfit(t, z_arr, 1)
            z_pred = slope * t[-1] + intercept
            residuals = z_arr - (slope * t + intercept)
            std_z = float(np.std(residuals))
        else:
            z_pred = float(np.median(z_arr))
            std_z = float(np.std(z_arr)) if len(z_arr) > 1 else 0.0

        prec_sensor = max(0.0, min(100.0, 100.0 * (1.0 - std_z / mean_z)))
        avg_joint_pct = float(np.mean(self.joint_ratio_hist)) * 100.0
        precision_pct = 0.85 * prec_sensor + 0.15 * avg_joint_pct

        # 2. Hitung Error Jarak & Akurasi terhadap Referensi Ground-Truth atau Referensi Terfilter
        if self.ref_dist is not None:
            err_dist_m = abs(z_meas - self.ref_dist)
            accuracy_pct = max(0.0, min(100.0, 100.0 * (1.0 - err_dist_m / max(self.ref_dist, 0.1))))
        else:
            err_dist_m = abs(z_meas - z_pred)
            acc_dist = max(0.0, min(100.0, 100.0 * (1.0 - err_dist_m / mean_z)))
            accuracy_pct = 0.85 * acc_dist + 0.15 * avg_joint_pct

        return PerfMetrics(
            has_data=True,
            accuracy_pct=accuracy_pct,
            precision_pct=precision_pct,
            err_dist_cm=err_dist_m * 100.0,
            err_angle_deg=err_angle,
            std_z_cm=std_z * 100.0,
            ref_dist_m=self.ref_dist,
        )


# =============================================================================
# PEREKAM VIDEO POV KAMERA & DASHBOARD (MP4)
# =============================================================================
class DualVideoRecorder:
    def __init__(self, out_dir: str = "rekaman_kinect", fps: float = 20.0):
        self.out_dir = out_dir
        self.fps = fps
        self.recording = False
        self.pov_writer = None
        self.hud_writer = None
        self.pov_path = ""
        self.hud_path = ""
        self.start_time = 0.0

    def toggle(self, cv2):
        if self.recording:
            self.stop()
        else:
            self.start(cv2)

    def start(self, cv2):
        os.makedirs(self.out_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.pov_path = os.path.join(self.out_dir, f"pov_kinect_{ts}.mp4")
        self.hud_path = os.path.join(self.out_dir, f"hud_kinect_{ts}.mp4")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.pov_writer = cv2.VideoWriter(self.pov_path, fourcc, self.fps, (640, 480))
        self.hud_writer = cv2.VideoWriter(self.hud_path, fourcc, self.fps, (1280, 720))
        self.recording = True
        self.start_time = time.time()
        print(f"[REC START] Merekam POV ke: {self.pov_path}")

    def write(self, pov_frame: np.ndarray, hud_frame: np.ndarray):
        if not self.recording:
            return
        if self.pov_writer is not None:
            self.pov_writer.write(pov_frame)
        if self.hud_writer is not None:
            self.hud_writer.write(hud_frame)

    def elapsed_sec(self) -> float:
        return (time.time() - self.start_time) if self.recording else 0.0

    def stop(self):
        if not self.recording:
            return
        self.recording = False
        if self.pov_writer is not None:
            self.pov_writer.release()
            self.pov_writer = None
        if self.hud_writer is not None:
            self.hud_writer.release()
            self.hud_writer = None
        print(f"[REC SAVED] Video POV tersimpan di: {self.pov_path}")
        print(f"[REC SAVED] Video HUD tersimpan di: {self.hud_path}")


# =============================================================================
# DETEKSI UKURAN OBSTACLE & GEOMETRI 3D
# =============================================================================
@dataclass
class ObstacleInfo:
    detected: bool
    dist_z: float
    center_x: float
    x_min: float
    x_max: float
    width_m: float
    height_m: float
    y_min: float
    y_max: float


@dataclass
class ArcCandidate:
    curvature: float
    pts_xz: np.ndarray
    safe: bool
    goal_err: float


def make_points(depth_m: np.ndarray, cfg: Cfg):
    s = cfg.stride
    d = depth_m[::s, ::s]
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]]
    u, v = u * s, v * s
    ok = (d > 0.3) & (d < 6.0)
    Z = d[ok]
    u_ok = u[ok]
    v_ok = v[ok]
    X = (u_ok - cfg.cx) * Z / cfg.fx
    Yup = cfg.cam_height - (v_ok - cfg.cy) * Z / cfg.fy
    return X, Yup, Z, u_ok, v_ok


def _obs_height_mask(Yup, cfg: Cfg):
    return (Yup > cfg.h_min) & (Yup < cfg.h_max)


def get_obstacle_points(X, Yup, Z, target, cfg: Cfg):
    m = _obs_height_mask(Yup, cfg) & (Z < 4.3)
    if target is not None:
        dist_to_target = np.hypot(X - target.x, Z - target.z)
        m = m & (dist_to_target > 0.45)
    return X[m], Yup[m], Z[m], m


def analyze_obstacle(Xo, Yo, Zo, cfg: Cfg) -> ObstacleInfo:
    in_search = np.abs(Xo) <= 1.50
    if int(in_search.sum()) < cfg.min_pts:
        return ObstacleInfo(False, math.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    Xs, Ys, Zs = Xo[in_search], Yo[in_search], Zo[in_search]
    z_near = float(np.percentile(Zs, 5))

    cluster = Zs <= (z_near + 0.40)
    if int(cluster.sum()) < cfg.min_pts:
        return ObstacleInfo(False, math.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    Xc, Yc, Zc = Xs[cluster], Ys[cluster], Zs[cluster]
    x_min = float(np.percentile(Xc, 2))
    x_max = float(np.percentile(Xc, 98))
    y_min = max(0.0, float(np.percentile(Yc, 2)))
    y_max = float(np.percentile(Yc, 98))

    width_m = max(0.05, x_max - x_min)
    height_m = max(0.05, y_max - y_min)
    center_x = 0.5 * (x_min + x_max)
    dist_z = float(np.percentile(Zc, 5))

    return ObstacleInfo(True, dist_z, center_x, x_min, x_max, width_m, height_m, y_min, y_max)


def bumper_min_distance(Xo, Zo, cfg: Cfg) -> float:
    m = (np.abs(Xo) <= (cfg.robot_half_width + 0.05)) & (Zo < 1.0)
    if int(m.sum()) < cfg.min_pts:
        return math.inf
    return float(np.percentile(Zo[m], 5))


def blind_ratio(depth_m: np.ndarray) -> float:
    h, w = depth_m.shape
    roi = depth_m[int(h * 0.35):int(h * 0.75), int(w * 0.30):int(w * 0.70)]
    return float((roi <= 0).mean())


def path_to_target_blocked(Xo, Zo, target, cfg: Cfg) -> bool:
    if target is None or Xo.size == 0:
        return False

    tx, tz = target.x, target.z
    goal_dist = math.hypot(tx, tz)
    if goal_dist <= 0.4:
        return False

    ux, uz = tx / goal_dist, tz / goal_dist
    along = Xo * ux + Zo * uz
    perp = np.abs(-Xo * uz + Zo * ux)

    half_clearance = cfg.robot_half_width + cfg.side_margin
    blocking = (along > 0.25) & (along < goal_dist - cfg.person_clear) & (perp <= half_clearance)
    return int(blocking.sum()) >= cfg.min_pts


def compute_trajectory_rollout(Xo, Zo, target, cfg: Cfg) -> Tuple[List[ArcCandidate], Optional[ArcCandidate]]:
    goal_z = min(target.z, 3.8) if target is not None else 2.5
    arc_len = max(1.0, goal_z)
    s_vals = np.linspace(0.35, arc_len, 24)
    curvatures = np.linspace(-0.52, 0.52, cfg.num_arcs)

    Xo_sub = Xo[::2]
    Zo_sub = Zo[::2]
    clearance_sq = (cfg.robot_half_width + cfg.side_margin) ** 2

    candidates: List[ArcCandidate] = []
    for k in curvatures:
        if abs(k) < 1e-4:
            xs = np.zeros_like(s_vals)
            zs = s_vals.copy()
        else:
            r = 1.0 / k
            phi = k * s_vals
            xs = r * (1.0 - np.cos(phi))
            zs = r * np.sin(phi)

        pts_xz = np.column_stack((xs, zs))

        safe = True
        if Xo_sub.size > 0:
            dx = xs[:, None] - Xo_sub[None, :]
            dz = zs[:, None] - Zo_sub[None, :]
            d2 = dx * dx + dz * dz
            hits_per_step = (d2 < clearance_sq).sum(axis=1)
            if int(hits_per_step.max()) >= 4:
                safe = False

        if target is not None:
            dists = np.hypot(xs - target.x, zs - target.z)
            goal_err = float(dists.min())
        else:
            goal_err = abs(k)

        candidates.append(ArcCandidate(float(k), pts_xz, safe, goal_err))

    best = min(candidates, key=lambda c: c.goal_err)
    return candidates, best


def project_3d_to_cam(x_m: float, y_up_m: float, z_m: float, cfg: Cfg) -> Optional[Tuple[int, int]]:
    if z_m <= 0.15:
        return None
    u = int(cfg.cx + x_m * cfg.fx / z_m)
    v = int(cfg.cy + (cfg.cam_height - y_up_m) * cfg.fy / z_m)
    u = max(-2000, min(2640, u))
    v = max(-2000, min(2480, v))
    return (u, v)


def project_floor_to_cam(x_m: float, z_m: float, cfg: Cfg) -> Optional[Tuple[int, int]]:
    return project_3d_to_cam(x_m, 0.0, z_m, cfg)


# =============================================================================
# MULTI-SKELETON & DETEKSI GESTUR TANGAN (KINECT SDK v1.8)
# =============================================================================
BONES = [
    (0, 1), (1, 2), (2, 3),
    (2, 4), (4, 5), (5, 6), (6, 7),
    (2, 8), (8, 9), (9, 10), (10, 11),
    (0, 12), (12, 13), (13, 14), (14, 15),
    (0, 16), (16, 17), (17, 18), (18, 19)
]
SPINE = 1
SHOULDER_CENTER = 2
HEAD = 3
WRIST_LEFT, HAND_LEFT = 6, 7
WRIST_RIGHT, HAND_RIGHT = 10, 11


@dataclass
class Person:
    slot: int
    state: int
    z: float
    x: float
    bearing: float
    pos: np.ndarray
    joints: Optional[np.ndarray] = None
    left_hand_up: bool = False
    right_hand_up: bool = False

    @property
    def any_hand_up(self) -> bool:
        return self.left_hand_up or self.right_hand_up

    @property
    def one_hand_up(self) -> bool:
        return self.left_hand_up ^ self.right_hand_up

    @property
    def two_hands_up(self) -> bool:
        return self.left_hand_up and self.right_hand_up


def detect_hand_raise(joints: np.ndarray) -> Tuple[bool, bool]:
    if np.isfinite(joints[SHOULDER_CENTER, 1]):
        ref_y = float(joints[SHOULDER_CENTER, 1])
    elif np.isfinite(joints[HEAD, 1]):
        ref_y = float(joints[HEAD, 1]) - 0.18
    elif np.isfinite(joints[SPINE, 1]):
        ref_y = float(joints[SPINE, 1]) + 0.22
    else:
        return False, False

    left_up = False
    if np.isfinite(joints[HAND_LEFT, 1]) and joints[HAND_LEFT, 1] > ref_y + 0.10:
        left_up = True
    elif np.isfinite(joints[WRIST_LEFT, 1]) and joints[WRIST_LEFT, 1] > ref_y + 0.05:
        left_up = True

    right_up = False
    if np.isfinite(joints[HAND_RIGHT, 1]) and joints[HAND_RIGHT, 1] > ref_y + 0.10:
        right_up = True
    elif np.isfinite(joints[WRIST_RIGHT, 1]) and joints[WRIST_RIGHT, 1] > ref_y + 0.05:
        right_up = True

    return left_up, right_up


def parse_people(states: np.ndarray, positions: np.ndarray, all_joints: np.ndarray) -> List[Person]:
    people = []
    for i in range(len(states)):
        st = int(states[i])
        if st == 0:
            continue
        if st == 2 and np.isfinite(all_joints[i, SPINE]).all() and all_joints[i, SPINE, 2] > 0.3:
            x, _, z = all_joints[i, SPINE]
            joints = all_joints[i]
            l_up, r_up = detect_hand_raise(joints)
        elif np.isfinite(positions[i]).all() and positions[i, 2] > 0.3:
            x, _, z = positions[i]
            joints = None
            l_up, r_up = False, False
        else:
            continue
        x, z = float(x), float(z)
        people.append(Person(i, st, z, x, math.degrees(math.atan2(x, z)), positions[i], joints, l_up, r_up))
    return people


def select_target(people: List[Person], locked_slot: Optional[int], cfg: Cfg) -> Optional[Person]:
    tracked = [p for p in people if p.state == 2]
    if not tracked:
        return None

    if locked_slot is not None:
        for p in tracked:
            if p.slot == locked_slot:
                return p

    callers = [p for p in tracked if p.one_hand_up]
    if callers:
        in_cone = [p for p in callers if abs(p.bearing) <= cfg.max_bearing]
        cands = in_cone if in_cone else callers
        return min(cands, key=lambda p: p.z)

    in_cone = [p for p in tracked if abs(p.bearing) <= cfg.max_bearing]
    cands = in_cone if in_cone else tracked
    return min(cands, key=lambda p: p.z)


def project_joint(p, cfg: Cfg) -> Optional[Tuple[int, int]]:
    if not np.isfinite(p).all() or p[2] <= 0.1:
        return None
    return int(cfg.cx + p[0] * cfg.fx / p[2]), int(cfg.cy - p[1] * cfg.fy / p[2])


# =============================================================================
# KONTROLER KEPUTUSAN DDMR (TEPAT 1 TANGAN = AKTIF, 2 TANGAN = STOP)
# =============================================================================
@dataclass
class Decision:
    cmd: str
    called: bool
    locked_slot: Optional[int]
    ok_streak: int
    bumper_danger: bool
    path_blocked: bool
    correcting_heading: bool
    standoff_reached: bool
    gesture_text: str
    reasons: List[str] = field(default_factory=list)


class Controller:
    def __init__(self, cfg: Cfg):
        self.cfg = cfg
        self._ok = 0
        self._latched_call = False
        self.locked_slot: Optional[int] = None

    def update(self, bumper_dist: float, is_blind: bool, person: Optional[Person],
               path_blocked: bool) -> Decision:
        c, why = self.cfg, []

        called = False
        gesture_text = "TIDAK ADA SKELETON"

        if person is not None:
            if c.hold_gesture:
                if person.two_hands_up:
                    called = False
                    self.locked_slot = None
                    gesture_text = "2 TANGAN TERANGKAT (TIDAK VALID / STOP)"
                elif person.one_hand_up:
                    called = True
                    self.locked_slot = person.slot
                    sisi = "KIRI" if person.left_hand_up else "KANAN"
                    gesture_text = f"1 TANGAN {sisi} TERANGKAT (GOAL LOCKED)"
                else:
                    called = False
                    self.locked_slot = None
                    gesture_text = "TANGAN TURUN (STANDBY / STOP)"
            else:
                if person.two_hands_up:
                    self._latched_call = False
                    self.locked_slot = None
                    gesture_text = "2 TANGAN TERANGKAT (STOP)"
                elif person.one_hand_up:
                    self._latched_call = True
                    self.locked_slot = person.slot
                called = self._latched_call
                if called and not person.two_hands_up:
                    gesture_text = "GOAL LOCKED (OTONOM)"
                elif not called and not person.two_hands_up:
                    gesture_text = "MENUNGGU ANGKAT 1 TANGAN"
        else:
            self._latched_call = False
            self.locked_slot = None

        bumper_danger = (bumper_dist < c.bumper_stop_dist) or is_blind
        standoff_reached = (person is not None and person.z <= c.standoff)

        if is_blind:
            why.append("BLIND ZONE (<0.80m) - ROBOT STOP")
        elif bumper_danger:
            why.append(f"OBSTACLE MENEMPEL BUMPER ({bumper_dist:.2f}m) - STOP")

        if path_blocked:
            why.append("JALUR MENUJU TARGET TERHALANG OBSTACLE - STOP")

        if person is None:
            why.append("MANUSIA TIDAK TERDETEKSI (MAKS 4.0m)")
        else:
            if person.two_hands_up:
                why.append("2 TANGAN TERANGKAT: ANGKAT 1 TANGAN SAJA UNTUK JALAN")
            elif not called:
                why.append("STANDBY: ANGKAT 1 TANGAN UNTUK MEMANGGIL")
            if standoff_reached:
                why.append(f"SAFETY DISTANCE 80 CM TERCAPAI ({person.z:.2f} m)")
            if abs(person.bearing) > c.max_bearing:
                why.append(f"DI LUAR SUDUT LENSA KINECT ({person.bearing:+.0f} deg)")

        if why:
            self._ok = 0
            return Decision("S", called, self.locked_slot, 0, bumper_danger,
                            path_blocked, False, standoff_reached, gesture_text, why)

        if abs(person.bearing) > c.align_tol:
            self._ok = 0
            if person.bearing > 0:
                return Decision("R", called, self.locked_slot, 0, False,
                                False, True, False, gesture_text,
                                [f"JALUR BEBAS -> PUTAR KANAN ({person.bearing:+.1f} deg -> 0 deg)"])
            else:
                return Decision("L", called, self.locked_slot, 0, False,
                                False, True, False, gesture_text,
                                [f"JALUR BEBAS -> PUTAR KIRI ({person.bearing:+.1f} deg -> 0 deg)"])

        self._ok += 1
        if self._ok >= c.confirm_frames:
            return Decision("F", called, self.locked_slot, self._ok, False, False, False, False,
                            gesture_text, [f"JALUR HIJAU AMAN ({person.bearing:+.1f} deg) - ROBOT MAJU"])
        return Decision("S", called, self.locked_slot, self._ok, False, False, False, False,
                        gesture_text, [f"VALIDASI STABILITAS FRAME ({self._ok}/{c.confirm_frames})"])


# =============================================================================
# KOMUNIKASI ROBOT, BRIDGE & SIMULATOR INTERAKTIF
# =============================================================================
class DryRunLink:
    def __init__(self):
        self._last = None

    def send(self, cmd: str):
        if cmd != self._last:
            names = {"F": "FORWARD (MAJU)", "L": "TURN LEFT (KIRI)", "R": "TURN RIGHT (KANAN)", "S": "STOP"}
            print(f"[ROBOT DRY-RUN] CMD -> {cmd} ({names.get(cmd, cmd)})")
            self._last = cmd

    def close(self):
        pass


class SerialLink:
    def __init__(self, port: str, baud: int = 115200):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.05)
        time.sleep(1.5)

    def send(self, cmd: str):
        self.ser.write((cmd + "\n").encode())

    def close(self):
        try:
            self.ser.write(b"S\n")
        finally:
            self.ser.close()


class BridgeSource:
    MAGIC = b"KB02"
    W, H, NJ, MAX_SKEL = 640, 480, 20, 6
    HEAD = struct.Struct("<4s6B")
    SIZE_P = MAX_SKEL * 3 * 4
    SIZE_J = MAX_SKEL * NJ * 3 * 4
    SIZE_D = W * H * 2

    def __init__(self, host="127.0.0.1", port=9999, timeout=3.0, wait_sec=10.0):
        deadline = time.time() + wait_sec
        last_err = None
        self.sock = None
        while time.time() < deadline:
            try:
                self.sock = socket.create_connection((host, port), timeout=timeout)
                self.sock.settimeout(timeout)
                break
            except OSError as e:
                last_err = e
                time.sleep(0.4)
        if self.sock is None:
            raise last_err

    def _recv(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Koneksi ke KinectBridge.exe terputus")
            buf += chunk
        return bytes(buf)

    def read(self):
        unpacked = self.HEAD.unpack(self._recv(self.HEAD.size))
        if unpacked[0] != self.MAGIC:
            raise ValueError("Format paket salah. Pastikan KinectBridge.cs terbaru sudah di-compile.")
        states = np.array(unpacked[1:], dtype=np.uint8)
        positions = np.frombuffer(self._recv(self.SIZE_P), dtype="<f4").reshape(self.MAX_SKEL, 3).astype(np.float64)
        all_joints = np.frombuffer(self._recv(self.SIZE_J), dtype="<f4").reshape(self.MAX_SKEL, self.NJ, 3).astype(np.float64)
        depth = np.frombuffer(self._recv(self.SIZE_D), dtype="<u2").reshape(self.H, self.W)
        return parse_people(states, positions, all_joints), depth.astype(np.float32) / 1000.0

    def close(self):
        self.sock.close()


class InteractiveSimSource:
    def __init__(self, cfg: Cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.px = 0.0
        self.pz = 2.60
        self.hands_mode = 0
        self.obstacle = False
        self.obs_x = 0.0

    def handle_key(self, key: int):
        if key == ord(" "):
            self.hands_mode = (self.hands_mode + 1) % 3
        elif key in (ord("w"), ord("W")):
            self.pz = max(0.55, self.pz - 0.15)
        elif key in (ord("s"), ord("S")):
            self.pz = min(4.35, self.pz + 0.15)
        elif key in (ord("a"), ord("A")):
            self.px = max(-1.60, self.px - 0.12)
        elif key in (ord("d"), ord("D")):
            self.px = min(1.60, self.px + 0.12)
        elif key in (ord("o"), ord("O")):
            self.obstacle = not self.obstacle
        elif key in (ord("b"), ord("B")):
            if abs(self.obs_x) < 0.1:
                self.obs_x = -0.55
            elif self.obs_x < 0:
                self.obs_x = 0.55
            else:
                self.obs_x = 0.0
        elif key in (ord("r"), ord("R")):
            self.reset()

    def read(self):
        c = self.cfg
        v = np.arange(480, dtype=np.float32)[:, None]
        depth = np.full((480, 640), 4.5, dtype=np.float32)
        floor_mask = v > (c.cy + 4)
        floor_z = np.where(floor_mask, c.cam_height * c.fy / np.maximum(v - c.cy, 1.0), 4.5)
        valid_floor = floor_mask & (floor_z > 0.4) & (floor_z < 4.5)
        depth = np.where(valid_floor, floor_z, depth)

        x, z = self.px, self.pz
        u_c = int(c.cx + x * c.fx / z)
        v_top = max(0, int(c.cy - 0.80 * c.fy / z))
        v_bot = min(480, int(c.cy - (-0.95) * c.fy / z))
        hw = max(14, int(0.22 * c.fx / z))
        u1, u2 = max(0, u_c - hw), min(640, u_c + hw)
        if u2 > u1 and v_bot > v_top:
            depth[v_top:v_bot, u1:u2] = z

        if z < 0.70:
            depth[150:380, 180:460] = 0.0

        if self.obstacle:
            z_obs = min(1.50, max(0.65, z - 0.65))
            u_obs_c = int(c.cx + self.obs_x * c.fx / z_obs)
            vo_top = max(0, int(c.cy - 0.25 * c.fy / z_obs))
            vo_bot = min(480, int(c.cy - (-0.30) * c.fy / z_obs))
            hwo = max(16, int(0.20 * c.fx / z_obs))
            uo1, uo2 = max(0, u_obs_c - hwo), min(640, u_obs_c + hwo)
            if uo2 > uo1 and vo_bot > vo_top:
                depth[vo_top:vo_bot, uo1:uo2] = z_obs

        states = np.zeros(6, dtype=np.uint8)
        positions = np.full((6, 3), np.nan, dtype=np.float64)
        all_joints = np.full((6, 20, 3), np.nan, dtype=np.float64)

        if z <= c.max_skel_range:
            states[0] = 2
            positions[0] = (x, 0.10, z)
            j = all_joints[0]
            j[0] = (x, -0.15, z)
            j[1] = (x, 0.10, z)
            j[2] = (x, 0.45, z)
            j[3] = (x, 0.70, z)
            j[4] = (x - 0.20, 0.42, z)
            if self.hands_mode == 2:
                j[5], j[6], j[7] = (x - 0.32, 0.52, z), (x - 0.30, 0.78, z), (x - 0.30, 0.88, z)
            else:
                j[5], j[6], j[7] = (x - 0.26, 0.18, z), (x - 0.28, -0.02, z), (x - 0.28, -0.10, z)
            j[8] = (x + 0.20, 0.42, z)
            if self.hands_mode in (1, 2):
                j[9], j[10], j[11] = (x + 0.32, 0.52, z), (x + 0.30, 0.78, z), (x + 0.30, 0.88, z)
            else:
                j[9], j[10], j[11] = (x + 0.26, 0.18, z), (x + 0.28, -0.02, z), (x + 0.28, -0.10, z)
            j[12], j[13], j[14], j[15] = (x - 0.12, -0.18, z), (x - 0.12, -0.55, z), (x - 0.12, -0.90, z), (x - 0.12, -0.95, z + 0.1)
            j[16], j[17], j[18], j[19] = (x + 0.12, -0.18, z), (x + 0.12, -0.55, z), (x + 0.12, -0.90, z), (x + 0.12, -0.95, z + 0.1)

        time.sleep(0.03)
        return parse_people(states, positions, all_joints), depth

    def close(self):
        pass


# =============================================================================
# RENDERING DASHBOARD FULLSCREEN 1280x720
# =============================================================================
def draw_target_reticle(cv2, img: np.ndarray, center: Tuple[int, int], locked: bool, blocked: bool, label: str):
    cx, cy = center
    if blocked:
        col = (0, 60, 255)
    elif locked:
        col = (0, 255, 100)
    else:
        col = (0, 215, 255)

    r_outer = 34 if locked else 30
    r_inner = 18

    for start_ang in (20, 110, 200, 290):
        cv2.ellipse(img, (cx, cy), (r_outer, r_outer), 0, start_ang, start_ang + 50, col, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r_inner, col, 1, cv2.LINE_AA)

    cv2.line(img, (cx - r_outer - 8, cy), (cx - r_inner, cy), col, 2)
    cv2.line(img, (cx + r_inner, cy), (cx + r_outer + 8, cy), col, 2)
    cv2.line(img, (cx, cy - r_outer - 8), (cx, cy - r_inner), col, 2)
    cv2.line(img, (cx, cy + r_inner), (cx, cy + r_outer + 8), col, 2)

    tx = min(440, cx + r_outer + 10)
    ty = max(45, cy - 8)
    cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)


def draw_top_down_radar(cv2, width: int, height: int, Xo, Zo, obs_info: ObstacleInfo,
                        people: List[Person], target: Optional[Person],
                        arcs: List[ArcCandidate], best_arc: Optional[ArcCandidate],
                        dec: Decision, cfg: Cfg) -> np.ndarray:
    radar = np.full((height, width, 3), (16, 20, 26), dtype=np.uint8)
    rx, ry = width // 2, height - 58
    max_z = 4.5
    scale = (height - 96) / max_z

    def to_px(x_m: float, z_m: float) -> Tuple[int, int]:
        return int(rx + x_m * scale), int(ry - z_m * scale)

    for r_m in [1.0, 2.0, 3.0, 4.0]:
        rad_px = int(r_m * scale)
        col_ring = (70, 82, 105) if r_m == 4.0 else (40, 46, 56)
        cv2.ellipse(radar, (rx, ry), (rad_px, rad_px), 0, 180, 360, col_ring, 2 if r_m == 4.0 else 1)
        lbl_r = "4m (MAX SKEL)" if r_m == 4.0 else f"{r_m:.0f}m"
        cv2.putText(radar, lbl_r, (rx + 5, ry - rad_px - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (125, 135, 150), 1)

    safe_px = int(cfg.standoff * scale)
    cv2.ellipse(radar, (rx, ry), (safe_px, safe_px), 0, 180, 360, (0, 60, 220), 2)
    cv2.putText(radar, "0.8m SAFE", (rx - 85, ry - safe_px - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 110, 255), 1)

    for arc in arcs:
        if best_arc is not None and abs(arc.curvature - best_arc.curvature) < 1e-5:
            continue
        pts_2d = np.array([to_px(x, z) for x, z in arc.pts_xz], dtype=np.int32)
        col_arc = (95, 85, 50) if arc.safe else (45, 45, 125)
        cv2.polylines(radar, [pts_2d], False, col_arc, 1, cv2.LINE_AA)

    is_blocked = dec.path_blocked or dec.bumper_danger
    if best_arc is not None:
        best_pts = np.array([to_px(x, z) for x, z in best_arc.pts_xz], dtype=np.int32)
        if is_blocked:
            col_best = (0, 0, 255)
        elif dec.called:
            col_best = (0, 255, 95)
        else:
            col_best = (0, 215, 255)
        cv2.polylines(radar, [best_pts], False, col_best, 3, cv2.LINE_AA)
        for pt in best_pts[::3]:
            cv2.circle(radar, tuple(pt), 3, (255, 255, 255) if not is_blocked else (0, 180, 255), -1)

    if Xo.size > 0:
        px = (rx + Xo * scale).astype(np.int32)
        py = (ry - Zo * scale).astype(np.int32)
        in_box = (px >= 1) & (px < width - 1) & (py >= 52) & (py < ry)
        radar[py[in_box], px[in_box]] = (0, 120, 255)

    if obs_info.detected:
        p1 = to_px(obs_info.x_min, obs_info.dist_z + 0.15)
        p2 = to_px(obs_info.x_max, obs_info.dist_z)
        box_col = (0, 0, 255) if is_blocked else (0, 200, 255)
        cv2.rectangle(radar, (p1[0] - 4, p1[1] - 4), (p2[0] + 4, p2[1] + 4), box_col, 2)
        cv2.putText(radar, f"OBS {obs_info.width_m*100:.0f}x{obs_info.height_m*100:.0f}cm ({obs_info.dist_z:.2f}m)",
                    (max(10, p1[0] - 35), max(65, p1[1] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, box_col, 1)

    for p in people:
        is_target = (target is not None and p.slot == target.slot)
        tx, ty = to_px(p.x, p.z)
        tx = max(15, min(width - 15, tx))
        ty = max(55, min(ry - 10, ty))

        if is_target:
            dot_col = (0, 60, 255) if is_blocked else ((0, 255, 100) if dec.called else (0, 215, 255))
            tag = "BLOCKED (STOP)" if is_blocked else (f"GOAL #{p.slot}" if dec.called else f"STANDBY #{p.slot}")
            cv2.circle(radar, (tx, ty), 11, dot_col, -1)
            cv2.circle(radar, (tx, ty), 17, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(radar, f"{tag} ({p.z:.2f}m, {p.bearing:+.0f}d)",
                        (max(10, tx - 85), max(66, ty - 22)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, dot_col, 2)
        else:
            col_other = (255, 200, 0) if p.state == 2 else (220, 80, 220)
            cv2.circle(radar, (tx, ty), 7, col_other, -1)

    rw, rh = int(cfg.robot_half_width * scale), 12
    cv2.rectangle(radar, (rx - rw, ry - rh), (rx + rw, ry + rh), (225, 230, 235), -1)
    cv2.rectangle(radar, (rx - rw - 5, ry - 8), (rx - rw, ry + 8), (80, 180, 255), -1)
    cv2.rectangle(radar, (rx + rw, ry - 8), (rx + rw + 5, ry + 8), (80, 180, 255), -1)

    safe_cnt = sum(1 for a in arcs if a.safe)
    cv2.rectangle(radar, (0, 0), (width, 46), (26, 30, 38), -1)
    cv2.putText(radar, f"DYNAMIC CORRIDOR & OBSTACLE SIZE RADAR ({safe_cnt}/{len(arcs)} SECTORS)", (12, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.49, (235, 240, 250), 2)
    cv2.putText(radar, "HIJAU = JALUR KE TARGET AMAN  |  MERAH = JALUR TERHALANG OBSTACLE",
                (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (145, 160, 180), 1)

    bar_y = height - 20
    bar_x1, bar_x2 = 90, width - 90
    bar_mid = (bar_x1 + bar_x2) // 2
    cv2.line(radar, (bar_x1, bar_y), (bar_x2, bar_y), (70, 80, 95), 4)
    cv2.line(radar, (bar_mid, bar_y - 7), (bar_mid, bar_y + 7), (180, 190, 205), 2)

    if is_blocked:
        steer_lbl = "STOP (OBSTACLE BLOCKED)"
        ind_col = (0, 0, 255)
        ind_x = bar_mid
    elif target is not None:
        norm_b = max(-1.0, min(1.0, target.bearing / cfg.max_bearing))
        ind_x = int(bar_mid + norm_b * ((bar_x2 - bar_x1) // 2))
        ind_col = (0, 255, 100) if abs(target.bearing) <= cfg.align_tol else (0, 200, 255)
        steer_lbl = "STRAIGHT AHEAD" if abs(target.bearing) <= cfg.align_tol else ("TURN RIGHT" if target.bearing > 0 else "TURN LEFT")
    else:
        steer_lbl = "NO GOAL"
        ind_col = (140, 140, 140)
        ind_x = bar_mid

    cv2.circle(radar, (ind_x, bar_y), 7, ind_col, -1)
    cv2.putText(radar, f"STATUS GERAK: {steer_lbl}", (bar_mid - 95, bar_y - 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.41, (210, 220, 235), 1)
    return radar


def draw_status_card(cv2, canvas, x: int, y: int, w: int, h: int,
                     title: str, badge_text: str, badge_col: Tuple[int, int, int],
                     lines: List[str]):
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (30, 33, 38), -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (65, 70, 80), 1)
    cv2.rectangle(canvas, (x, y), (x + w, y + 26), (42, 46, 54), -1)
    cv2.putText(canvas, title, (x + 8, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 225, 235), 1)

    bw = max(62, len(badge_text) * 8 + 10)
    cv2.rectangle(canvas, (x + w - bw - 5, y + 3), (x + w - 5, y + 23), badge_col, -1)
    cv2.putText(canvas, badge_text, (x + w - bw, y + 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1)

    for idx, line in enumerate(lines):
        cv2.putText(canvas, line, (x + 9, y + 48 + idx * 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 240, 245), 1)


def build_dashboard(cv2, depth: np.ndarray, Xo, Zo, obs_info: ObstacleInfo,
                    people: List[Person], target: Optional[Person],
                    arcs: List[ArcCandidate], best_arc: Optional[ArcCandidate],
                    b_ratio: float, dec: Decision, perf: PerfMetrics,
                    cfg: Cfg, fps: float, mode_str: str, is_sim: bool,
                    recorder: DualVideoRecorder) -> Tuple[np.ndarray, np.ndarray]:
    dash = np.full((720, 1280, 3), (18, 20, 24), dtype=np.uint8)

    # 1. TOP HEADER BAR
    cv2.rectangle(dash, (0, 0), (1280, 62), (28, 31, 37), -1)
    cv2.line(dash, (0, 62), (1280, 62), (70, 75, 85), 1)
    cv2.putText(dash, "KINECT V1 DDMR VISUAL SERVOING & PERFORMANCE HUD", (18, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 245, 255), 2)
    cv2.putText(dash, f"Mode: {mode_str} | FPS: {fps:.1f} | [V] Rekam | [G] Ref Jarak | [F] Fullscreen | [Q] Keluar",
                (18, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 170, 185), 1)

    if recorder.recording:
        sec = int(recorder.elapsed_sec())
        rec_lbl = f"REC {sec // 60:02d}:{sec % 60:02d}"
        cv2.rectangle(dash, (710, 12), (838, 50), (0, 0, 210), -1)
        cv2.circle(dash, (726, 31), 6, (255, 255, 255), -1)
        cv2.putText(dash, rec_lbl, (740, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)

    if dec.cmd == "F":
        cmd_label, cmd_bg = "CMD [F]: FORWARD (MAJU)", (0, 155, 45)
    elif dec.cmd == "R":
        cmd_label, cmd_bg = "CMD [R]: KOREKSI KANAN", (0, 140, 220)
    elif dec.cmd == "L":
        cmd_label, cmd_bg = "CMD [L]: KOREKSI KIRI", (0, 140, 220)
    else:
        cmd_label, cmd_bg = "CMD [S]: STOP (BERHENTI)", (0, 35, 210)

    cv2.rectangle(dash, (850, 7), (1266, 55), cmd_bg, -1)
    cv2.rectangle(dash, (850, 7), (1266, 55), (255, 255, 255), 1)
    cv2.putText(dash, cmd_label, (872, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.76, (255, 255, 255), 2)

    # 2. PANEL KIRI ATAS: CAMERA POV (640x480)
    depth_vis = cv2.applyColorMap(cv2.convertScaleAbs(np.clip(depth, 0, 4.5), alpha=255 / 4.5),
                                  cv2.COLORMAP_JET)

    for arc in arcs:
        if best_arc is not None and abs(arc.curvature - best_arc.curvature) < 1e-5:
            continue
        cam_pts = [project_floor_to_cam(x, z, cfg) for x, z in arc.pts_xz]
        cam_pts = [pt for pt in cam_pts if pt is not None]
        if len(cam_pts) >= 2:
            col_c = (150, 140, 90) if arc.safe else (55, 55, 165)
            cv2.polylines(depth_vis, [np.array(cam_pts, dtype=np.int32)], False, col_c, 1, cv2.LINE_AA)

    is_blocked = dec.path_blocked or dec.bumper_danger
    if best_arc is not None:
        best_cam = [project_floor_to_cam(x, z, cfg) for x, z in best_arc.pts_xz]
        best_cam = [pt for pt in best_cam if pt is not None]
        if len(best_cam) >= 2:
            if is_blocked:
                col_b = (0, 0, 255)
            elif dec.called:
                col_b = (0, 255, 95)
            else:
                col_b = (0, 230, 255)
            arr_b = np.array(best_cam, dtype=np.int32)
            cv2.polylines(depth_vis, [arr_b], False, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.polylines(depth_vis, [arr_b], False, col_b, 3, cv2.LINE_AA)
            for pt in best_cam[::4]:
                cv2.circle(depth_vis, pt, 4, (255, 255, 255) if not is_blocked else (0, 180, 255), -1)

    if obs_info.detected:
        tl = project_3d_to_cam(obs_info.x_min, obs_info.y_max, obs_info.dist_z, cfg)
        br = project_3d_to_cam(obs_info.x_max, obs_info.y_min, obs_info.dist_z, cfg)
        if tl and br:
            u1, v1 = max(2, min(637, tl[0])), max(30, min(422, tl[1]))
            u2, v2 = max(2, min(637, br[0])), max(30, min(422, br[1]))
            box_c = (0, 0, 255) if is_blocked else (0, 215, 255)
            cv2.rectangle(depth_vis, (u1, v1), (u2, v2), box_c, 2)
            obs_lbl = f"OBS: {obs_info.width_m*100:.0f}x{obs_info.height_m*100:.0f}cm ({obs_info.dist_z:.2f}m)"
            cv2.rectangle(depth_vis, (u1, max(30, v1 - 18)), (min(638, u1 + len(obs_lbl) * 8), v1), (0, 0, 0), -1)
            cv2.putText(depth_vis, obs_lbl, (u1 + 2, max(44, v1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, box_c, 1)

    for p in people:
        is_target = (target is not None and p.slot == target.slot)
        bone_col = (0, 255, 100) if (is_target and dec.called) else ((0, 220, 255) if is_target else (255, 220, 0))
        joint_col = (0, 255, 255) if is_target else (255, 160, 0)

        if p.state == 2 and p.joints is not None:
            pts = [project_joint(j, cfg) for j in p.joints]
            for a_, b_ in BONES:
                if pts[a_] and pts[b_]:
                    cv2.line(depth_vis, pts[a_], pts[b_], bone_col, 3 if is_target else 2, cv2.LINE_AA)
            for pt in pts:
                if pt:
                    cv2.circle(depth_vis, pt, 4 if is_target else 3, joint_col, -1)

            hand_col = (0, 60, 255) if p.two_hands_up else (0, 255, 100)
            if p.left_hand_up and pts[HAND_LEFT]:
                cv2.circle(depth_vis, pts[HAND_LEFT], 14, hand_col, 3)
                if pts[SPINE]:
                    cv2.line(depth_vis, pts[HAND_LEFT], pts[SPINE], hand_col, 1, cv2.LINE_AA)
            if p.right_hand_up and pts[HAND_RIGHT]:
                cv2.circle(depth_vis, pts[HAND_RIGHT], 14, hand_col, 3)
                if pts[SPINE]:
                    cv2.line(depth_vis, pts[HAND_RIGHT], pts[SPINE], hand_col, 1, cv2.LINE_AA)

            if is_target and pts[SPINE]:
                if is_blocked:
                    r_lbl = "PATH BLOCKED (STOP)"
                elif p.two_hands_up:
                    r_lbl = "2 TANGAN (STOP)"
                elif dec.called:
                    r_lbl = f"GOAL LOCKED ({p.z:.2f}m)"
                else:
                    r_lbl = "STANDBY (ANGKAT 1 TANGAN)"
                draw_target_reticle(cv2, depth_vis, pts[SPINE], dec.called, is_blocked or p.two_hands_up, r_lbl)
        else:
            cpt = project_joint(p.pos, cfg)
            if cpt:
                cv2.circle(depth_vis, cpt, 10, (255, 0, 255), 2)

    cv2.rectangle(depth_vis, (0, 0), (640, 28), (20, 20, 20), -1)
    cv2.putText(depth_vis, f"ROBOT KINECT POV  |  CMD: [{dec.cmd}]", (10, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1)

    # Strip Performa Sistem pada POV Kamera (ikut terekam di video POV)
    cv2.rectangle(depth_vis, (0, 426), (640, 452), (18, 22, 28), -1)
    if perf.has_data:
        ref_tag = f"Ref:{perf.ref_dist_m:.1f}m" if perf.ref_dist_m is not None else "Auto"
        perf_strip = (f"AKURASI: {perf.accuracy_pct:.1f}% ({ref_tag})  |  "
                      f"PRESISI: {perf.precision_pct:.1f}%  |  "
                      f"ERR: {perf.err_dist_cm:.1f}cm / {perf.err_angle_deg:.1f}deg")
        strip_col = (110, 255, 160) if perf.accuracy_pct >= 90.0 else (80, 210, 255)
    else:
        perf_strip = "AKURASI: -  |  PRESISI: -  |  ERR: MENUNGGU TARGET / OBJEK"
        strip_col = (160, 170, 185)
    cv2.putText(depth_vis, perf_strip, (10, 444), cv2.FONT_HERSHEY_SIMPLEX, 0.41, strip_col, 1)

    pov_clean = depth_vis.copy()

    if is_sim:
        cv2.rectangle(depth_vis, (0, 452), (640, 480), (12, 12, 12), -1)
        cv2.putText(depth_vis, "SIM: [SPASI] Tangan | [W/S] Jarak | [A/D] Kiri/Kanan | [O] Obs | [B] Geser | [G] Ref | [V] Rec",
                    (5, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 245, 255), 1)

    dash[62:542, 0:640] = depth_vis

    # 3. PANEL KANAN ATAS: TOP-DOWN RADAR (640x480)
    radar = draw_top_down_radar(cv2, 640, 480, Xo, Zo, obs_info, people, target, arcs, best_arc, dec, cfg)
    dash[62:542, 640:1280] = radar

    # 4. BARIS BAWAH: 4 KARTU METRIK + 1 PANEL DIAGNOSTIK (y = 546..702, tinggi = 156)
    obs_badge = "BLOKIR" if is_blocked else ("ADA OBS" if obs_info.detected else "BERSIH")
    obs_col = (0, 40, 200) if is_blocked else ((0, 140, 220) if obs_info.detected else (0, 145, 50))
    dim_txt = f"{obs_info.width_m*100:.0f}x{obs_info.height_m*100:.0f} cm" if obs_info.detected else "-"
    dist_txt = f"{obs_info.dist_z:.2f} m (X:{obs_info.center_x:+.2f})" if obs_info.detected else "> 4.30 m"
    draw_status_card(
        cv2, dash, 6, 546, 204, 156,
        "1. DIMENSI OBSTACLE", obs_badge, obs_col,
        [
            f"Ukuran: {dim_txt}",
            f"Posisi: {dist_txt}",
            f"Lebar Robot: {(cfg.robot_half_width*200):.0f} cm",
            f"Blind Zone: {b_ratio * 100:.0f}%"
        ]
    )

    if is_blocked:
        hal_badge, hal_col = "TERHALANG", (0, 40, 200)
    elif dec.correcting_heading:
        hal_badge, hal_col = f"KOREKSI {dec.cmd}", (0, 140, 220)
    else:
        hal_badge, hal_col = "BEBAS", (0, 145, 50)

    if target:
        pos_arah = "LURUS" if abs(target.bearing) <= cfg.align_tol else ("KANAN" if target.bearing > 0 else "KIRI")
        sudut_txt = f"{target.bearing:+.1f} deg ({pos_arah})"
    else:
        sudut_txt = "-"
    k_txt = f"{best_arc.curvature:+.2f} m^-1" if best_arc else "-"
    draw_status_card(
        cv2, dash, 215, 546, 204, 156,
        "2. HALUAN DINAMIS", hal_badge, hal_col,
        [
            f"Sudut: {sudut_txt}",
            f"Kurvatura: {k_txt}",
            f"Jalur Goal: {'BLOKIR' if is_blocked else 'CLEAR'}",
            f"Perintah: {dec.cmd} ({'STOP' if dec.cmd == 'S' else 'JALAN'})"
        ]
    )

    trk_badge = "GOAL LOCK" if dec.called else ("2 TANGAN" if (target and target.two_hands_up) else ("STANDBY" if target else "NO SKEL"))
    trk_col = (0, 145, 50) if dec.called else ((0, 40, 200) if (target and target.two_hands_up) else ((0, 140, 210) if target else (110, 110, 120)))
    t_dist = f"{target.z:.2f} m (X:{target.x:+.2f})" if target else "-"
    if target and target.two_hands_up:
        g_short = "2 TANGAN (STOP)"
    elif target and target.one_hand_up:
        g_short = "1 TANGAN NAIK"
    else:
        g_short = "TANGAN TURUN"
    draw_status_card(
        cv2, dash, 424, 546, 212, 156,
        "3. GESTUR & SKELETON", trk_badge, trk_col,
        [
            f"Gestur: {g_short}",
            f"Goal 3D: {t_dist}",
            f"Stop Jarak: {cfg.standoff:.2f} m",
            f"Status: {'STOP 80CM' if dec.standoff_reached else ('AKTIF' if dec.called else 'DIAM')}"
        ]
    )

    # KARTU 4: PERFORMA SISTEM (AKURASI, PRESISI, ERROR)
    if perf.has_data:
        perf_badge = f"REF {perf.ref_dist_m:.1f}M" if perf.ref_dist_m is not None else "AUTO"
        perf_col = (0, 145, 50) if perf.accuracy_pct >= 90.0 else (0, 140, 220)
        perf_lines = [
            f"Akurasi : {perf.accuracy_pct:.1f} %",
            f"Presisi : {perf.precision_pct:.1f} % (sd:{perf.std_z_cm:.1f}cm)",
            f"Err Jarak: {perf.err_dist_cm:.1f} cm",
            f"Err Sudut: {perf.err_angle_deg:.1f} deg"
        ]
    else:
        perf_badge = "STANDBY"
        perf_col = (110, 110, 120)
        perf_lines = [
            "Akurasi : -",
            "Presisi : -",
            "Err Jarak: -",
            "Err Sudut: -"
        ]
    draw_status_card(
        cv2, dash, 644, 546, 236, 156,
        "4. PERFORMA SISTEM", perf_badge, perf_col,
        perf_lines
    )

    # PANEL 5: DIAGNOSTIK KEPUTUSAN
    cv2.rectangle(dash, (886, 546), (1274, 702), (30, 33, 38), -1)
    cv2.rectangle(dash, (886, 546), (1274, 702), (65, 70, 80), 1)
    cv2.rectangle(dash, (886, 546), (1274, 572), (42, 46, 54), -1)
    cv2.putText(dash, "5. STATUS & KEPUTUSAN KONTROL", (896, 564),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 225, 235), 1)

    cv2.putText(dash, dec.gesture_text[:44], (896, 594),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 215, 255), 1)

    reason_text = " | ".join(dec.reasons)
    if dec.cmd == "F":
        r_col = (100, 255, 130)
    elif dec.cmd in ("L", "R"):
        r_col = (80, 210, 255)
    else:
        r_col = (110, 130, 255)

    wrapped = textwrap.wrap(reason_text, width=42)
    for idx, line in enumerate(wrapped[:3]):
        cv2.putText(dash, line, (896, 624 + idx * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, r_col, 1 if idx > 0 else 2)

    return pov_clean, dash


# =============================================================================
# LOOP UTAMA
# =============================================================================
def run(source, link, cfg: Cfg, show=True, mode_str="DRY-RUN"):
    ctrl = Controller(cfg)
    perf_mon = PerformanceMonitor(window=30)
    recorder = DualVideoRecorder(out_dir="rekaman_kinect", fps=20.0)
    cv2 = None
    win_name = "Kinect v1 DDMR Visual Servoing Dashboard"
    is_fullscreen = True
    is_sim = isinstance(source, InteractiveSimSource)

    if show:
        import cv2 as _cv2
        cv2 = _cv2
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    prev_t = time.time()
    fps = 30.0
    n = 0

    try:
        while True:
            people, depth = source.read()
            now = time.time()
            dt = max(now - prev_t, 1e-4)
            fps = 0.85 * fps + 0.15 * (1.0 / dt)
            prev_t = now

            X, Yup, Z, _, _ = make_points(depth, cfg)
            target = select_target(people, ctrl.locked_slot, cfg)
            Xo, Yo, Zo, _ = get_obstacle_points(X, Yup, Z, target, cfg)

            obs_info = analyze_obstacle(Xo, Yo, Zo, cfg)
            b_dist = bumper_min_distance(Xo, Zo, cfg)
            b_rat = blind_ratio(depth)
            is_blind = b_rat > cfg.blind_frac
            p_blocked = path_to_target_blocked(Xo, Zo, target, cfg)

            arcs, best_arc = compute_trajectory_rollout(Xo, Zo, target, cfg)
            dec = ctrl.update(b_dist, is_blind, target, p_blocked)
            perf = perf_mon.update(target, obs_info)
            link.send(dec.cmd)
            n += 1

            if show:
                pov_clean, dash = build_dashboard(
                    cv2, depth, Xo, Zo, obs_info,
                    people, target, arcs, best_arc,
                    b_rat, dec, perf, cfg, fps, mode_str, is_sim, recorder
                )
                recorder.write(pov_clean, dash)
                cv2.imshow(win_name, dash)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("v"), ord("V")):
                    recorder.toggle(cv2)
                elif key in (ord("g"), ord("G")):
                    perf_mon.cycle_ref_dist()
                elif key in (ord("f"), ord("F")):
                    is_fullscreen = not is_fullscreen
                    prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, prop)
                    if not is_fullscreen:
                        cv2.resizeWindow(win_name, 1280, 720)
                elif is_sim and key != 255:
                    source.handle_key(key)
            elif n % 10 == 0:
                print(f"{dec.cmd} | Acc={perf.accuracy_pct:.1f}% Prec={perf.precision_pct:.1f}% Err={perf.err_dist_cm:.1f}cm | {dec.reasons}")
    finally:
        recorder.stop()
        link.send("S")
        link.close()
        source.close()
        if cv2 is not None:
            cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="jalankan simulator virtual tanpa Kinect")
    ap.add_argument("--port", help="port serial robot, mis. COM5 (tanpa ini: DRY-RUN)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--bridge-port", type=int, default=9999)
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()

    cfg = Cfg()
    if args.port:
        link = SerialLink(args.port, args.baud)
        mode_str = f"SERIAL ({args.port} @ {args.baud})"
    else:
        link = DryRunLink()
        mode_str = "SIMULATOR VIRTUAL" if args.sim else "DRY-RUN (KINECT ASLI)"

    if args.sim:
        source = InteractiveSimSource(cfg)
    else:
        try:
            source = BridgeSource(port=args.bridge_port)
        except OSError as e:
            link.close()
            sys.exit(f"Tidak bisa terhubung ke KinectBridge.exe ({e}). Jalankan KinectBridge.exe dulu, atau pakai --sim.")

    run(source, link, cfg, show=not args.no_gui, mode_str=mode_str)
    return 0


if __name__ == "__main__":
    sys.exit(main())