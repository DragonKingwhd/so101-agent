"""SO-101 跨平台硬件控制层（macOS + Jetson Orin Nano Super ARM64 Linux）与双摄管理。"""

from __future__ import annotations

import glob
import math
import pathlib
import platform
import shutil
import threading
import time
from typing import Any

import cv2
import numpy as np

from .config import AgentConfig

BODY_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ALL_MOTORS = (*BODY_JOINTS, "gripper")

# 垂直向下姿态矩阵（base frame: +X 向前, +Y 向左, +Z 向上）
R_DOWN = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)


def radial_tilt_matrix(x: float, y: float, tilt_deg: float) -> np.ndarray:
    """将垂直向下姿态 R_DOWN 在机械臂径向平面内微倾，避免远处伸展时 wrist_flex 饱和在 95°。"""
    if abs(float(tilt_deg)) < 1e-3:
        return R_DOWN
    yaw = math.atan2(float(y), float(x))
    cz, sz = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    th = math.radians(float(tilt_deg))
    cy, sy = math.cos(th), math.sin(th)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    return Rz @ Ry @ Rz.T @ R_DOWN

_STOP_EVENT = threading.Event()


def request_stop(reason: str = "") -> None:
    _STOP_EVENT.set()
    if reason:
        print(f"\n[安全停止] {reason}，完成当前安全步后自动折回待机位...")


def reset_stop() -> None:
    _STOP_EVENT.clear()


def is_stop_requested() -> bool:
    return _STOP_EVENT.is_set()


def find_follower_port(preferred_port: str = "auto", serial_hint: str = "5B79083043") -> str:
    """跨平台查找 SO-101 从臂串口（支持 udev 软链、USB 序列号、macOS/Linux glob）。"""
    if preferred_port and preferred_port.lower() != "auto":
        p = pathlib.Path(preferred_port)
        if p.exists():
            return str(p)
        raise RuntimeError(f"配置的串口不存在: {preferred_port}")

    udev_link = pathlib.Path("/dev/so101_follower")
    if udev_link.exists():
        return str(udev_link)

    try:
        from serial.tools import list_ports

        ports = list(list_ports.comports())
        if serial_hint:
            for info in ports:
                hay = f"{info.serial_number or ''} {info.device or ''} {info.hwid or ''}"
                if serial_hint.lower() in hay.lower():
                    return info.device
        # 退回首个 USB modem / ACM / USB 串口
        for info in ports:
            dev = info.device or ""
            if any(tok in dev for tok in ("usbmodem", "ttyACM", "ttyUSB")):
                return dev
    except Exception:
        pass

    patterns = ["/dev/cu.usbmodem*", "/dev/ttyACM*", "/dev/ttyUSB*"]
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[0]

    raise RuntimeError(
        "未检测到 SO-101 串口设备！请检查 USB 线连接及 Linux 下 dialout 权限（可运行 scripts/discover_hardware.py）。"
    )


def open_camera(source: int | str, width: int = 640, height: int = 480) -> cv2.VideoCapture:
    """跨平台打开 USB 摄像头（Linux/Jetson 优先 V4L2 + MJPG）。"""
    is_linux = platform.system().lower() == "linux"
    src: int | str = source
    if isinstance(source, str) and source.isdigit():
        src = int(source)

    if is_linux:
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(src)
    else:
        cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头 source={source}")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    # 尝试减小缓冲队列，降低延迟（V4L2 支持）
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.6:
        cap.read()
    return cap


def draw_tray_overlay(img: np.ndarray, tray_info: dict[str, Any] | None) -> np.ndarray:
    """在俯视图上绘制料盒 3D 透视实体包络棱柱（若含 envelope_3d）；否则退回 2D 框。"""
    if tray_info is None:
        return img
    env3d = tray_info.get("envelope_3d")
    if env3d is not None:
        return env3d.draw_3d_overlay(img)
    x1, y1, x2, y2 = tray_info["outer"]
    ix1, iy1, ix2, iy2 = tray_info["inner"]
    cx, cy = int(tray_info["center"][0]), int(tray_info["center"][1])
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv2.rectangle(img, (ix1, iy1), (ix2, iy2), (0, 255, 0), 2)
    cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1)
    return img


class SO101Controller:
    """SO-101 平滑余弦轨迹控制器（硬限速 <= 1.00 rad/s + 卡阻检测 + 安全收臂）。"""

    def __init__(self, cfg: AgentConfig, port: str | None = None):
        from lerobot.model.kinematics import RobotKinematics
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self.cfg = cfg
        self.cal = cfg.calibration
        self.port = port or find_follower_port(cfg.robot.port, cfg.robot.follower_serial)
        self.max_speed_deg_s = math.degrees(min(cfg.robot.max_speed_rad_s, 1.00))
        self.hz = cfg.robot.control_hz

        cal_dir = cfg.robot.calibration_dir
        cal_kwargs: dict[str, Any] = {}
        if cal_dir.exists() and (cal_dir / f"{cfg.robot.robot_id}.json").exists():
            cal_kwargs["calibration_dir"] = cal_dir

        self.robot = SO101Follower(
            SO101FollowerConfig(
                port=self.port,
                id=cfg.robot.robot_id,
                use_degrees=True,
                disable_torque_on_disconnect=True,
                max_relative_target=None,
                num_read_retries=cfg.robot.num_read_retries,
                **cal_kwargs,
            )
        )
        self.kin = RobotKinematics(
            str(cfg.robot.urdf_path),
            target_frame_name="gripper_frame_link",
            joint_names=list(BODY_JOINTS),
        )
        self.rest_pose_deg: dict[str, float] = {}
        self.connected = False

    def connect(self) -> None:
        self.robot.connect(calibrate=False)
        self.connected = True
        self.rest_pose_deg = self.read_all_deg()
        if (
            abs(self.rest_pose_deg["shoulder_pan"]) > 25.0
            or self.rest_pose_deg["shoulder_lift"] > -55.0
        ):
            print("[待机位] 检测到当前臂未折叠，收臂将回归标准折叠待机位")
            for i, j in enumerate(BODY_JOINTS):
                self.rest_pose_deg[j] = float(self.cal.home_rest_deg[i])
            self.rest_pose_deg["gripper"] = 1.0

    def disconnect(self) -> None:
        if self.connected:
            try:
                self.robot.disconnect()
            finally:
                self.connected = False

    def _call_bus_with_retry(self, fn, retries: int = 3):
        """对串口瞬时超时/总线抖动做缓冲清理、退避重试与中文过载诊断。"""
        delays = (0.08, 0.18, 0.35)
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return fn()
            except (ConnectionError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt >= retries:
                    raise type(last_exc)(
                        "舵机总线通信超时（常见原因：夹爪撞到料盒壁或过载保护，请检查是否卡阻；必要时重新插拔12V供电）: "
                        f"{last_exc}"
                    ) from last_exc
                try:
                    bus = getattr(self.robot, "bus", None)
                    ph = getattr(bus, "port_handler", None)
                    ser = getattr(ph, "ser", None)
                    if ser is not None:
                        ser.reset_input_buffer()
                        ser.reset_output_buffer()
                except Exception:
                    pass
                time.sleep(delays[min(attempt, len(delays) - 1)])
        assert last_exc is not None
        raise last_exc

    def read_all_deg(self) -> dict[str, float]:
        obs = self._call_bus_with_retry(self.robot.get_observation)
        return {m: float(obs[f"{m}.pos"]) for m in ALL_MOTORS}

    def read_body_deg(self) -> np.ndarray:
        obs = self._call_bus_with_retry(self.robot.get_observation)
        return np.array([float(obs[f"{j}.pos"]) for j in BODY_JOINTS], dtype=np.float64)

    def read_grip(self) -> float:
        obs = self._call_bus_with_retry(self.robot.get_observation)
        return float(obs["gripper.pos"])

    def send_raw_deg(self, body_deg: np.ndarray, grip_pos: float) -> None:
        action = {f"{j}.pos": float(body_deg[i]) for i, j in enumerate(BODY_JOINTS)}
        action["gripper.pos"] = float(grip_pos)
        self._call_bus_with_retry(lambda: self.robot.send_action(action))

    def send_grip(self, grip_pos: float) -> None:
        self._call_bus_with_retry(lambda: self.robot.send_action({"gripper.pos": float(grip_pos)}))

    def move_j(
        self,
        target_deg: np.ndarray,
        grip_target: float | None = None,
        speed_scale: float = 1.0,
        min_duration: float = 0.20,
        check_stall: bool = True,
        stall_deg: float | None = None,
    ) -> float:
        cur_all = self.read_all_deg()
        q0 = np.array([cur_all[j] for j in BODY_JOINTS], dtype=np.float64)
        q1 = np.asarray(target_deg, dtype=np.float64)
        g0 = float(cur_all["gripper"])
        g1 = g0 if grip_target is None else float(grip_target)

        max_delta = float(np.max(np.abs(q1 - q0)))
        grip_delta = abs(g1 - g0)
        v_cap = max(10.0, self.max_speed_deg_s * min(speed_scale, 1.0))
        dur_body = (math.pi / 2.0) * max_delta / v_cap if max_delta > 0.2 else 0.0
        dur_grip = grip_delta / 220.0 if grip_delta > 1.0 else 0.0
        dur = max(min_duration, dur_body, dur_grip)

        steps = max(2, int(math.ceil(dur * self.hz)))
        dt = dur / steps
        t_start = time.monotonic()
        for k in range(1, steps + 1):
            s = 0.5 * (1.0 - math.cos(math.pi * k / steps))
            q = q0 + s * (q1 - q0)
            g = g0 + s * (g1 - g0)
            self.send_raw_deg(q, g)
            sleep_for = t_start + k * dt - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)

        actual = self.read_body_deg()
        max_err = float(np.max(np.abs(actual - q1)))
        limit = self.cfg.robot.stall_deg if stall_deg is None else stall_deg
        if check_stall and max_err > limit:
            joint_idx = int(np.argmax(np.abs(actual - q1)))
            raise RuntimeError(
                f"检测到运动卡阻/碰撞！关节 {BODY_JOINTS[joint_idx]} "
                f"目标={q1[joint_idx]:.1f}° 实际={actual[joint_idx]:.1f}° (误差={max_err:.1f}°)"
            )
        return max_err

    def move_grip_smooth(self, g_target: float, duration: float = 0.22) -> None:
        g0 = self.read_grip()
        if abs(g_target - g0) < 0.8:
            return
        steps = max(2, int(math.ceil(duration * self.hz)))
        dt = duration / steps
        t_start = time.monotonic()
        for k in range(1, steps + 1):
            s = 0.5 * (1.0 - math.cos(math.pi * k / steps))
            self.send_grip(g0 + s * (g_target - g0))
            sleep_for = t_start + k * dt - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)

    def fk_pose(self, q_deg: np.ndarray | None = None) -> np.ndarray:
        if q_deg is None:
            q_deg = self.read_body_deg()
        return self.kin.forward_kinematics(q_deg).astype(np.float64)

    def fk(self, q_deg: np.ndarray | None = None) -> np.ndarray:
        return self.fk_pose(q_deg)[:3, 3].astype(np.float64)

    def ik(
        self,
        xyz: np.ndarray,
        q_seed: np.ndarray | None = None,
        ori_weight: float = 0.30,
        tilt_deg: float = 0.0,
    ) -> np.ndarray:
        if q_seed is None:
            q_seed = self.read_body_deg()
        pos = np.asarray(xyz, dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = radial_tilt_matrix(float(pos[0]), float(pos[1]), tilt_deg)
        T[:3, 3] = pos
        return self.kin.inverse_kinematics(
            q_seed, T, position_weight=1.0, orientation_weight=ori_weight
        )

    def check_reachability(
        self,
        xyz: np.ndarray,
        *,
        q_seed: np.ndarray | None = None,
        ori_weight: float = 0.25,
        tilt_deg: float = 0.0,
        pos_tol_m: float = 0.015,
    ) -> dict[str, Any]:
        """纯运动学可达性预检（不驱动任何电机），提前识别越界或高 IK 残差点位。"""
        pos = np.asarray(xyz, dtype=np.float64)
        ws_x = self.cal.workspace_x
        ws_y = self.cal.workspace_y
        in_bounds = bool(
            (ws_x[0] - 0.010) <= float(pos[0]) <= (self.cal.container_x_clip[1] + 0.015)
            and (ws_y[0] - 0.010) <= float(pos[1]) <= (ws_y[1] + 0.010)
            and -0.032 <= float(pos[2]) <= 0.180
        )
        q_sol = self.ik(pos, q_seed=q_seed, ori_weight=ori_weight, tilt_deg=tilt_deg)
        p_fk = self.fk(q_sol)
        pos_err_m = float(np.linalg.norm(p_fk - pos))
        reachable = bool(in_bounds and pos_err_m <= float(pos_tol_m))
        reason = "ok" if reachable else ("out_of_workspace" if not in_bounds else f"ik_err={pos_err_m:.4f}m")
        return {
            "reachable": reachable,
            "pos_err_m": round(pos_err_m, 4),
            "q_sol": [round(float(v), 2) for v in q_sol],
            "reason": reason,
        }

    def move_l(
        self,
        xyz: np.ndarray,
        *,
        grip_target: float | None = None,
        ori_weight: float = 0.30,
        tilt_deg: float = 0.0,
        speed_scale: float = 1.0,
        min_duration: float = 0.18,
        check_stall: bool = True,
        stall_deg: float | None = None,
    ) -> np.ndarray:
        q_cur = self.read_body_deg()
        q_sol = self.ik(xyz, q_seed=q_cur, ori_weight=ori_weight, tilt_deg=tilt_deg)
        self.move_j(
            q_sol,
            grip_target=grip_target,
            speed_scale=speed_scale,
            min_duration=min_duration,
            check_stall=check_stall,
            stall_deg=stall_deg,
        )
        return q_sol

    def safe_park(self) -> None:
        if not self.connected or not self.rest_pose_deg:
            return
        print("[安全收臂] 正在经安全过渡位平滑折回待机位...")
        try:
            p = self.fk()
            if p[2] < 0.12:
                self.move_l(
                    np.array([p[0], p[1], 0.125]),
                    grip_target=15.0,
                    ori_weight=0.10,
                    speed_scale=0.6,
                    check_stall=False,
                )
            self.move_j(
                self.cal.pre_park_deg,
                grip_target=10.0,
                speed_scale=0.65,
                min_duration=0.6,
                check_stall=False,
            )
            rest_body = np.array([self.rest_pose_deg[j] for j in BODY_JOINTS], dtype=np.float64)
            self.move_j(
                rest_body,
                grip_target=float(self.rest_pose_deg["gripper"]),
                speed_scale=0.55,
                min_duration=0.8,
                check_stall=False,
            )
            print("[安全收臂] 已平稳回位，准备断开力矩。")
        except Exception as exc:
            msg = str(exc)
            if "通信超时" in msg or "timed out" in msg.lower():
                print(f"[安全收臂警告] 总线超时，已放弃自动回位（请检查夹爪是否卡住料盒，必要时重插12V供电）: {msg}")
            else:
                print(f"[安全收臂警告] 回位过程出错: {msg}")


class DualCamManager:
    """后台线程双摄采集与录屏管理（提供 wait_fresh 彻底消除 USB 旧帧滞后）。"""

    def __init__(
        self,
        cam_overhead: cv2.VideoCapture,
        cam_wrist: cv2.VideoCapture,
        *,
        fps: float = 12.0,
        width: int = 640,
        height: int = 480,
        log_dir: pathlib.Path | None = None,
        record_video: bool = True,
    ):
        self.cam_o = cam_overhead
        self.cam_w = cam_wrist
        self.fps = fps
        self.width = width
        self.height = height
        self.log_dir = log_dir
        self.record_video = record_video and (log_dir is not None)
        self.phase = "INIT"
        self.tray_info: dict[str, Any] | None = None
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._latest_o: np.ndarray | None = None
        self._latest_w: np.ndarray | None = None
        self._writer: cv2.VideoWriter | None = None
        self._video_path: pathlib.Path | None = None
        self.frame_count = 0

        if self.record_video and self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._video_path = self.log_dir / "last_run.mp4"
            self._writer = cv2.VideoWriter(
                str(self._video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width * 2, height),
            )
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()
        t0 = time.monotonic()
        while self.frame_count < 2 and (time.monotonic() - t0) < 2.0:
            time.sleep(0.03)

    def set_phase(self, label: str) -> None:
        self.phase = label

    def get_latest(self, cam: str = "wrist", retries: int = 10) -> np.ndarray:
        for _ in range(retries):
            with self.lock:
                f = self._latest_w if cam == "wrist" else self._latest_o
            if f is not None:
                return f.copy()
            time.sleep(0.03)
        raise RuntimeError(f"无法读取最新 {cam} 画面")

    def wait_fresh(
        self, cam: str = "wrist", min_new_frames: int = 3, timeout_s: float = 0.9
    ) -> np.ndarray:
        start_fc = self.frame_count
        t0 = time.monotonic()
        while self.frame_count < start_fc + min_new_frames and (time.monotonic() - t0) < timeout_s:
            time.sleep(0.02)
        return self.get_latest(cam)

    def save_keyframe(self, path: pathlib.Path, label: str = "") -> None:
        with self.lock:
            fo = None if self._latest_o is None else self._latest_o.copy()
            fw = None if self._latest_w is None else self._latest_w.copy()
        if fo is None or fw is None:
            return
        draw_tray_overlay(fo, self.tray_info)
        canvas = np.hstack([fo, fw])
        cv2.putText(canvas, label or self.phase, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), canvas)

    def _loop(self) -> None:
        dt = 1.0 / max(1.0, self.fps)
        t0 = time.monotonic()
        while not self._stop.is_set():
            t_tick = time.monotonic()
            ok_o, fo = self.cam_o.read()
            ok_w, fw = self.cam_w.read()
            if ok_o and ok_w:
                if fo.shape[:2] != (self.height, self.width):
                    fo = cv2.resize(fo, (self.width, self.height))
                if fw.shape[:2] != (self.height, self.width):
                    fw = cv2.resize(fw, (self.width, self.height))
                with self.lock:
                    self._latest_o = fo
                    self._latest_w = fw
                if self._writer is not None:
                    fo_vis = draw_tray_overlay(fo.copy(), self.tray_info)
                    canvas = np.hstack([fo_vis, fw])
                    cv2.putText(
                        canvas,
                        f"{t_tick - t0:5.1f}s | {self.phase}",
                        (14, 34),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.85,
                        (0, 255, 0),
                        2,
                    )
                    self._writer.write(canvas)
                self.frame_count += 1
            sleep_for = dt - (time.monotonic() - t_tick)
            if sleep_for > 0:
                time.sleep(sleep_for)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self._writer is not None:
            self._writer.release()
            if self._video_path is not None and self._video_path.exists() and self.log_dir is not None:
                ts_path = self.log_dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                shutil.copy2(self._video_path, ts_path)
                print(f"[录屏已保存] {self._video_path}（备份：{ts_path.name}，共 {self.frame_count} 帧）")
        self.cam_o.release()
        self.cam_w.release()
