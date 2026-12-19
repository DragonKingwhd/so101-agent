"""配置加载与跨平台路径解析模块。"""

from __future__ import annotations

from dataclasses import dataclass, field
import pathlib
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "robot_config.yaml"


def resolve_project_path(raw: str | pathlib.Path, root: pathlib.Path = PROJECT_ROOT) -> pathlib.Path:
    p = pathlib.Path(raw).expanduser()
    if p.is_absolute():
        return p
    return (root / p).resolve()


@dataclass
class RobotConfig:
    port: str = "auto"
    follower_serial: str = "5B79083043"
    robot_id: str = "my_follower"
    calibration_dir: pathlib.Path = PROJECT_ROOT / "config"
    urdf_path: pathlib.Path = PROJECT_ROOT / "assets" / "so101" / "so101_new_calib.urdf"
    max_speed_rad_s: float = 0.90
    control_hz: float = 40.0
    num_read_retries: int = 5
    stall_deg: float = 15.0


@dataclass
class CameraConfig:
    overhead: int | str = 0
    wrist: int | str = 1
    width: int = 640
    height: int = 480
    fps: float = 12.0
    record_video: bool = True
    log_dir: pathlib.Path = PROJECT_ROOT / "logs"


@dataclass
class VLMConfig:
    backend: str = "gemini"  # gemini | openai_compat | opencv
    gemini_model: str = "gemini-4-hydrogen"
    thinking_level: str = "low"
    fast_rule_router: bool = True
    openai_base_url: str = "http://127.0.0.1:11434/v1"
    openai_model: str = "qwen2.5vl:7b"
    openai_api_key_env: str = "VLM_API_KEY"
    timeout_s: float = 45.0


@dataclass
class CalibrationConfig:
    home_rest_deg: np.ndarray = field(
        default_factory=lambda: np.array([6.0, -88.0, 97.0, 60.0, -3.0], dtype=np.float64)
    )
    pre_park_deg: np.ndarray = field(
        default_factory=lambda: np.array([0.0, -48.0, 48.0, 20.0, 0.0], dtype=np.float64)
    )
    scan_deg: np.ndarray = field(
        default_factory=lambda: np.array([28.0, -48.0, 48.0, 20.0, 0.0], dtype=np.float64)
    )
    search_xyz: np.ndarray = field(
        default_factory=lambda: np.array([0.195, 0.085, 0.085], dtype=np.float64)
    )
    align_z: float = 0.032
    grasp_z: float = -0.018
    lift_z: float = 0.130
    tray_over_xyz: np.ndarray = field(
        default_factory=lambda: np.array([0.295, 0.128, 0.138], dtype=np.float64)
    )
    tray_drop_xyz: np.ndarray = field(
        default_factory=lambda: np.array([0.295, 0.128, 0.088], dtype=np.float64)
    )
    workspace_x: tuple[float, float] = (0.050, 0.280)
    workspace_y: tuple[float, float] = (-0.150, 0.240)
    pick_x_clip: tuple[float, float] = (0.060, 0.260)
    pick_y_clip: tuple[float, float] = (-0.060, 0.230)
    tray_x_clip: tuple[float, float] = (0.250, 0.325)
    tray_y_clip: tuple[float, float] = (0.040, 0.210)
    container_x_clip: tuple[float, float] = (0.200, 0.330)
    container_tilt_deg: float = -22.0
    container_hover_z: float = 0.095
    container_grasp_z: float = -0.006
    container_grip_open: float = 48.0
    container_min_grasp_grip: float = 6.0
    desk_place_z: float = 0.022
    default_tray_center_uv: tuple[float, float] = (316.0, 103.0)
    tray_anchor_xy: tuple[float, float] = (0.252, 0.128)
    tray_drop_anchor_uv: tuple[float, float] = (300.0, 103.0)
    tray_drop_anchor_xy: tuple[float, float] = (0.295, 0.140)
    overhead_m_per_px: float = 0.00072
    overhead_arm_mask_x_min: int = 455
    overhead_desk_y_max: int = 425
    tray_detect_max_y: int = 235
    tray_inset_px: int = 24
    wrist_target_uv: np.ndarray = field(
        default_factory=lambda: np.array([307.0, 215.0], dtype=np.float64)
    )
    init_j_xy_uv: np.ndarray = field(
        default_factory=lambda: np.array([[0.0, -4000.0], [-2000.0, 0.0]], dtype=np.float64)
    )
    servo_coarse_gain: float = 0.45
    servo_fine_gain: float = 0.38
    servo_coarse_switch_px: float = 30.0
    servo_fine_x_comp_m: float = -0.012
    servo_tol_px: float = 25.0
    servo_max_iters: int = 15
    servo_coarse_max_step_m: float = 0.032
    servo_fine_max_step_m: float = 0.018
    wrist_roll_limit_deg: float = 85.0
    grip_open: float = 70.0
    grip_closed: float = 0.0
    grip_empty_closed: float = 0.8
    grip_n_steps: int = 20
    grip_settle_s: float = 0.06
    grip_stall_steps: int = 3
    grip_hold_extra_frac: float = 0.12
    drop_y_offsets: tuple[float, ...] = (0.045, -0.032, 0.0)
    verify_diff_area_min: float = 450.0
    verify_color_delta_min: float = 200.0
    cube_height_m: float = 0.025
    stack_clearance_m: float = 0.0
    tray_floor_z_m: float = -0.025
    tray_wall_height_m: float = 0.052
    tray_wall_thickness_m: float = 0.016
    tray_gripper_radius_m: float = 0.026
    tray_gripper_clearance_z_m: float = 0.086
    overhead_cam_height_m: float = 0.44


@dataclass
class AgentConfig:
    robot: RobotConfig = field(default_factory=RobotConfig)
    cameras: CameraConfig = field(default_factory=CameraConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    config_path: pathlib.Path = DEFAULT_CONFIG_PATH
    project_root: pathlib.Path = PROJECT_ROOT


def _to_array(val: Any, default: np.ndarray) -> np.ndarray:
    if val is None:
        return default.copy()
    return np.asarray(val, dtype=np.float64)


def _to_pair(val: Any, default: tuple[float, float]) -> tuple[float, float]:
    if val is None:
        return default
    return (float(val[0]), float(val[1]))


def load_config(path: str | pathlib.Path | None = None) -> AgentConfig:
    cfg_path = pathlib.Path(path).expanduser().resolve() if path else DEFAULT_CONFIG_PATH
    root = cfg_path.parent.parent if cfg_path.parent.name == "config" else PROJECT_ROOT
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    r_raw = raw.get("robot", {}) or {}
    c_raw = raw.get("cameras", {}) or {}
    v_raw = raw.get("vlm", {}) or {}
    k_raw = raw.get("calibration", {}) or {}

    robot = RobotConfig(
        port=str(r_raw.get("port", "auto")),
        follower_serial=str(r_raw.get("follower_serial", "5B79083043")),
        robot_id=str(r_raw.get("robot_id", "my_follower")),
        calibration_dir=resolve_project_path(r_raw.get("calibration_dir", "config"), root),
        urdf_path=resolve_project_path(
            r_raw.get("urdf_path", "assets/so101/so101_new_calib.urdf"), root
        ),
        max_speed_rad_s=min(float(r_raw.get("max_speed_rad_s", 0.90)), 1.00),
        control_hz=float(r_raw.get("control_hz", 40.0)),
        num_read_retries=int(r_raw.get("num_read_retries", 5)),
        stall_deg=float(r_raw.get("stall_deg", 15.0)),
    )

    cameras = CameraConfig(
        overhead=c_raw.get("overhead", 0),
        wrist=c_raw.get("wrist", 1),
        width=int(c_raw.get("width", 640)),
        height=int(c_raw.get("height", 480)),
        fps=float(c_raw.get("fps", 12.0)),
        record_video=bool(c_raw.get("record_video", True)),
        log_dir=resolve_project_path(c_raw.get("log_dir", "logs"), root),
    )

    vlm = VLMConfig(
        backend=str(v_raw.get("backend", "gemini")).lower(),
        gemini_model=str(v_raw.get("gemini_model", "gemini-4-hydrogen")),
        thinking_level=str(v_raw.get("thinking_level", "low")),
        fast_rule_router=bool(v_raw.get("fast_rule_router", True)),
        openai_base_url=str(v_raw.get("openai_base_url", "http://127.0.0.1:11434/v1")),
        openai_model=str(v_raw.get("openai_model", "qwen2.5vl:7b")),
        openai_api_key_env=str(v_raw.get("openai_api_key_env", "VLM_API_KEY")),
        timeout_s=float(v_raw.get("timeout_s", 45.0)),
    )

    d = CalibrationConfig()
    cal = CalibrationConfig(
        home_rest_deg=_to_array(k_raw.get("home_rest_deg"), d.home_rest_deg),
        pre_park_deg=_to_array(k_raw.get("pre_park_deg"), d.pre_park_deg),
        scan_deg=_to_array(k_raw.get("scan_deg"), d.scan_deg),
        search_xyz=_to_array(k_raw.get("search_xyz"), d.search_xyz),
        align_z=float(k_raw.get("align_z", d.align_z)),
        grasp_z=float(k_raw.get("grasp_z", d.grasp_z)),
        lift_z=float(k_raw.get("lift_z", d.lift_z)),
        tray_over_xyz=_to_array(k_raw.get("tray_over_xyz"), d.tray_over_xyz),
        tray_drop_xyz=_to_array(k_raw.get("tray_drop_xyz"), d.tray_drop_xyz),
        workspace_x=_to_pair(k_raw.get("workspace_x"), d.workspace_x),
        workspace_y=_to_pair(k_raw.get("workspace_y"), d.workspace_y),
        pick_x_clip=_to_pair(k_raw.get("pick_x_clip"), d.pick_x_clip),
        pick_y_clip=_to_pair(k_raw.get("pick_y_clip"), d.pick_y_clip),
        tray_x_clip=_to_pair(k_raw.get("tray_x_clip"), d.tray_x_clip),
        tray_y_clip=_to_pair(k_raw.get("tray_y_clip"), d.tray_y_clip),
        container_x_clip=_to_pair(k_raw.get("container_x_clip"), d.container_x_clip),
        container_tilt_deg=float(k_raw.get("container_tilt_deg", d.container_tilt_deg)),
        container_hover_z=float(k_raw.get("container_hover_z", d.container_hover_z)),
        container_grasp_z=float(k_raw.get("container_grasp_z", d.container_grasp_z)),
        container_grip_open=float(k_raw.get("container_grip_open", d.container_grip_open)),
        container_min_grasp_grip=float(k_raw.get("container_min_grasp_grip", d.container_min_grasp_grip)),
        desk_place_z=float(k_raw.get("desk_place_z", d.desk_place_z)),
        default_tray_center_uv=_to_pair(k_raw.get("default_tray_center_uv"), d.default_tray_center_uv),
        tray_anchor_xy=_to_pair(k_raw.get("tray_anchor_xy"), d.tray_anchor_xy),
        tray_drop_anchor_uv=_to_pair(k_raw.get("tray_drop_anchor_uv"), d.tray_drop_anchor_uv),
        tray_drop_anchor_xy=_to_pair(k_raw.get("tray_drop_anchor_xy"), d.tray_drop_anchor_xy),
        overhead_m_per_px=float(k_raw.get("overhead_m_per_px", d.overhead_m_per_px)),
        overhead_arm_mask_x_min=int(k_raw.get("overhead_arm_mask_x_min", d.overhead_arm_mask_x_min)),
        overhead_desk_y_max=int(k_raw.get("overhead_desk_y_max", d.overhead_desk_y_max)),
        tray_detect_max_y=int(k_raw.get("tray_detect_max_y", d.tray_detect_max_y)),
        tray_inset_px=int(k_raw.get("tray_inset_px", d.tray_inset_px)),
        wrist_target_uv=_to_array(k_raw.get("wrist_target_uv"), d.wrist_target_uv),
        init_j_xy_uv=_to_array(k_raw.get("init_j_xy_uv"), d.init_j_xy_uv),
        servo_coarse_gain=float(k_raw.get("servo_coarse_gain", d.servo_coarse_gain)),
        servo_fine_gain=float(k_raw.get("servo_fine_gain", d.servo_fine_gain)),
        servo_coarse_switch_px=float(k_raw.get("servo_coarse_switch_px", d.servo_coarse_switch_px)),
        servo_fine_x_comp_m=float(k_raw.get("servo_fine_x_comp_m", d.servo_fine_x_comp_m)),
        servo_tol_px=float(k_raw.get("servo_tol_px", d.servo_tol_px)),
        servo_max_iters=int(k_raw.get("servo_max_iters", d.servo_max_iters)),
        servo_coarse_max_step_m=float(k_raw.get("servo_coarse_max_step_m", d.servo_coarse_max_step_m)),
        servo_fine_max_step_m=float(k_raw.get("servo_fine_max_step_m", d.servo_fine_max_step_m)),
        wrist_roll_limit_deg=float(k_raw.get("wrist_roll_limit_deg", d.wrist_roll_limit_deg)),
        grip_open=float(k_raw.get("grip_open", d.grip_open)),
        grip_closed=float(k_raw.get("grip_closed", d.grip_closed)),
        grip_empty_closed=float(k_raw.get("grip_empty_closed", d.grip_empty_closed)),
        grip_n_steps=int(k_raw.get("grip_n_steps", d.grip_n_steps)),
        grip_settle_s=float(k_raw.get("grip_settle_s", d.grip_settle_s)),
        grip_stall_steps=int(k_raw.get("grip_stall_steps", d.grip_stall_steps)),
        grip_hold_extra_frac=float(k_raw.get("grip_hold_extra_frac", d.grip_hold_extra_frac)),
        drop_y_offsets=tuple(float(x) for x in k_raw.get("drop_y_offsets", d.drop_y_offsets)),
        verify_diff_area_min=float(k_raw.get("verify_diff_area_min", d.verify_diff_area_min)),
        verify_color_delta_min=float(k_raw.get("verify_color_delta_min", d.verify_color_delta_min)),
        cube_height_m=float(k_raw.get("cube_height_m", d.cube_height_m)),
        stack_clearance_m=float(k_raw.get("stack_clearance_m", d.stack_clearance_m)),
        tray_floor_z_m=float(k_raw.get("tray_floor_z_m", d.tray_floor_z_m)),
        tray_wall_height_m=float(k_raw.get("tray_wall_height_m", d.tray_wall_height_m)),
        tray_wall_thickness_m=float(k_raw.get("tray_wall_thickness_m", d.tray_wall_thickness_m)),
        tray_gripper_radius_m=float(k_raw.get("tray_gripper_radius_m", d.tray_gripper_radius_m)),
        tray_gripper_clearance_z_m=float(k_raw.get("tray_gripper_clearance_z_m", d.tray_gripper_clearance_z_m)),
        overhead_cam_height_m=float(k_raw.get("overhead_cam_height_m", d.overhead_cam_height_m)),
    )

    return AgentConfig(
        robot=robot,
        cameras=cameras,
        vlm=vlm,
        calibration=cal,
        config_path=cfg_path,
        project_root=root,
    )
