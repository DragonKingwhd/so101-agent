"""3D 实体包络建模、四壁碰撞检测、安全拱形轨迹规划与透视 3D 线框渲染。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .config import CalibrationConfig


@dataclass
class AABB3D:
    """基座坐标系下的 3D 轴对齐包围盒（米）。"""

    min_xyz: np.ndarray
    max_xyz: np.ndarray
    name: str = "box"

    def contains(self, p: np.ndarray) -> bool:
        v = np.asarray(p, dtype=np.float64)
        return bool(np.all(v >= self.min_xyz) and np.all(v <= self.max_xyz))

    def segment_intersects(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        *,
        samples: int = 24,
        pad_xy: float = 0.0,
        pad_z_down: float = 0.0,
    ) -> bool:
        """检测 3D TCP 线段（按夹爪水平半径 pad_xy 和下垂长度 pad_z_down 膨胀）是否穿入该实体盒。"""
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        lo = np.array(
            [self.min_xyz[0] - pad_xy, self.min_xyz[1] - pad_xy, self.min_xyz[2]],
            dtype=np.float64,
        )
        hi = np.array(
            [self.max_xyz[0] + pad_xy, self.max_xyz[1] + pad_xy, self.max_xyz[2] + pad_z_down],
            dtype=np.float64,
        )
        ts = np.linspace(0.0, 1.0, max(2, int(samples)))
        for t in ts:
            pt = a + t * (b - a)
            if np.all(pt >= lo) and np.all(pt <= hi):
                return True
        return False


@dataclass
class TrayEnvelope3D:
    """灰色料盒的真实 3D 中空盒体包络（含四面实体盒壁、安全内腔与透视投影）。"""

    outer_min: np.ndarray
    outer_max: np.ndarray
    inner_min: np.ndarray
    inner_max: np.ndarray
    center_xyz: np.ndarray
    outer_px: tuple[int, int, int, int]
    inner_px: tuple[int, int, int, int]
    wall_height_m: float
    wall_thickness_m: float
    cam_height_m: float
    gripper_radius_m: float
    gripper_clearance_z_m: float
    cube_height_m: float

    @property
    def size_m(self) -> tuple[float, float, float]:
        d = self.outer_max - self.outer_min
        return (float(d[0]), float(d[1]), float(d[2]))

    @property
    def z_floor(self) -> float:
        return float(self.outer_min[2])

    @property
    def z_rim(self) -> float:
        return float(self.outer_max[2])

    @property
    def wall_slabs(self) -> list[AABB3D]:
        """构建料盒四面实体盒壁 AABB（[z_floor, z_rim]），精确模拟中空容器。"""
        ox0, oy0, z0 = self.outer_min
        ox1, oy1, z1 = self.outer_max
        ix0, iy0 = float(self.inner_min[0]), float(self.inner_min[1])
        ix1, iy1 = float(self.inner_max[0]), float(self.inner_max[1])
        return [
            AABB3D(np.array([ox0, oy0, z0]), np.array([ix0, oy1, z1]), name="front_wall"),
            AABB3D(np.array([ix1, oy0, z0]), np.array([ox1, oy1, z1]), name="back_wall"),
            AABB3D(np.array([ox0, oy0, z0]), np.array([ox1, iy0, z1]), name="right_wall"),
            AABB3D(np.array([ox0, iy1, z0]), np.array([ox1, oy1, z1]), name="left_wall"),
        ]

    def safe_clearance_z(self, holding_cube: bool = False) -> float:
        """计算越过盒沿的安全净空 Z（携带方块时自动增加一个方块高度）。"""
        extra = self.cube_height_m if holding_cube else 0.0
        return float(min(0.148, self.z_rim + self.gripper_clearance_z_m + extra))

    def is_xy_inside_outer(self, x: float, y: float, margin_m: float = 0.0) -> bool:
        return bool(
            (self.outer_min[0] - margin_m) <= x <= (self.outer_max[0] + margin_m)
            and (self.outer_min[1] - margin_m) <= y <= (self.outer_max[1] + margin_m)
        )

    def contains_3d(self, x: float, y: float, z: float) -> bool:
        p = np.array([x, y, z], dtype=np.float64)
        return bool(np.all(p >= self.outer_min) and np.all(p <= self.outer_max))

    def clamp_drop_xy(self, x: float, y: float) -> tuple[float, float]:
        """将投放坐标严格钳制在 3D 安全内腔范围内，杜绝撞壁或扔出盒外。"""
        cx = float(np.clip(x, self.inner_min[0], self.inner_max[0]))
        cy = float(np.clip(y, self.inner_min[1], self.inner_max[1]))
        return cx, cy

    def collides_segment(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        *,
        holding_cube: bool = False,
    ) -> str | None:
        """检查 3D 线段是否撞到料盒四壁；返回撞击壁名称或 None。"""
        pad_z_down = 0.045 + (self.cube_height_m if holding_cube else 0.0)
        for wall in self.wall_slabs:
            if wall.segment_intersects(
                p0, p1, samples=24, pad_xy=self.gripper_radius_m, pad_z_down=pad_z_down
            ):
                return wall.name
        return None

    def plan_safe_path_3d(
        self,
        p_start: np.ndarray,
        p_goal: np.ndarray,
        *,
        holding_cube: bool = False,
    ) -> list[np.ndarray]:
        """自动规划无碰撞 3D 轨迹：直达无碰撞则返回 [p_goal]，否则生成高空拱形路点。"""
        s = np.asarray(p_start, dtype=np.float64)
        g = np.asarray(p_goal, dtype=np.float64)
        if self.collides_segment(s, g, holding_cube=holding_cube) is None:
            return [g]

        z_clear = float(max(self.safe_clearance_z(holding_cube), s[2], g[2]))
        wps: list[np.ndarray] = []
        if s[2] < z_clear - 0.010:
            wps.append(np.array([s[0], s[1], z_clear], dtype=np.float64))
        wps.append(np.array([g[0], g[1], z_clear], dtype=np.float64))
        if g[2] < z_clear - 0.005:
            wps.append(g)
        return wps

    def project_3d_wireframe(self, img_w: int = 640, img_h: int = 480) -> dict[str, list[tuple[int, int]]]:
        """以俯视检测到的盒沿轮廓作为顶面 (z_rim)，按透视比例向光心内缩投影到盒底 (z_floor)。"""
        x1, y1, x2, y2 = self.outer_px
        ix1, iy1, ix2, iy2 = self.inner_px
        cx, cy = img_w * 0.5, img_h * 0.5
        scale_bot = max(0.75, (self.cam_height_m - self.wall_height_m) / max(0.10, self.cam_height_m))

        def _sink(pt: tuple[float, float]) -> tuple[int, int]:
            px = cx + (pt[0] - cx) * scale_bot
            py = cy + (pt[1] - cy) * scale_bot
            return (int(np.clip(round(px), 0, img_w - 1)), int(np.clip(round(py), 0, img_h - 1)))

        outer_top = [(int(x1), int(y1)), (int(x2), int(y1)), (int(x2), int(y2)), (int(x1), int(y2))]
        outer_bot = [_sink(p) for p in outer_top]
        inner_top = [(int(ix1), int(iy1)), (int(ix2), int(iy1)), (int(ix2), int(iy2)), (int(ix1), int(iy2))]
        inner_bot = [_sink(p) for p in inner_top]
        return {
            "outer_bot": outer_bot,
            "outer_top": outer_top,
            "inner_bot": inner_bot,
            "inner_top": inner_top,
        }

    def draw_3d_overlay(self, img: np.ndarray) -> np.ndarray:
        """在俯视图上绘制半透明 3D 料盒实体棱柱、安全内腔与米制尺寸 HUD。"""
        h, w = img.shape[:2]
        wf = self.project_3d_wireframe(w, h)
        ob, ot = wf["outer_bot"], wf["outer_top"]
        ib, it = wf["inner_bot"], wf["inner_top"]

        # 1) 半透明着色四面实体盒壁，体现 3D 立体纵深
        overlay = img.copy()
        wall_faces = [
            [ob[0], ob[1], ot[1], ot[0]],
            [ob[1], ob[2], ot[2], ot[1]],
            [ob[2], ob[3], ot[3], ot[2]],
            [ob[3], ob[0], ot[0], ot[3]],
        ]
        for face in wall_faces:
            cv2.fillConvexPoly(overlay, np.array(face, dtype=np.int32), (255, 200, 40))
        cv2.addWeighted(overlay, 0.14, img, 0.86, 0.0, img)

        # 2) 外盒底面（黄）、四根立柱（橙黄）、外盒上沿（亮青）
        cv2.polylines(img, [np.array(ob, dtype=np.int32)], True, (0, 220, 255), 2)
        for i in range(4):
            cv2.line(img, ob[i], ot[i], (0, 180, 255), 2)
        cv2.polylines(img, [np.array(ot, dtype=np.int32)], True, (255, 235, 0), 2)

        # 3) 安全投放内腔底面与顶面（绿）+ 内腔立柱
        cv2.polylines(img, [np.array(ib, dtype=np.int32)], True, (0, 200, 0), 1)
        for i in range(4):
            cv2.line(img, ib[i], it[i], (0, 220, 80), 1)
        cv2.polylines(img, [np.array(it, dtype=np.int32)], True, (0, 255, 90), 2)

        # 4) 中心锚点
        cx_px = int((ob[0][0] + ob[2][0]) * 0.5)
        cy_px = int((ob[0][1] + ob[2][1]) * 0.5)
        cv2.circle(img, (cx_px, cy_px), 5, (0, 0, 255), -1)
        cv2.circle(img, (cx_px, cy_px), 7, (255, 255, 255), 1)

        # 5) 紧凑 3D 米制 HUD 徽章（置于料盒前缘下方居中，不遮挡顶面线框）
        dx, dy, dz = self.size_m
        hud = (
            f"3D TRAY {dy*100:.1f}x{dx*100:.1f}x{dz*100:.1f}cm | "
            f"Rim={self.z_rim*100:+.1f}cm Clear={self.safe_clearance_z(True)*100:.1f}cm"
        )
        (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        tx = int(np.clip(cx_px - tw // 2, 6, max(6, w - tw - 10)))
        ty = min(h - 10, max(ob[2][1], ot[2][1]) + 22)
        cv2.rectangle(img, (tx - 5, ty - th - 4), (tx + tw + 5, ty + 5), (20, 30, 45), -1)
        cv2.putText(img, hud, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 240, 80), 1, cv2.LINE_AA)
        return img


def build_tray_envelope_3d(tray_2d: dict[str, Any], cal: CalibrationConfig) -> TrayEnvelope3D:
    """从俯视检测到的 2D 外框/内框与实测标定参数构建真实米制 3D 中空盒体包络。"""
    x1, y1, x2, y2 = tray_2d["outer"]
    ix1, iy1, ix2, iy2 = tray_2d["inner"]
    tcx, tcy = tray_2d["center"]
    s = cal.overhead_m_per_px
    ax_u, ax_v = cal.tray_drop_anchor_uv
    ax_x, ax_y = cal.tray_drop_anchor_xy

    # 料盒中心在机械臂基座系的米制坐标
    tray_cx = float(ax_x + (ax_v - tcy) * s)
    tray_cy = float(ax_y + (ax_u - tcx) * s)

    # 像素宽高 -> 米制尺寸（注意：俯视图垂直方向 v 对应基座 X，水平方向 u 对应基座 Y）
    half_dx = 0.5 * (y2 - y1) * s
    half_dy = 0.5 * (x2 - x1) * s
    z_floor = float(cal.tray_floor_z_m)
    wall_h = float(cal.tray_wall_height_m)
    z_rim = z_floor + wall_h
    wall_t = float(cal.tray_wall_thickness_m)

    outer_min = np.array([tray_cx - half_dx, tray_cy - half_dy, z_floor], dtype=np.float64)
    outer_max = np.array([tray_cx + half_dx, tray_cy + half_dy, z_rim], dtype=np.float64)

    # 安全内腔：按 wall_thickness_m 从外盒四壁向内收缩，并留出顶部净空
    ix_min = min(tray_cx - 0.01, outer_min[0] + wall_t)
    ix_max = max(tray_cx + 0.01, outer_max[0] - wall_t)
    iy_min = min(tray_cy - 0.01, outer_min[1] + wall_t)
    iy_max = max(tray_cy + 0.01, outer_max[1] - wall_t)
    inner_min = np.array([ix_min, iy_min, z_floor], dtype=np.float64)
    inner_max = np.array([ix_max, iy_max, z_rim], dtype=np.float64)

    return TrayEnvelope3D(
        outer_min=outer_min,
        outer_max=outer_max,
        inner_min=inner_min,
        inner_max=inner_max,
        center_xyz=np.array([tray_cx, tray_cy, z_floor], dtype=np.float64),
        outer_px=(int(x1), int(y1), int(x2), int(y2)),
        inner_px=(int(ix1), int(iy1), int(ix2), int(iy2)),
        wall_height_m=wall_h,
        wall_thickness_m=wall_t,
        cam_height_m=float(cal.overhead_cam_height_m),
        gripper_radius_m=float(cal.tray_gripper_radius_m),
        gripper_clearance_z_m=float(cal.tray_gripper_clearance_z_m),
        cube_height_m=float(cal.cube_height_m),
    )


@dataclass
class ObjectGeometry3D:
    """轻量级物体 3D 几何估计结果（尺寸、顶面高度与自适应夹持参数）。"""

    center_xyz: np.ndarray
    size_xyz: np.ndarray
    top_z_m: float
    grip_width_m: float
    recommended_grip_open: float
    recommended_min_grip: float
    method: str = "overhead_footprint"

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "center_xyz": [round(float(v), 4) for v in self.center_xyz],
            "size_m": [round(float(v), 4) for v in self.size_xyz],
            "top_z_m": round(float(self.top_z_m), 4),
            "grip_width_m": round(float(self.grip_width_m), 4),
            "recommended_grip_open": round(float(self.recommended_grip_open), 1),
            "recommended_min_grip": round(float(self.recommended_min_grip), 1),
            "method": self.method,
        }


def estimate_object_geometry_3d(
    box_px: tuple[int, int, int, int],
    x_m: float,
    y_m: float,
    cal: CalibrationConfig,
    *,
    in_container: bool = False,
    wrist_box_px: tuple[int, int, int, int] | None = None,
    wrist_z_m: float | None = None,
    height_hint_m: float | None = None,
) -> ObjectGeometry3D:
    """结合俯视框（可选腕部双视角尺度三角化）估计物体 3D 尺寸、顶面高度与自适应夹爪开度。"""
    x1, y1, x2, y2 = box_px
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    s = float(cal.overhead_m_per_px)
    raw_size_y = bw * s
    raw_size_x = bh * s

    desk_z = float(cal.grasp_z - 0.5 * cal.cube_height_m)
    z_base = float(cal.tray_floor_z_m) if in_container else desk_z

    if height_hint_m is not None:
        height_m = float(np.clip(height_hint_m, 0.008, 0.100))
        method = "hint"
    elif wrist_box_px is not None and wrist_z_m is not None:
        wx1, wy1, wx2, wy2 = wrist_box_px
        w_px = max(10.0, 0.5 * (float(wx2 - wx1) + float(wy2 - wy1)))
        ref_w = max(0.008, min(raw_size_x, raw_size_y))
        f_wrist = 520.0
        dist_cam_to_top = f_wrist * ref_w / w_px
        height_m = float(np.clip((float(wrist_z_m) - dist_cam_to_top) - desk_z, 0.010, 0.085))
        method = "dual_view_scale"
    else:
        height_m = float(np.clip(min(raw_size_x, raw_size_y), 0.015, 0.060))
        method = "overhead_footprint"

    cam_h = max(0.15, float(cal.overhead_cam_height_m))
    persp_scale = max(0.65, (cam_h - height_m) / cam_h)
    size_x = raw_size_x * persp_scale
    size_y = raw_size_y * persp_scale
    top_z_m = z_base + height_m
    center_xyz = np.array([float(x_m), float(y_m), z_base + 0.5 * height_m], dtype=np.float64)

    grip_width_m = min(size_x, size_y)
    # my_follower: ~0.065m 对应 70% 开度 (~1077 pct/m)
    recommended_grip_open = float(np.clip((grip_width_m + 0.018) * 1077.0, 38.0, 75.0))
    recommended_min_grip = float(np.clip(grip_width_m * 1077.0 * 0.35, 4.5, 18.0))

    return ObjectGeometry3D(
        center_xyz=center_xyz,
        size_xyz=np.array([size_x, size_y, height_m], dtype=np.float64),
        top_z_m=top_z_m,
        grip_width_m=grip_width_m,
        recommended_grip_open=recommended_grip_open,
        recommended_min_grip=recommended_min_grip,
        method=method,
    )
