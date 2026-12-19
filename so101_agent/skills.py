"""SO-101 经实机验证的技能原语库（供 System 2 自然语言生成的 Python 脚本调用）。"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import cv2
import numpy as np

from . import grasp_helpers
from .config import AgentConfig
from .geometry3d import TrayEnvelope3D
from .hardware import BODY_JOINTS, DualCamManager, SO101Controller, draw_tray_overlay, is_stop_requested
from .perception import DetectedObject, PerceptionEngine, _resolve_color_hint, pixel_to_base_xy


class SO101Skills:
    """高可靠确定性操作原语，内部封装了全部实机标定参数、避障轨迹和闭环校验。"""

    def __init__(
        self,
        cfg: AgentConfig,
        ctrl: SO101Controller,
        cam_mgr: DualCamManager,
        perception: PerceptionEngine,
        *,
        verbose: bool = False,
    ):
        self.cfg = cfg
        self.cal = cfg.calibration
        self.ctrl = ctrl
        self.cam_mgr = cam_mgr
        self.perception = perception
        self.verbose = verbose
        self.log_dir = cfg.cameras.log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.tray_info: dict[str, Any] | None = None
        self.tray_env3d: TrayEnvelope3D | None = None
        self.tray_over_xyz = self.cal.tray_over_xyz.copy()
        self.tray_drop_xyz = self.cal.tray_drop_xyz.copy()
        self._last_scene: list[DetectedObject] = []
        self._exact_xy_cache: dict[str, dict[str, Any]] = {}
        self._drops_done = 0
        self._active_g_hold: float | None = None
        self._held_label: str | None = None

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _write_pick_trace(self, record: dict[str, Any]) -> None:
        """静音追加单行 JSON 抓取轨迹，便于排查实机偏差而不刷屏终端。"""
        try:
            payload = {"ts": round(time.time(), 3), **record}
            with open(self.log_dir / "last_pick_trace.log", "a", encoding="utf-8") as fp:
                fp.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def record_episode_step(self, step: dict[str, Any]) -> None:
        """追加标准 JSONL 轨迹步骤到 logs/episodes.jsonl，供复盘或后续微调使用。"""
        try:
            payload = {"ts": round(time.time(), 3), **step}
            with open(self.log_dir / "episodes.jsonl", "a", encoding="utf-8") as fp:
                fp.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def check_reachability(
        self,
        x_m: float,
        y_m: float,
        z_m: float = 0.03,
        in_container: bool = False,
    ) -> dict[str, Any]:
        """纯运动学预检目标坐标是否可达（不驱动电机）。"""
        tilt_deg = float(self.cal.container_tilt_deg) if in_container else 0.0
        ori_w = 0.15 if in_container else 0.25
        return self.ctrl.check_reachability(
            np.array([float(x_m), float(y_m), float(z_m)], dtype=np.float64),
            ori_weight=ori_w,
            tilt_deg=tilt_deg,
        )

    def _choose_wrist_roll(
        self,
        q_roll_now: float,
        cube_angle: float,
        target_xy: np.ndarray,
        in_container: bool,
    ) -> float:
        """选择 [-lim, lim] 内最短 90° 等价腕部转角；贴近盒壁时优先让夹爪开合方向平行盒壁。"""
        lim = float(self.cal.wrist_roll_limit_deg)
        cands = [float(q_roll_now) - (float(cube_angle) + k * 90.0) for k in (-1, 0, 1)]
        in_bounds = [c for c in cands if -lim <= c <= lim]
        pool = in_bounds if in_bounds else [float(np.clip(c, -lim, lim)) for c in cands]

        if in_container and self.tray_env3d is not None:
            env = self.tray_env3d
            tx, ty = float(target_xy[0]), float(target_xy[1])
            d_y = min(abs(ty - float(env.outer_min[1])), abs(float(env.outer_max[1]) - ty))
            d_x = min(abs(tx - float(env.outer_min[0])), abs(float(env.outer_max[0]) - tx))
            if d_y < 0.048 and d_y < d_x:
                clipped_pool = [float(np.clip(c, -lim, lim)) for c in cands]
                return max(clipped_pool, key=lambda c: (abs(c), -abs(c - float(q_roll_now))))
            if d_x < 0.048 and d_x < d_y:
                return min(pool, key=lambda c: abs(c))

        return min(pool, key=lambda c: abs(c - float(q_roll_now)))

    def _check_stop(self) -> None:
        if is_stop_requested():
            raise KeyboardInterrupt("收到安全停止信号")

    def _update_tray_geometry(self, overhead_bgr: np.ndarray) -> dict[str, Any] | None:
        info = self.perception.detect_tray_bbox(overhead_bgr)
        self.tray_info = info
        self.tray_env3d = info.get("envelope_3d") if info is not None else None
        self.cam_mgr.tray_info = info
        if info is not None and self.tray_env3d is not None:
            env = self.tray_env3d
            tray_x = float(np.clip(env.center_xyz[0], self.cal.tray_x_clip[0], self.cal.tray_x_clip[1]))
            tray_y = float(np.clip(env.center_xyz[1], self.cal.tray_y_clip[0], self.cal.tray_y_clip[1]))
            safe_z = env.safe_clearance_z(holding_cube=True)
            self.tray_over_xyz = np.array([tray_x, tray_y, safe_z], dtype=np.float64)
            self.tray_drop_xyz = np.array([tray_x, tray_y, self.cal.tray_drop_xyz[2]], dtype=np.float64)
            cv2.imwrite(
                str(self.log_dir / "tray_bbox.jpg"),
                draw_tray_overlay(overhead_bgr.copy(), info),
            )
            dx, dy, dz = env.size_m
            self._log(
                f"[3D料盒包络] 尺寸={dy*100:.1f}×{dx*100:.1f}×{dz*100:.1f}cm | "
                f"X=[{env.outer_min[0]:.3f},{env.outer_max[0]:.3f}] "
                f"Y=[{env.outer_min[1]:.3f},{env.outer_max[1]:.3f}] "
                f"Z=[{env.z_floor:+.3f},{env.z_rim:+.3f}] | 安全越障Z={safe_z:.3f}m"
            )
        else:
            self.tray_over_xyz = self.cal.tray_over_xyz.copy()
            self.tray_drop_xyz = self.cal.tray_drop_xyz.copy()
            self._log("[料盒检测提示] 未检测到灰色料盒，使用默认标定投递坐标")
        return info

    def move_l_safe_3d(
        self,
        target_xyz: np.ndarray,
        *,
        holding_cube: bool = False,
        grip_target: float | None = None,
        ori_weight: float = 0.20,
        tilt_deg: float = 0.0,
        speed_scale: float = 0.90,
        min_duration: float = 0.22,
    ) -> None:
        """带 3D 料盒四壁碰撞检测的直线运动；若直连穿壁则自动抬高生成无碰撞拱形轨迹。"""
        goal = np.asarray(target_xyz, dtype=np.float64)
        if self.tray_env3d is None:
            self.ctrl.move_l(
                goal,
                grip_target=grip_target,
                ori_weight=ori_weight,
                tilt_deg=tilt_deg,
                speed_scale=speed_scale,
                min_duration=min_duration,
            )
            return
        cur = self.ctrl.fk()
        waypoints = self.tray_env3d.plan_safe_path_3d(cur, goal, holding_cube=holding_cube)
        if len(waypoints) > 1:
            self._log(f"  [3D避障规划] 检测到直线路径可能擦碰料盒壁，自动升至 z={waypoints[0][2]:.3f}m 越障")
        for wp in waypoints:
            self.ctrl.move_l(
                wp,
                grip_target=grip_target,
                ori_weight=ori_weight,
                tilt_deg=tilt_deg,
                speed_scale=speed_scale,
                min_duration=min_duration,
            )

    def is_clear_of_overhead(self) -> bool:
        """判断机械臂是否已处于折叠待机位或右偏扫描位（不遮挡俯视画面，免去多余移动）。"""
        try:
            q = self.ctrl.read_body_deg()
        except Exception:
            return False
        is_parked = (abs(float(q[0])) < 25.0) and (float(q[1]) < -55.0)
        is_scan = (float(q[0]) > 20.0) and (float(q[1]) < -35.0)
        return bool(is_parked or is_scan)

    def prepare_overhead_frame(self) -> tuple[np.ndarray, dict[str, Any] | None]:
        """仅在机械臂可能遮挡画面时才让开视野，抓最新俯视图并更新料盒包络框。"""
        self._check_stop()
        self.cam_mgr.set_phase("SCAN_SCENE")
        if not self.is_clear_of_overhead():
            self.ctrl.move_j(
                self.cal.scan_deg,
                grip_target=self.cal.grip_open,
                speed_scale=0.82,
                min_duration=0.40,
            )
            time.sleep(0.18)
        overhead = self.cam_mgr.wait_fresh("overhead", min_new_frames=2)
        self._update_tray_geometry(overhead)
        return overhead, self.tray_info

    def set_cached_scene(
        self,
        objects: list[DetectedObject],
        overhead_bgr: np.ndarray | None = None,
    ) -> None:
        """缓存最新场景检测结果，供后续 skills.pick/find 直接复用（零重复扫描）。"""
        self._last_scene = list(objects)
        self._exact_xy_cache.clear()
        if overhead_bgr is not None:
            cv2.imwrite(
                str(self.log_dir / "last_scan.jpg"),
                self.perception.annotate_detections(overhead_bgr, objects, self.tray_info),
            )
        self._log(f"[场景扫描] 共识别 {len(objects)} 个目标：")
        for i, o in enumerate(objects, 1):
            flag = "（已在盒内）" if o.in_container else ""
            self._log(
                f"  {i}. [{o.category}] {o.label} -> ({o.x_m:.3f}, {o.y_m:.3f})m "
                f"px=({o.u:.0f},{o.v:.0f}) [{o.source}]{flag}"
            )

    def scan_scene(self, move_to_scan: bool = True) -> list[dict[str, Any]]:
        """让开俯视视野并识别桌面所有物体和容器。"""
        self._check_stop()
        self.cam_mgr.set_phase("SCAN_SCENE")
        if move_to_scan and not self.is_clear_of_overhead():
            self.ctrl.move_j(
                self.cal.scan_deg,
                grip_target=self.cal.grip_open,
                speed_scale=0.78,
                min_duration=0.45,
            )
            time.sleep(0.20)
        overhead = self.cam_mgr.wait_fresh("overhead", min_new_frames=2)
        self._update_tray_geometry(overhead)
        objs = self.perception.scan_scene(overhead, tray_info=self.tray_info)
        self.set_cached_scene(objs, overhead)
        return [o.to_public_dict() for o in objs]

    def _match_cached(
        self, query: str, *, category: str | None = None, include_in_container: bool = False
    ) -> DetectedObject | None:
        q = query.strip().lower()
        cands = self._last_scene
        if category:
            cands = [o for o in cands if o.category == category]
        if not include_in_container and category != "container":
            cands = [o for o in cands if not o.in_container]
        for o in cands:
            if o.label.strip().lower() == q:
                return o
        for o in cands:
            lbl = o.label.strip().lower()
            if q in lbl or lbl in q:
                return o
        return None

    def find(
        self,
        query: str,
        *,
        include_in_container: bool = False,
        rescan: bool = False,
    ) -> dict[str, Any] | None:
        """按自然语言描述查找桌面目标（默认排除已在料盒内的物体）。"""
        self._check_stop()
        if not rescan:
            cached = self._match_cached(query, include_in_container=include_in_container)
            if cached is not None:
                return cached.to_public_dict()

        if rescan:
            self.ctrl.move_j(
                self.cal.scan_deg,
                grip_target=self.cal.grip_open,
                speed_scale=0.80,
                min_duration=0.40,
            )
            time.sleep(0.18)
        overhead = self.cam_mgr.wait_fresh("overhead", min_new_frames=2)
        if self.tray_info is None:
            self._update_tray_geometry(overhead)
        det = self.perception.locate_in_image(
            overhead,
            query,
            is_wrist=False,
            tray_info=self.tray_info,
            include_in_container=include_in_container,
        )
        if det is None:
            print(f"[查找] 未在桌面上找到「{query}」")
            return None
        self._last_scene.append(det)
        return det.to_public_dict()

    def find_container(self, query: str = "灰色盒子") -> dict[str, Any] | None:
        """查找目标容器（默认使用高速 Lab 灰色料盒检测，其余名称走 VLM）。"""
        self._check_stop()
        q = query.lower()
        if self.tray_info is not None and any(k in q for k in ("灰", "料盒", "盒子", "tray", "grey", "gray")):
            tcx, tcy = self.tray_info["center"]
            return {
                "label": "灰色盒子",
                "category": "container",
                "x_m": round(float(self.tray_drop_xyz[0]), 4),
                "y_m": round(float(self.tray_drop_xyz[1]), 4),
                "u": round(float(tcx), 1),
                "v": round(float(tcy), 1),
                "box_px": list(self.tray_info["outer"]),
                "in_container": False,
                "source": "opencv_tray",
            }
        overhead = self.cam_mgr.wait_fresh("overhead", min_new_frames=2)
        det = self.perception.locate_in_image(
            overhead, query, is_wrist=False, tray_info=self.tray_info, include_in_container=True, prefer_fast_cv=False
        )
        return det.to_public_dict() if det is not None else None

    def _visual_servo_align(
        self,
        target_query: str,
        seed_obj: DetectedObject | None,
        *,
        in_container: bool = False,
        tol_px_override: float | None = None,
    ) -> dict[str, Any] | None:
        """在指令坐标 cmd_xy 上积分的阻尼腕部视觉伺服（消除舵机下垂静差 + USB 旧帧滞后）。"""
        cal = self.cal
        J_inv = np.linalg.inv(cal.init_j_xy_uv)
        p_cur = self.ctrl.fk()
        cmd_xy = p_cur[:2].copy()

        tilt_deg = cal.container_tilt_deg if in_container else 0.0
        ori_w = 0.15 if in_container else 0.20
        grip_open_cmd = cal.container_grip_open if in_container else cal.grip_open
        if in_container and self.tray_env3d is not None:
            env = self.tray_env3d
            x_min = max(cal.workspace_x[0], float(env.outer_min[0]) + 0.008)
            x_max = min(cal.container_x_clip[1], float(env.outer_max[0]) - 0.008)
            y_min = max(cal.workspace_y[0], float(env.outer_min[1]) + 0.008)
            y_max = min(cal.workspace_y[1], float(env.outer_max[1]) - 0.008)
        else:
            x_min = cal.workspace_x[0]
            x_max = cal.container_x_clip[1] if in_container else cal.workspace_x[1]
            y_min, y_max = cal.workspace_y[0], cal.workspace_y[1]
        z_hover = cal.container_hover_z if in_container else 0.065
        z_cur = max(float(p_cur[2]), z_hover)
        self.ctrl.move_l(
            np.array([cmd_xy[0], cmd_xy[1], z_cur]),
            grip_target=grip_open_cmd,
            ori_weight=ori_w,
            tilt_deg=tilt_deg,
            speed_scale=0.85,
            min_duration=0.20,
        )

        color_hint = seed_obj.color_hint if seed_obj is not None else None
        lab_proto = seed_obj.lab_proto if seed_obj is not None else None
        use_vlm_wrist = bool(in_container and color_hint == "white" and self.perception.vlm is not None)
        max_iters = min(cal.servo_max_iters, 7) if use_vlm_wrist else cal.servo_max_iters
        if tol_px_override is not None:
            tol_px = float(tol_px_override)
            coarse_switch = max(tol_px + 12.0, 26.0)
        else:
            tol_px = max(cal.servo_tol_px, 30.0) if use_vlm_wrist else cal.servo_tol_px
            coarse_switch = 42.0 if use_vlm_wrist else cal.servo_coarse_switch_px
        coarse_gain = 0.55 if use_vlm_wrist else cal.servo_coarse_gain
        fine_gain = 0.48 if use_vlm_wrist else cal.servo_fine_gain
        x_comp = 0.0 if in_container else cal.servo_fine_x_comp_m

        prev_uv: tuple[float, float] | None = None
        fine_mode = False
        last_good: dict[str, Any] | None = None
        frame = None

        for it in range(1, max_iters + 1):
            self._check_stop()
            frame = self.cam_mgr.wait_fresh("wrist", min_new_frames=3)
            det: DetectedObject | None = None

            if use_vlm_wrist:
                det = self.perception.locate_in_image(
                    frame, target_query, is_wrist=True, prefer_fast_cv=False
                )
            elif color_hint is not None:
                det = self.perception.detect_cube_opencv(
                    frame, colors=(color_hint,), min_area=500.0, is_wrist=True
                )
            elif it == 1:
                # 任意开放词汇新物体：仅在首帧腕部用 VLM 锁定像素中心并采样 Lab 原型，后续全本地毫秒级跟踪！
                det = self.perception.locate_in_image(
                    frame, target_query, is_wrist=True, prefer_fast_cv=False
                )
                if det is not None and det.lab_proto is not None:
                    lab_proto = det.lab_proto
                    print(f"  [腕部 VLM 锁定] 「{target_query}」像素=({det.u:.1f},{det.v:.1f})，切换本地高速跟踪")
            elif lab_proto is not None:
                det = self.perception.track_by_lab_proto(
                    frame, lab_proto, prev_uv=prev_uv, label=target_query
                )

            if det is None and not use_vlm_wrist and self.perception.vlm is not None:
                # 白色方块紧贴灰色料盒时 OpenCV 易受反光干扰，自动热切换 Gemini VLM 腕部闭环定位
                use_vlm_wrist = True
                tol_px = max(tol_px, 30.0)
                coarse_switch = 42.0
                coarse_gain = 0.55
                fine_gain = 0.48
                max_iters = min(max_iters, it + 6)
                print("  [自动切换 VLM 腕部对准] 本地 OpenCV 受反光/料盒干扰，启用 Gemini 闭环定位")
                det = self.perception.locate_in_image(
                    frame, target_query, is_wrist=True, prefer_fast_cv=False
                )

            if det is None:
                print(f"  [对准 {it}/{max_iters}] 腕部画面未检测到目标「{target_query}」")
                return None

            prev_uv = (det.u, det.v)
            uv = np.array([det.u, det.v], dtype=np.float64)
            err = cal.wrist_target_uv - uv
            dist = float(np.linalg.norm(err))
            cur_xyz = self.ctrl.fk()
            last_good = {
                "label": det.label,
                "color_hint": color_hint,
                "lab_proto": lab_proto,
                "xyz": np.array([cmd_xy[0], cmd_xy[1], cal.align_z], dtype=np.float64),
                "fk_xyz": cur_xyz.copy(),
                "err_px": dist,
                "iters": it,
                "uv": (det.u, det.v),
                "angle_deg": float(det.angle_deg),
                "frame": frame,
                "fine_mode": fine_mode,
                "use_vlm_wrist": use_vlm_wrist,
            }

            gain = fine_gain if fine_mode else coarse_gain
            mode_tag = "VLM精" if (use_vlm_wrist and fine_mode) else ("VLM粗" if use_vlm_wrist else ("精" if fine_mode else "粗"))
            self._log(
                f"  [对准 {it}/{max_iters} {mode_tag} z={cur_xyz[2]:.3f}] "
                f"目标={target_query} 像素=({uv[0]:.1f},{uv[1]:.1f}) 误差={dist:.1f}px"
            )

            if not fine_mode and dist <= coarse_switch:
                fine_mode = True
                z_cur = cal.align_z
                cmd_xy[0] = float(np.clip(cmd_xy[0] + x_comp, x_min, x_max))
                last_good["xyz"] = np.array([cmd_xy[0], cmd_xy[1], cal.align_z], dtype=np.float64)
                self.ctrl.move_l(
                    np.array([cmd_xy[0], cmd_xy[1], cal.align_z]),
                    grip_target=grip_open_cmd,
                    ori_weight=ori_w,
                    tilt_deg=tilt_deg,
                    speed_scale=0.80,
                    min_duration=0.22,
                )
                continue

            if fine_mode and dist <= tol_px:
                vis = frame.copy()
                cv2.circle(
                    vis,
                    (int(cal.wrist_target_uv[0]), int(cal.wrist_target_uv[1])),
                    8,
                    (0, 255, 0),
                    2,
                )
                cv2.circle(vis, (int(uv[0]), int(uv[1])), 6, (0, 0, 255), -1)
                cv2.imwrite(str(self.log_dir / "last_aligned.jpg"), vis)
                self._log(f"  ✅ 腕部视觉对准完成！残差 {dist:.1f} px (≤ {tol_px:.0f} px)")
                last_good["xyz"] = np.array([cmd_xy[0], cmd_xy[1], z_cur], dtype=np.float64)
                last_good["q_roll"] = float(self.ctrl.read_body_deg()[4])
                return last_good

            dxy = (J_inv @ err) * gain
            max_step = cal.servo_fine_max_step_m if fine_mode else cal.servo_coarse_max_step_m
            step_norm = float(np.linalg.norm(dxy))
            if step_norm > max_step:
                dxy = dxy * (max_step / step_norm)

            next_x = float(np.clip(cmd_xy[0] + dxy[0], x_min, x_max))
            next_y = float(np.clip(cmd_xy[1] + dxy[1], y_min, y_max))
            cmd_xy[0], cmd_xy[1] = next_x, next_y
            self.ctrl.move_l(
                np.array([cmd_xy[0], cmd_xy[1], z_cur]),
                grip_target=grip_open_cmd,
                ori_weight=ori_w,
                tilt_deg=tilt_deg,
                speed_scale=0.80,
                min_duration=0.16,
            )

        if frame is not None:
            cv2.imwrite(str(self.log_dir / "last_fail.jpg"), frame)
        print("  [对准] 达到最大迭代次数，未完全收敛")
        return None

    def pick(
        self,
        target: str | dict[str, Any],
        *,
        yaw_mode: str = "face",
        max_retries: int = 2,
    ) -> bool:
        """抓取指定物体并抬升校验（失败时在原地微调重试，不退回初始搜索位）。"""
        self._check_stop()
        cal = self.cal

        seed_obj: DetectedObject | None = None
        if isinstance(target, dict):
            query = str(target.get("label", "target"))
            est_x, est_y = float(target["x_m"]), float(target["y_m"])
            in_container = bool(target.get("in_container", False))
            seed_obj = self._match_cached(query, include_in_container=True)
            if not in_container and seed_obj is not None and seed_obj.in_container:
                in_container = True
            if not in_container and self.tray_info is not None and "u" in target and "v" in target:
                tx1, ty1, tx2, ty2 = self.tray_info["outer"]
                if tx1 <= float(target["u"]) <= tx2 and ty1 <= float(target["v"]) <= ty2:
                    in_container = True
        else:
            query = str(target)
            res = self.find(query, include_in_container=False, rescan=False)
            if res is None:
                res = self.find(query, include_in_container=False, rescan=True)
            if res is None:
                return False
            est_x, est_y = float(res["x_m"]), float(res["y_m"])
            in_container = bool(res.get("in_container", False))
            seed_obj = self._match_cached(query, include_in_container=in_container)

        tilt_deg = cal.container_tilt_deg if in_container else 0.0
        grasp_z = cal.container_grasp_z if in_container else cal.grasp_z
        lift_z = cal.tray_over_xyz[2] if in_container else cal.lift_z
        ori_w = 0.15 if in_container else 0.25
        retry_z = cal.container_hover_z if in_container else 0.065
        grip_open_cmd = cal.container_grip_open if in_container else cal.grip_open

        mode_str = f"盒内微倾 tilt={tilt_deg:+.0f}°" if in_container else "桌面"
        self._log(f"\n[抓取任务] 目标=「{query}」 ({mode_str}) 粗定位=[{est_x:.3f}, {est_y:.3f}]")
        if in_container:
            # 高空 3D 越过料盒壁后再降入盒内粗对准高度，防止刮擦盒壁
            self.move_l_safe_3d(
                np.array([est_x, est_y, cal.container_hover_z]),
                holding_cube=False,
                grip_target=grip_open_cmd,
                ori_weight=ori_w,
                tilt_deg=tilt_deg,
                speed_scale=0.88,
                min_duration=0.30,
            )
        else:
            self.ctrl.move_l(
                np.array([est_x, est_y, cal.search_xyz[2]]),
                grip_target=grip_open_cmd,
                ori_weight=0.20,
                speed_scale=0.95,
            )

        for attempt in range(1, max_retries + 1):
            self._check_stop()
            self.cam_mgr.set_phase(f"ALIGN_{attempt}")
            aligned = self._visual_servo_align(query, seed_obj, in_container=in_container)
            if aligned is None:
                if attempt < max_retries:
                    cur = self.ctrl.fk()
                    self.ctrl.move_l(
                        np.array([cur[0], cur[1], retry_z]),
                        grip_target=grip_open_cmd,
                        ori_weight=ori_w,
                        tilt_deg=tilt_deg,
                        speed_scale=0.80,
                    )
                    continue
                return False

            self.cam_mgr.save_keyframe(self.log_dir / "kf_1_aligned.jpg", "1_ALIGNED")
            target_xy = aligned["xyz"][:2]
            if (
                not in_container
                and self.tray_env3d is not None
                and self.tray_env3d.is_xy_inside_outer(float(target_xy[0]), float(target_xy[1]), margin_m=0.012)
            ):
                print(
                    f"  ❌ 检测到抓取点 ({target_xy[0]:.3f}, {target_xy[1]:.3f}) 落入 3D 料盒盒壁区，拒绝下探以防撞盒！"
                )
                return False
            cube_angle = float(aligned.get("angle_deg", 0.0))

            # 贴近盒侧壁时即使 cube_angle≈0° 也触发旋转，确保夹爪平行于侧壁而非跨壁
            near_side_wall = False
            if in_container and self.tray_env3d is not None:
                env = self.tray_env3d
                ty = float(target_xy[1])
                d_y = min(abs(ty - float(env.outer_min[1])), abs(float(env.outer_max[1]) - ty))
                near_side_wall = d_y < 0.048

            # 平行对边最短 90° 等价旋转（严格限制在 [-85°, +85°]，避免拧线缆）
            q_rot = None
            if str(yaw_mode).lower() == "face" and (abs(cube_angle) > 1.0 or near_side_wall):
                self.cam_mgr.set_phase(f"ROTATE_{cube_angle:+.0f}deg")
                q_now = self.ctrl.read_body_deg()
                q_rot = q_now.copy()
                lim = cal.wrist_roll_limit_deg
                q_rot[4] = self._choose_wrist_roll(float(q_now[4]), cube_angle, target_xy, in_container)
                if abs(float(q_rot[4] - q_now[4])) > 0.5:
                    self._log(
                        f"  [平行对边] 目标倾角={cube_angle:+.1f}° -> wrist_roll {q_now[4]:.1f}° -> {q_rot[4]:.1f}°"
                    )
                    self.ctrl.move_j(q_rot, grip_target=grip_open_cmd, speed_scale=0.90, min_duration=0.30)
                    time.sleep(0.18)
                # 闭环复核旋转后倾角（VLM 腕部模式或贴近侧壁保护模式跳过自动回摆）
                if not aligned.get("use_vlm_wrist", False) and not near_side_wall:
                    ch = aligned.get("color_hint")
                    det_chk = None
                    if ch is not None:
                        det_chk = self.perception.detect_cube_opencv(
                            self.cam_mgr.get_latest("wrist"), colors=(ch,), min_area=500.0, is_wrist=True
                        )
                    elif aligned.get("lab_proto") is not None:
                        det_chk = self.perception.track_by_lab_proto(
                            self.cam_mgr.get_latest("wrist"),
                            aligned["lab_proto"],
                            prev_uv=aligned.get("uv"),
                            label=query,
                        )
                    if det_chk is not None and abs(det_chk.angle_deg) > 5.0:
                        q_rot[4] = float(np.clip(q_rot[4] - det_chk.angle_deg, -lim, lim))
                        print(f"  [平行度复核] 剩余倾角={det_chk.angle_deg:+.1f}° -> 微调至 {q_rot[4]:.1f}°")
                        self.ctrl.move_j(q_rot, grip_target=grip_open_cmd, speed_scale=0.85, min_duration=0.18)
                        time.sleep(0.14)

            self.cam_mgr.save_keyframe(self.log_dir / "kf_2_rotated.jpg", "2_ROTATED")

            # 下降至抓取高度并力控轻柔夹持（盒内微倾时按实测高度 fk_z 沿光轴受限下探）
            self.cam_mgr.set_phase("DESCEND_AND_GRASP")
            q_before_descend = self.ctrl.read_body_deg()
            T_now = self.ctrl.fk_pose(q_before_descend)
            fk_at_align = np.asarray(aligned.get("fk_xyz", T_now[:3, 3]), dtype=np.float64)
            if in_container:
                z_now = float(T_now[2, 3])
                dz = float(np.clip(z_now - grasp_z, 0.0, 0.032))
                z_axis = T_now[:3, 2]
                shift_xy = (dz / max(0.65, -float(z_axis[2]))) * z_axis[:2]
                shift_norm = float(np.linalg.norm(shift_xy))
                if shift_norm > 0.010:
                    shift_xy = shift_xy * (0.010 / shift_norm)
                grasp_xyz = np.array(
                    [float(target_xy[0] + shift_xy[0]), float(target_xy[1] + shift_xy[1]), float(grasp_z)],
                    dtype=np.float64,
                )
                if self.tray_env3d is not None:
                    env = self.tray_env3d
                    grasp_xyz[0] = float(np.clip(grasp_xyz[0], env.outer_min[0] + 0.012, env.outer_max[0] - 0.012))
                    grasp_xyz[1] = float(np.clip(grasp_xyz[1], env.outer_min[1] + 0.012, env.outer_max[1] - 0.012))
                q_grasp = self.ctrl.ik(grasp_xyz, q_seed=q_before_descend, ori_weight=ori_w, tilt_deg=tilt_deg)
                lift_xy = grasp_xyz[:2]
            else:
                grasp_xyz = np.array([float(target_xy[0]), float(target_xy[1]), float(grasp_z)], dtype=np.float64)
                q_grasp = self.ctrl.ik(grasp_xyz, q_seed=q_before_descend, ori_weight=0.25)
                lift_xy = target_xy
            if q_rot is not None:
                q_grasp[4] = q_rot[4]

            pan_jump_deg = abs(float(q_grasp[0] - q_before_descend[0]))
            if pan_jump_deg > 8.0:
                print(
                    f"  ⚠️ 拦截异常侧移 (Δpan={pan_jump_deg:.1f}° > 8.0°)，放弃本次下探防撞盒壁"
                )
                self._write_pick_trace(
                    {
                        "target": query,
                        "attempt": attempt,
                        "in_container": in_container,
                        "status": "abort_pan_jump",
                        "est_xy": [round(est_x, 4), round(est_y, 4)],
                        "target_xy": [round(float(target_xy[0]), 4), round(float(target_xy[1]), 4)],
                        "fk_at_align": [round(float(v), 4) for v in fk_at_align],
                        "grasp_xyz": [round(float(v), 4) for v in grasp_xyz],
                        "q_before_descend": [round(float(v), 2) for v in q_before_descend],
                        "q_grasp": [round(float(v), 2) for v in q_grasp],
                        "pan_jump_deg": round(pan_jump_deg, 2),
                    }
                )
                if attempt < max_retries:
                    self.ctrl.move_l(
                        np.array([target_xy[0], target_xy[1], retry_z]),
                        grip_target=grip_open_cmd,
                        ori_weight=ori_w,
                        tilt_deg=tilt_deg,
                        speed_scale=0.80,
                    )
                    continue
                return False

            fk_err = float(np.linalg.norm(self.ctrl.fk(q_grasp) - grasp_xyz))
            if fk_err > 0.022:
                print(f"  ⚠️ 拦截不可达抓取点 (IK 残差={fk_err * 1000:.1f}mm > 22mm)，放弃本次下探")
                self._write_pick_trace(
                    {
                        "target": query,
                        "attempt": attempt,
                        "in_container": in_container,
                        "status": "abort_unreachable",
                        "est_xy": [round(est_x, 4), round(est_y, 4)],
                        "target_xy": [round(float(target_xy[0]), 4), round(float(target_xy[1]), 4)],
                        "grasp_xyz": [round(float(v), 4) for v in grasp_xyz],
                        "fk_err_m": round(fk_err, 4),
                    }
                )
                if attempt < max_retries:
                    self.ctrl.move_l(
                        np.array([target_xy[0], target_xy[1], retry_z]),
                        grip_target=grip_open_cmd,
                        ori_weight=ori_w,
                        tilt_deg=tilt_deg,
                        speed_scale=0.80,
                    )
                    continue
                return False

            self.ctrl.move_j(q_grasp, grip_target=grip_open_cmd, speed_scale=0.72, min_duration=0.26)
            q_at_grasp = self.ctrl.read_body_deg()
            drift_state = {"max_pan": 0.0, "max_body": 0.0, "tripped": False, "last_grip": grip_open_cmd}

            def _read_grip_monitored() -> float:
                all_deg = self.ctrl.read_all_deg()
                pan_d = abs(float(all_deg["shoulder_pan"]) - float(q_at_grasp[0]))
                body_d = max(abs(float(all_deg[j]) - float(q_at_grasp[i])) for i, j in enumerate(BODY_JOINTS))
                if pan_d > drift_state["max_pan"]:
                    drift_state["max_pan"] = pan_d
                if body_d > drift_state["max_body"]:
                    drift_state["max_body"] = body_d
                if pan_d >= 7.5 or body_d >= 10.0:
                    drift_state["tripped"] = True
                g_val = float(all_deg["gripper"])
                drift_state["last_grip"] = g_val
                return g_val

            res = grasp_helpers.close_until_contact(
                cmd_grip_fn=self.ctrl.send_grip,
                read_grip_fn=_read_grip_monitored,
                open_cmd=grip_open_cmd,
                closed_cmd=cal.grip_closed,
                empty_closed=cal.grip_empty_closed,
                n_steps=cal.grip_n_steps,
                settle_s=cal.grip_settle_s,
                stall_steps=cal.grip_stall_steps,
                hold_extra_frac=cal.grip_hold_extra_frac,
                read_force_fn=lambda: max(drift_state["max_pan"], drift_state["max_body"] * 0.75),
                force_threshold=7.5,
            )
            time.sleep(0.18)
            self.cam_mgr.save_keyframe(self.log_dir / "kf_3_grasped.jpg", f"3_GRASPED_{res['g_actual']:.1f}%")

            drift_tripped = bool(drift_state["tripped"] or drift_state["max_pan"] >= 7.5 or drift_state["max_body"] >= 10.0)
            thin_wall_or_empty = bool(in_container and float(res["g_actual"]) < cal.container_min_grasp_grip)
            self._write_pick_trace(
                {
                    "target": query,
                    "attempt": attempt,
                    "in_container": in_container,
                    "status": "drift_abort" if drift_tripped else ("thin_wall_abort" if thin_wall_or_empty else "closing_done"),
                    "est_xy": [round(est_x, 4), round(est_y, 4)],
                    "target_xy": [round(float(target_xy[0]), 4), round(float(target_xy[1]), 4)],
                    "fk_at_align": [round(float(v), 4) for v in fk_at_align],
                    "grasp_xyz": [round(float(v), 4) for v in grasp_xyz],
                    "q_before_descend": [round(float(v), 2) for v in q_before_descend],
                    "q_grasp": [round(float(v), 2) for v in q_grasp],
                    "g_actual": round(float(res["g_actual"]), 2),
                    "g_hold": round(float(res["g_hold"]), 2),
                    "drift_state": {
                        "max_pan": round(float(drift_state["max_pan"]), 2),
                        "max_body": round(float(drift_state["max_body"]), 2),
                        "tripped": bool(drift_state["tripped"]),
                    },
                    "thin_wall_or_empty": thin_wall_or_empty,
                }
            )

            if drift_tripped or thin_wall_or_empty:
                if drift_tripped:
                    print(
                        f"  ⚠️ 闭爪期间疑似夹到盒壁/阻力拖偏 "
                        f"(Δpan={drift_state['max_pan']:.1f}°, Δbody={drift_state['max_body']:.1f}°)，立即松爪防过载"
                    )
                else:
                    print(
                        f"  ⚠️ 开度仅 {float(res['g_actual']):.1f}% < {cal.container_min_grasp_grip:.1f}%，"
                        f"疑似空抓或夹到 3mm 盒壁，立即松爪防过载"
                    )
                self.ctrl.move_grip_smooth(grip_open_cmd, duration=0.18)
                self.ctrl.move_l(
                    np.array([target_xy[0], target_xy[1], retry_z]),
                    grip_target=grip_open_cmd,
                    ori_weight=ori_w,
                    tilt_deg=tilt_deg,
                    speed_scale=0.80,
                )
                if attempt < max_retries:
                    continue
                return False

            # 全程保持 g_hold 抬升至安全高度并校验
            self.cam_mgr.set_phase("LIFT_AND_VERIFY")
            g_hold = float(res["g_hold"])
            q_lift = self.ctrl.ik(
                np.array([lift_xy[0], lift_xy[1], lift_z]),
                q_seed=q_grasp,
                ori_weight=ori_w,
                tilt_deg=tilt_deg,
            )
            if q_rot is not None:
                q_lift[4] = q_rot[4]
            try:
                self.ctrl.move_j(q_lift, grip_target=g_hold, speed_scale=0.95, min_duration=0.32)
            except RuntimeError:
                try:
                    self.ctrl.move_grip_smooth(grip_open_cmd, duration=0.15)
                except Exception:
                    pass
                raise
            chk = grasp_helpers.verify_grasp(
                read_grip_fn=self.ctrl.read_grip,
                empty_closed=cal.grip_empty_closed,
                open_cmd=grip_open_cmd,
                g_cmd=g_hold,
            )
            self.cam_mgr.save_keyframe(self.log_dir / "kf_4_lifted.jpg", f"4_LIFTED_{chk['status']}")

            if chk["grasped"]:
                self._active_g_hold = g_hold
                self._held_label = query
                self._log(f"  ✅ 抓取校验通过！grip={chk['q_grip']:.1f}% (g_hold={g_hold:.1f}%)")
                return True

            print(f"  ⚠️ 空抓重试 ({attempt}/{max_retries}) ({chk['status']}, grip={chk['q_grip']:.1f}%)")
            if attempt < max_retries:
                self.ctrl.move_grip_smooth(grip_open_cmd, duration=0.18)
                self.ctrl.move_l(
                    np.array([target_xy[0], target_xy[1], retry_z]),
                    grip_target=grip_open_cmd,
                    ori_weight=ori_w,
                    tilt_deg=tilt_deg,
                    speed_scale=0.85,
                )

        return False

    def find_free_desk_spot(self) -> tuple[float, float]:
        """根据 3D 料盒前壁与桌面现有物体，自动选出离料盒 >=8cm 且远离其他方块的空桌面位置。"""
        tray_front_x = float(self.tray_env3d.outer_min[0]) if self.tray_env3d is not None else 0.238
        max_desk_x = float(np.clip(min(0.165, tray_front_x - 0.080), 0.100, 0.165))
        back_row_x = max(0.095, max_desk_x - 0.045)
        candidates = [
            (max_desk_x, 0.135),
            (max_desk_x, 0.195),
            (max_desk_x, 0.075),
            (back_row_x, 0.135),
            (back_row_x, 0.190),
            (back_row_x, 0.080),
        ]
        obstacles = [
            (float(o.x_m), float(o.y_m))
            for o in self._last_scene
            if o.category == "object" and not o.in_container
        ]
        if not obstacles:
            return candidates[0]

        def _min_dist(pt: tuple[float, float]) -> float:
            return min(math.hypot(pt[0] - ox, pt[1] - oy) for ox, oy in obstacles)

        best = max(candidates, key=_min_dist)
        return (round(float(best[0]), 3), round(float(best[1]), 3))

    def place(
        self,
        dest: str | dict[str, Any] | tuple[float, float] = "灰色盒子",
        *,
        offset_xy: tuple[float, float] | None = None,
        verify: bool = True,
    ) -> bool:
        """高空避障搬运并安全释放到指定容器或桌面坐标，含防扔出修正与差分入盒校验。"""
        self._check_stop()
        cal = self.cal
        g_hold = self._active_g_hold
        if g_hold is None:
            print("[放置提示] 当前未记录有效 g_hold，按当前夹爪位置保持搬运")
            g_hold = float(self.ctrl.read_grip())

        is_tray = False
        verify_box: tuple[int, int, int, int] | None = None
        if isinstance(dest, tuple) and len(dest) == 2:
            drop_x, drop_y = float(dest[0]), float(dest[1])
        elif isinstance(dest, dict):
            drop_x, drop_y = float(dest["x_m"]), float(dest["y_m"])
            box = dest.get("box_px")
            verify_box = (int(box[0]), int(box[1]), int(box[2]), int(box[3])) if box and len(box) == 4 else None
            lbl = str(dest.get("label", ""))
            is_tray = ("灰" in lbl or "tray" in lbl.lower()) and not any(
                k in lbl for k in ("外", "桌")
            )
        else:
            q = str(dest).lower()
            # 优先判断“盒外/外面/桌面”，防止“盒子外面”因包含“盒子”被误判回料盒内！
            is_outside_desk = any(
                k in q for k in ("盒外", "外面", "外边", "桌面", "桌上", "桌", "desk", "table", "outside")
            )
            if is_outside_desk:
                is_tray = False
                drop_x, drop_y = self.find_free_desk_spot()
                verify_box = None
                self._log(f"  [盒外空位] 自动选定安全桌面坐标 ({drop_x:.3f}, {drop_y:.3f})m（远离3D料盒前壁）")
            elif any(k in q for k in ("灰", "料盒", "盒子", "tray", "box", "grey", "gray")):
                is_tray = True
                drop_x, drop_y = float(self.tray_drop_xyz[0]), float(self.tray_drop_xyz[1])
                verify_box = self.tray_info["inner"] if self.tray_info is not None else (205, 48, 396, 165)
            else:
                found = self.find_container(str(dest))
                if found is None:
                    print(f"[放置失败] 未找到目标位置「{dest}」")
                    return False
                drop_x, drop_y = float(found["x_m"]), float(found["y_m"])
                box = found.get("box_px")
                verify_box = (int(box[0]), int(box[1]), int(box[2]), int(box[3])) if box and len(box) == 4 else None

        if offset_xy is not None:
            drop_x += float(offset_xy[0])
            drop_y += float(offset_xy[1])
        elif is_tray and len(cal.drop_y_offsets) > 0:
            drop_y += float(cal.drop_y_offsets[self._drops_done % len(cal.drop_y_offsets)])

        if is_tray:
            if self.tray_env3d is not None:
                drop_x, drop_y = self.tray_env3d.clamp_drop_xy(drop_x, drop_y)
                drop_x = float(np.clip(drop_x, cal.tray_x_clip[0], cal.tray_x_clip[1]))
            else:
                drop_x = float(np.clip(drop_x, cal.tray_x_clip[0], cal.tray_x_clip[1]))
                drop_y = float(np.clip(drop_y, 0.06, 0.19))
        else:
            drop_x = float(np.clip(drop_x, cal.workspace_x[0], cal.tray_x_clip[1]))
            drop_y = float(np.clip(drop_y, cal.workspace_y[0], cal.workspace_y[1]))
            # 硬安全保护：任何非入盒放置都不允许落在 3D 料盒外框内部或盒沿上
            if self.tray_env3d is not None and self.tray_env3d.is_xy_inside_outer(drop_x, drop_y, margin_m=0.025):
                drop_x = float(np.clip(self.tray_env3d.outer_min[0] - 0.075, cal.workspace_x[0], 0.180))
                self._log(f"  [盒外保护] 目标落入 3D 料盒范围，自动移出至盒外 x={drop_x:.3f}m")

        before_img = self.cam_mgr.get_latest("overhead")
        self.cam_mgr.set_phase("CARRY_TO_DEST")

        # 3D 避障高空越过四壁边缘
        safe_over_z = (
            self.tray_env3d.safe_clearance_z(holding_cube=True)
            if self.tray_env3d is not None
            else float(cal.tray_over_xyz[2])
        )
        self.move_l_safe_3d(
            np.array([drop_x, drop_y, safe_over_z]),
            holding_cube=True,
            grip_target=g_hold,
            ori_weight=0.0,
            speed_scale=0.95,
            min_duration=0.40,
        )
        time.sleep(0.18)

        # 灰色料盒释放前，用腕部底面检测防扔出过冲
        if is_tray:
            w_tray = self.perception.detect_wrist_tray_floor(self.cam_mgr.get_latest("wrist"))
            if w_tray is not None and w_tray["v"] < 160.0:
                pull_back = float(np.clip((180.0 - w_tray["v"]) * 0.00025, 0.015, 0.035))
                drop_x = max(cal.tray_x_clip[0], drop_x - pull_back)
                print(f"  [防扔出修正] 料盒偏在后方，自动回拉 {pull_back * 100:.1f} cm -> x={drop_x:.3f}")
                self.ctrl.move_l(
                    np.array([drop_x, drop_y, cal.tray_over_xyz[2]]),
                    grip_target=g_hold,
                    ori_weight=0.0,
                    speed_scale=0.80,
                    min_duration=0.22,
                )

        release_z = cal.tray_drop_xyz[2] if is_tray else cal.desk_place_z
        release_ow = 0.0 if is_tray else 0.15
        self.ctrl.move_l(
            np.array([drop_x, drop_y, release_z]),
            grip_target=g_hold,
            ori_weight=release_ow,
            speed_scale=0.80,
            min_duration=0.22,
        )
        time.sleep(0.15)
        self.cam_mgr.save_keyframe(self.log_dir / "kf_5_over_dest.jpg", "5_OVER_DEST")

        self.cam_mgr.set_phase("RELEASE")
        self.ctrl.move_grip_smooth(cal.grip_open, duration=0.20)
        self._active_g_hold = None
        self._held_label = None

        self.ctrl.move_l(
            np.array([drop_x, drop_y, cal.tray_over_xyz[2]]),
            grip_target=cal.grip_open,
            ori_weight=0.0,
            speed_scale=0.95,
            min_duration=0.25,
        )
        self.ctrl.move_l(cal.search_xyz, grip_target=cal.grip_open, speed_scale=0.95, min_duration=0.45)

        if not verify or verify_box is None:
            self._drops_done += 1
            return True

        after_img = self.cam_mgr.wait_fresh("overhead", min_new_frames=3)
        diff_area = self.perception.measure_region_change(before_img, after_img, verify_box)
        color_delta = (
            self.perception.measure_tray_color_area(after_img, ("red", "orange"), verify_box)
            - self.perception.measure_tray_color_area(before_img, ("red", "orange"), verify_box)
        )
        cv2.imwrite(
            str(self.log_dir / "last_tray_verify.jpg"),
            draw_tray_overlay(after_img.copy(), self.tray_info),
        )
        if diff_area >= cal.verify_diff_area_min or color_delta >= cal.verify_color_delta_min:
            self._drops_done += 1
            print(f"  🎉 放置校验通过！（差分面积 +{diff_area:.0f} px²，彩色增量 {color_delta:+.0f} px²）")
            # 更新缓存中已搬走的目标状态
            self._last_scene = []
            return True
        print(f"  ❌ 放置校验未通过！（差分面积 +{diff_area:.0f} px²，彩色增量 {color_delta:+.0f} px²）")
        return False

    def pick_and_place(
        self,
        obj: str,
        dest: str | dict[str, Any] | tuple[float, float] = "灰色盒子",
        *,
        offset_xy: tuple[float, float] | None = None,
        yaw_mode: str = "face",
    ) -> bool:
        """组合原语：抓取 obj 并安全放到 dest，带校验。"""
        ok_pick = self.pick(obj, yaw_mode=yaw_mode)
        if not ok_pick:
            return False
        return self.place(dest, offset_xy=offset_xy, verify=True)

    def _measure_exact_pose(self, target: str | dict[str, Any]) -> dict[str, Any] | None:
        """空爪飞到目标方块上方做高精度腕部闭环对准（≤10px），记录坐标、倾角、当前腕角与俯视位置。"""
        cal = self.cal
        ovh_uv: tuple[float, float] | None = None
        if isinstance(target, dict):
            query = str(target.get("label", "target"))
            est_x, est_y = float(target["x_m"]), float(target["y_m"])
            in_container = bool(target.get("in_container", False))
            if "u" in target and "v" in target:
                ovh_uv = (float(target["u"]), float(target["v"]))
            seed_obj = self._match_cached(query, include_in_container=True)
            if ovh_uv is None and seed_obj is not None:
                ovh_uv = (float(seed_obj.u), float(seed_obj.v))
        else:
            query = str(target)
            res = self.find(query, include_in_container=False, rescan=False)
            if res is None:
                res = self.find(query, include_in_container=False, rescan=True)
            if res is None:
                return None
            est_x, est_y = float(res["x_m"]), float(res["y_m"])
            if "u" in res and "v" in res:
                ovh_uv = (float(res["u"]), float(res["v"]))
            in_container = bool(res.get("in_container", False))
            seed_obj = self._match_cached(query, include_in_container=in_container)

        color_hint = seed_obj.color_hint if (seed_obj is not None and seed_obj.color_hint) else _resolve_color_hint(query)
        self._log(f"[精确标定底座] 先高精度对准「{query}」(≤10px)...")
        self.ctrl.move_l(
            np.array([est_x, est_y, cal.search_xyz[2]]),
            grip_target=cal.grip_open,
            ori_weight=0.20,
            speed_scale=0.90,
        )
        aligned = self._visual_servo_align(
            query, seed_obj, in_container=in_container, tol_px_override=10.0
        )
        if aligned is None:
            return None
        exact_xy = aligned["xyz"][:2].copy()
        angle_deg = float(aligned.get("angle_deg", 0.0))
        q_roll = float(aligned.get("q_roll", self.ctrl.read_body_deg()[4]))
        self.ctrl.move_l(
            np.array([exact_xy[0], exact_xy[1], cal.search_xyz[2]]),
            grip_target=cal.grip_open,
            ori_weight=0.20,
            speed_scale=0.90,
        )
        height_m = float(cal.cube_height_m)
        if seed_obj is not None and isinstance(seed_obj.geometry_3d, dict):
            size_m = seed_obj.geometry_3d.get("size_m")
            if isinstance(size_m, list) and len(size_m) == 3:
                height_m = float(size_m[2])
        meta: dict[str, Any] = {
            "xy": exact_xy,
            "angle_deg": angle_deg,
            "q_roll": q_roll,
            "ovh_uv": ovh_uv,
            "color_hint": color_hint,
            "height_m": height_m,
        }
        self._exact_xy_cache[query] = meta
        return meta

    def _verify_stack_overhead(
        self,
        after_ovh: np.ndarray,
        *,
        top_label: str,
        top_color: str | None,
        base_label: str,
        base_color: str | None,
        base_ovh_uv: tuple[float, float],
    ) -> dict[str, Any]:
        """俯视闭环校验摞放结果：确认顶部方块落在底座正上方（<=28px），而非滑落桌面。"""
        bu, bv = float(base_ovh_uv[0]), float(base_ovh_uv[1])
        h, w = after_ovh.shape[:2]
        roi_y_min = (self.tray_info["outer"][3] + 10) if self.tray_info is not None else 190

        top_det: DetectedObject | None = None
        if top_color in ("red", "orange", "white"):
            top_det = self.perception.detect_cube_opencv(
                after_ovh,
                colors=(top_color,),
                roi_y_min=roi_y_min,
                roi_y_max=self.cal.overhead_desk_y_max,
                roi_x_max=self.cal.overhead_arm_mask_x_min,
                min_area=320.0,
                is_wrist=False,
                tray_info=self.tray_info,
            )
        else:
            top_det = self.perception.locate_in_image(
                after_ovh,
                top_label,
                is_wrist=False,
                tray_info=self.tray_info,
                include_in_container=False,
                prefer_fast_cv=False,
            )

        dist_px: float | None = None
        top_uv: tuple[float, float] | None = None
        if top_det is not None:
            top_uv = (float(top_det.u), float(top_det.v))
            dist_px = float(math.hypot(top_det.u - bu, top_det.v - bv))

        base_color_px: int | None = None
        base_color_occluded = False
        if base_color in ("red", "orange") and top_color != base_color:
            x0, x1 = max(0, int(bu) - 18), min(w, int(bu) + 18)
            y0, y1 = max(0, int(bv) - 18), min(h, int(bv) + 18)
            if x1 > x0 and y1 > y0:
                roi_box = (x0, y0, x1, y1)
                base_color_px = int(self.perception.measure_tray_color_area(after_ovh, (base_color,), roi_box))
                base_color_occluded = base_color_px < 120

        if top_det is not None and dist_px is not None and dist_px <= 28.0:
            verified = True
        elif top_det is None and base_color_occluded:
            verified = True
        elif top_det is not None and dist_px is not None and dist_px > 28.0:
            verified = False
        else:
            verified = False

        vis = after_ovh.copy()
        cv2.circle(vis, (int(round(bu)), int(round(bv))), 18, (0, 255, 0) if verified else (0, 165, 255), 2)
        if top_uv is not None:
            color = (0, 255, 0) if verified else (0, 0, 255)
            cv2.circle(vis, (int(round(top_uv[0])), int(round(top_uv[1]))), 7, color, -1)
            cv2.line(
                vis,
                (int(round(bu)), int(round(bv))),
                (int(round(top_uv[0])), int(round(top_uv[1]))),
                color,
                2,
            )
        cv2.imwrite(str(self.log_dir / "last_stack_verify.jpg"), vis)
        return {
            "verified": bool(verified),
            "dist_px": None if dist_px is None else round(dist_px, 1),
            "top_uv": None if top_uv is None else [round(top_uv[0], 1), round(top_uv[1], 1)],
            "base_color_px": base_color_px,
            "base_color_occluded": bool(base_color_occluded),
        }

    def stack(
        self,
        top_obj: str | dict[str, Any],
        base_obj: str | dict[str, Any],
        *,
        level: int = 1,
        yaw_mode: str = "face",
        verify: bool = True,
        max_retries: int = 2,
    ) -> bool:
        """精确摞放：高精度锁定底座、腕部转角 XY 偏心补偿、两段轻柔释放及俯视闭环校验。"""
        self._check_stop()
        cal = self.cal
        base_label = str(base_obj["label"]) if isinstance(base_obj, dict) else str(base_obj)
        top_label = str(top_obj["label"]) if isinstance(top_obj, dict) else str(top_obj)

        for attempt in range(1, max_retries + 1):
            self._check_stop()
            base_meta = self._exact_xy_cache.get(base_label)
            if not isinstance(base_meta, dict):
                base_meta = self._measure_exact_pose(base_obj)
                if base_meta is None:
                    print(f"  ❌ 摞放失败：无法精确对准底座「{base_label}」")
                    return False

            base_xy = np.asarray(base_meta["xy"], dtype=np.float64)
            base_angle = float(base_meta["angle_deg"])
            base_q_roll = float(base_meta["q_roll"])
            base_ovh_uv = base_meta.get("ovh_uv")
            base_color = base_meta.get("color_hint")

            top_seed = self._match_cached(top_label, include_in_container=False)
            top_color = (
                top_seed.color_hint
                if (top_seed is not None and top_seed.color_hint)
                else _resolve_color_hint(top_label)
            )

            if not self.pick(top_obj, yaw_mode=yaw_mode):
                if attempt < max_retries:
                    self._last_scene = []
                    continue
                return False

            g_hold = self._active_g_hold if self._active_g_hold is not None else float(self.ctrl.read_grip())
            base_h = float(base_meta.get("height_m", cal.cube_height_m))
            release_z = cal.grasp_z + int(level) * base_h + cal.stack_clearance_m
            approach_z = max(cal.lift_z, release_z + 0.075)
            pre_drop_z = release_z + 0.030

            self.cam_mgr.set_phase(f"STACK_L{level + 1}")
            self.ctrl.move_l(
                np.array([base_xy[0], base_xy[1], approach_z]),
                grip_target=g_hold,
                ori_weight=0.25,
                speed_scale=0.85,
                min_duration=0.45,
            )

            q_pre = self.ctrl.ik(np.array([base_xy[0], base_xy[1], pre_drop_z]), ori_weight=0.25)
            q_place = self.ctrl.ik(
                np.array([base_xy[0], base_xy[1], release_z]), q_seed=q_pre, ori_weight=0.25
            )
            best_roll = float(q_place[4])
            comp_xy = np.zeros(2, dtype=np.float64)
            if str(yaw_mode).lower() == "face":
                lim = float(cal.wrist_roll_limit_deg)
                cands = [base_q_roll - (base_angle + k * 90.0) for k in (-2, -1, 0, 1, 2)]
                in_bounds = [c for c in cands if -lim <= c <= lim]
                pool = in_bounds if in_bounds else [float(np.clip(c, -lim, lim)) for c in cands]
                best_roll = min(pool, key=lambda c: abs(c - float(q_pre[4])))
                q_pre[4] = best_roll
                q_place[4] = best_roll

                # 腕部旋转偏心 1 步 TCP XY 补偿，消除改写 q[4] 造成的 3~5mm 偏移
                fk_xy = self.ctrl.fk(q_place)[:2]
                err_xy = fk_xy - base_xy
                err_norm = float(np.linalg.norm(err_xy))
                if 0.0005 < err_norm <= 0.015:
                    comp_xy = err_xy.copy()
                    target_comp = base_xy - comp_xy
                    q_place = self.ctrl.ik(
                        np.array([target_comp[0], target_comp[1], release_z]),
                        q_seed=q_place,
                        ori_weight=0.25,
                    )
                    q_place[4] = best_roll
                    q_pre = self.ctrl.ik(
                        np.array([target_comp[0], target_comp[1], pre_drop_z]),
                        q_seed=q_pre,
                        ori_weight=0.25,
                    )
                    q_pre[4] = best_roll

            self.ctrl.move_j(q_pre, grip_target=g_hold, speed_scale=0.60, min_duration=0.35)
            self.ctrl.move_j(q_place, grip_target=g_hold, speed_scale=0.35, min_duration=0.55)
            self.cam_mgr.save_keyframe(self.log_dir / "kf_5_over_dest.jpg", f"STACK_L{level + 1}")

            # 两段轻柔释放：先慢松至刚好脱离方块，再垂直抬升保持腕角，防止弹飞顶层方块
            g_soft_open = min(cal.grip_open, max(36.0, float(self.ctrl.read_grip()) + 16.0))
            self.ctrl.move_grip_smooth(g_soft_open, duration=0.45)
            time.sleep(0.18)
            self._active_g_hold = None
            self._held_label = None

            lift_xy = base_xy - comp_xy
            q_lift = self.ctrl.ik(
                np.array([lift_xy[0], lift_xy[1], approach_z]),
                q_seed=q_place,
                ori_weight=0.25,
            )
            q_lift[4] = best_roll
            self.ctrl.move_j(q_lift, grip_target=g_soft_open, speed_scale=0.50, min_duration=0.45)
            self.ctrl.move_grip_smooth(cal.grip_open, duration=0.20)

            if verify and base_ovh_uv is not None:
                self.ctrl.move_j(cal.scan_deg, grip_target=cal.grip_open, speed_scale=0.90, min_duration=0.45)
                after_ovh = self.cam_mgr.wait_fresh("overhead", min_new_frames=3)
                chk = self._verify_stack_overhead(
                    after_ovh,
                    top_label=top_label,
                    top_color=top_color,
                    base_label=base_label,
                    base_color=base_color,
                    base_ovh_uv=base_ovh_uv,
                )
                self._write_pick_trace(
                    {
                        "action": "stack",
                        "top": top_label,
                        "base": base_label,
                        "attempt": attempt,
                        "level": int(level) + 1,
                        "base_xy": [round(float(base_xy[0]), 4), round(float(base_xy[1]), 4)],
                        "comp_xy": [round(float(comp_xy[0]), 4), round(float(comp_xy[1]), 4)],
                        "base_angle": round(base_angle, 2),
                        "base_q_roll": round(base_q_roll, 2),
                        "best_roll": round(best_roll, 2),
                        "release_z": round(float(release_z), 4),
                        "dist_px": chk["dist_px"],
                        "base_color_px": chk["base_color_px"],
                        "verified": chk["verified"],
                    }
                )
                if not chk["verified"]:
                    dist_mm = (
                        f"{float(chk['dist_px']) * cal.overhead_m_per_px * 1000:.0f}mm"
                        if chk["dist_px"] is not None
                        else "未知位置"
                    )
                    print(f"  ❌ 摞放校验失败：{top_label} 滑落到距 {base_label} 约 {dist_mm} 处！")
                    self._last_scene = []
                    if attempt < max_retries:
                        continue
                    return False

            print(f"  ✅ 摞放校验通过：{top_label} → {base_label}（第 {level + 1} 层，z={release_z:+.3f}m）")
            return True
        return False

    def stack_tower(self, order: list[str] | None = None) -> bool:
        """将桌面多个方块垂直摞成一塔（默认优先用彩色方块做底座以加速视觉锁定）。"""
        self._check_stop()
        if not order:
            desk = [o for o in self._last_scene if o.category == "object" and not o.in_container]
            if len(desk) < 2:
                print(f"  ❌ 桌面可摞放方块不足 2 个（当前 {len(desk)} 个）")
                return False
            # 彩色块优先作底座（Wrist OpenCV 对准快且稳），其次靠近工作区中心
            desk.sort(key=lambda o: (1 if o.color_hint == "white" else 0, math.hypot(o.x_m - 0.15, o.y_m - 0.13)))
            order = [o.label for o in desk]
        if len(order) < 2:
            print("  ❌ 摞塔至少需要 2 个目标")
            return False

        base = order[0]
        print(f"  🏗 摞塔顺序（底 → 顶）：{' → '.join(order)}")
        all_ok = True
        for lvl, top in enumerate(order[1:], start=1):
            ok = self.stack(top, base, level=lvl)
            if not ok:
                all_ok = False
                break
        return all_ok

    def push(self, target: str | dict[str, Any], dx_m: float = -0.04, dy_m: float = 0.0) -> bool:
        """轻推物体（用于把紧贴料盒壁或邻块的物体拨开）。"""
        self._check_stop()
        cal = self.cal
        if isinstance(target, dict):
            x0, y0 = float(target["x_m"]), float(target["y_m"])
        else:
            res = self.find(str(target), include_in_container=False, rescan=True)
            if res is None:
                return False
            x0, y0 = float(res["x_m"]), float(res["y_m"])
        x1 = float(np.clip(x0 + dx_m, cal.workspace_x[0], cal.workspace_x[1]))
        y1 = float(np.clip(y0 + dy_m, cal.workspace_y[0], cal.workspace_y[1]))
        self.cam_mgr.set_phase("PUSH")
        self.ctrl.move_l(np.array([x0, y0, 0.08]), grip_target=5.0, ori_weight=0.20, speed_scale=0.80)
        self.ctrl.move_l(np.array([x0, y0, 0.015]), grip_target=5.0, ori_weight=0.20, speed_scale=0.60)
        self.ctrl.move_l(np.array([x1, y1, 0.015]), grip_target=5.0, ori_weight=0.20, speed_scale=0.55)
        self.ctrl.move_l(np.array([x1, y1, 0.09]), grip_target=cal.grip_open, ori_weight=0.20, speed_scale=0.85)
        self._last_scene = []
        self._exact_xy_cache.clear()
        return True

    def move_to(self, x_m: float, y_m: float, z_m: float = 0.085) -> None:
        """安全移动到工作空间内指定坐标（自动避开 3D 料盒四壁）。"""
        self._check_stop()
        cal = self.cal
        x = float(np.clip(x_m, cal.workspace_x[0], cal.tray_x_clip[1]))
        y = float(np.clip(y_m, cal.workspace_y[0], cal.workspace_y[1]))
        z = float(np.clip(z_m, 0.025, 0.160))
        self.move_l_safe_3d(np.array([x, y, z]), holding_cube=False, ori_weight=0.20, speed_scale=0.80)

    def move_relative(self, dx_m: float = 0.0, dy_m: float = 0.0, dz_m: float = 0.0) -> None:
        """相对当前位置平移（基座坐标系：+X 向前, +Y 向左, -Y 向右, +Z 向上）。"""
        self._check_stop()
        cur = self.ctrl.fk()
        self.move_to(float(cur[0]) + float(dx_m), float(cur[1]) + float(dy_m), float(cur[2]) + float(dz_m))

    def park(self) -> None:
        """安全折叠回待机位。"""
        self._exact_xy_cache.clear()
        self.cam_mgr.set_phase("SAFE_PARK")
        self.ctrl.safe_park()
