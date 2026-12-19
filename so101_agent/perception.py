"""统一感知引擎：通用开放词汇 VLM（Gemini Interactions / OpenAI 兼容本地模型）+ 高速本地 OpenCV 跟踪。"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import json
import math
import os
import re
from typing import Any

import cv2
import numpy as np
import requests

from .config import AgentConfig, CalibrationConfig, VLMConfig
from .geometry3d import build_tray_envelope_3d, estimate_object_geometry_3d
from .hardware import draw_tray_overlay

# 已标定的高速颜色通道（仅用于快捷匹配与 OpenCV 离线兜底；任意新物体走 VLM）
COLOR_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 100, 65), (4, 255, 255)), ((165, 100, 65), (180, 255, 255))],
    "orange": [((4, 85, 100), (26, 255, 255))],
}

_COLOR_ALIASES: dict[str, str] = {
    "red": "red",
    "红": "red",
    "红色": "red",
    "红块": "red",
    "红方块": "red",
    "orange": "orange",
    "橙": "orange",
    "橙色": "orange",
    "橘": "orange",
    "橘色": "orange",
    "橙块": "orange",
    "橙方块": "orange",
    "white": "white",
    "白": "white",
    "白色": "white",
    "白块": "white",
    "白方块": "white",
}


@dataclass
class DetectedObject:
    label: str
    category: str  # "object" | "container"
    u: float
    v: float
    box_px: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    x_m: float
    y_m: float
    area: float = 0.0
    angle_deg: float = 0.0
    in_container: bool = False
    source: str = "opencv"
    lab_proto: tuple[float, float, float] | None = None
    color_hint: str | None = None
    geometry_3d: dict[str, Any] | None = None

    def to_public_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "label": self.label,
            "category": self.category,
            "x_m": round(float(self.x_m), 4),
            "y_m": round(float(self.y_m), 4),
            "u": round(float(self.u), 1),
            "v": round(float(self.v), 1),
            "box_px": list(self.box_px),
            "angle_deg": round(float(self.angle_deg), 1),
            "in_container": bool(self.in_container),
            "source": self.source,
        }
        if self.geometry_3d is not None:
            out["size_m"] = self.geometry_3d["size_m"]
            out["top_z_m"] = self.geometry_3d["top_z_m"]
        return out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _encode_jpeg_b64(bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _extract_json(text: str) -> Any:
    raw = (text or "").strip()
    if not raw:
        raise ValueError("模型返回为空")
    # 去掉可能的 Markdown 代码块包裹
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", raw, flags=re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(1))


def _extract_rect_angle(contour: np.ndarray) -> float:
    (_rc, (_rw, _rh), rect_angle) = cv2.minAreaRect(contour)
    angle = float(rect_angle)
    while angle > 45.0:
        angle -= 90.0
    while angle < -45.0:
        angle += 90.0
    return angle


def _resolve_color_hint(query: str) -> str | None:
    q = query.strip().lower()
    if q in _COLOR_ALIASES:
        return _COLOR_ALIASES[q]
    # 仅在明显是单一颜色方块描述时走快速 OpenCV 通道，复杂自然语言描述交给 VLM
    cube_words = ("方块", "积木", "木块", "块", "cube", "block")
    if any(cw in q for cw in cube_words) or len(q) <= 4:
        for k, v in _COLOR_ALIASES.items():
            if k in q and not any(neg in q for neg in ("不", "除", "旁", "左", "右", "最", "第", "和", "与", "跟")):
                return v
    return None


def sample_lab_proto(bgr: np.ndarray, u: float, v: float, half: int = 8) -> tuple[float, float, float]:
    h, w = bgr.shape[:2]
    x0, x1 = max(0, int(u - half)), min(w, int(u + half))
    y0, y1 = max(0, int(v - half)), min(h, int(v + half))
    if x1 <= x0 or y1 <= y0:
        return (128.0, 128.0, 128.0)
    patch = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).reshape(-1, 3)
    med = np.median(patch, axis=0)
    return (float(med[0]), float(med[1]), float(med[2]))


def extract_box_angle(bgr: np.ndarray, box_px: tuple[int, int, int, int]) -> float:
    """在 VLM 检测框内提取方块主轴倾角：优先 Lab 中心-边框分割（抗白块低对比度），失败再回退 Canny。"""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box_px
    pad = 6
    cx1, cy1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
    cx2, cy2 = min(w, int(x2) + pad), min(h, int(y2) + pad)
    if cx2 - cx1 < 12 or cy2 - cy1 < 12:
        return 0.0
    crop = bgr[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    crop_area = float(ch * cw)

    # 1) Lab 中心 vs 外边框分割（对浅木桌上的白方块同样稳定）
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    r = max(4, min(12, min(ch, cw) // 6))
    center_patch = lab[ch // 2 - r : ch // 2 + r, cw // 2 - r : cw // 2 + r].reshape(-1, 3)
    border_strips = np.concatenate(
        [
            lab[: min(6, ch), :, :].reshape(-1, 3),
            lab[max(0, ch - 6) :, :, :].reshape(-1, 3),
            lab[:, : min(6, cw), :].reshape(-1, 3),
            lab[:, max(0, cw - 6) :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    if center_patch.size > 0 and border_strips.size > 0:
        c_med = np.median(center_patch, axis=0)
        b_med = np.median(border_strips, axis=0)
        d_c = np.linalg.norm(lab - c_med, axis=2)
        d_b = np.linalg.norm(lab - b_med, axis=2)
        mask = ((d_c < d_b) & (d_c < 24.0)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_c = None
        best_area = 0.0
        for c in cnts:
            area = float(cv2.contourArea(c))
            ratio = area / max(1.0, crop_area)
            if not (0.15 <= ratio <= 0.90):
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            if bx <= cw * 0.5 <= bx + bw and by <= ch * 0.5 <= by + bh:
                if area > best_area:
                    best_area = area
                    best_c = c
        if best_c is not None:
            return _extract_rect_angle(best_c)

    # 2) Canny 轮廓回退
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    c = max(cnts, key=cv2.contourArea)
    if float(cv2.contourArea(c)) < 0.15 * crop_area:
        return 0.0
    return _extract_rect_angle(c)


def pixel_to_base_xy(
    u: float,
    v: float,
    tray_info: dict[str, Any] | None,
    cal: CalibrationConfig,
    *,
    clip_for_pick: bool = True,
    in_container: bool = False,
) -> tuple[float, float]:
    tcx, tcy = tray_info["center"] if tray_info is not None else cal.default_tray_center_uv
    anchor_x = cal.tray_drop_anchor_xy[0] if in_container else cal.tray_anchor_xy[0]
    est_x = anchor_x - (float(v) - float(tcy)) * cal.overhead_m_per_px
    est_y = cal.tray_anchor_xy[1] + (float(tcx) - float(u)) * cal.overhead_m_per_px
    if in_container:
        est_x = float(np.clip(est_x, cal.container_x_clip[0], cal.container_x_clip[1]))
        est_y = float(np.clip(est_y, cal.workspace_y[0], cal.workspace_y[1]))
    elif clip_for_pick:
        est_x = float(np.clip(est_x, cal.pick_x_clip[0], cal.pick_x_clip[1]))
        est_y = float(np.clip(est_y, cal.pick_y_clip[0], cal.pick_y_clip[1]))
    else:
        est_x = float(np.clip(est_x, cal.workspace_x[0], cal.tray_x_clip[1]))
        est_y = float(np.clip(est_y, cal.workspace_y[0], cal.workspace_y[1]))
    return est_x, est_y


class GeminiVLMClient:
    """使用 google-genai >= 3.8.0 Interactions API 的多模态客户端。"""

    def __init__(
        self,
        model: str = "gemini-4-hydrogen",
        timeout_s: float = 45.0,
        thinking_level: str = "low",
    ):
        from google import genai

        self.model = model
        self.timeout_s = timeout_s
        self.thinking_level = thinking_level
        self.client = genai.Client(http_options={"timeout": int(timeout_s * 1000)})

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        image_bgr: np.ndarray | None = None,
        thinking_level: str | None = None,
    ) -> Any:
        inputs: list[dict[str, Any]] = []
        if image_bgr is not None:
            inputs.append(
                {
                    "type": "image",
                    "data": _encode_jpeg_b64(image_bgr, quality=85),
                    "mime_type": "image/jpeg",
                }
            )
        inputs.append({"type": "text", "text": prompt})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": inputs,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": schema,
            },
            "store": False,
        }
        level = self.thinking_level if thinking_level is None else thinking_level
        if level:
            kwargs["generation_config"] = {"thinking_level": str(level)}

        interaction = self.client.interactions.create(**kwargs)
        return _extract_json(interaction.output_text)


class OpenAICompatVLMClient:
    """兼容 Ollama / vLLM / llama.cpp 的 OpenAI Chat Completions 多模态客户端（Jetson 离线首选）。"""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str = "VLM_API_KEY",
        timeout_s: float = 60.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = os.environ.get(api_key_env, "ollama")
        self.timeout_s = timeout_s

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        image_bgr: np.ndarray | None = None,
    ) -> Any:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if image_bgr is not None:
            b64 = _encode_jpeg_b64(image_bgr, quality=85)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a precise robotics vision & planning assistant. Reply with valid JSON only.",
                },
                {"role": "user", "content": content},
            ],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        return _extract_json(text)


def build_vlm_client(cfg: VLMConfig) -> GeminiVLMClient | OpenAICompatVLMClient | None:
    backend = cfg.backend.lower()
    if backend == "opencv":
        return None
    if backend == "gemini":
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise RuntimeError(
                "当前 backend=gemini，但未检测到 GEMINI_API_KEY 环境变量。"
                "请先 export GEMINI_API_KEY=...，或切换 --backend openai_compat / --backend opencv。"
            )
        return GeminiVLMClient(
            model=cfg.gemini_model,
            timeout_s=cfg.timeout_s,
            thinking_level=cfg.thinking_level,
        )
    if backend in ("openai_compat", "ollama", "vllm", "local"):
        return OpenAICompatVLMClient(
            base_url=cfg.openai_base_url,
            model=cfg.openai_model,
            api_key_env=cfg.openai_api_key_env,
            timeout_s=cfg.timeout_s,
        )
    raise ValueError(f"不支持的 VLM backend: {cfg.backend}")


_SCENE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "category": {"type": "string", "enum": ["object", "container"]},
                    "point": {"type": "array", "items": {"type": "integer"}},
                    "box_2d": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["label", "category", "point", "box_2d"],
            },
        }
    },
    "required": ["items"],
}


class PerceptionEngine:
    """结合 VLM 开放词汇理解与本地毫秒级几何/颜色跟踪的统一感知器。"""

    def __init__(self, cfg: AgentConfig, vlm_client: Any | None = None):
        self.cfg = cfg
        self.cal = cfg.calibration
        self.vlm = vlm_client

    # ---------------- 料盒检测与校验（已实机验证） ----------------

    def detect_tray_bbox(self, overhead_bgr: np.ndarray) -> dict[str, Any] | None:
        """在俯视画面中用 Lab 颜色空间检测灰色料盒外包络框与安全内部投递区。"""
        lab = cv2.cvtColor(overhead_bgr, cv2.COLOR_BGR2LAB)
        mask = (
            (lab[:, :, 1] <= 128) & (lab[:, :, 2] <= 130) & (lab[:, :, 0] >= 140)
        ).astype(np.uint8) * 255
        mask[self.cal.tray_detect_max_y :, :] = 0
        mask[:, self.cal.overhead_arm_mask_x_min :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < 12000.0:
                continue
            comp = np.zeros_like(mask)
            cv2.drawContours(comp, [c], -1, 1, -1)
            rc = comp.sum(axis=1)
            cc = comp.sum(axis=0)
            ys = np.where(rc >= 0.55 * rc.max())[0]
            xs = np.where(cc >= 0.35 * cc.max())[0]
            if len(xs) < 120 or len(ys) < 80:
                continue
            x1, y1, x2, y2 = int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1])
            if (x2 - x1) >= 140 and (y2 - y1) >= 90:
                if best is None or area > best[0]:
                    best = (area, (x1, y1, x2, y2))
        if best is None:
            return None
        x1, y1, x2, y2 = best[1]
        inset = self.cal.tray_inset_px
        ix1 = min(x2 - 10, x1 + inset)
        iy1 = min(y2 - 10, y1 + inset)
        ix2 = max(ix1 + 10, x2 - inset)
        iy2 = max(iy1 + 10, y2 - inset)
        info: dict[str, Any] = {
            "outer": (x1, y1, x2, y2),
            "inner": (ix1, iy1, ix2, iy2),
            "center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            "area": best[0],
        }
        env3d = build_tray_envelope_3d(info, self.cal)
        info["envelope_3d"] = env3d
        info["size_m"] = env3d.size_m
        info["z_rim_m"] = env3d.z_rim
        info["safe_over_z_m"] = env3d.safe_clearance_z(True)
        return info

    def detect_wrist_tray_floor(self, wrist_bgr: np.ndarray) -> dict[str, float] | None:
        """腕部视图检测灰色料盒底面（释放前防扔出闭环检查）。"""
        lab = cv2.cvtColor(wrist_bgr, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(wrist_bgr, cv2.COLOR_BGR2HSV)
        mask = (
            (lab[:, :, 1] <= 128)
            & (lab[:, :, 2] <= 130)
            & (lab[:, :, 0] >= 140)
            & (lab[:, :, 0] <= 232)
        ).astype(np.uint8) * 255
        color_mask = cv2.inRange(hsv, (0, 80, 50), (28, 255, 255)) | cv2.inRange(
            hsv, (160, 80, 50), (180, 255, 255)
        )
        mask[color_mask > 0] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        area = float(cv2.contourArea(c))
        if area < 4000.0:
            return None
        M = cv2.moments(c)
        if M["m00"] <= 1e-6:
            return None
        return {"u": float(M["m10"] / M["m00"]), "v": float(M["m01"] / M["m00"]), "area": area}

    def measure_region_change(
        self,
        before_bgr: np.ndarray,
        after_bgr: np.ndarray,
        inner_box: tuple[int, int, int, int],
    ) -> float:
        ix1, iy1, ix2, iy2 = inner_box
        b_roi = before_bgr[iy1:iy2, ix1:ix2]
        a_roi = after_bgr[iy1:iy2, ix1:ix2]
        diff = np.max(cv2.absdiff(a_roi, b_roi), axis=2)
        mask = (diff >= 22).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        return float(np.count_nonzero(mask))

    def measure_tray_color_area(
        self,
        bgr: np.ndarray,
        colors: tuple[str, ...] = ("red", "orange"),
        inner_box: tuple[int, int, int, int] | None = None,
    ) -> float:
        ix1, iy1, ix2, iy2 = inner_box if inner_box is not None else (205, 48, 396, 165)
        roi = bgr[iy1:iy2, ix1:ix2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        kernel = np.ones((5, 5), np.uint8)
        total = 0.0
        for cname in colors:
            if cname not in COLOR_RANGES:
                continue
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in COLOR_RANGES[cname]:
                mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            total += float(np.count_nonzero(mask))
        return total

    # ---------------- 高速本地 OpenCV 检测与跟踪 ----------------

    def detect_cube_opencv(
        self,
        bgr: np.ndarray,
        *,
        colors: tuple[str, ...] = ("red", "orange", "white"),
        roi_y_min: int = 0,
        roi_y_max: int | None = None,
        roi_x_max: int | None = None,
        min_area: float = 350.0,
        max_area: float = 40000.0,
        is_wrist: bool = False,
        tray_info: dict[str, Any] | None = None,
    ) -> DetectedObject | None:
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        if roi_y_min > 0:
            hsv[:roi_y_min, :] = 0
        if roi_y_max is not None:
            hsv[roi_y_max:, :] = 0
        if roi_x_max is not None:
            hsv[:, roi_x_max:] = 0

        best_color: DetectedObject | None = None
        kernel = np.ones((5, 5), np.uint8)
        for cname in colors:
            if cname not in COLOR_RANGES:
                continue
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in COLOR_RANGES[cname]:
                mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            area = float(cv2.contourArea(c))
            if not (min_area <= area <= max_area):
                continue
            M = cv2.moments(c)
            if M["m00"] <= 1e-6:
                continue
            u, v = float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])
            x, y, bw, bh = cv2.boundingRect(c)
            x_m, y_m = (0.0, 0.0) if is_wrist else pixel_to_base_xy(u, v, tray_info, self.cal)
            if best_color is None or area > best_color.area:
                label = "红色方块" if cname == "red" else "橙色方块"
                box_px = (int(x), int(y), int(x + bw), int(y + bh))
                geom = (
                    None
                    if is_wrist
                    else estimate_object_geometry_3d(
                        box_px, x_m, y_m, self.cal, in_container=False
                    ).to_public_dict()
                )
                best_color = DetectedObject(
                    label=label,
                    category="object",
                    u=u,
                    v=v,
                    box_px=box_px,
                    x_m=x_m,
                    y_m=y_m,
                    area=area,
                    angle_deg=_extract_rect_angle(c),
                    in_container=False,
                    source="opencv",
                    lab_proto=sample_lab_proto(bgr, u, v),
                    color_hint=cname,
                    geometry_3d=geom,
                )
        if best_color is not None:
            return best_color

        if "white" not in colors:
            return None

        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

        def _find_white_square(
            mask_bin: np.ndarray,
            a_min: float,
            a_max: float,
            aspect_max: float,
            fill_min: float,
            exclude_edges: bool,
        ) -> DetectedObject | None:
            cnts, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best = None
            for c in cnts:
                area = float(cv2.contourArea(c))
                if not (a_min <= area <= a_max):
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                if exclude_edges:
                    if y <= 6:
                        continue
                    if (y + bh) >= h - 4 and area > 14000.0:
                        continue
                (_rc, (rw, rh), _ang) = cv2.minAreaRect(c)
                if min(rw, rh) < 15.0:
                    continue
                aspect = max(rw, rh) / max(1.0, min(rw, rh))
                fill = area / max(1.0, rw * rh)
                if aspect > aspect_max or fill < fill_min:
                    continue
                M = cv2.moments(c)
                if M["m00"] <= 1e-6:
                    continue
                u, v = float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])
                x_m, y_m = (0.0, 0.0) if is_wrist else pixel_to_base_xy(u, v, tray_info, self.cal)
                if best is None or area > best.area:
                    box_px = (int(x), int(y), int(x + bw), int(y + bh))
                    geom = (
                        None
                        if is_wrist
                        else estimate_object_geometry_3d(
                            box_px, x_m, y_m, self.cal, in_container=False
                        ).to_public_dict()
                    )
                    best = DetectedObject(
                        label="白色方块",
                        category="object",
                        u=u,
                        v=v,
                        box_px=box_px,
                        x_m=x_m,
                        y_m=y_m,
                        area=area,
                        angle_deg=_extract_rect_angle(c),
                        in_container=False,
                        source="opencv",
                        lab_proto=sample_lab_proto(bgr, u, v),
                        color_hint="white",
                        geometry_3d=geom,
                    )
            return best

        if not is_wrist:
            mask_w = (
                (lab[:, :, 0] >= 200) & (lab[:, :, 2] <= 125) & (lab[:, :, 1] <= 130)
            ).astype(np.uint8) * 255
            if roi_y_min > 0:
                mask_w[:roi_y_min, :] = 0
            y_lim = self.cal.overhead_desk_y_max if roi_y_max is None else roi_y_max
            x_lim = self.cal.overhead_arm_mask_x_min if roi_x_max is None else roi_x_max
            mask_w[y_lim:, :] = 0
            mask_w[:, x_lim:] = 0
            mask_w = cv2.morphologyEx(mask_w, cv2.MORPH_OPEN, kernel)
            mask_w = cv2.morphologyEx(mask_w, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            found = _find_white_square(mask_w, 700.0, 6000.0, 1.75, 0.65, False)
            if found is not None:
                return found

            # 较暗/阴影光线下的桌面相对 Lab 兜底（自动排除左下角白色主臂）
            y0 = max(0, int(roi_y_min))
            desk_roi = lab[y0:y_lim, :x_lim]
            if desk_roi.size == 0:
                return None
            desk_L = float(np.median(desk_roi[:, :, 0]))
            desk_b = float(np.median(desk_roi[:, :, 2]))
            mask_w2 = (
                (lab[:, :, 0] >= max(150.0, desk_L + 10.0))
                & (lab[:, :, 2] <= min(131.0, desk_b - 6.0))
                & (lab[:, :, 1] <= 132)
            ).astype(np.uint8) * 255
            if roi_y_min > 0:
                mask_w2[:roi_y_min, :] = 0
            mask_w2[y_lim:, :] = 0
            mask_w2[:, x_lim:] = 0
            mask_w2[355:, :235] = 0
            mask_w2 = cv2.morphologyEx(mask_w2, cv2.MORPH_OPEN, kernel)
            mask_w2 = cv2.morphologyEx(mask_w2, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            return _find_white_square(mask_w2, 700.0, 5000.0, 1.60, 0.65, False)

        med_L = float(np.median(lab[:, :, 0]))
        med_b = float(np.median(lab[:, :, 2]))
        mask_w = (
            (lab[:, :, 0] >= max(195.0, med_L + 8.0))
            & (lab[:, :, 2] <= med_b - 5.0)
            & (lab[:, :, 1] <= 132)
        ).astype(np.uint8) * 255
        mask_w = cv2.morphologyEx(mask_w, cv2.MORPH_OPEN, kernel)
        mask_w = cv2.morphologyEx(mask_w, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        found = _find_white_square(mask_w, 3000.0, 36000.0, 1.65, 0.55, True)
        if found is not None:
            return found

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 35, 100)
        edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        return _find_white_square(edges, 3000.0, 36000.0, 1.65, 0.55, True)

    def track_by_lab_proto(
        self,
        wrist_bgr: np.ndarray,
        lab_proto: tuple[float, float, float],
        prev_uv: tuple[float, float] | None = None,
        *,
        label: str = "target",
        dist_thresh: float = 28.0,
        min_area: float = 500.0,
        max_area: float = 65000.0,
    ) -> DetectedObject | None:
        """用于任意开放词汇物体的毫秒级腕部局部 Lab 原型跟踪 + 主轴倾角提取。"""
        lab = cv2.cvtColor(wrist_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref = np.array(lab_proto, dtype=np.float32).reshape(1, 1, 3)
        # 权重略侧重色度 (a, b)，降低光照阴影波动影响
        diff = (lab - ref) * np.array([0.75, 1.35, 1.35], dtype=np.float32)
        d = np.linalg.norm(diff, axis=2)
        mask = (d <= dist_thresh).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_score = float("inf")
        h, w = wrist_bgr.shape[:2]
        pu, pv = prev_uv if prev_uv is not None else (w * 0.5, h * 0.5)
        for c in cnts:
            area = float(cv2.contourArea(c))
            if not (min_area <= area <= max_area):
                continue
            M = cv2.moments(c)
            if M["m00"] <= 1e-6:
                continue
            u, v = float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])
            spatial_dist = math.hypot(u - pu, v - pv)
            score = spatial_dist - 0.002 * area
            if score < best_score:
                best_score = score
                x, y, bw, bh = cv2.boundingRect(c)
                best = DetectedObject(
                    label=label,
                    category="object",
                    u=u,
                    v=v,
                    box_px=(int(x), int(y), int(x + bw), int(y + bh)),
                    x_m=0.0,
                    y_m=0.0,
                    area=area,
                    angle_deg=_extract_rect_angle(c),
                    in_container=False,
                    source="lab_track",
                    lab_proto=lab_proto,
                )
        return best

    # ---------------- VLM 开放词汇场景扫描与指代定位 ----------------

    def _parse_vlm_items(
        self,
        raw: Any,
        bgr: np.ndarray,
        tray_info: dict[str, Any] | None,
        *,
        is_wrist: bool,
        filter_arm: bool,
    ) -> list[DetectedObject]:
        h, w = bgr.shape[:2]
        items = raw.get("items", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        out: list[DetectedObject] = []
        source_name = self.cfg.vlm.backend
        tray_outer = tray_info["outer"] if tray_info is not None else None

        for it in items:
            if not isinstance(it, dict):
                continue
            label = str(it.get("label", "")).strip()
            if not label:
                continue
            category = str(it.get("category", "object")).lower()
            if category not in ("object", "container"):
                category = "container" if any(k in label for k in ("盒", "盘", "碗", "箱", "tray", "box", "bowl")) else "object"

            box_raw = it.get("box_2d")
            pt_raw = it.get("point")
            if isinstance(box_raw, list) and len(box_raw) == 4:
                ymin, xmin, ymax, xmax = [float(x) for x in box_raw]
                y1 = int(np.clip(ymin / 1000.0 * h, 0, h - 1))
                x1 = int(np.clip(xmin / 1000.0 * w, 0, w - 1))
                y2 = int(np.clip(ymax / 1000.0 * h, 0, h - 1))
                x2 = int(np.clip(xmax / 1000.0 * w, 0, w - 1))
                if x2 < x1:
                    x1, x2 = x2, x1
                if y2 < y1:
                    y1, y2 = y2, y1
            else:
                x1 = y1 = x2 = y2 = 0

            if isinstance(pt_raw, list) and len(pt_raw) == 2:
                py, px = float(pt_raw[0]), float(pt_raw[1])
                v = float(np.clip(py / 1000.0 * h, 0, h - 1))
                u = float(np.clip(px / 1000.0 * w, 0, w - 1))
            elif x2 > x1 and y2 > y1:
                u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            else:
                continue

            if x2 == x1 or y2 == y1:
                x1, y1 = max(0, int(u - 20)), max(0, int(v - 20))
                x2, y2 = min(w - 1, int(u + 20)), min(h - 1, int(v + 20))

            # 过滤画面右侧的白色机械臂本体，避免 VLM 把夹爪/臂体当成目标
            if filter_arm and not is_wrist and u > self.cal.overhead_arm_mask_x_min and category == "object":
                continue

            in_container = False
            if category == "object" and tray_outer is not None:
                tx1, ty1, tx2, ty2 = tray_outer
                if tx1 <= u <= tx2 and ty1 <= v <= ty2:
                    in_container = True

            x_m, y_m = (
                (0.0, 0.0)
                if is_wrist
                else pixel_to_base_xy(
                    u,
                    v,
                    tray_info,
                    self.cal,
                    clip_for_pick=(category == "object"),
                    in_container=in_container,
                )
            )
            area = float(max(1, (x2 - x1) * (y2 - y1)))
            angle_deg = extract_box_angle(bgr, (x1, y1, x2, y2)) if is_wrist else 0.0
            proto = sample_lab_proto(bgr, u, v)
            geom = (
                estimate_object_geometry_3d(
                    (x1, y1, x2, y2), x_m, y_m, self.cal, in_container=in_container
                ).to_public_dict()
                if (not is_wrist and category == "object")
                else None
            )
            out.append(
                DetectedObject(
                    label=label,
                    category=category,
                    u=u,
                    v=v,
                    box_px=(x1, y1, x2, y2),
                    x_m=x_m,
                    y_m=y_m,
                    area=area,
                    angle_deg=angle_deg,
                    in_container=in_container,
                    source=source_name,
                    lab_proto=proto,
                    color_hint=_resolve_color_hint(label),
                    geometry_3d=geom,
                )
            )
        return out

    def parse_vlm_items(
        self,
        raw: Any,
        bgr: np.ndarray,
        tray_info: dict[str, Any] | None,
        *,
        is_wrist: bool,
        filter_arm: bool,
    ) -> list[DetectedObject]:
        return self._parse_vlm_items(raw, bgr, tray_info, is_wrist=is_wrist, filter_arm=filter_arm)

    def scan_scene_fast_cv(
        self,
        overhead_bgr: np.ndarray,
        tray_info: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, list[DetectedObject]]:
        """毫秒级纯本地场景扫描：灰盒 + 桌面红/橙/白方块 + 盒内红/橙方块（0 云端调用）。"""
        if tray_info is None:
            tray_info = self.detect_tray_bbox(overhead_bgr)

        objs: list[DetectedObject] = []
        if tray_info is not None:
            tx1, ty1, tx2, ty2 = tray_info["outer"]
            ix1, iy1, ix2, iy2 = tray_info["inner"]
            tcx, tcy = tray_info["center"]
            tx_m, ty_m = pixel_to_base_xy(tcx, tcy, tray_info, self.cal, clip_for_pick=False)
            objs.append(
                DetectedObject(
                    label="灰色盒子",
                    category="container",
                    u=float(tcx),
                    v=float(tcy),
                    box_px=(tx1, ty1, tx2, ty2),
                    x_m=tx_m,
                    y_m=ty_m,
                    area=float(tray_info["area"]),
                    source="opencv",
                )
            )
            # 盒内彩色方块（红/橙对比度极高，本地 < 3ms 准确检出；白色盒内易反光交给 VLM）
            tray_crop = overhead_bgr[iy1:iy2, ix1:ix2]
            for cname in ("red", "orange"):
                det_in = self.detect_cube_opencv(
                    tray_crop,
                    colors=(cname,),
                    min_area=320.0,
                    max_area=8000.0,
                    is_wrist=True,
                )
                if det_in is not None:
                    u_full = float(det_in.u + ix1)
                    v_full = float(det_in.v + iy1)
                    bx1, by1, bx2, by2 = det_in.box_px
                    x_m, y_m = pixel_to_base_xy(
                        u_full, v_full, tray_info, self.cal, clip_for_pick=True, in_container=True
                    )
                    objs.append(
                        DetectedObject(
                            label=det_in.label,
                            category="object",
                            u=u_full,
                            v=v_full,
                            box_px=(bx1 + ix1, by1 + iy1, bx2 + ix1, by2 + iy1),
                            x_m=x_m,
                            y_m=y_m,
                            area=det_in.area,
                            angle_deg=det_in.angle_deg,
                            in_container=True,
                            source="opencv",
                            lab_proto=sample_lab_proto(overhead_bgr, u_full, v_full),
                            color_hint=cname,
                        )
                    )

        y_min = (tray_info["outer"][3] + 12) if tray_info is not None else 200
        for cname in ("red", "orange", "white"):
            det = self.detect_cube_opencv(
                overhead_bgr,
                colors=(cname,),
                roi_y_min=y_min,
                roi_y_max=self.cal.overhead_desk_y_max,
                roi_x_max=self.cal.overhead_arm_mask_x_min,
                min_area=400.0,
                is_wrist=False,
                tray_info=tray_info,
            )
            if det is not None:
                objs.append(det)
        return tray_info, objs

    def scan_scene(
        self,
        overhead_bgr: np.ndarray,
        tray_info: dict[str, Any] | None = None,
    ) -> list[DetectedObject]:
        """扫描桌面所有可抓取物体与容器。"""
        if tray_info is None:
            tray_info = self.detect_tray_bbox(overhead_bgr)

        if self.vlm is not None:
            prompt = (
                "请检测俯视桌面图像中所有可抓取的小物体（category='object'）以及放置容器/料盒/盘子/盒子（category='container'）。"
                "忽略右侧的白色机械臂本体、桌面木纹和背景边缘。"
                "每个目标给出简洁中文名称 label、center point [y, x]（0~1000 归一化）以及紧凑 bounding box box_2d [ymin, xmin, ymax, xmax]（0~1000 归一化）。"
                "如果画面中有灰色料盒里的方块也请列出来，不要漏掉颜色偏白的物体。"
                '严格按 JSON 返回：{"items": [{"label": "...", "category": "object|container", "point": [y, x], "box_2d": [ymin, xmin, ymax, xmax]}]}。'
            )
            raw = self.vlm.generate_json(prompt, _SCENE_SCHEMA, image_bgr=overhead_bgr)
            objs = self._parse_vlm_items(raw, overhead_bgr, tray_info, is_wrist=False, filter_arm=True)
            if objs:
                return objs

        # OpenCV 离线兜底：返回检测到的料盒 + 桌面红/橙/白方块
        objs: list[DetectedObject] = []
        if tray_info is not None:
            tx1, ty1, tx2, ty2 = tray_info["outer"]
            tcx, tcy = tray_info["center"]
            tx_m, ty_m = pixel_to_base_xy(tcx, tcy, tray_info, self.cal, clip_for_pick=False)
            objs.append(
                DetectedObject(
                    label="灰色盒子",
                    category="container",
                    u=float(tcx),
                    v=float(tcy),
                    box_px=(tx1, ty1, tx2, ty2),
                    x_m=tx_m,
                    y_m=ty_m,
                    area=float(tray_info["area"]),
                    source="opencv",
                )
            )
        y_min = (tray_info["outer"][3] + 12) if tray_info is not None else 200
        for cname in ("red", "orange", "white"):
            det = self.detect_cube_opencv(
                overhead_bgr,
                colors=(cname,),
                roi_y_min=y_min,
                roi_y_max=self.cal.overhead_desk_y_max,
                roi_x_max=self.cal.overhead_arm_mask_x_min,
                min_area=400.0,
                is_wrist=False,
                tray_info=tray_info,
            )
            if det is not None:
                objs.append(det)
        return objs

    def locate_in_image(
        self,
        bgr: np.ndarray,
        query: str,
        *,
        is_wrist: bool = False,
        tray_info: dict[str, Any] | None = None,
        include_in_container: bool = False,
        prefer_fast_cv: bool = True,
    ) -> DetectedObject | None:
        """按自然语言描述定位单个目标（常用颜色方块可走高速本地通道，其余走开放词汇 VLM）。"""
        if tray_info is None and not is_wrist:
            tray_info = self.detect_tray_bbox(bgr)

        color_hint = _resolve_color_hint(query)
        if prefer_fast_cv and color_hint is not None:
            if is_wrist:
                det = self.detect_cube_opencv(
                    bgr, colors=(color_hint,), min_area=500.0, is_wrist=True
                )
            else:
                y_min = 0 if include_in_container else ((tray_info["outer"][3] + 12) if tray_info is not None else 200)
                det = self.detect_cube_opencv(
                    bgr,
                    colors=(color_hint,),
                    roi_y_min=y_min,
                    roi_y_max=self.cal.overhead_desk_y_max,
                    roi_x_max=self.cal.overhead_arm_mask_x_min,
                    min_area=400.0,
                    is_wrist=False,
                    tray_info=tray_info,
                )
            if det is not None:
                return det

        if self.vlm is None:
            return None

        scope_hint = (
            "这是机械臂腕部俯拍相机画面，请定位最接近画面中央的目标。"
            if is_wrist
            else (
                "忽略右侧白色机械臂本体。"
                + ("" if include_in_container else "优先定位在灰色料盒外侧桌面上的目标。")
            )
        )
        prompt = (
            f"请在图像中定位用户描述的目标：「{query}」。{scope_hint}"
            "如果找不到目标，items 返回空数组。"
            "point 为中心 [y, x]（0~1000 归一化），box_2d 为 [ymin, xmin, ymax, xmax]（0~1000 归一化）。"
            '严格按 JSON 返回：{"items": [{"label": "...", "category": "object|container", "point": [y, x], "box_2d": [ymin, xmin, ymax, xmax]}]}。'
        )
        raw = self.vlm.generate_json(prompt, _SCENE_SCHEMA, image_bgr=bgr)
        objs = self._parse_vlm_items(raw, bgr, tray_info, is_wrist=is_wrist, filter_arm=(not is_wrist))
        if not include_in_container and not is_wrist:
            outside = [o for o in objs if not o.in_container]
            if outside:
                objs = outside
        return objs[0] if objs else None

    def annotate_detections(
        self,
        bgr: np.ndarray,
        objects: list[DetectedObject],
        tray_info: dict[str, Any] | None = None,
    ) -> np.ndarray:
        canvas = draw_tray_overlay(bgr.copy(), tray_info)
        for obj in objects:
            x1, y1, x2, y2 = obj.box_px
            color = (255, 180, 0) if obj.category == "container" else (0, 220, 255)
            if obj.in_container:
                color = (180, 180, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.circle(canvas, (int(obj.u), int(obj.v)), 5, (0, 0, 255), -1)
            tag = f"{obj.label} ({obj.x_m:.2f},{obj.y_m:.2f})"
            if obj.in_container:
                tag += " [IN]"
            # OpenCV putText 不支持中文渲染，保留可读 ASCII 摘要 + 索引，终端打印完整中文标签
            ascii_tag = tag.encode("ascii", errors="ignore").decode("ascii").strip()
            if not ascii_tag:
                ascii_tag = f"{obj.category} ({obj.x_m:.2f},{obj.y_m:.2f})"
            cv2.putText(
                canvas,
                ascii_tag,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2,
            )
        return canvas
