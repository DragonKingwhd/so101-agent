#!/usr/bin/env python3
"""零动作离线测试套件：AST 安全沙箱 + OpenCV 兜底 + 真实 Gemini VLM 识物 + System 2 规划验证。"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
from typing import Any

import cv2

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from so101_agent.config import load_config  # noqa: E402
from so101_agent.perception import PerceptionEngine, build_vlm_client  # noqa: E402
from so101_agent.planner import System2Planner, UnsafePlanError, validate_plan_code  # noqa: E402


class MockSkills:
    def __init__(self, scene: list[dict[str, Any]]):
        self._scene = scene
        self.calls: list[str] = []

    def scan_scene(self, move_to_scan: bool = True) -> list[dict[str, Any]]:
        self.calls.append(f"scan_scene(move_to_scan={move_to_scan})")
        return self._scene

    def find(self, query: str, include_in_container: bool = False, rescan: bool = False) -> dict[str, Any] | None:
        self.calls.append(f"find({query!r})")
        for o in self._scene:
            if query in o["label"] or o["label"] in query:
                return o
        return None

    def find_container(self, query: str = "灰色盒子") -> dict[str, Any] | None:
        self.calls.append(f"find_container({query!r})")
        for o in self._scene:
            if o["category"] == "container":
                return o
        return None

    def pick(self, target: Any, yaw_mode: str = "face", max_retries: int = 2) -> bool:
        self.calls.append(f"pick({target!r})")
        return True

    def place(self, dest: Any = "灰色盒子", offset_xy: Any = None, verify: bool = True) -> bool:
        self.calls.append(f"place({dest!r})")
        return True

    def pick_and_place(self, obj: str, dest: Any = "灰色盒子", offset_xy: Any = None, yaw_mode: str = "face") -> bool:
        self.calls.append(f"pick_and_place({obj!r}, {dest!r})")
        return True

    def push(self, target: Any, dx_m: float = -0.04, dy_m: float = 0.0) -> bool:
        self.calls.append(f"push({target!r}, {dx_m}, {dy_m})")
        return True

    def move_to(self, x_m: float, y_m: float, z_m: float = 0.085) -> None:
        self.calls.append(f"move_to({x_m}, {y_m}, {z_m})")

    def park(self) -> None:
        self.calls.append("park()")


def test_ast_sandbox() -> None:
    print("\n=== [1/4] AST 沙箱安全测试 ===")
    good = 'skills.pick_and_place("橙色方块", "灰色盒子")\nprint("done")'
    validate_plan_code(good)
    print("  ✅ 合法 skills 调用通过")

    bad_cases = [
        ("import os", "禁止 import"),
        ("from pathlib import Path", "禁止 from import"),
        ("__import__('os').system('ls')", "禁止 __import__"),
        ("open('/etc/passwd').read()", "禁止 open"),
        ("skills._active_g_hold", "禁止访问私有属性"),
        ("skills.hack_motor()", "禁止未授权 skills 方法"),
        ("eval('1+1')", "禁止 eval"),
        ("class A: pass", "禁止 class"),
    ]
    for snippet, desc in bad_cases:
        try:
            validate_plan_code(snippet)
        except UnsafePlanError:
            print(f"  ✅ 已拦截: {desc} -> `{snippet}`")
        else:
            raise AssertionError(f"AST 沙箱未能拦截: {snippet}")


def test_opencv_fallback(bgr, cfg) -> None:
    print("\n=== [2/4] OpenCV 本地兜底感知测试 ===")
    perc = PerceptionEngine(cfg, vlm_client=None)
    tray = perc.detect_tray_bbox(bgr)
    objs = perc.scan_scene(bgr, tray_info=tray)
    print(f"  料盒检测: {tray['outer'] if tray else None}")
    for o in objs:
        print(f"  - [{o.category}] {o.label} px=({o.u:.0f},{o.v:.0f}) xy=({o.x_m:.3f},{o.y_m:.3f})m")
    assert len(objs) >= 2, f"OpenCV 兜底检出目标过少: {len(objs)}"
    print("  ✅ OpenCV 兜底通过")


def test_gemini_vlm_and_planner(bgr, cfg) -> None:
    print("\n=== [3/4] Gemini VLM 开放词汇识物测试 ===")
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        print("  ⚠️ 未设置 GEMINI_API_KEY，跳过云端测试")
        return

    cfg.vlm.backend = "gemini"
    vlm = build_vlm_client(cfg.vlm)
    perc = PerceptionEngine(cfg, vlm)
    tray = perc.detect_tray_bbox(bgr)
    objs = perc.scan_scene(bgr, tray_info=tray)
    print(f"  模型={cfg.vlm.gemini_model}，共识别 {len(objs)} 个目标：")
    for o in objs:
        flag = " [已在盒内]" if o.in_container else ""
        print(
            f"  - [{o.category}] {o.label} box={o.box_px} px=({o.u:.0f},{o.v:.0f}) "
            f"xy=({o.x_m:.3f},{o.y_m:.3f})m{flag}"
        )

    out_path = PROJECT_ROOT / "logs" / "vlm_test_grounding.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), perc.annotate_detections(bgr, objs, tray))
    print(f"  📸 标注图已保存: {out_path}")
    assert len(objs) >= 2, "Gemini VLM 返回目标数少于 2"

    print("\n=== [4/4] System 2 自然语言 -> Python 脚本规划 + Mock 执行测试 ===")
    planner = System2Planner(cfg, vlm)
    instruction = "把桌上的橙色方块和白色方块放进灰色盒子里，先抓橙色再抓白色"
    public_scene = [o.to_public_dict() for o in objs]
    plan = planner.plan(instruction, bgr, public_scene)
    print(f"  指令: {instruction}")
    print(f"  思路: {plan['thought']}")
    print("  生成代码:")
    for line in plan["code"].splitlines():
        print(f"    {line}")

    mock = MockSkills(public_scene)
    res = planner.execute(plan["code"], mock)
    print(f"  Mock 执行结果: ok={res['ok']} calls={mock.calls}")
    assert res["ok"], f"Mock 执行失败: {res['error']}"
    assert len(mock.calls) >= 2, f"生成代码未调用足够的 skills 原语: {mock.calls}"
    print("  ✅ System 2 规划与沙箱执行通过")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image",
        default="logs/last_scan.jpg",
        help="离线测试俯视图片路径（默认 logs/last_scan.jpg）",
    )
    args = parser.parse_args()

    cfg = load_config()
    bgr = cv2.imread(args.image)
    if bgr is None:
        print(f"错误：无法读取测试图片 {args.image}")
        return 1

    test_ast_sandbox()
    test_opencv_fallback(bgr, cfg)
    test_gemini_vlm_and_planner(bgr, cfg)
    print("\n🎉 所有离线测试全部通过！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
