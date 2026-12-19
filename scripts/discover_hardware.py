#!/usr/bin/env python3
"""跨平台硬件自动发现工具（macOS / Jetson Orin Nano Super Linux）。"""

from __future__ import annotations

import argparse
import pathlib
import platform
import sys

import cv2
import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from so101_agent.hardware import find_follower_port, open_camera  # noqa: E402


def list_serial_ports() -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    try:
        from serial.tools import list_ports

        for p in list_ports.comports():
            found.append(
                {
                    "device": p.device or "",
                    "serial": p.serial_number or "",
                    "description": p.description or "",
                    "hwid": p.hwid or "",
                }
            )
    except Exception as exc:
        print(f"[警告] 枚举串口失败: {exc}")
    return found


def probe_cameras(max_index: int = 6, save_dir: pathlib.Path | None = None) -> list[int]:
    ok_ids: list[int] = []
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(max_index):
        cap = None
        try:
            cap = open_camera(idx, 640, 480)
            ok, frame = cap.read()
            if ok and frame is not None:
                ok_ids.append(idx)
                if save_dir is not None:
                    out = save_dir / f"cam_probe_{idx}.jpg"
                    cv2.imwrite(str(out), frame)
                    print(f"  [摄像头 {idx}] OK ({frame.shape[1]}x{frame.shape[0]}) -> {out}")
                else:
                    print(f"  [摄像头 {idx}] OK ({frame.shape[1]}x{frame.shape[0]})")
        except Exception:
            pass
        finally:
            if cap is not None:
                cap.release()
    return ok_ids


def main() -> int:
    parser = argparse.ArgumentParser(description="发现 SO-101 串口和双USB摄像头")
    parser.add_argument("--max-cam", type=int, default=6)
    parser.add_argument("--write-config", action="store_true", help="将探测到的结果写回 config/robot_config.yaml")
    parser.add_argument("--overhead", type=int, default=None, help="手动指定俯视摄像头索引")
    parser.add_argument("--wrist", type=int, default=None, help="手动指定腕部摄像头索引")
    args = parser.parse_args()

    print(f"[系统] {platform.system()} {platform.machine()}")
    print("\n=== 1. 扫描 USB 串口 ===")
    ports = list_serial_ports()
    for p in ports:
        print(f"  {p['device']} | serial={p['serial'] or '-'} | {p['description']}")

    follower_port = None
    try:
        follower_port = find_follower_port("auto", "5B79083043")
        print(f"✅ 自动匹配到 SO-101 从臂串口: {follower_port}")
    except RuntimeError as exc:
        print(f"⚠️ {exc}")

    print("\n=== 2. 扫描 USB 摄像头 ===")
    probe_dir = PROJECT_ROOT / "logs" / "probes"
    cams = probe_cameras(args.max_cam, save_dir=probe_dir)
    if not cams:
        print("⚠️ 未检测到可用 USB 摄像头，请检查 USB 连接或 video 组权限。")
    else:
        print(f"✅ 可用摄像头索引: {cams}（请打开 {probe_dir} 确认哪个是俯视、哪个是腕部）")

    if args.write_config:
        cfg_path = PROJECT_ROOT / "config" / "robot_config.yaml"
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if follower_port:
            data.setdefault("robot", {})["port"] = follower_port
        if args.overhead is not None:
            data.setdefault("cameras", {})["overhead"] = int(args.overhead)
        elif len(cams) >= 1:
            data.setdefault("cameras", {})["overhead"] = int(cams[0])
        if args.wrist is not None:
            data.setdefault("cameras", {})["wrist"] = int(args.wrist)
        elif len(cams) >= 2:
            data.setdefault("cameras", {})["wrist"] = int(cams[1])
        cfg_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"✅ 已更新配置: {cfg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
