#!/usr/bin/env python3
"""SO-101 通用 VLM 识物 + 技能原语 + System 2 自然语言直接执行 CLI（支持持续监听模式）。"""

from __future__ import annotations

import argparse
import pathlib
import queue
import signal
import sys
import threading
import time

import cv2

from so101_agent.config import load_config
from so101_agent.hardware import (
    DualCamManager,
    SO101Controller,
    open_camera,
    request_stop,
    reset_stop,
)
from so101_agent.harness import ToolHarness
from so101_agent.perception import PerceptionEngine, build_vlm_client
from so101_agent.planner import System2Planner, UnsafePlanError
from so101_agent.server import CommandQueueServer, get_lan_ip
from so101_agent.skills import SO101Skills
from so101_agent.voice import ContinuousVoiceListener, transcribe_audio_bytes


def _print_plan(plan: dict[str, str]) -> None:
    print("\n" + "=" * 56)
    print(f"[规划思路] {plan['thought']}")
    print("-" * 56)
    for i, line in enumerate(plan["code"].splitlines(), 1):
        print(f"  {i:2d} | {line}")
    print("=" * 56)


def _print_route_timing(res: dict, cfg) -> None:
    if res["mode"] == "fast_rule":
        print(
            f"[极速规则直通] 本地检测 {res['t_cv_ms']:.1f}ms | 规则规划 {res['t_plan_ms']:.1f}ms | 跳过云端 VLM"
        )
    else:
        print(
            f"[单次融合 VLM] 本地预检 {res['t_cv_ms']:.1f}ms | "
            f"VLM识物+规划 {res['t_plan_ms'] / 1000.0:.2f}s (model={cfg.vlm.gemini_model}, thinking={cfg.vlm.thinking_level})"
        )


def _summarize_plan(res: dict) -> str:
    if res["mode"] == "fast_rule":
        return f"规则 {(res['t_cv_ms'] + res['t_plan_ms']):.0f}ms"
    return f"VLM {res['t_plan_ms'] / 1000.0:.1f}s"


def _run_dry_run(args: argparse.Namespace, cfg) -> int:
    if not args.image:
        print("错误：--dry-run 模式需要指定 --image 俯视图片路径。")
        return 1
    img_path = pathlib.Path(args.image).expanduser()
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        print(f"错误：无法读取图片 {img_path}")
        return 1
    if not args.cmd:
        print("错误：--dry-run 模式需要指定 --cmd 自然语言指令。")
        return 1

    vlm = build_vlm_client(cfg.vlm)
    perception = PerceptionEngine(cfg, vlm)
    planner = System2Planner(cfg, vlm)

    res = planner.scan_and_plan(
        args.cmd,
        bgr,
        perception,
        allow_fast_rule=cfg.vlm.fast_rule_router,
    )
    objs = res["objects"]
    tray_info = res["tray_info"]
    out_img = cfg.cameras.log_dir / "dry_run_scene.jpg"
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), perception.annotate_detections(bgr, objs, tray_info))

    if args.verbose:
        _print_route_timing(res, cfg)
        print(f"[离线场景识别] mode={res['mode']} 共发现 {len(objs)} 个目标：")
        for i, o in enumerate(objs, 1):
            flag = "（已在盒内）" if o.in_container else ""
            print(f"  {i}. [{o.category}] {o.label} -> ({o.x_m:.3f}, {o.y_m:.3f})m [{o.source}]{flag}")
        print(f"[标注图已保存] {out_img}")
        _print_plan(res)
    else:
        print(f"▶ [{_summarize_plan(res)}] {args.cmd}")
        print(f"  代码: {' ; '.join(line.strip() for line in res['code'].splitlines())}")
    print("[Dry-Run 完成] AST 安全校验通过，未连接或驱动机械臂。")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-101 自然语言极速直接执行器")
    parser.add_argument("--config", default=None, help="YAML 配置文件路径（默认 config/robot_config.yaml）")
    parser.add_argument("--cmd", default=None, help="单次执行的自然语言指令")
    parser.add_argument("--backend", choices=["gemini", "openai_compat", "opencv"], default=None)
    parser.add_argument("--no-fast-rule", action="store_true", help="禁用本地规则直通，强制走单次融合 VLM")
    parser.add_argument(
        "--agent-loop",
        action="store_true",
        help="启用 Robota-Harness 多轮闭环原生工具调用模式（每步看图→调原语→校验→恢复）",
    )
    parser.add_argument("--port", default=None, help="覆盖配置文件中的串口路径")
    parser.add_argument("--confirm", action="store_true", help="执行前人工确认 [Y/n]（默认直接执行）")
    parser.add_argument("--auto", action="store_true", help="兼容参数（现已默认直接执行）")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印详细检测表、规划思路与代码")
    parser.add_argument(
        "--voice",
        action="store_true",
        help="开启本机麦克风持续语音监听（自动断句 + Gemini 中文转写，无需打开浏览器）",
    )
    parser.add_argument(
        "--wake-word",
        default=None,
        help="可选语音唤醒词（嘈杂环境防误触发，如 --wake-word 小臂）",
    )
    parser.add_argument(
        "--voice-thresh",
        type=float,
        default=0.024,
        help="本机麦克风 VAD 最低触发阈值（默认 0.024，越嘈杂可调越高如 0.035）",
    )
    parser.add_argument(
        "--listen",
        nargs="?",
        const=8765,
        type=int,
        default=None,
        help="启动持续监听 Web/HTTP 控制台（含录音转写与快捷按钮，默认端口 8765）",
    )
    parser.add_argument("--no-record", action="store_true", help="关闭双摄 MP4 录屏")
    parser.add_argument("--dry-run", action="store_true", help="只做识别和代码规划，不连接机械臂")
    parser.add_argument("--image", default=None, help="--dry-run 模式下的俯视图片路径")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.backend:
        cfg.vlm.backend = args.backend
    if args.no_fast_rule:
        cfg.vlm.fast_rule_router = False
    if args.port:
        cfg.robot.port = args.port
    if args.no_record:
        cfg.cameras.record_video = False

    if args.dry_run:
        return _run_dry_run(args, cfg)

    signal.signal(signal.SIGTERM, lambda s, _f: request_stop(f"收到信号 {s}"))

    vlm = build_vlm_client(cfg.vlm)
    perception = PerceptionEngine(cfg, vlm)
    planner = System2Planner(cfg, vlm)

    ctrl: SO101Controller | None = None
    cam_mgr: DualCamManager | None = None
    server: CommandQueueServer | None = None
    voice_listener: ContinuousVoiceListener | None = None
    is_busy = threading.Event()

    def _transcribe(audio_bytes: bytes, mime_type: str) -> str:
        return transcribe_audio_bytes(
            audio_bytes,
            mime_type,
            model=cfg.vlm.gemini_model,
            timeout_s=cfg.vlm.timeout_s,
        )

    try:
        reset_stop()
        ctrl = SO101Controller(cfg)
        print(f"[启动] 连接 SO-101 从臂 {ctrl.port} ...")
        ctrl.connect()

        cam_o = open_camera(cfg.cameras.overhead, cfg.cameras.width, cfg.cameras.height)
        cam_w = open_camera(cfg.cameras.wrist, cfg.cameras.width, cfg.cameras.height)
        cam_mgr = DualCamManager(
            cam_o,
            cam_w,
            fps=cfg.cameras.fps,
            width=cfg.cameras.width,
            height=cfg.cameras.height,
            log_dir=cfg.cameras.log_dir,
            record_video=cfg.cameras.record_video,
        )
        cam_mgr.start()
        skills = SO101Skills(cfg, ctrl, cam_mgr, perception, verbose=args.verbose)
        print(f"[就绪] 双摄在线 | 直接执行模式（--verbose 看详情，--confirm 手动确认）")

        def handle_instruction(inst: str) -> None:
            t_start = time.monotonic()
            reset_stop()
            is_busy.set()
            prev_handler = signal.signal(signal.SIGINT, lambda s, _f: request_stop(f"收到信号 {s}"))
            if server is not None:
                server.set_status("running", inst)
            try:
                if args.agent_loop and vlm is not None:
                    print(f"▶ [Harness 多轮闭环] {inst}")
                    h_res = ToolHarness(cfg, vlm, perception, skills, verbose=args.verbose).run(inst)
                    elapsed = time.monotonic() - t_start
                    if h_res["ok"]:
                        msg = f"✅ 完成 ({elapsed:.1f}s, {h_res['turns']}轮): {h_res['final_message'] or inst}"
                    else:
                        msg = f"❌ 中断 ({elapsed:.1f}s, {h_res['turns']}轮): {h_res['error']}"
                    print(msg)
                    if server is not None:
                        server.append_log(msg)
                    return

                overhead, tray_info = skills.prepare_overhead_frame()
                try:
                    res_plan = planner.scan_and_plan(
                        inst,
                        overhead,
                        perception,
                        tray_info=tray_info,
                        allow_fast_rule=cfg.vlm.fast_rule_router,
                    )
                except UnsafePlanError as exc:
                    msg = f"[安全拦截] {exc}"
                    print(msg)
                    if server is not None:
                        server.append_log(msg)
                    return

                tag = _summarize_plan(res_plan)
                if args.verbose:
                    _print_route_timing(res_plan, cfg)
                    skills.set_cached_scene(res_plan["objects"], overhead)
                    _print_plan(res_plan)
                else:
                    # 静音更新场景缓存与标注图
                    skills._last_scene = list(res_plan["objects"])
                    skills._exact_xy_cache.clear()
                    cv2.imwrite(
                        str(skills.log_dir / "last_scan.jpg"),
                        perception.annotate_detections(overhead, res_plan["objects"], skills.tray_info),
                    )
                    print(f"▶ [{tag}] {inst}")

                if args.confirm:
                    if not args.verbose:
                        _print_plan(res_plan)
                    ans = input("确认执行上述脚本？[Y/n] ").strip().lower()
                    if ans in ("n", "no"):
                        print("[已取消]")
                        return

                res = planner.execute(res_plan["code"], skills)
                elapsed = time.monotonic() - t_start
                if res["ok"]:
                    msg = f"✅ 完成 ({elapsed:.1f}s): {inst}"
                    print(msg)
                else:
                    msg = f"❌ 中断 ({elapsed:.1f}s): {res['error']}"
                    print(msg)
                if server is not None:
                    server.append_log(msg)
            finally:
                is_busy.clear()
                signal.signal(signal.SIGINT, prev_handler)
                if server is not None:
                    server.set_status("idle", "")

        if args.cmd:
            handle_instruction(args.cmd)
            return 0

        if args.listen is not None or args.voice:
            cmd_q: queue.Queue[str] = queue.Queue()
            if args.listen is not None:
                server = CommandQueueServer(cmd_q, port=args.listen, transcribe_fn=_transcribe)
                actual_port = server.start()
                lan_ip = get_lan_ip()
                print(f"[Web控制台] 本机打开（支持浏览器麦克风）: http://localhost:{actual_port}")
                print(f"[Web控制台] 局域网访问/API: http://{lan_ip}:{actual_port}")
            if args.voice:
                voice_listener = ContinuousVoiceListener(
                    cmd_q,
                    _transcribe,
                    is_busy_fn=is_busy.is_set,
                    on_text=(lambda txt: server.append_log(f"语音: {txt}")) if server is not None else None,
                    min_thresh=args.voice_thresh,
                    wake_word=args.wake_word,
                )
                voice_listener.start()
            print("[持续监听] 也可直接在此终端输入中文指令（:quit 退出，Ctrl+C 安全停止）。")

            stop_stdin = threading.Event()

            def _stdin_reader() -> None:
                while not stop_stdin.is_set():
                    try:
                        line = sys.stdin.readline()
                    except Exception:
                        break
                    if not line:
                        break
                    s = line.strip()
                    if s:
                        cmd_q.put(s)

            threading.Thread(target=_stdin_reader, daemon=True).start()
            while True:
                try:
                    inst = cmd_q.get(timeout=0.3)
                except queue.Empty:
                    continue
                except KeyboardInterrupt:
                    print("\n[退出] 正在关闭监听并安全收臂...")
                    break
                if inst in (":quit", ":q", "exit", "quit"):
                    break
                if inst == ":scan":
                    skills.scan_scene(move_to_scan=True)
                    continue
                if inst == ":park":
                    skills.park()
                    continue
                handle_instruction(inst)
            stop_stdin.set()
            return 0

        print("输入中文或英文指令，回车立即执行（:scan 扫描 / :park 归位 / :quit 退出）。")
        while True:
            try:
                inst = input("\n指令> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[退出] 正在安全收臂并退出...")
                break
            if not inst:
                continue
            if inst in (":quit", ":q", "exit", "quit"):
                break
            if inst == ":scan":
                skills.scan_scene(move_to_scan=True)
                continue
            if inst == ":park":
                skills.park()
                continue
            handle_instruction(inst)

        return 0
    finally:
        if voice_listener is not None:
            voice_listener.stop()
        if server is not None:
            server.stop()
        if ctrl is not None:
            ctrl.safe_park()
        if cam_mgr is not None:
            cam_mgr.stop()
        if ctrl is not None:
            ctrl.disconnect()


if __name__ == "__main__":
    sys.exit(main())
