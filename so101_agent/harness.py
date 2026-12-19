"""Robota-Harness 风格多轮闭环原生工具调用执行器（Observe -> Tool Call -> Check -> Recover）。"""

from __future__ import annotations

import json
import time
from typing import Any

from .config import AgentConfig
from .planner import SKILLS_API_DOC

_TOOL_ALLOWLIST = frozenset(
    {
        "pick",
        "place",
        "pick_and_place",
        "stack",
        "stack_tower",
        "push",
        "move_to",
        "move_relative",
        "check_reachability",
        "find_free_desk_spot",
        "scan_scene",
        "park",
        "done",
    }
)

_TOOL_STEP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "done": {"type": "boolean"},
        "tool": {"type": "string"},
        "args_json": {"type": "string"},
        "final_message": {"type": "string"},
    },
    "required": ["thought", "done", "tool", "args_json", "final_message"],
}


def _parse_args_dict(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    s = (raw or "").strip()
    if not s:
        return {}
    parsed = json.loads(s)
    if not isinstance(parsed, dict):
        raise ValueError(f"args_json 必须是 JSON 对象，实际得到: {type(parsed).__name__}")
    return parsed


class ToolHarness:
    """每执行一步原语后把最新画面与校验结果反馈给 VLM，支持复杂多步任务的自主纠错与恢复。"""

    def __init__(
        self,
        cfg: AgentConfig,
        vlm: Any,
        perception: Any,
        skills: Any,
        *,
        max_turns: int = 8,
        verbose: bool = False,
    ):
        self.cfg = cfg
        self.vlm = vlm
        self.perception = perception
        self.skills = skills
        self.max_turns = max(1, int(max_turns))
        self.verbose = verbose

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _observe(self, *, need_prepare: bool) -> tuple[Any, list[dict[str, Any]]]:
        if need_prepare:
            overhead, tray_info = self.skills.prepare_overhead_frame()
        else:
            overhead = self.skills.cam_mgr.wait_fresh("overhead", min_new_frames=2)
            tray_info = self.skills.tray_info
        tray_info, local_objs = self.perception.scan_scene_fast_cv(overhead, tray_info=tray_info)
        self.skills._last_scene = list(local_objs)
        return overhead, [o.to_public_dict() for o in local_objs]

    def run(self, instruction: str) -> dict[str, Any]:
        """运行多轮闭环工具调用，返回 {ok, turns, history, final_message, error}。"""
        history: list[dict[str, Any]] = []
        moved = False
        parked = False
        need_prepare = True
        final_message = ""
        last_error: str | None = None

        for turn in range(1, self.max_turns + 1):
            overhead, local_public = self._observe(need_prepare=need_prepare)
            need_prepare = False

            prompt = (
                "你是 SO-101 机械臂的 Robota-Harness 多轮闭环控制器（Calls, not code）。\n"
                "每次只调用【一个】原生工具完成当前最小子目标，不要输出 Python 代码。\n"
                "请结合最新俯视画面、本地检测结果和历史执行结果决定下一步；"
                "若上一步失败，请自主调整策略（例如先 push 拨开、check_reachability 预检或换抓法）。\n"
                "任务已全部达成时，设 done=true, tool=\"done\", args_json=\"{}\" 并给出简洁中文 final_message。\n\n"
                f"允许的 tool 名称：{sorted(_TOOL_ALLOWLIST)}\n\n"
                f"{SKILLS_API_DOC}\n\n"
                f"用户指令：{instruction}\n"
                f"当前第 {turn}/{self.max_turns} 轮，本地场景摘要：{json.dumps(local_public, ensure_ascii=False)}\n"
                f"历史执行记录：{json.dumps(history, ensure_ascii=False)}\n\n"
                '严格按 JSON 返回：{"thought": "简短中文判断", "done": false, "tool": "工具名", '
                '"args_json": "{\\"param\\": \\"value\\"}", "final_message": ""}'
            )

            t0 = time.monotonic()
            raw = self.vlm.generate_json(prompt, _TOOL_STEP_SCHEMA, image_bgr=overhead)
            thought = str(raw.get("thought", "")).strip()
            done = bool(raw.get("done", False))
            tool = str(raw.get("tool", "")).strip()
            final_message = str(raw.get("final_message", "")).strip()
            self._log(f"  [Harness {turn}/{self.max_turns}] {thought} -> {tool}({raw.get('args_json', '')})")

            if done or tool == "done":
                if moved and not parked:
                    self.skills.park()
                    parked = True
                return {
                    "ok": True,
                    "turns": turn,
                    "history": history,
                    "final_message": final_message or "任务完成",
                    "error": None,
                }

            if tool not in _TOOL_ALLOWLIST:
                err = f"未授权或未知工具: {tool}"
                last_error = err
                rec = {"turn": turn, "tool": tool, "args": {}, "ok": False, "result": err}
                history.append(rec)
                self.skills.record_episode_step(
                    {
                        "instruction": instruction,
                        "mode": "agent_loop",
                        "turn": turn,
                        "tool": tool,
                        "args": {},
                        "ok": False,
                        "result": err,
                        "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    }
                )
                print(f"  [Harness 拦截] {err}")
                continue

            try:
                args = _parse_args_dict(raw.get("args_json", "{}"))
            except Exception as exc:
                err = f"args_json 解析失败: {exc}"
                last_error = err
                history.append({"turn": turn, "tool": tool, "args": {}, "ok": False, "result": err})
                self.skills.record_episode_step(
                    {
                        "instruction": instruction,
                        "mode": "agent_loop",
                        "turn": turn,
                        "tool": tool,
                        "args": {},
                        "ok": False,
                        "result": err,
                        "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    }
                )
                continue

            t_exec = time.monotonic()
            ok = True
            result: Any = None
            try:
                fn = getattr(self.skills, tool)
                result = fn(**args)
                if isinstance(result, bool):
                    ok = result
                if tool in {"pick", "place", "pick_and_place", "stack", "stack_tower", "push", "move_to", "move_relative"}:
                    moved = True
                if tool == "park":
                    parked = True
                if tool in {"push", "scan_scene"}:
                    need_prepare = True
            except Exception as exc:
                ok = False
                result = str(exc)
                last_error = str(exc)

            latency_ms = round((time.monotonic() - t_exec) * 1000.0, 1)
            step_rec = {
                "turn": turn,
                "tool": tool,
                "args": args,
                "ok": ok,
                "result": result,
            }
            history.append(step_rec)
            self.skills.record_episode_step(
                {
                    "instruction": instruction,
                    "mode": "agent_loop",
                    "turn": turn,
                    "tool": tool,
                    "args": args,
                    "ok": ok,
                    "result": result,
                    "latency_ms": latency_ms,
                }
            )
            status_icon = "✅" if ok else "⚠️"
            print(f"  {status_icon} [Harness {turn}/{self.max_turns}] {tool} -> {'ok' if ok else result}")

        if moved and not parked:
            self.skills.park()
        return {
            "ok": False,
            "turns": self.max_turns,
            "history": history,
            "final_message": final_message,
            "error": last_error or f"达到最大轮次 ({self.max_turns}) 仍未完成",
        }
