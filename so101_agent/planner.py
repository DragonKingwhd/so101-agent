"""System 2 自然语言 -> 安全 Python 技能脚本生成器与 AST 沙箱执行器。"""

from __future__ import annotations

import ast
import io
import json
import re
import time
from contextlib import redirect_stdout
from typing import Any

import numpy as np

from .config import AgentConfig

SKILLS_API_DOC = """你可以使用且只能使用全局对象 `skills` 上的以下原语方法（内部已封装全部 IK、腕部闭环对准、平行旋转、力控夹持与入盒校验）：

- `skills.scan_scene(move_to_scan=True) -> list[dict]`
  重新扫描俯视桌面，返回物体与容器列表，每项含 `label`, `category` ("object"|"container"), `x_m`, `y_m`, `u`, `v`, `in_container`。
- `skills.find(query: str, include_in_container=False, rescan=False) -> dict | None`
  按自然语言查找单个目标物体（默认忽略已在灰色盒内的物体）。
- `skills.find_container(query: str = "灰色盒子") -> dict | None`
  查找容器或目标投放区域。
- `skills.pick(target: str | dict, yaw_mode="face", max_retries=2) -> bool`
  抓取指定目标并抬升校验（失败会原地微调重试）。
- `skills.place(dest="灰色盒子", offset_xy=None, verify=True) -> bool`
  将当前夹住的物体高空避障搬运并放到 `dest`。**注意**：从料盒取出放到盒外桌面时，直接传 `skills.place("桌面")`（系统会根据 3D 料盒包络自动选一个远离料盒且不压其他方块的空位），严禁传包含“盒子”的模糊名称。
- `skills.find_free_desk_spot() -> tuple[float, float]`
  返回远离 3D 料盒与现有桌面物体的空旷桌面坐标 `(x_m, y_m)`。
- `skills.pick_and_place(obj: str, dest="灰色盒子", offset_xy=None, yaw_mode="face") -> bool`
  一步完成抓取 `obj` -> 高空避障搬运 -> 放到 `dest` -> 俯视差分确认。
- `skills.stack(top_obj: str | dict, base_obj: str | dict, level=1, yaw_mode="face") -> bool`
  先空爪精确对准 `base_obj`，再抓 `top_obj` 缓慢竖直摞到第 `level+1` 层（如 `level=1` 放到第 2 层）。
- `skills.stack_tower(order: list[str] | None = None) -> bool`
  将桌面多个方块垂直摞成一塔；`order` 为 `[底, 中, 顶]`，传 `None` 自动排序。
- `skills.push(target: str | dict, dx_m=-0.04, dy_m=0.0) -> bool`
  轻推拨开紧贴障碍物或料盒壁的物体。
- `skills.move_to(x_m: float, y_m: float, z_m=0.085) -> None`
  移动到安全工作空间坐标。
- `skills.move_relative(dx_m=0.0, dy_m=0.0, dz_m=0.0) -> None`
  相对当前位置平移（`+X` 向前, `+Y` 向左, `-Y` 向右, `+Z` 向上）。
- `skills.check_reachability(x_m: float, y_m: float, z_m=0.03, in_container=False) -> dict`
  纯运动学可达性预检（不驱动电机），返回 `reachable`, `pos_err_m`, `reason`。
- `skills.park() -> None`
  结束任务安全折叠回待机位。

规则：
1. 不要写 `import`、不要定义类、不要访问任何下划线私有属性或文件/网络/系统命令。
2. 允许使用简单变量、`if/for/while`、以及安全纯函数 `print, len, range, enumerate, min, max, abs, round, sorted, list, dict, tuple, str, int, float, bool, any, all`。
3. 对已在 `in_container=True` 的物体不要重复抓取，除非用户明确要求从盒子里拿出来。
4. 尽量直接用 `skills.pick_and_place(obj, dest)`，并打印简洁中文执行进度。
5. 如果用户要求"全部/所有桌面方块"，先遍历或逐个调用 `pick_and_place`。
6. 场景已由系统完成最新扫描并缓存到 `skills`，严禁在脚本开头再次调用 `skills.scan_scene()`（除非中途执行了推动 `push` 导致物体大幅移位）。
"""

_ALLOWED_SKILLS_METHODS = frozenset(
    {
        "scan_scene",
        "find",
        "find_container",
        "find_free_desk_spot",
        "pick",
        "place",
        "pick_and_place",
        "stack",
        "stack_tower",
        "push",
        "move_to",
        "move_relative",
        "check_reachability",
        "park",
    }
)

_SAFE_BUILTINS: dict[str, Any] = {
    "print": print,
    "len": len,
    "range": range,
    "enumerate": enumerate,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "sorted": sorted,
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "any": any,
    "all": all,
    "True": True,
    "False": False,
    "None": None,
}

_FORBIDDEN_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.Lambda,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.With,
    ast.Try,
    ast.Raise,
)

_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "code": {"type": "string"},
    },
    "required": ["thought", "code"],
}

_MERGED_PLAN_SCHEMA: dict[str, Any] = {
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
        },
        "thought": {"type": "string"},
        "code": {"type": "string"},
    },
    "required": ["items", "thought", "code"],
}

_COMPLEX_KEYWORDS = (
    "推", "排", "最左", "最右", "旁边", "交换", "坐标", "移动", "如果", "条件",
    "push", "sort", "swap", "left", "right", "next to",
)

_COUNT_WORDS = {
    "1": 1, "一": 1, "一个": 1,
    "2": 2, "二": 2, "两": 2, "两个": 2,
    "3": 3, "三": 3, "三个": 3,
}

_KNOWN_COLORS = (
    (("红色", "红块", "红"), "红色方块"),
    (("橙色", "橘色", "橙块", "橙", "橘"), "橙色方块"),
    (("白色", "白块", "白"), "白色方块"),
)

_CLEANUP_TOKENS = (
    "把", "将", "给", "我", "帮", "请", "帮我", "一下", "的", "这", "那", "个", "只", "颗",
    "吧", "呢", "啊", "呀", "哦", "嘛", "去", "来", "下", "直接", "赶紧", "快点", "快", "现在",
    "和", "与", "跟", "再", "然后", "先", "后", "按", "顺序", "依次", "分别", "都", "全", "全部", "所有", "剩下", "其余",
    "红色方块", "橙色方块", "白色方块", "红色", "橙色", "橘色", "白色", "红块", "橙块", "白块", "红", "橙", "橘", "白",
    "物块", "方块", "积木", "木块", "块", "cube", "cubes", "block", "blocks",
    "灰色料盒", "灰色盒子", "灰盒", "料盒", "盒子", "盒子里", "盒内", "盒外", "外面", "外边", "盒", "tray", "box",
    "桌面", "桌上", "桌子上", "里面", "里", "内", "中", "上面", "顶部", "上", "到", "从", "往",
    "放到", "放进", "放入", "放回", "放出来", "移出来", "放", "抓出来", "抓", "抓取", "拿到", "拿出", "拿出来", "取出来", "取出", "拿回", "出来", "收起", "收",
    "摞起来", "摞起", "摞到", "摞在", "摞成一座塔", "摞成塔", "摞成一摞", "摞成", "摞",
    "叠起来", "叠起", "叠到", "叠在", "叠成一座塔", "叠成塔", "叠成", "叠",
    "堆起来", "堆", "一座塔", "一摞", "一座", "塔", "stack",
    "进", "入", "归位", "收臂", "回待机位", "安全", "park", "一", "二", "两", "三", "1", "2", "3",
)


class UnsafePlanError(ValueError):
    """AST 沙箱拒绝执行不安全的生成脚本。"""


def validate_plan_code(code: str) -> ast.Module:
    """严格白名单 AST 校验：仅允许安全控制流和 `skills.*` 原语调用。"""
    if not code or not code.strip():
        raise UnsafePlanError("生成的脚本为空。")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise UnsafePlanError(f"生成的 Python 语法错误: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise UnsafePlanError(f"禁止使用的语法结构: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise UnsafePlanError(f"禁止访问下划线标识符: {node.id}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise UnsafePlanError(f"禁止访问私有/魔术属性: .{node.attr}")
            if isinstance(node.value, ast.Name) and node.value.id == "skills":
                if node.attr not in _ALLOWED_SKILLS_METHODS:
                    raise UnsafePlanError(f"未知或未授权的 skills 方法: skills.{node.attr}")
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                if fn.id not in _SAFE_BUILTINS:
                    raise UnsafePlanError(f"禁止调用函数: {fn.id}()")
            elif isinstance(fn, ast.Attribute):
                # 允许 skills.<allowed>() 以及常规容器/字符串只读方法（get, lower, strip, append 等）
                if isinstance(fn.value, ast.Name) and fn.value.id == "skills":
                    if fn.attr not in _ALLOWED_SKILLS_METHODS:
                        raise UnsafePlanError(f"未授权的 skills 调用: skills.{fn.attr}()")
                elif fn.attr not in {
                    "get",
                    "lower",
                    "upper",
                    "strip",
                    "startswith",
                    "endswith",
                    "append",
                    "extend",
                    "items",
                    "keys",
                    "values",
                    "copy",
                }:
                    raise UnsafePlanError(f"禁止调用对象方法: .{fn.attr}()")
            else:
                raise UnsafePlanError("禁止动态/间接函数调用。")
    return tree


class System2Planner:
    """将中文/英文自然语言指令规划为可审计、可安全执行的 `skills.*` Python 脚本。"""

    def __init__(self, cfg: AgentConfig, vlm_client: Any | None = None):
        self.cfg = cfg
        self.vlm = vlm_client

    def _offline_rule_plan(self, instruction: str, scene_objects: list[dict[str, Any]]) -> dict[str, str]:
        """纯本地 OpenCV 模式下的简单规则回退规划（无网络/无 LLM 时仍可用）。"""
        text = instruction.lower()
        targets: list[str] = []
        mapping = [
            (("红", "red"), "红色方块"),
            (("橙", "橘", "orange"), "橙色方块"),
            (("白", "white"), "白色方块"),
        ]
        # 保持指令中出现的顺序
        found_pos: list[tuple[int, str]] = []
        for keys, name in mapping:
            positions = [text.find(k) for k in keys if text.find(k) >= 0]
            if positions:
                found_pos.append((min(positions), name))
        if found_pos:
            targets = [name for _, name in sorted(found_pos)]
        else:
            targets = [
                str(o["label"])
                for o in scene_objects
                if o.get("category") == "object" and not o.get("in_container")
            ]

        lines = ['print("开始执行本地规则规划...")']
        for name in targets:
            lines.append(f'ok = skills.pick_and_place("{name}", "灰色盒子")')
            lines.append(f'print("{name} ->", "成功" if ok else "失败")')
        return {
            "thought": "离线规则模式：按指令顺序将桌面目标依次放入灰色盒子。",
            "code": "\n".join(lines),
        }

    def _strip_code_fence(self, code: str) -> str:
        c = code.strip()
        if c.startswith("```"):
            lines = c.splitlines()[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            c = "\n".join(lines).strip()
        return c

    def _has_unknown_vocab(self, instruction: str) -> bool:
        rem = instruction.lower()
        for tok in sorted(_CLEANUP_TOKENS, key=len, reverse=True):
            rem = rem.replace(tok.lower(), "")
        rem = re.sub(r"[\s,，。；;、!！?？:：\"'“”()（）\-]+", "", rem)
        return len(rem) > 0

    def _extract_requested_colors(self, text: str) -> list[str]:
        found: list[tuple[int, str]] = []
        for aliases, canonical in _KNOWN_COLORS:
            positions = [text.find(a) for a in aliases if text.find(a) >= 0]
            if positions:
                found.append((min(positions), canonical))
        return [name for _, name in sorted(found)]

    def _extract_requested_count(self, text: str) -> int | None:
        for tok in ("三个", "两个", "一个", "3", "2", "1", "三", "两", "一"):
            if tok in text:
                return _COUNT_WORDS[tok]
        return None

    def try_fast_rule_plan(
        self,
        instruction: str,
        local_objects: list[dict[str, Any]],
    ) -> dict[str, str] | None:
        """高频已知目标规则直通（< 1 ms，0 云端调用）；遇新物体/复杂语义自动返回 None 交给 VLM。"""
        text = instruction.strip().lower()
        if not text:
            return None
        if any(k in text for k in _COMPLEX_KEYWORDS):
            return None

        # 1) 归位 / 收臂
        if any(k in text for k in ("收臂", "归位", "回待机位", "park")) and not any(
            k in text for k in ("放", "拿", "抓", "取")
        ):
            code = 'skills.park()\nprint("已安全归位")'
            validate_plan_code(code)
            return {
                "thought": "[极速规则直通] 识别为安全收臂指令，跳过云端 VLM 直接执行。",
                "code": code,
            }

        # 如果包含无法解释的名词（如“橡皮”“瓶盖”“螺丝刀”），交给开放词汇 VLM
        if self._has_unknown_vocab(text):
            return None

        is_stack = any(k in text for k in ("摞", "叠", "堆", "stack"))
        is_take_out = any(k in text for k in ("拿出", "取出", "拿回", "抓出", "移出", "放出", "出来", "外面", "盒外"))
        is_put_in = any(k in text for k in ("放", "进", "入", "收", "抓")) and not is_take_out and not is_stack
        if not is_stack and not is_take_out and not is_put_in:
            return None

        req_colors = self._extract_requested_colors(text)
        req_count = self._extract_requested_count(text)
        wants_all = any(k in text for k in ("剩下", "其余", "所有", "全部", "都", "全"))

        desk_objs = [o for o in local_objects if o.get("category") == "object" and not o.get("in_container")]
        tray_objs = [o for o in local_objects if o.get("category") == "object" and o.get("in_container")]
        desk_labels = {str(o["label"]) for o in desk_objs}
        tray_labels = {str(o["label"]) for o in tray_objs}

        if is_stack:
            if len(req_colors) == 2:
                top_name, base_name = req_colors[0], req_colors[1]
                if top_name not in desk_labels or base_name not in desk_labels:
                    return None
                code = (
                    f'ok = skills.stack("{top_name}", "{base_name}", level=1)\n'
                    f'skills.park()'
                )
                validate_plan_code(code)
                return {
                    "thought": f"[极速规则直通] 摞放 {top_name} → {base_name}（第 2 层）。",
                    "code": code,
                }
            if len(req_colors) >= 3:
                if not all(name in desk_labels for name in req_colors):
                    return None
                code = f'ok = skills.stack_tower({req_colors!r})\nskills.park()'
                validate_plan_code(code)
                return {
                    "thought": f"[极速规则直通] 按顺序摞塔 {req_colors}。",
                    "code": code,
                }
            if len(desk_objs) >= 2 and (req_count is None or len(desk_objs) == req_count):
                code = 'ok = skills.stack_tower()\nskills.park()'
                validate_plan_code(code)
                return {
                    "thought": f"[极速规则直通] 自动将桌面 {len(desk_objs)} 个方块摞成一塔。",
                    "code": code,
                }
            return None

        if is_put_in:
            if req_colors:
                if not all(name in desk_labels for name in req_colors):
                    return None
                targets = req_colors
            elif wants_all or req_count is not None:
                if not desk_objs:
                    return None
                if req_count is not None and len(desk_objs) != req_count:
                    return None
                targets = [str(o["label"]) for o in desk_objs]
            else:
                return None

            lines = ['print("开始极速规则搬运...")']
            for name in targets:
                lines.append(f'ok = skills.pick_and_place("{name}", "灰色盒子")')
                lines.append(f'print("{name} ->", "成功" if ok else "失败")')
            lines.append("skills.park()")
            code = "\n".join(lines)
            validate_plan_code(code)
            return {
                "thought": f"[极速规则直通] 本地 OpenCV 已锁定桌面目标 {targets}，跳过云端 VLM 直接执行。",
                "code": code,
            }

        # is_take_out: 从盒内取出
        if "白色方块" in req_colors:
            # 盒内白块易反光，交给单次融合 VLM 精准定位
            return None
        if req_colors:
            if not all(name in tray_labels for name in req_colors):
                return None
            targets = req_colors
        elif wants_all or req_count is not None:
            # 若白块不在桌面上，可能藏在盒内（OpenCV 盒内不检白块），保守交给 VLM
            if "白色方块" not in desk_labels:
                return None
            if not tray_objs:
                return None
            if req_count is not None and len(tray_objs) != req_count:
                return None
            targets = [str(o["label"]) for o in tray_objs]
        else:
            return None

        lines = ['print("开始从料盒取出目标...")']
        for name in targets:
            lines.append(f'obj = skills.find("{name}", include_in_container=True)')
            lines.append('ok = (obj is not None) and skills.pick(obj) and skills.place("桌面")')
            lines.append(f'print("{name} ->", "成功" if ok else "失败")')
        lines.append("skills.park()")
        code = "\n".join(lines)
        validate_plan_code(code)
        return {
            "thought": f"[极速规则直通] 本地 OpenCV 已锁定盒内目标 {targets}，跳过云端 VLM 直接执行。",
            "code": code,
        }

    def scan_and_plan(
        self,
        instruction: str,
        overhead_bgr: np.ndarray,
        perception: Any,
        tray_info: dict[str, Any] | None = None,
        *,
        allow_fast_rule: bool = True,
    ) -> dict[str, Any]:
        """先跑 <15ms 本地感知 + 规则直通；未命中则合并为【单次低思考 VLM 识物+规划】。"""
        t0 = time.monotonic()
        tray_info, local_objs = perception.scan_scene_fast_cv(overhead_bgr, tray_info=tray_info)
        t_cv_ms = (time.monotonic() - t0) * 1000.0
        local_public = [o.to_public_dict() for o in local_objs]

        t1 = time.monotonic()
        if allow_fast_rule or self.vlm is None:
            fast = self.try_fast_rule_plan(instruction, local_public)
            if fast is not None:
                return {
                    "mode": "fast_rule",
                    "tray_info": tray_info,
                    "objects": local_objs,
                    "thought": fast["thought"],
                    "code": fast["code"],
                    "t_cv_ms": t_cv_ms,
                    "t_plan_ms": (time.monotonic() - t1) * 1000.0,
                }
            if self.vlm is None:
                fb = self._offline_rule_plan(instruction, local_public)
                return {
                    "mode": "fast_rule",
                    "tray_info": tray_info,
                    "objects": local_objs,
                    "thought": fb["thought"],
                    "code": fb["code"],
                    "t_cv_ms": t_cv_ms,
                    "t_plan_ms": (time.monotonic() - t1) * 1000.0,
                }

        hint_json = json.dumps(local_public, ensure_ascii=False)
        prompt = (
            "你是 SO-101 机械臂的 System 2 感知与规划一体引擎。请在【这一次调用】里同时完成：\n"
            "1. 检测俯视画面中所有可抓取物体（category='object'）和容器（category='container'），忽略右侧白色机械臂本体与桌面木纹，不要漏掉灰色料盒内的白色/红色/橙色物体；"
            "给出简洁中文 label、point [y, x]（0~1000）、紧凑 box_2d [ymin, xmin, ymax, xmax]（0~1000）。\n"
            "2. 根据检测结果和用户指令编写简短直接的 Python 控制脚本（不要在开头重复调用 skills.scan_scene()）。\n\n"
            f"本地 OpenCV 预检提示（仅供参考，请补全遗漏或新物体）：{hint_json}\n\n"
            f"{SKILLS_API_DOC}\n\n"
            f"用户指令：{instruction}\n\n"
            '严格按 JSON 返回：{"items": [{"label": "...", "category": "object|container", "point": [y, x], "box_2d": [ymin, xmin, ymax, xmax]}], "thought": "简短中文思路", "code": "纯 Python 代码字符串"}。'
        )
        raw = self.vlm.generate_json(prompt, _MERGED_PLAN_SCHEMA, image_bgr=overhead_bgr)
        vlm_objs = perception.parse_vlm_items(
            raw, overhead_bgr, tray_info, is_wrist=False, filter_arm=True
        )
        thought = str(raw.get("thought", "")).strip()
        code = self._strip_code_fence(str(raw.get("code", "")))
        validate_plan_code(code)
        return {
            "mode": "vlm_merged",
            "tray_info": tray_info,
            "objects": vlm_objs if vlm_objs else local_objs,
            "thought": thought,
            "code": code,
            "t_cv_ms": t_cv_ms,
            "t_plan_ms": (time.monotonic() - t1) * 1000.0,
        }

    def plan(
        self,
        instruction: str,
        overhead_bgr: np.ndarray | None,
        scene_objects: list[dict[str, Any]],
    ) -> dict[str, str]:
        if self.vlm is None:
            return self._offline_rule_plan(instruction, scene_objects)

        scene_json = json.dumps(scene_objects, ensure_ascii=False, indent=2)
        prompt = (
            "你是 SO-101 机械臂的 System 2 任务规划器。请根据俯视画面、场景检测结果和用户指令，"
            "编写一段简短、清晰、直接可执行的 Python 控制脚本。\n\n"
            f"{SKILLS_API_DOC}\n\n"
            f"当前俯视场景检测结果：\n{scene_json}\n\n"
            f"用户指令：{instruction}\n\n"
            '严格按 JSON 返回：{"thought": "简短中文思路", "code": "纯 Python 代码字符串（不要包含 markdown 代码块）"}。'
        )
        raw = self.vlm.generate_json(prompt, _PLAN_SCHEMA, image_bgr=overhead_bgr)
        thought = str(raw.get("thought", "")).strip()
        code = self._strip_code_fence(str(raw.get("code", "")))
        validate_plan_code(code)
        return {"thought": thought, "code": code}

    def execute(self, code: str, skills: Any) -> dict[str, Any]:
        tree = validate_plan_code(code)
        compiled = compile(tree, "<system2_plan>", "exec")
        env_globals: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS, "skills": skills}
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                exec(compiled, env_globals, {})
            out = buf.getvalue()
            if out:
                print(out, end="" if out.endswith("\n") else "\n")
            return {"ok": True, "stdout": out, "error": None}
        except Exception as exc:
            out = buf.getvalue()
            if out:
                print(out, end="" if out.endswith("\n") else "\n")
            return {"ok": False, "stdout": out, "error": str(exc)}
