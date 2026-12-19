"""本机麦克风持续语音监听（自适应 VAD + 人声频带门限 + 防幻觉结构化转写）模块。"""

from __future__ import annotations

import base64
from collections import deque
import io
import json
import os
import queue
import threading
import time
from typing import Callable
import wave

import numpy as np

_STT_SCHEMA = {
    "type": "object",
    "properties": {
        "has_speech": {"type": "boolean"},
        "confidence": {"type": "number"},
        "transcript": {"type": "string"},
    },
    "required": ["has_speech", "confidence", "transcript"],
}

_HALLUCINATION_FILTERS = {
    "空",
    "无",
    "无语音",
    "静音",
    "嗯",
    "啊",
    "哦",
    "呃",
    "哈",
    "好的",
    "谢谢",
    "感谢观看",
    "请订阅",
    "字幕",
    "None",
    "none",
    "N/A",
    "Thank you",
    "Thanks for watching",
}

_SHORT_VALID_COMMANDS = {"收臂", "归位", "停", "停止", "退出", "待机"}


def pcm16_to_wav_bytes(pcm: np.ndarray, sample_rate: int = 16000) -> bytes:
    """将 int16 单声道 PCM 数组封装为内存 WAV 字节流。"""
    arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


def is_likely_human_speech(
    pcm: np.ndarray,
    sample_rate: int,
    *,
    thresh: float,
    voiced_blocks: int,
    min_voiced_blocks: int,
) -> tuple[bool, str]:
    """本地快速人声能量与频带门限，拦截单次点击、键盘敲击与低频轰鸣。"""
    if voiced_blocks < min_voiced_blocks:
        return False, f"voiced_blocks={voiced_blocks}<{min_voiced_blocks}"

    arr = np.asarray(pcm, dtype=np.float32).reshape(-1) / 32768.0
    if arr.size < max(160, int(sample_rate * 0.15)):
        return False, "too_short"

    peak = float(np.max(np.abs(arr)))
    if peak < max(0.045, float(thresh) * 1.6):
        return False, f"low_peak={peak:.3f}"

    # 取能量最高的 25% 采样计算 active_rms，避免被尾部静音稀释
    sq = np.sort(arr * arr)
    top_n = max(1, int(round(sq.size * 0.25)))
    active_rms = float(np.sqrt(np.mean(sq[-top_n:])))
    if active_rms < max(0.022, float(thresh) * 1.15):
        return False, f"low_active_rms={active_rms:.3f}"

    # 人声核心频带 [250Hz, 3600Hz] 占总能量 (>60Hz) 比例
    win = arr - float(np.mean(arr))
    spec = np.abs(np.fft.rfft(win)) ** 2
    freqs = np.fft.rfftfreq(win.size, d=1.0 / float(sample_rate))
    total_mask = freqs > 60.0
    speech_mask = (freqs >= 250.0) & (freqs <= 3600.0)
    total_pow = float(np.sum(spec[total_mask]))
    if total_pow <= 1e-12:
        return False, "zero_power"
    speech_ratio = float(np.sum(spec[speech_mask])) / total_pow
    if speech_ratio < 0.45:
        return False, f"low_speech_band_ratio={speech_ratio:.2f}"

    return True, "ok"


def _extract_stt_json(raw_text: str) -> dict:
    s = (raw_text or "").strip()
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start = s.find("{")
        end = s.rfind("}")
        if start >= 0 and end > start:
            return json.loads(s[start : end + 1])
        return {}


def transcribe_audio_bytes(
    audio_bytes: bytes,
    mime_type: str = "audio/wav",
    *,
    model: str = "gemini-4-hydrogen",
    timeout_s: float = 30.0,
) -> str:
    """通过 Gemini Interactions API 进行结构化防幻觉语音检测与转写。"""
    if not audio_bytes:
        return ""
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        raise RuntimeError("未检测到 GEMINI_API_KEY，无法使用 Gemini 语音转写。")

    from google import genai

    clean_mime = mime_type.split(";", 1)[0].strip().lower() or "audio/wav"
    client = genai.Client(http_options={"timeout": int(timeout_s * 1000)})
    b64 = base64.b64encode(audio_bytes).decode("ascii")
    prompt = (
        "你是一个严格的语音活动检测与转写引擎。仔细听音频："
        "只有当音频中存在清晰、可辨识的人类说话声音时，才返回 has_speech=true、confidence(0~1) 与逐字转写 transcript。"
        "如果音频中只有静音、环境底噪、风扇声、键盘鼠标敲击声、物体碰撞声、舵机声、叹气/咳嗽或含糊听不清的声音，"
        '严禁猜测、脑补或编造任何内容，必须返回 has_speech=false, confidence=0.0, transcript=""。'
    )
    interaction = client.interactions.create(
        model=model,
        input=[
            {"type": "audio", "data": b64, "mime_type": clean_mime},
            {"type": "text", "text": prompt},
        ],
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": _STT_SCHEMA,
        },
        generation_config={"thinking_level": "low"},
        store=False,
    )
    data = _extract_stt_json(interaction.output_text or "")
    has_speech = bool(data.get("has_speech", False))
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    if not has_speech or confidence < 0.72:
        return ""

    text = str(data.get("transcript", "")).strip().strip('"\'“”‘’。！!？?，,、 ')
    if not text or text in _HALLUCINATION_FILTERS:
        return ""
    return text


def apply_wake_word(text: str, wake_word: str | None) -> str | None:
    """若配置了唤醒词，则要求包含唤醒词并剥离其前导部分；否则原样返回。"""
    cleaned = text.strip()
    if not cleaned:
        return None
    if wake_word:
        ww = wake_word.strip()
        if ww not in cleaned:
            return None
        after = cleaned.split(ww, 1)[1].lstrip(" ，,。！!？?、:：")
        cleaned = after.strip()
    if len(cleaned) < 3 and cleaned not in _SHORT_VALID_COMMANDS:
        return None
    return cleaned


class ContinuousVoiceListener:
    """后台线程持续监听本机麦克风（自适应噪声底 + 双帧起音 + 人声频带门限 + 冷却防误触）。"""

    def __init__(
        self,
        cmd_queue: queue.Queue[str],
        transcribe_fn: Callable[[bytes, str], str],
        *,
        is_busy_fn: Callable[[], bool] | None = None,
        on_text: Callable[[str], None] | None = None,
        sample_rate: int = 16000,
        block_ms: int = 100,
        silence_s: float = 0.85,
        min_speech_s: float = 0.40,
        max_speech_s: float = 10.0,
        post_busy_cooldown_s: float = 1.5,
        min_thresh: float = 0.024,
        noise_mult: float = 3.5,
        wake_word: str | None = None,
    ):
        self.cmd_queue = cmd_queue
        self.transcribe_fn = transcribe_fn
        self.is_busy_fn = is_busy_fn or (lambda: False)
        self.on_text = on_text
        self.sample_rate = int(sample_rate)
        self.block_size = max(160, int(self.sample_rate * block_ms / 1000))
        self.block_s = self.block_size / float(self.sample_rate)
        self.silence_blocks = max(3, int(round(silence_s / self.block_s)))
        self.min_speech_blocks = max(2, int(round(min_speech_s / self.block_s)))
        self.max_speech_blocks = max(self.min_speech_blocks + 1, int(round(max_speech_s / self.block_s)))
        self.post_busy_cooldown_s = max(0.0, float(post_busy_cooldown_s))
        self.min_thresh = max(0.005, float(min_thresh))
        self.noise_mult = max(1.5, float(noise_mult))
        self.wake_word = wake_word.strip() if wake_word else None

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)

    def start(self) -> bool:
        try:
            import sounddevice as sd
        except ImportError:
            print("[语音监听] 缺少 sounddevice 库，请运行: pip install sounddevice")
            return False

        try:
            dev_idx = sd.default.device[0]
            if dev_idx is None or dev_idx < 0:
                print("[语音监听] 未检测到可用麦克风输入设备。")
                return False
            dev_name = sd.query_devices(dev_idx)["name"]
        except Exception as exc:
            print(f"[语音监听] 无法打开麦克风设备（请检查系统隐私麦克风权限）: {exc}")
            return False

        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, args=(dev_name,), daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run_loop(self, dev_name: str) -> None:
        import sounddevice as sd

        def _cb(indata, _frames, _time_info, _status) -> None:
            if self._stop.is_set():
                return
            try:
                self._audio_q.put_nowait(indata.copy().reshape(-1))
            except queue.Full:
                pass

        try:
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.block_size,
                callback=_cb,
            )
            stream.start()
        except Exception as exc:
            print(f"[语音监听] 启动麦克风流失败（macOS 请在「隐私与安全性 → 麦克风」授权终端/应用）: {exc}")
            return

        try:
            # 0.8s 环境噪声底自动校准
            calib_rms: list[float] = []
            for _ in range(8):
                if self._stop.is_set():
                    return
                try:
                    blk = self._audio_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                rms = float(np.sqrt(np.mean((blk.astype(np.float32) / 32768.0) ** 2)))
                calib_rms.append(rms)
            noise_floor = float(np.median(calib_rms)) if calib_rms else 0.005
            thresh = max(self.min_thresh, noise_floor * self.noise_mult)
            ww_tip = f" 唤醒词=「{self.wake_word}」" if self.wake_word else ""
            print(
                f"🎤 [本机语音监听已开启] 麦克风=「{dev_name}」 "
                f"触发阈值={thresh:.3f} 冷却={self.post_busy_cooldown_s:.1f}s{ww_tip}"
                "（执行期间及收臂后自动静音）"
            )

            pre_roll: deque[np.ndarray] = deque(maxlen=2)
            onset_buf: list[np.ndarray] = []
            speech_buf: list[np.ndarray] = []
            speaking = False
            onset_cnt = 0
            voiced_blocks = 0
            silence_cnt = 0
            was_busy = False
            cooldown_until = 0.0

            def _reset_state() -> None:
                nonlocal speaking, onset_cnt, voiced_blocks, silence_cnt
                speaking = False
                onset_cnt = 0
                voiced_blocks = 0
                silence_cnt = 0
                onset_buf.clear()
                speech_buf.clear()
                pre_roll.clear()

            while not self._stop.is_set():
                try:
                    blk = self._audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue

                # 机械臂运动中及收臂冷却期内丢弃录音，防止舵机声/回位声自我触发
                if self.is_busy_fn():
                    was_busy = True
                    _reset_state()
                    continue
                if was_busy:
                    was_busy = False
                    cooldown_until = time.monotonic() + self.post_busy_cooldown_s
                    _reset_state()
                    continue
                if time.monotonic() < cooldown_until:
                    continue

                rms = float(np.sqrt(np.mean((blk.astype(np.float32) / 32768.0) ** 2)))
                if not speaking:
                    if rms < thresh * 0.85:
                        noise_floor = 0.96 * noise_floor + 0.04 * rms
                        thresh = max(self.min_thresh, noise_floor * self.noise_mult)
                    if rms >= thresh:
                        onset_cnt += 1
                        onset_buf.append(blk)
                        if onset_cnt >= 2:
                            speaking = True
                            speech_buf = list(pre_roll) + list(onset_buf)
                            voiced_blocks = onset_cnt
                            onset_buf.clear()
                            onset_cnt = 0
                            silence_cnt = 0
                    else:
                        if onset_buf:
                            pre_roll.extend(onset_buf)
                            onset_buf.clear()
                        onset_cnt = 0
                        pre_roll.append(blk)
                else:
                    speech_buf.append(blk)
                    if rms >= thresh * 0.85:
                        voiced_blocks += 1
                        silence_cnt = 0
                    else:
                        silence_cnt += 1

                    if silence_cnt >= self.silence_blocks or len(speech_buf) >= self.max_speech_blocks:
                        vb = voiced_blocks
                        pcm = np.concatenate(speech_buf)
                        _reset_state()

                        ok_speech, _reason = is_likely_human_speech(
                            pcm,
                            self.sample_rate,
                            thresh=thresh,
                            voiced_blocks=vb,
                            min_voiced_blocks=self.min_speech_blocks,
                        )
                        if not ok_speech:
                            continue

                        wav_bytes = pcm16_to_wav_bytes(pcm, self.sample_rate)
                        try:
                            raw_text = self.transcribe_fn(wav_bytes, "audio/wav").strip()
                        except Exception as exc:
                            print(f"  [语音转写失败] {exc}")
                            continue

                        if not raw_text:
                            continue
                        text = apply_wake_word(raw_text, self.wake_word)
                        if text is None:
                            if self.wake_word and self.wake_word not in raw_text:
                                print(f"  [忽略非唤醒词语音] 「{raw_text}」")
                            continue

                        print(f"\n🗣 语音识别: 「{text}」")
                        if self.on_text is not None:
                            self.on_text(text)
                        self.cmd_queue.put(text)
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
