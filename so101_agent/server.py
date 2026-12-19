"""零依赖持续监听指令服务：HTTP API (POST /cmd, POST /audio, GET /status) + 浏览器语音控制台。"""

from __future__ import annotations

from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import re
import socket
import subprocess
import threading
import time
from typing import Any, Callable

_HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SO-101 持续指令控制台</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --fg:#f1f5f9; --muted:#94a3b8; --pri:#3b82f6; --ok:#22c55e; --warn:#f59e0b; --err:#ef4444; }
    * { box-sizing: border-box; }
    body { margin:0; padding:16px; background:var(--bg); color:var(--fg); font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }
    .wrap { max-width: 720px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
    .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
    h1 { margin:0; font-size: 18px; }
    .badge { font-size:12px; padding:3px 10px; border-radius:999px; font-weight:600; background:#334155; }
    .badge.running { background:var(--warn); color:#111; }
    .badge.idle { background:var(--ok); color:#052e16; }
    input[type=text] { flex:1; min-width:200px; padding:10px 12px; border-radius:8px; border:1px solid var(--border); background:#0f172a; color:var(--fg); font-size:15px; }
    button { padding:10px 14px; border-radius:8px; border:1px solid var(--border); background:#334155; color:var(--fg); font-size:14px; cursor:pointer; }
    button.pri { background:var(--pri); border-color:var(--pri); font-weight:600; }
    button.mic.on { background:var(--err); border-color:var(--err); animation: pulse 1.4s infinite; }
    @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:0.65; } }
    .quick button { padding:7px 11px; font-size:13px; background:#0f172a; }
    .logs { font-family: ui-monospace, SFMono-Regular, monospace; font-size:12px; line-height:1.6; max-height:260px; overflow-y:auto; background:#0f172a; padding:10px; border-radius:8px; border:1px solid var(--border); }
    .muted { color:var(--muted); font-size:12px; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card row" style="justify-content:space-between;">
      <h1>SO-101 持续指令控制台</h1>
      <span id="state-badge" class="badge idle">待机中</span>
    </div>

    <div class="card" style="display:flex; flex-direction:column; gap:10px;">
      <div class="row">
        <input id="cmd-input" type="text" placeholder="输入中文指令，例如：把橙色方块摞到红色方块上面" />
        <button class="pri" id="btn-send">发送</button>
        <button class="mic" id="btn-mic">🎤 点击说话</button>
      </div>
      <div class="row quick">
        <button data-q="把桌上所有方块放进盒子">全部放进盒子</button>
        <button data-q="把三个方块从盒子里拿出来">全部从盒取出</button>
        <button data-q="把桌上三个方块摞起来">三块摞成塔</button>
        <button data-q="安全归位">安全归位</button>
      </div>
      <div class="muted" id="hint">提示：点击「点击说话」直接说中文指令（说完停顿 1.1 秒自动发送给 Gemini 转写，再点击也可立即发送）。</div>
    </div>

    <div class="card" style="display:flex; flex-direction:column; gap:8px;">
      <div class="row" style="justify-content:space-between;">
        <span class="muted">当前任务：<strong id="cur-cmd" style="color:var(--fg)">无</strong></span>
        <span class="muted">排队：<strong id="q-size" style="color:var(--fg)">0</strong> 条</span>
      </div>
      <div class="logs" id="logs"></div>
    </div>
  </div>

  <script>
    const hint = document.getElementById("hint");
    const micBtn = document.getElementById("btn-mic");

    if (!window.isSecureContext && location.hostname !== "localhost" && location.hostname !== "127.0.0.1") {
      hint.innerHTML = "⚠️ 当前是非 localhost 的 HTTP 地址，浏览器会禁用麦克风。请在 Mac 本机打开 <strong>http://localhost:" + (location.port || "8765") + "</strong>，或直接在终端运行 <code>python cli.py --voice</code>。";
    }

    async function sendCmd(text) {
      const cmd = (text || "").trim();
      if (!cmd) return;
      const res = await fetch("/cmd", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cmd }),
      });
      if (res.ok) {
        document.getElementById("cmd-input").value = "";
        refreshStatus();
      }
    }

    document.getElementById("btn-send").onclick = () => sendCmd(document.getElementById("cmd-input").value);
    document.getElementById("cmd-input").addEventListener("keydown", e => {
      if (e.key === "Enter") sendCmd(e.target.value);
    });
    document.querySelectorAll("[data-q]").forEach(b => b.onclick = () => sendCmd(b.dataset.q));

    async function refreshStatus() {
      try {
        const res = await fetch("/status");
        const data = await res.json();
        const badge = document.getElementById("state-badge");
        badge.textContent = data.state === "running" ? "执行中" : "待机中";
        badge.className = "badge " + (data.state === "running" ? "running" : "idle");
        document.getElementById("cur-cmd").textContent = data.current_cmd || "无";
        document.getElementById("q-size").textContent = String(data.queue_size);
        const box = document.getElementById("logs");
        box.innerHTML = (data.history || []).map(x => `<div>${x.replace(/</g,"&lt;")}</div>`).join("") || "<div class='muted'>暂无执行记录</div>";
      } catch (e) {}
    }
    setInterval(refreshStatus, 1000);
    refreshStatus();

    // 可靠方案：MediaRecorder 录音 -> POST /audio -> 后端 Gemini 转写（兼容 Chrome/Safari/Firefox）
    let mediaStream = null, recorder = null, chunks = [], recording = false, audioCtx = null, rafId = null;

    function stopRecording() {
      if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
      if (recorder && recorder.state !== "inactive") recorder.stop();
      recording = false;
      micBtn.classList.remove("on");
      micBtn.textContent = "🎤 点击说话";
    }

    async function uploadAudio(blob) {
      hint.textContent = "正在转写语音...";
      try {
        const mime = (blob.type || "audio/webm").split(";")[0];
        const res = await fetch("/audio", {
          method: "POST",
          headers: { "Content-Type": mime },
          body: blob,
        });
        const data = await res.json();
        if (data.ok && data.text) {
          hint.textContent = `已识别并入队：「${data.text}」`;
          refreshStatus();
        } else if (data.error) {
          hint.textContent = "语音错误：" + data.error;
        } else {
          hint.textContent = "未听清有效指令，请重试。";
        }
      } catch (err) {
        hint.textContent = "上传录音失败：" + err.message;
      }
    }

    micBtn.onclick = async () => {
      if (recording) { stopRecording(); return; }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        hint.textContent = "当前页面无麦克风权限。请访问 http://localhost:" + (location.port || "8765") + " 或用 python cli.py --voice";
        return;
      }
      try {
        if (!mediaStream) {
          mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        }
        chunks = [];
        const mimePick = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"].find(t => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || "";
        recorder = mimePick ? new MediaRecorder(mediaStream, { mimeType: mimePick }) : new MediaRecorder(mediaStream);
        recorder.ondataavailable = e => { if (e.data && e.data.size > 0) chunks.push(e.data); };
        recorder.onstop = () => {
          const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
          if (blob.size > 800) uploadAudio(blob);
          else hint.textContent = "录音过短，请重试。";
        };
        recorder.start();
        recording = true;
        micBtn.classList.add("on");
        micBtn.textContent = "⏹ 停止并发送";
        hint.textContent = "正在录音，请说出中文指令（说完停顿 1.1 秒自动发送）...";

        // 简易 Web Audio 静音检测：有声音后静音 1.1s 自动停止并上传
        audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
        const src = audioCtx.createMediaStreamSource(mediaStream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 512;
        src.connect(analyser);
        const buf = new Uint8Array(analyser.fftSize);
        let heardSpeech = false, lastLoud = performance.now(), tStart = performance.now();
        function tick() {
          if (!recording) return;
          analyser.getByteTimeDomainData(buf);
          let sum = 0;
          for (let i = 0; i < buf.length; i++) { const v = (buf[i] - 128) / 128; sum += v * v; }
          const rms = Math.sqrt(sum / buf.length);
          const now = performance.now();
          if (rms > 0.03) { heardSpeech = true; lastLoud = now; }
          if ((heardSpeech && now - lastLoud > 1100) || (now - tStart > 10000)) {
            stopRecording();
            return;
          }
          rafId = requestAnimationFrame(tick);
        }
        rafId = requestAnimationFrame(tick);
      } catch (err) {
        hint.textContent = "无法打开麦克风：" + err.message + "（也可直接运行 python cli.py --voice）";
      }
    };
  </script>
</body>
</html>
"""


def _is_usable_lan_ip(ip: str) -> bool:
    if not ip or ip.startswith(("127.", "169.254.", "198.18.", "198.19.", "100.")):
        return False
    return bool(re.match(r"^\d{1,3}(\.\d{1,3}){3}$", ip))


def get_lan_ip() -> str:
    """获取真实局域网 Wi-Fi/以太网 IP，自动过滤 Clash/TUN (198.18.x.x) 和 Tailscale (100.x.x.x)。"""
    candidates: list[str] = []
    for cmd in (["ifconfig"], ["hostname", "-I"]):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=2.0)
        except Exception:
            continue
        for ip in re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", out):
            if _is_usable_lan_ip(ip) and ip not in candidates:
                candidates.append(ip)
    for prefix in ("192.168.", "10.", "172."):
        for ip in candidates:
            if ip.startswith(prefix):
                return ip
    if candidates:
        return candidates[0]
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        if _is_usable_lan_ip(ip):
            return ip
    except Exception:
        pass
    return "127.0.0.1"


class CommandQueueServer:
    """后台线程 HTTP/Web 指令队列服务（绝不直接操作电机，只往 FIFO 队列投递指令）。"""

    def __init__(
        self,
        cmd_queue: queue.Queue[str],
        *,
        host: str = "0.0.0.0",
        port: int = 8765,
        max_history: int = 40,
        transcribe_fn: Callable[[bytes, str], str] | None = None,
    ):
        self.cmd_queue = cmd_queue
        self.host = host
        self.port = int(port)
        self.transcribe_fn = transcribe_fn
        self._lock = threading.Lock()
        self._state = "idle"
        self._current_cmd = ""
        self._history: deque[str] = deque(maxlen=max_history)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def set_status(self, state: str, current_cmd: str = "") -> None:
        with self._lock:
            self._state = state
            self._current_cmd = current_cmd

    def append_log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self._history.appendleft(f"[{ts}] {msg}")

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "current_cmd": self._current_cmd,
                "queue_size": self.cmd_queue.qsize(),
                "history": list(self._history),
            }

    def start(self) -> int:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/" or self.path.startswith("/?"):
                    body = _HTML_PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/status":
                    self._send_json(200, parent.status_snapshot())
                else:
                    self._send_json(404, {"ok": False, "error": "not found"})

            def do_POST(self) -> None:
                if self.path == "/audio":
                    if parent.transcribe_fn is None:
                        self._send_json(501, {"ok": False, "error": "后端未配置语音转写函数"})
                        return
                    length = int(self.headers.get("Content-Length", "0"))
                    audio_bytes = self.rfile.read(max(0, length))
                    raw_ct = self.headers.get("Content-Type", "audio/webm")
                    mime = raw_ct.split(";", 1)[0].strip().lower() or "audio/webm"
                    try:
                        text = parent.transcribe_fn(audio_bytes, mime).strip()
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": str(exc)})
                        return
                    if text:
                        parent.cmd_queue.put(text)
                        parent.append_log(f"语音: {text}")
                        self._send_json(200, {"ok": True, "text": text, "queued": True})
                    else:
                        self._send_json(200, {"ok": True, "text": "", "queued": False})
                    return

                if self.path != "/cmd":
                    self._send_json(404, {"ok": False, "error": "not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(max(0, length)).decode("utf-8", errors="replace").strip()
                cmd = raw
                if raw.startswith("{"):
                    try:
                        cmd = str(json.loads(raw).get("cmd", "")).strip()
                    except json.JSONDecodeError:
                        self._send_json(400, {"ok": False, "error": "invalid json"})
                        return
                if not cmd:
                    self._send_json(400, {"ok": False, "error": "empty cmd"})
                    return
                parent.cmd_queue.put(cmd)
                parent.append_log(f"入队: {cmd}")
                self._send_json(
                    200,
                    {"ok": True, "queued": cmd, "queue_size": parent.cmd_queue.qsize()},
                )

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
