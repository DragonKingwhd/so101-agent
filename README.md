# SO-101 通用 VLM 识物 + 技能原语 + System 2 自然语言控制框架

无需录制示范数据、无需训练 ACT/VLA。固定底座机械臂直接由：

1. **通用开放词汇 VLM 感知层** (`so101_agent/perception.py`)：默认使用 Gemini `gemini-4-hydrogen`（也支持 Jetson 本地 Ollama/vLLM OpenAI 兼容接口和纯本地 OpenCV 颜色兜底）识别任意物体与容器。
2. **实机验证技能原语库** (`so101_agent/skills.py`)：封装全部经真实 SO-101 验证的标定参数（`cmd_xy` 积分阻尼腕部视觉伺服、90° 最短平行对边 `wrist_roll` 旋转、自适应轻柔夹持、`g_hold` 保持抬升、高空避障投递与差分入盒校验）。
3. **System 2 自然语言写脚本执行层** (`so101_agent/planner.py`)：把你的中文/英文指令直接编译为只调用 `skills.*` 的 Python 脚本，经 **AST 白名单沙箱** 校验后再安全执行。

## 目录结构

- `cli.py`：交互式中文 REPL / 单次指令 / `--dry-run` 入口
- `config/robot_config.yaml`：跨平台串口、双摄、VLM 后端与全部实机标定参数
- `config/my_follower.json`：已同步的从臂标定文件（Jetson 免重复校准）
- `assets/so101/`：自包含 URDF 与 STL 网格（无外部路径依赖）
- `so101_agent/hardware.py`：跨 macOS / Linux 自动串口与双摄录屏管理
- `so101_agent/perception.py`：VLM + 本地毫秒级 Lab/OpenCV 跟踪
- `so101_agent/geometry3d.py`：真实 3D 中空料盒包络、四壁碰撞检测、透视 3D 线框 HUD 与轻量物体 3D 尺寸/顶高估计（`size_m` / `top_z_m`）
- `so101_agent/harness.py`：Robota-Harness 风格多轮闭环原生工具调用执行器（`--agent-loop`）
- `so101_agent/voice.py`：自适应 VAD、人声频带门限与结构化防幻觉 Gemini 语音转写
- `so101_agent/server.py`：持续监听 Web/HTTP 控制台（支持录音转写与快捷指令）
- `so101_agent/skills.py`：安全抓取（含盒内防撞/防过载与 IK 可达性预检）、放置、摞放/摞塔、轻推、扫描与 `logs/episodes.jsonl` 轨迹沉淀
- `so101_agent/planner.py`：自然语言 -> 安全 Python 脚本 + AST 沙箱
- `scripts/discover_hardware.py`：串口和双摄探测工具
- `scripts/setup_jetson.sh`：Jetson Orin Nano Super 一键安装脚本

## 在 Mac 上直接运行

```bash
conda activate so101
cd so101_agent

# 交互式自然语言控制（默认极速直接执行；加 --confirm 手动确认，-v 查看详情）
python cli.py

# Robota-Harness 多轮闭环原生工具调用模式（每步看图→调原语→校验→恢复，记录 logs/episodes.jsonl）
python cli.py --agent-loop

# 本机麦克风持续语音监听（嘈杂环境可加唤醒词与提高阈值）
python cli.py --voice
python cli.py --voice --wake-word 小臂 --voice-thresh 0.030

# Web/HTTP 持续监听控制台（默认端口 8765）
python cli.py --listen

# 单次指令
python cli.py --cmd "把橙色方块和白色方块放进灰色盒子里"
```

## 部署到 Jetson Orin Nano Super（3 步独立运行）

1. **克隆或拷贝到 Jetson**（推荐直接 `git clone`）：
   ```bash
   git clone https://github.com/DragonKingwhd/so101-agent.git
   ```
   或从本机同步：
   ```bash
   rsync -avz --exclude logs ./so101_agent/ <jetson_user>@<jetson_ip>:~/so101_agent/
   ```

2. **插上 SO-101 从臂 USB + 双 USB 摄像头，在 Jetson 上运行一键脚本**：
   ```bash
   cd ~/so101_agent
   bash scripts/setup_jetson.sh
   ```
   如需核对哪路是俯视/腕部摄像头，可查看 `logs/probes/cam_probe_*.jpg` 后执行：
   ```bash
   source .venv/bin/activate
   python scripts/discover_hardware.py --write-config --overhead 0 --wrist 1
   ```

3. **启动（二选一）**：
   - **云端 Gemini（推荐，延迟低、不占 Jetson 显存）**：
     ```bash
     source .venv/bin/activate
     export GEMINI_API_KEY="你的_GEMINI_API_KEY"
     python cli.py
     ```
   - **100% 离线本地 VLM（Ollama on Jetson Orin Nano Super 8GB）**：
     ```bash
     curl -fsSL https://ollama.com/install.sh | sh
     ollama pull qwen2.5vl:3b   # 或 qwen2.5vl:7b（4bit 约占 5GB）
     source .venv/bin/activate
     python cli.py --backend openai_compat
     ```
   - **纯本地 OpenCV 兜底（无网、无 VLM，仅红/橙/白方块）**：
     ```bash
     python cli.py --backend opencv --cmd "把桌上的方块全放到灰色盒子里"
     ```

> 安全提示：任何时候按 `Ctrl+C` 或发生运动卡阻，机械臂都会先竖直抬离桌面，再经安全过渡位平滑折回待机位并断开力矩。
