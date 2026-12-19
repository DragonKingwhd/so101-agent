#!/usr/bin/env bash
# Jetson Orin Nano Super (JetPack 6 / Ubuntu 22.04/24.04 ARM64) 一键部署脚本
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv"
FOLLOWER_SERIAL="5B79083043"

echo "=== [1/5] 配置串口与摄像头权限 (dialout / video + udev 规则) ==="
if command -v sudo >/dev/null 2>&1; then
  sudo usermod -aG dialout,video "${USER}" || true
  UDEV_RULE="/etc/udev/rules.d/99-so101.rules"
  echo "SUBSYSTEM==\"tty\", ATTRS{serial}==\"${FOLLOWER_SERIAL}*\", MODE=\"0666\", SYMLINK+=\"so101_follower\"" | sudo tee "${UDEV_RULE}" >/dev/null
  sudo udevadm control --reload-rules || true
  sudo udevadm trigger || true
  echo "已写入 udev 规则: ${UDEV_RULE} -> /dev/so101_follower"
fi

echo "=== [2/5] 安装系统依赖 (python3-venv / libgl / v4l-utils) ==="
if command -v apt-get >/dev/null 2>&1 && command -v sudo >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y python3-venv python3-pip v4l-utils libglib2.0-0 libgomp1 libportaudio2
fi

echo "=== [3/5] 创建独立 Python 虚拟环境并安装依赖 ==="
if [ ! -d "${VENV_DIR}" ]; then
  python3 -m venv "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel setuptools
pip install -r "${PROJECT_DIR}/requirements.txt"

echo "=== [4/5] 同步 SO-101 从臂标定文件到 LeRobot 缓存 ==="
CAL_DST="${HOME}/.cache/huggingface/lerobot/calibration/robots/so_follower"
mkdir -p "${CAL_DST}"
if [ -f "${PROJECT_DIR}/config/my_follower.json" ]; then
  cp "${PROJECT_DIR}/config/my_follower.json" "${CAL_DST}/my_follower.json"
  echo "已同步标定文件 -> ${CAL_DST}/my_follower.json"
fi

echo "=== [5/5] 探测硬件 ==="
python "${PROJECT_DIR}/scripts/discover_hardware.py" || true

cat <<EOF

🎉 Jetson Orin Nano Super 部署完成！

常用启动方式：
  1) 云端 Gemini（推荐，零本地显存占用，速度最快）:
     source "${VENV_DIR}/bin/activate"
     export GEMINI_API_KEY="你的密钥"
     python "${PROJECT_DIR}/cli.py"

  2) 100% 离线本地 VLM（Jetson Orin Nano Super 8GB 跑 Ollama）:
     # 另开终端安装并拉取轻量多模态模型:
     #   curl -fsSL https://ollama.com/install.sh | sh
     #   ollama pull qwen2.5vl:3b   # 或 qwen2.5vl:7b（4bit 量化约占 5GB）
     python "${PROJECT_DIR}/cli.py" --backend openai_compat

  3) 纯本地 OpenCV 颜色快速兜底（无网、无 VLM，仅红/橙/白方块）:
     python "${PROJECT_DIR}/cli.py" --backend opencv --cmd "把桌上的方块全放到盒子里"

提示：如刚把用户加入 dialout/video 组，请先重新登录一次终端再运行。
EOF
