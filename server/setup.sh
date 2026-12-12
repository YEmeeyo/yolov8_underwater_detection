#!/usr/bin/env bash
# ============================================================
# 服务器端一键配置脚本（GPU 服务器上执行）
# 用途：装依赖 + 覆盖自定义模块补丁 + 替换路径，使本地项目可直接训练
# 用法：cd 到项目根目录，执行  bash server/setup.sh
# 前提：已把 data/DUO、src/、yolov8*.pt、server/ 上传到项目根目录
# ============================================================
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo ">>> 项目目录: $PROJ_DIR"

# ---------- 1. 安装 ultralytics（锁定版本，与本地 8.4.228 一致） ----------
echo ">>> [1/5] 安装 ultralytics 8.4.228 ..."
pip install "ultralytics==8.4.228" -i https://mirrors.aliyun.com/pypi/simple/ --quiet

# ---------- 2. 定位 ultralytics 安装路径 ----------
SITE="$(python -c "import ultralytics, os; print(os.path.dirname(ultralytics.__file__))")"
echo ">>> [2/5] ultralytics 安装路径: $SITE"

# ---------- 3. 覆盖自定义模块 + 注册补丁 ----------
echo ">>> [3/5] 覆盖自定义模块与注册补丁 ..."
PATCH="$PROJ_DIR/server/patches/ultralytics"
cp -v "$PATCH/nn/modules/spd.py"       "$SITE/nn/modules/"
cp -v "$PATCH/nn/modules/tracon.py"    "$SITE/nn/modules/"
cp -v "$PATCH/nn/modules/bifpn.py"     "$SITE/nn/modules/"
cp -v "$PATCH/nn/modules/rab.py"       "$SITE/nn/modules/"
cp -v "$PATCH/nn/modules/carafe.py"    "$SITE/nn/modules/"
cp -v "$PATCH/nn/modules/__init__.py"  "$SITE/nn/modules/"
cp -v "$PATCH/nn/tasks.py"             "$SITE/nn/"
cp -v "$PATCH/utils/loss.py"            "$SITE/utils/"

# ---------- 4. 替换 Windows 路径为 Linux 路径 ----------
echo ">>> [4/5] 替换硬编码的 Windows 路径 ..."
sed -i "s#D:/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection#$PROJ_DIR#g" \
    "$PROJ_DIR/data/duo.yaml" \
    "$PROJ_DIR"/src/tools/*.py
echo "    已替换 duo.yaml 与 src/tools/*.py 中的路径 -> $PROJ_DIR"

# ---------- 5. 验证 ----------
echo ">>> [5/5] 验证环境 ..."
python - <<'PY'
import torch
print(f"  torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"  GPU: {p.name} | 显存 {p.total_memory/1e9:.1f}GB")
from ultralytics.nn.modules.spd import SPDConv
from ultralytics.nn.modules.bifpn import BiFPN_Concat
from ultralytics.nn.modules.tracon import TRACON
print("  自定义模块 SPDConv / BiFPN_Concat 导入成功")
print("  自定义模块 TRACON 导入成功")
PY

echo ""
echo "======== 配置完成 ========"
echo "下一步:"
echo "  1) 冒烟测试:  python server/smoke_test.py"
echo "  2) 正式训练:  python src/tools/train_spd_bifpn.py"
