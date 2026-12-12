#!/bin/bash
# macOS 上 LightGBM 的动态库依赖 libomp.dylib，pip 安装的包里不带。
# 有 Homebrew 的话：brew install libomp 即可，不需要这个脚本。
# 没有 Homebrew 时：scikit-learn 的包里自带一份 libomp，这个脚本让 LightGBM 去那里找。
# 只改动 .venv 里的文件；重装 lightgbm 之后要再跑一次。
set -euo pipefail
cd "$(dirname "$0")/.."

SP=$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
LIB="$SP/lightgbm/lib/lib_lightgbm.dylib"
OMP_DIR="$SP/sklearn/.dylibs"

[ -f "$LIB" ] || { echo "找不到 $LIB，先 pip install lightgbm"; exit 1; }
[ -f "$OMP_DIR/libomp.dylib" ] || { echo "找不到 $OMP_DIR/libomp.dylib，先 pip install scikit-learn"; exit 1; }

if otool -l "$LIB" | grep -q "$OMP_DIR"; then
    echo "已经处理过了"
else
    install_name_tool -add_rpath "$OMP_DIR" "$LIB"
    codesign --force --sign - "$LIB"      # 改过的库要重新做本地签名，否则 Apple 芯片上加载不了
fi
.venv/bin/python -c "import lightgbm; print('lightgbm', lightgbm.__version__, '可以导入')"
