#!/bin/bash
# Cross-compile script - run inside a BSTOS SDK shell (cross toolchain on PATH after sourcing environment-setup)
set -e

BUILD_DIR=build

if [ "$#" -ne 1 ] || { [ "$1" != "a1000" ] && [ "$1" != "c1200" ]; }; then
    echo "Usage: $0 <a1000|c1200>" >&2
    exit 1
fi

TARGET_SUFFIX=$1
TARGET_NAME="lightglue-${TARGET_SUFFIX}"

# Stale caches cause odd errors after environment changes; always reconfigure from scratch
rm -rf ${BUILD_DIR}

cmake -B ${BUILD_DIR} -DCMAKE_BUILD_TYPE=Release -DLIGHTGLUE_TARGET_SUFFIX=${TARGET_SUFFIX}
cmake --build ${BUILD_DIR} --target ${TARGET_NAME} -j$(nproc)

echo ""
echo "build done: ${BUILD_DIR}/${TARGET_NAME} -> ../prebuild/${TARGET_NAME}"
echo "板端部署和运行示例:"
echo "  scp -r ../prebuild <user>@<board>:<board_workdir>/"
echo "  ssh <user>@<board> 'cd <board_workdir>/prebuild && ./run_demo.sh <a1000|c1200>'"