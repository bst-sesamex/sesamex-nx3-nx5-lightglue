#!/bin/sh

set -e

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

detect_platform() {
    sysinfo=""
    for p in \
        /proc/device-tree/compatible \
        /proc/device-tree/model \
        /sys/firmware/devicetree/base/compatible \
        /sys/firmware/devicetree/base/model \
        /etc/os-release; do
        if [ -r "$p" ]; then
            sysinfo="$sysinfo $(tr '\000' ' ' < "$p" 2>/dev/null || true)"
        fi
    done
    sysinfo="$sysinfo $(uname -a 2>/dev/null || true)"
    sysinfo_lc=$(printf '%s' "$sysinfo" | tr '[:upper:]' '[:lower:]')
    case "$sysinfo_lc" in
        *a1000*) echo "a1000" ;;
        *c1200*) echo "c1200" ;;
        *) echo "c1200" ;;
    esac
}

PLATFORM=""
if [ "$#" -ge 1 ]; then
    case "$1" in
        c1200|-C1200|-c1200)
            PLATFORM="c1200"
            shift
            ;;
        a1000|-A1000|-a1000)
            PLATFORM="a1000"
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [c1200|a1000|-C1200|-A1000] [lightglue args...]" >&2
            exit 0
            ;;
        --*)
            PLATFORM=$(detect_platform)
            ;;
        *)
            echo "Usage: $0 [c1200|a1000|-C1200|-A1000] [lightglue args...]" >&2
            exit 1
            ;;
    esac
else
    PLATFORM=$(detect_platform)
fi

TARGET=""
for cand in \
    "$SCRIPT_DIR/lightglue-$PLATFORM" \
    "$SCRIPT_DIR/../prebuild/lightglue-$PLATFORM" \
    "$SCRIPT_DIR/build/lightglue-$PLATFORM"; do
    if [ -x "$cand" ]; then
        TARGET="$cand"
        break
    fi
done
if [ -z "$TARGET" ]; then
    echo "lightglue-$PLATFORM not found in $SCRIPT_DIR, ../prebuild, or ./build" >&2
    exit 1
fi

MODEL=""
for cand in \
    "$SCRIPT_DIR/lightglue-$PLATFORM/lightglue_scores_opt_kpts_512_0_3_$PLATFORM.meta" \
    "$SCRIPT_DIR/../../model/$PLATFORM/lightglue-$PLATFORM/lightglue_scores_opt_kpts_512_0_3_$PLATFORM.meta"; do
    if [ -f "$cand" ]; then
        MODEL="$cand"
        break
    fi
done
if [ -z "$MODEL" ]; then
    echo "Model meta for $PLATFORM not found" >&2
    exit 1
fi

DATA_DIR=""
if [ -f "$SCRIPT_DIR/features/feat0.bin" ]; then
    DATA_DIR="$SCRIPT_DIR/features"
elif [ -f "$SCRIPT_DIR/../../test_data/feat0.bin" ]; then
    DATA_DIR="$SCRIPT_DIR/../../test_data"
fi

if [ -n "$DATA_DIR" ]; then
    exec "$TARGET" \
        --model "$MODEL" \
        --feat0 "$DATA_DIR/feat0.bin" \
        --feat1 "$DATA_DIR/feat1.bin" \
        --img0 "$DATA_DIR/image0_prepared.png" \
        --img1 "$DATA_DIR/image1_prepared.png" \
        --result-dir "result-$PLATFORM" \
        "$@"
else
    exec "$TARGET" --model "$MODEL" --result-dir "result-$PLATFORM" "$@"
fi
