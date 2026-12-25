#!/bin/sh
# Run the C++ demo on the repository test image with the n-variant package.
# Executed from runtime/cpp on the board after build.sh. The chip defaults to
# a2000l (the only chip in this repository); other packages in model/a2000l/
# can be run by editing VARIANT below.
set -e
CHIP="${1:-a2000l}"
APP="./build/yolov10_demo"
MODEL_ROOT="../../model/$CHIP"
VARIANT="yolov10n"
IMAGE="../../test_data/bus.jpg"
echo "[Info] Chip: $CHIP  model root: $MODEL_ROOT"
mkdir -p ./output
echo "============== Running $VARIANT =============="
"$APP" -i "$IMAGE" -m "$MODEL_ROOT/$VARIANT" -o "./output/${VARIANT}_inferresult.jpg"
echo "[Info] output in ./output/"
