#!/usr/bin/env bash
# convert.sh: downloads the original weights (pinned, checksummed) and writes models/fijery.gguf,
# plus reference outputs from ONNX Runtime / LiteRT in models/ref for `fijery verifie`. Python packages go to .venv.
set -euo pipefail
cd "$(dirname "$0")/.."
S=models/sources H=https://huggingface.co; mkdir -p "$S"
get() {
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --status; then return; fi
  curl -sSLf --retry 3 -o "$2" "$1"; echo "$3  $2" | sha256sum -c --quiet
}
get $H/edgetools/u2netp/resolve/25dee37ab19c5b6ad64ba6578eba63f1ae07720c/u2netp.onnx "$S/u2netp.onnx" 309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8
get $H/Xenova/modnet/resolve/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx "$S/modnet.onnx" 07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9
get https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite "$S/efficientdet_lite0.tflite" 40338edf5ec70d43e318b0a716a84d4564cd1802759a7a07170c7e43796dbf58
get https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/sinet/releases/v0.70.0/sinet-onnx-float.zip "$S/sinet.zip" 8ca076085539d14e0a07d6f86e22ea56d120875685afc05cf955525f2d9cf36c
[ -f "$S/sinet/sinet.onnx" ] || { python3 -I -m zipfile -e "$S/sinet.zip" "$S/z"; mkdir -p "$S/sinet"; mv "$S"/z/*/sinet_onnx/* "$S/sinet/"; }
get https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg "$S/chien.jpg" f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a
[ -x .venv/bin/pip ] || { python3 -m venv --without-pip .venv; curl -sSLf https://bootstrap.pypa.io/get-pip.py | .venv/bin/python - -q; }
.venv/bin/pip install -q ai-edge-litert==2.5.0 numpy==2.5.5 onnx==1.24.0 onnxruntime==1.32.0 pillow==13.0.0 tflite==2.18.0
.venv/bin/python -B scripts/convert.py "$S" models/fijery.gguf --ref models/ref "$S/chien.jpg"
.venv/bin/python -c "import sys; from PIL import Image; Image.open(sys.argv[1]).convert('RGB').save(sys.argv[2])" "$S/chien.jpg" models/dog.ppm
