#!/usr/bin/env sh
# Downloads VoxNexus-ASR-en-24M-v1 (int8 ONNX) into ./model and checks the checksums.
#
# The repo is gated: first log in at huggingface.co, open
# https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1 and accept the license,
# then create a Read token (Settings > Access Tokens).
#
# Usage: HF_TOKEN=hf_xxx ./download_model.sh [dest_dir]
set -eu
: "${HF_TOKEN:?Set HF_TOKEN to a Hugging Face read token}"
DEST="${1:-./model}"
REPO="voxnexusai/VoxNexus-ASR-en-24M-v1"
BASE="https://huggingface.co/$REPO/resolve/main/int8"

mkdir -p "$DEST"
for f in encoder.onnx decoder.onnx joiner.onnx tokens.txt SHA256SUMS; do
  echo "Downloading $f"
  curl -fL --retry 3 -H "Authorization: Bearer $HF_TOKEN" -o "$DEST/$f" "$BASE/$f"
done
(cd "$DEST" && sha256sum -c SHA256SUMS)
echo "Model ready in $DEST"
