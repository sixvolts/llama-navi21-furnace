#!/bin/bash
# Download the model and both drafters (about 20 GB) into $MODELS.
#
#   deploy/scripts/download-models.sh
#
# Environment:
#   MODELS    target directory                (default: ~/models)
#   HF_REPO   Hugging Face repo with the files (default: SixVolts/Swift-1.5-Qwen3.8-27B-GGUF)
#   HF_TOKEN  access token, if the repo is gated
set -euo pipefail

MODELS=${MODELS:-$HOME/models}
HF_REPO=${HF_REPO:-SixVolts/Swift-1.5-Qwen3.8-27B-GGUF}
FILES=(
  Swift-1.5-Qwen3.8-27B-Q4_K_XL-noIQ.gguf         # the model, 16.2 GiB
  dflash-Qwen3.8-27B-Q4_0-d2t64k-swift15xl.gguf   # DFlash2 drafter, 1.3 GiB
  mtp-Qwen3.8-27B-d2t64k-swift15xl.gguf           # MTP drafter, 1.0 GiB
)

mkdir -p "$MODELS"
cd "$MODELS"
curl_auth() {
  if [ -n "${HF_TOKEN:-}" ]; then
    curl "$@" -K <(printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN")
  else
    curl "$@"
  fi
}
check_hash() {
  local target=$1
  local key=$2
  local expected
  expected=$(awk -v f="$key" '$2 == f || $2 == ("*" f) { print $1; exit }' SHA256SUMS)
  [ -n "$expected" ] && printf '%s  %s\n' "$expected" "$target" | sha256sum -c --status -
}

echo "== SHA256SUMS"
curl_auth -fL -o SHA256SUMS.part "https://huggingface.co/$HF_REPO/resolve/main/SHA256SUMS"
mv SHA256SUMS.part SHA256SUMS

for f in "${FILES[@]}"; do
  if [ -f "$f" ]; then
    if check_hash "$f" "$f"; then
      echo "have $f"
      continue
    fi
    echo "== $f (checksum mismatch, resuming)"
    mv "$f" "$f.part"
  fi
  if [ -f "$f.part" ] && check_hash "$f.part" "$f"; then
    echo "== $f (completed .part verified)"
    mv "$f.part" "$f"
    continue
  fi
  echo "== $f"
  # -C - resumes an interrupted .part download; fall back to a fresh download on HTTP 416 / corrupt .part
  if ! curl_auth -fL -C - -o "$f.part" "https://huggingface.co/$HF_REPO/resolve/main/$f"; then
    rm -f "$f.part"
    curl_auth -fL -o "$f.part" "https://huggingface.co/$HF_REPO/resolve/main/$f"
  fi
  mv "$f.part" "$f"
done
sha256sum -c SHA256SUMS
