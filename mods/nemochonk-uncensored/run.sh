#!/bin/bash
set -euo pipefail

PREFIX="[nemochonk-uncensored]"
HF=/root/.cache/huggingface
OUT="$HF/local/NemoChonk-Nano-95B-A7B-Uncensored"
SRC_REPO="$HF/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
SRC_REV=001e8a39c5a0559a4da5683056bcc5547f0a2a18
EDIT_URL=https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/5d76e142d95f82a763bc73134d9d50433f36d609/abliteration_edit.safetensors
HERE="$(cd "$(dirname "$0")" && pwd)"

if [ -f "$OUT/.complete" ]; then
    echo "$PREFIX $OUT is ready"
    exit 0
fi

SRC="$SRC_REPO/snapshots/$SRC_REV"
if [ ! -f "$SRC/consolidated.safetensors.index.json" ]; then
    echo "$PREFIX Mistral's checkpoint at revision $SRC_REV not found; run the recipe with --setup" >&2
    exit 1
fi

cd "$HERE"
TMP="$OUT.partial"
rm -rf "$TMP"
mkdir -p "$TMP"
echo "$PREFIX Downloading the 1 MB edit file"
python3 - "$EDIT_URL" "$TMP/abliteration_edit.safetensors" <<'PY'
import sys, urllib.request
urllib.request.urlretrieve(sys.argv[1], sys.argv[2])
PY
(cd "$TMP" && grep ' abliteration_edit.safetensors$' "$HERE/checksums.sha256" | sha256sum -c --quiet) || {
    echo "$PREFIX Edit file checksum mismatch" >&2; exit 1; }

echo "$PREFIX Applying the edit to $SRC (about a minute)"
python3 -I "$HERE/apply_edit.py" "$SRC" "$TMP/abliteration_edit.safetensors" "$TMP"
cp "$SRC/LICENSE.md" "$TMP/" 2>/dev/null || true
rm "$TMP/abliteration_edit.safetensors"

echo "$PREFIX Checking against OpenUncensored's published files"
if (cd "$TMP" && grep -v ' abliteration_edit.safetensors$' "$HERE/checksums.sha256" | sha256sum -c --quiet); then
    echo "$PREFIX Bit-identical to OpenUncensored's release"
else
    echo "$PREFIX Warning: output differs from OpenUncensored's release (BF16 last-bit rounding can vary by CPU)" >&2
fi

rm -rf "$OUT"
mv "$TMP" "$OUT"
touch "$OUT/.complete"
chown -R --reference="$HF/local" "$OUT" 2>/dev/null || chown -R --reference="$HF" "$OUT" 2>/dev/null || true
echo "$PREFIX Wrote $OUT"
