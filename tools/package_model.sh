#!/usr/bin/env bash
# Bundle an export folder as a release asset: dist/wishboard-model-<name>.zip with the model licence.
#
#   tools/package_model.sh export/neural_v4s v4s
#
# Upload it as a release of the research repository, e.g. with gh:
#   gh release create model-v4s dist/wishboard-model-v4s.zip -R tomthe/wishboard-research --title "Model v4s" --notes "..."
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${1:?export folder}"
NAME="${2:?model name, e.g. v4s}"
OUT="$PROJECT/dist/wishboard-model-$NAME.zip"
mkdir -p "$PROJECT/dist"
TMP="$(mktemp -d)"
cp "$SRC/encoder.onnx" "$SRC/lm.onnx" "$SRC/lexicon.bin" "$SRC/tokenizer.txt" "$SRC/golden.json" "$TMP/"
cp "$PROJECT/LICENSE-MODEL" "$TMP/LICENSE"
cp "$PROJECT/MODEL_CARD.md" "$TMP/MODEL_CARD.md"
PY="$PROJECT/.venv/Scripts/python.exe"; [ -x "$PY" ] || PY=python
OUTP="$(cygpath -w "$OUT" 2>/dev/null || echo "$OUT")"   # Windows Python needs a Windows path
(cd "$TMP" && rm -f "$OUT" && "$PY" -c "import sys, zipfile; z = zipfile.ZipFile(sys.argv[1], 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in sys.argv[2:]]" "$OUTP" encoder.onnx lm.onnx lexicon.bin tokenizer.txt golden.json LICENSE MODEL_CARD.md)
ls -la "$OUT"
