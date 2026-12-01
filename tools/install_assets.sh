#!/usr/bin/env bash
# Put the decoder model files into the app checkout (they are not in git), for the German edition.
#
#   tools/install_assets.sh export/neural_v4s            # an export folder (scripts/export_neural.py)
#   tools/install_assets.sh dist/wishboard-model-v4s.zip # a model bundle (tools/package_model.sh / a release)
#   tools/install_assets.sh --release model-v4s          # download that release's bundle with gh
#
# The app checkout is BUILD_TREE from tools/local.env (or the environment), or a second argument.
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$PROJECT/tools/local.env" ]; then set -a; . "$PROJECT/tools/local.env"; set +a; fi

if [ "${1:-}" = "--release" ]; then
    TAG="${2:?release tag, e.g. model-v4s}"
    TREE="${3:-${BUILD_TREE:?set BUILD_TREE in tools/local.env}}"
    TMP="$(mktemp -d)"
    REPO="${MODEL_REPO:-tomthe/wishboard-research}"
    if command -v gh >/dev/null; then
        gh release download "$TAG" -R "$REPO" -p 'wishboard-model-*.zip' -D "$TMP"
    else
        # without gh: works once the repository is public (release assets are then downloadable anonymously)
        curl -fsSL -o "$TMP/wishboard-model-${TAG#model-}.zip" \
            "https://github.com/$REPO/releases/download/$TAG/wishboard-model-${TAG#model-}.zip"
    fi
    SRC="$(ls "$TMP"/wishboard-model-*.zip)"
else
    SRC="${1:?export folder or model zip}"
    TREE="${2:-${BUILD_TREE:?set BUILD_TREE in tools/local.env}}"
fi

if [ -f "$SRC" ]; then
    DIR="$(mktemp -d)"
    unzip -q "$SRC" -d "$DIR"
    SRC="$DIR"
fi
ASSETS="$TREE/app/src/german/assets/swipe_neural"   # the German edition bundles the model
TESTRES="$TREE/app/src/test/resources/swipe_neural"
mkdir -p "$ASSETS" "$TESTRES"
cp "$SRC/encoder.onnx" "$SRC/lm.onnx" "$SRC/lexicon.bin" "$SRC/tokenizer.txt" "$ASSETS/"
cp "$SRC/golden.json" "$TESTRES/"
ls -la "$ASSETS" "$TESTRES"
