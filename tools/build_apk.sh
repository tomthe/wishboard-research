#!/usr/bin/env bash
# Build the WishBoard app (debug APK of the German edition) without admin rights or an emulator.
#
#   tools/build_apk.sh                                 # gradlew assembleGermanDebug, then copy the APK to apk/
#   tools/build_apk.sh :app:compileGermanDebugKotlin   # any other gradle task(s): just run them
#
# Gradle task names include the edition (product flavor): assembleGermanRelease, testGermanDebugUnitTest, ...
#
# Paths (app checkout, JDK, Android SDK, Rust, Gradle home) come from tools/local.env; copy
# tools/local.env.example to start. The variables only apply to this script's processes.
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$PROJECT/tools/local.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$PROJECT/tools/local.env"
    set +a
fi
: "${BUILD_TREE:?set BUILD_TREE (checkout of the wishboard app) in tools/local.env}"
export ANDROID_SDK_ROOT="${ANDROID_HOME:-}"
if [ -n "${EXTRA_PATH:-}" ]; then export PATH="$EXTRA_PATH:$PATH"; fi

cd "$BUILD_TREE"
if [ $# -gt 0 ]; then
    exec ./gradlew --no-daemon --console=plain "$@"
fi
./gradlew --no-daemon --console=plain assembleGermanDebug
APK=app/build/outputs/apk/german/debug/app-german-debug.apk
VER=$(grep '^projectVersionName=' gradle.properties | cut -d= -f2)
OUT="$PROJECT/apk/wishboard-german-$VER-debug.apk"
mkdir -p "$PROJECT/apk"
cp "$APK" "$OUT"
ls -la "$OUT"
