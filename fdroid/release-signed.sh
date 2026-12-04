#!/usr/bin/env bash
# Build the four release APKs exactly as F-Droid does (fdroid build, same recipe) and sign them with
# the WishBoard release key, for the GitHub release that F-Droid compares against (reproducible builds).
#
#   bash release-signed.sh            # run inside WSL; versions/commit come from the recipe
#
# Needs: the fdroid toolchain from fdroid/README.md (~/fdroid-venv, ~/fdtools, ~/fdroiddata),
# and the release keystore. apksigner asks for the keystore password (or set KS_PASS).
#   KS     keystore file          (default ~/keys/wishboard-release.jks)
#   ALIAS  key alias              (default wishboard)
#   OUT    where the signed APKs go (default ~/wishboard-release)
# --alignment-preserved: F-Droid copies this signature onto its own unsigned build; that only works
# if signing leaves the zip layout untouched.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP=de.tomthe.wishboard.german
KS="${KS:-$HOME/keys/wishboard-release.jks}"
ALIAS="${ALIAS:-wishboard}"
OUT="${OUT:-$HOME/wishboard-release}"
T=$HOME/fdtools
[ -f "$KS" ] || { echo "keystore not found: $KS" >&2; exit 1; }

export JAVA_HOME=$T/jdk17 ANDROID_HOME=$T/sdk ANDROID_SDK_ROOT=$T/sdk
export PATH=$T/jdk17/bin:$T/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin
source "$HOME/fdroid-venv/bin/activate"
APKSIGNER=$(ls -d "$ANDROID_HOME"/build-tools/*/apksigner | sort -V | tail -1)

cd "$HOME/fdroiddata"
# fdroid derives SOURCE_DATE_EPOCH from the git time of the metadata file, so it must be committed.
cp "$HERE/$APP.yml" metadata/
git add --sparse metadata/$APP.yml
git diff --cached --quiet || git -c user.name=release -c user.email=release@localhost commit -qm "local: $APP"

VERSION=$(sed -n 's/^CurrentVersion: //p' metadata/$APP.yml)
CODES=$(grep -A1 "versionName: $VERSION\$" metadata/$APP.yml | sed -n 's/.*versionCode: //p')
declare -A ABI=([1]=armeabi-v7a [2]=arm64-v8a [3]=x86 [4]=x86_64)
mkdir -p "$OUT"
rm -f unsigned/${APP}_*.apk
for c in $CODES; do
    fdroid build --no-tarball "$APP:$c"
    a=${ABI[${c: -1}]}
    dst="$OUT/wishboard-german-$VERSION-$a.apk"
    "$APKSIGNER" sign --alignment-preserved --ks "$KS" --ks-key-alias "$ALIAS" ${KS_PASS:+--ks-pass env:KS_PASS} --out "$dst" "unsigned/${APP}_$c.apk"
    "$APKSIGNER" verify "$dst"
    rm -f "$dst.idsig"
done
cd "$OUT"
sha256sum wishboard-german-$VERSION-*.apk
echo "AllowedAPKSigningKeys:"
"$APKSIGNER" verify --print-certs "wishboard-german-$VERSION-arm64-v8a.apk" | sed -n 's/.*SHA-256 digest: //p' | head -1
