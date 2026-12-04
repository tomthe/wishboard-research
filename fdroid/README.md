# F-Droid recipe for WishBoard-German

`de.tomthe.wishboard.german.yml` goes into fdroiddata as `metadata/de.tomthe.wishboard.german.yml`.
fdroiddata's CI runs `fdroid rewritemeta`, which removes comments, so notes about the recipe live here.

- Based on FlorisBoard's recipe (`metadata/dev.patrickgold.florisboard.yml`, build 0.5.2), adapted to
  v0.6.0-alpha02's toolchain (`gradle/tools.versions.toml`: NDK 26.1.10909125 = r26b, CMake 4.0.2,
  Rust 1.83.0) and to the model download.
- Release tags in the app repo are `german-v<version>` (`german-v0.1.0`, `german-v0.1.1`; only the newest goes into the first submission), because the repo also
  holds FlorisBoard's own `v0.x` tags; `UpdateCheckMode` only looks at `german-v` tags. The build entry
  pins the tag's commit hash, as fdroiddata prefers.
- One APK per ABI, as F-Droid recommends: each build block passes `gradleprops: targetAbi=<abi>`, which
  builds only that ABI (app and native library) and sets versionCode = 10 * projectVersionCode + digit
  (armeabi-v7a 1, arm64-v8a 2, x86 3, x86_64 4); `VercodeOperation` does the same for auto-updates. Each
  APK carries ONNX Runtime for its own ABI. Native libraries are stored compressed.
- Changelogs: F-Droid shows `changelogs/<CurrentVersionCode>.txt`, i.e. the x86_64 code (10 * code + 4),
  e.g. `54.txt` for 0.1.4.
- CI build server: `sudo` installs `gcc libc6-dev`, because Rust build scripts (proc-macro2, thiserror)
  need a host C compiler and the buildserver installs without recommended packages.
- Reproducible builds (since 0.1.4): F-Droid builds from source, copies the developer's signature from
  the GitHub release APK (`binary:` per build block) onto its own build and publishes it only if that
  verifies; `AllowedAPKSigningKeys` pins the release certificate. Two things make the build reproducible:
  `lib/native/src/main/rust/CMakeLists.txt` remaps the cargo home and repo root in Rust paths
  (`--remap-path-prefix`), and `release-signed.sh` signs with `apksigner --alignment-preserved`.
  Checked 2026-12-04: two `fdroid build`s with different HOME and checkout path give the same APK, and
  `common.verify_apks` accepts a signed APK against the other build.
- Releasing: bump `projectVersionCode`/`projectVersionName`, add `changelogs/<10*code+4>.txt`, commit,
  update the recipe (versions, commit), run `bash release-signed.sh` in WSL, tag `german-v<version>`,
  upload the four `wishboard-german-<version>-<abi>.apk` to the GitHub release of that tag.
- The prebuild step `fetch-model.sh` downloads the decoder model bundle named in `model.properties`
  (a release asset of wishboard-research) and checks its SHA-256.
- Review questions to expect: (a) the model download during the build; if refused, commit the model zip
  to the app repo or a separate repo used as a srclib; (b) onnxruntime-android, a prebuilt AAR with
  native libraries from Maven Central (MIT).
- Training data (see MODEL_CARD.md): Leipzig download corpora are CC BY, Tatoeba CC BY 2.0 FR, FUTO MIT.
  OpenSubtitles (LM only) has no clear licence: say so in the merge request; if F-Droid insists, retrain
  the LM without it.
- `scanignore` covers the downloaded model folder: the scanner flags `lexicon.bin` as a binary. Explain
  in the merge request what the files are and how they are made; an alternative that reviewers may
  prefer is building `lexicon.bin` from a text word list during the build.

Local test (Linux, fdroidserver): copy the yml into `metadata/` of an fdroiddata checkout, then
`fdroid lint de.tomthe.wishboard.german`, `fdroid rewritemeta de.tomthe.wishboard.german` (must not
change the file) and `fdroid build -v -l de.tomthe.wishboard.german`.
