# Wishboard research pipeline

This is a Android keyboard app, a fork of [FlorisBoard](https://github.com/florisboard/florisboard), but with better glide-typing (or swipe typing or "wischen" in German) support for German. I couldn't find a good open-source glide-typing keyboard for Android, so I told Claude to create one for me. I provided several hundred human "swipes" and we also used the Futo  [Dataset](https://swipe.futo.tech/). (BTW: Futo is also a great keyboard, but ther German swiping is abysmal). Then we simulated a few million synthetic swipes of the 200 000 most common German words and trained a small language model. We also added support for compound words, which most keyboards lack.
The result is a really good! 

I might add other languages in the future.

This repository contains the data creation and model training code. The [other repository](https://github.com/tomthe/wishboard) contains the actual app.

Disclaimer: The code written on top of FlorisBoard is mostly AI-written!


# AI-readme

A German-first swipe ("glide") decoder for Android, built into Wishboard, a fork of
[FlorisBoard](https://github.com/florisboard/florisboard). It covers the whole path: collecting
swipes, simulating more of them, training the models, exporting them to ONNX, and running them in
the keyboard app.

```
 touch points ──► encoder (CNN + BiGRU, CTC) ──► per-frame key probabilities [T × 27]
                                                        │
                    lexicon trie (300k cased words) ──► CTC beam search (+ compound building)
                                                        │  shortlist of ~24 words, each also capitalised
            text before cursor ──► small transformer LM ──► rescoring: ctc + 0.8 · LM
                                                        ▼
                                          committed word + alternatives in the bar
```

There are two halves, in two git repositories (both private for now):

| Half | Repository | Language |
|---|---|---|
| Research pipeline: data, simulators, training, evaluation, export | **wishboard-research** (this one: `swipedec/`, `scripts/`, `tools/`) | Python (PyTorch, polars), bash |
| On-phone decoder, suggestions, swipe collector, usage log | **wishboard** (FlorisBoard v0.6.0-alpha02 + our commits, branch `wishboard`, remote `upstream` = FlorisBoard) | Kotlin, ONNX Runtime |

The model files are in neither repository: they are attached to releases of this repository
(`model-<name>`, a zip made by `tools/package_model.sh`) and installed into the app checkout with
`tools/install_assets.sh`. Machine-specific paths (app checkout, toolchain) go into `tools/local.env`
(copy `tools/local.env.example`). Python dependencies: `requirements.txt`.

Licences: code Apache-2.0 like FlorisBoard (`LICENSE`, `NOTICE`); model files MIT (`LICENSE-MODEL`,
training data listed in `MODEL_CARD.md`). Downloaded datasets, collected swipes and usage logs stay
out of git (`.gitignore`).

---

## Core ideas (read these first)

- **Key units.** All geometry is in key units: x ∈ [0, 10] key widths, y ∈ [0, 3] rows, on an
  ideal grid (`swipedec/layouts.py:key_centres`). Pixel traces are mapped onto it using the key
  rectangles the app logs, so screen size and keyboard height don't matter.
- **Key slots, not letters.** The encoder predicts 26 *slots* (plus a CTC blank, id 0), named after
  the QWERTY letter on that physical key. QWERTZ only relabels keys (y↔z), so it is a lookup table
  (`LAYOUT_RELABEL`) and needs no retraining.
- **Folding.** A word becomes the keys a finger visits: ä→a, ö→o, ü→u, ß→s, accents and
  apostrophes dropped, back-to-back repeats merged ("Schifffahrt" → s-c-h-i-f-a-h-r-t). See
  `layouts.fold` and `layouts.key_sequence`. Words sharing a key sequence (schon/schön) share one trie
  node. The frequency prior and the LM pick between them.
- **Too little real German data.** The models are trained mostly on real *English* swipes (FUTO
  dataset) plus *simulated* German swipes. `geo_relabel` mirrors and shifts real swipes so the encoder
  learns geometry instead of English spelling.
- **Python is the reference, Kotlin is a port.** Every stage of the Kotlin decoder is checked against
  the Python pipeline through `golden.json` (see [Parity](#pythonkotlin-parity-change-both-sides)).

---

## Directory map

```
swipedec/            Python library (the reference implementation)
  layouts.py           key grid, folding, word → key-slot sequence, QWERTZ relabel
  model.py             SwipeSet (data on GPU), featurize, augment, geo_relabel, Encoder, greedy decode
  lexicon.py           trie over key sequences + CTC prefix beam search, compound building
  lm.py                small causal transformer LM + WordScorer (log P(word | context), incl. word end)
  simulator.py         trace simulator v1: stitch real key-to-key "legs" (LegLibrary)
  simulator2.py        trace simulator v2: longest real multi-leg pieces, cross-faded (ChunkLibrary)
  flowgen.py           trace simulator v3: flow-matching generative model (FlowGen)
  gpuwait.py           shared-GPU helpers: wait for memory, retry on OOM, retry on network-drive I/O errors

scripts/             one script per pipeline step (usage line in each docstring)
tools/               bash: APK build, asset install, overnight experiment queues
data/                inputs and intermediates (large, not versioned)
runs/                training runs and evaluation outputs, one folder per experiment
export/              on-phone model bundles (neural_v0, v1, v1s, v2s, c1)
apk/                 built APKs
.venv/               Python environment (Python 3.14)
```

### `data/`

| Path | Contents | Made by |
|---|---|---|
| `raw/futo-swipe/` | FUTO swipe dataset (JSONL, mostly English, some German) | download |
| `raw/leipzig`, `raw/opensubtitles`, `raw/tatoeba` | German text corpora | download |
| `own collection/` | the user's swipes from the Swipe Collector app (`swipes-*.jsonl`) | phone |
| `proc/s1_{train,dev,test}` | real FUTO swipes, mostly English; `s1_train_A/B` = split by word parity (for testing simulators on unseen words) | `prep_futo.py` |
| `proc/s5_de`, `proc/s5_en` | real FUTO **German** swipes: the main German benchmark (2,605 swipes) | `prep_futo.py` |
| `proc/own` | the own collection, same format | `prep_own.py` |
| `usage logs/` (suggested) | usage logs shared from phones (`usage-*.jsonl.gz`), see [Usage log](#usage-log-learning-from-normal-typing) | phone |
| `proc/usage`, `proc/usage_all.parquet` | labelled swipes from the usage logs; `_all` = every swipe with status, label and decoder rank | `prep_usage.py` |
| `proc/sim_de_{iv,oov}`, `proc/sim543_{iv,oov}` | simulated sentence tests: in-lexicon words / words missing from the lexicon (compounds) | `synth_sentences.py` |
| `sim/legs_s1_train.npz` | leg library for simulators v1/v2 | `build_leg_library.py` |
| `sim/de_v1*_N`, `sim/de_v2_N` | ~1M simulated German swipes each, sharded (v1 = legs, v2 = chunks) | `synth_dataset.py` |
| `sim/de_flow` | 1M German swipes from the generative simulator | `sample_flowgen.py` |
| `sim/h_*_enB` | simulated English test sets for simulator comparison | `synth_dataset.py`, `sample_flowgen.py` |
| `lex/de_counts.parquet` | cased word counts per source, split sentence-initial / other | `count_words_de.py` |
| `lex/de_lexicon.parquet` | cased German word list with frequencies | `build_lexicon_de.py` |
| `lex/de_compound_parts.parquet`, `de_parts_t*.parquet` | productive compound modifiers ("arbeits", "schul") and heads | `build_compounds_de.py` |
| `text/de/*.txt` | cleaned LM training text (test sentences removed) | `prep_lm_text_de.py` |
| `lm/de/` | BPE tokenizer + token streams (`*.bin`) | `build_lm_data.py` |
| `collect_prompts/` | Tatoeba IDs of the collector's prompt sentences | `make_collect_prompts.py` |

**Swipe file format** (used by real and simulated data alike): `<name>.npz` with `xy` (all frames
stacked, float32, key units, 60 Hz), `offsets`, `lengths`, `targets` [N, 48] int8 slot ids,
`target_lengths`, `aspect` (key width/height). Real sets also have a row-aligned `<name>.parquet` with
`word`, `sentence`, `word_idx`, `session`, `layout`, …. Traces longer than 256 frames are squeezed in
time.

---

## The pipeline, step by step

Run Python as `./.venv/Scripts/python.exe -X utf8 scripts/<script>.py …`. Scripts that read
downloaded files are written to be run with `-I`. Exact arguments are in each script's docstring.

| # | Step | Script(s) | Output |
|---|---|---|---|
| 1 | Prepare real swipes | `prep_futo.py`, `prep_own.py`, `prep_usage.py` | `data/proc/*` |
| 2 | Count words, build lexicon | `count_words_de.py` → `build_lexicon_de.py` | `data/lex/de_lexicon.parquet` |
| 3 | Learn compound parts | `build_compounds_de.py` | `data/lex/de_compound_parts.parquet` |
| 4 | LM text and tokenizer | `prep_lm_text_de.py` → `build_lm_data.py` | `data/text/de`, `data/lm/de` |
| 5 | Train LM | `train_lm.py` | `runs/lm_de_v*/last.pt` |
| 6 | Simulate swipes | v1/v2: `build_leg_library.py` → `synth_dataset.py`; v3: `train_flowgen.py` → `sample_flowgen.py` | `data/sim/*` |
| 7 | Train encoder | `train_encoder.py --train "a.npz:geo,b.npz,…"` (`:geo` = apply `geo_relabel`) | `runs/<name>/best.pt` |
| 8 | Fine-tune on real German | `finetune_cv.py` (k-fold by session; `--final` for the app model) | `runs/ft_*/fold*.pt`, `final.pt` |
| 9 | Evaluate | `eval_decode.py` (word level, no context), `eval_context.py` (sentence level, LM, capitalisation) | stdout / `runs/…/*.txt` |
| 10 | Export for the phone | `export_neural.py --out export/<name> --enc … --lm … [--shrink]` | `export/<name>/` |

The evaluation scripts tune their weights on even rows and report on odd rows (or use fixed
`--weights`). Both print an error breakdown: target missing from the lexicon, wrong capitalisation,
same key sequence, different key sequence.

**Scoreboard:** `runs/night/results.tsv` (one line per job from the `tools/*.sh` queues). The
standard German number is `eval_context.py … --data data/proc/s5_de --weights 0.8,0.0,0.6`, "ctx
top-1". Best so far: about 0.90 (`de_mix`, `ft_flow`, `ft_mix`).

### Running experiments

`tools/job.sh` runs one step and logs it to the scoreboard. You can chain steps on the command line:

```bash
tools/job.sh train de_flow 16 data/proc/s5_de.npz "data/proc/s1_train.npz:geo,data/sim/de_flow.npz" \
  && tools/job.sh eval_de de_flow
tools/night2.sh ft ft_x runs/de_mix/best.pt --lr 1e-4      # fine-tune with cross-validation, then score
```

`night_jobs.sh` and `night3.sh` are recorded overnight queues. They are mostly history. Several jobs
share one GPU, so the training scripts wait for free memory (`gpuwait.py`) instead of crashing.

---

## Shipping a model to the phone

```bash
./.venv/Scripts/python.exe -X utf8 scripts/export_neural.py --out export/neural_X \
    --enc runs/<run>/best.pt --lm runs/lm_de_v0/last.pt --shrink
tools/install_assets.sh export/neural_X                       # → app checkout: assets + test resources
tools/build_apk.sh :app:testGermanDebugUnitTest --tests '*SwipeDecoderGoldenTest'   # Kotlin vs Python
tools/build_apk.sh                                            # assembleGermanDebug → apk/
tools/package_model.sh export/neural_X X                      # → dist/wishboard-model-X.zip for a release
```

Elsewhere (another machine, a fresh checkout): `tools/install_assets.sh --release model-X` downloads
the release zip with `gh` and installs it, or pass a downloaded zip. Without model files the app falls
back to FlorisBoard's glide typing and the decoder unit tests are skipped.

An export bundle holds `encoder.onnx` (float32, includes featurize), `lm.onnx` (incremental step
with a KV cache; `--shrink` stores the weights as float16), `lexicon.bin` (BFS trie, format v2 with
compound parts), `tokenizer.txt` (BPE vocab and merges) and `golden.json` (reference results for the
unit test). The export itself checks ONNX against PyTorch and the Python BPE port against
`tokenizers`.

`build_apk.sh` names its output `wishboard-german-<ver>-debug.apk` (older files in `apk/` were named by
hand). The app is built in editions (Gradle product flavors); the only one so far is `german`: app id
`de.tomthe.wishboard.german` (debug: `.debug`), app name WishBoard-German, model inside the APK
(`app/src/german/assets/`). It installs next to FlorisBoard.
There is no Android emulator on the development server, so on-device testing happens on a real phone.

---

## Android side (the wishboard repository)

Our code is under `app/src/main/kotlin/dev/patrickgold/florisboard/ime/`:

| File | Role |
|---|---|
| `swipeneural/SwipeDecoderCore.kt` | Pure-Kotlin decoder, no Android dependencies: `KeyGeometry`, `Trace.resample`, `KeyFold`, `LexiconTrie` (beam search + compounds), `BpeTokenizer`, `SwipeDecoder` (settings: `beam`, `shortlist`, `maxContext`, `lmWeight`, `shortlistFreqWeight`) |
| `swipeneural/OrtModels.kt` | ONNX Runtime wrappers for the encoder and the cached-KV LM step |
| `swipeneural/NeuralGlide.kt` | Singleton: loads assets in the background, captures raw touch points with timestamps, decodes a finished gesture; reads the user dictionaries into the decoder and adds words picked from the bar (`learnPickedWord`) |
| `swipeneural/GlideAlternativeCandidate.kt` | Alternatives shown in the suggestion bar after a glide |
| `swipeneural/NextWordCandidate.kt` | A predicted next word in the suggestion bar (see [Next-word prediction](#next-word-prediction)) |
| `swipecollect/SwipeCollector.kt`, `SwipeCollectActivity.kt` | Collector mode: prompts sentences (`assets/swipe_collect/sentences_de.txt`), logs swipes and key rectangles to JSONL |
| `swipecollect/UsageLog.kt`, `UsageLogActivity.kt` | Opt-in usage log of normal typing (see below), and its settings page (switch, share, delete) |
| `app/src/test/.../SwipeDecoderGoldenTest.kt` | JVM unit test against `golden.json` |
| `app/src/test/.../UserWordsTest.kt` | JVM unit test of the user-word trie and bonus (no models) |

Hooks into FlorisBoard's own files are small and marked with **`// [swipe-neural]`** or
**`// [swipe-collect]`** comments. Search for those tags to find every touch point:
`GlideTypingManager.kt` (routes a finished glide to the neural decoder and falls back to
FlorisBoard's classifier on failure), `TextKeyboardLayout.kt` (forwards raw touch events),
`NlpManager.kt` (shows glide alternatives), `EditorInstance.kt` (glide-word replacement; usage-log
field start/end and text changes), `KeyboardManager.kt` (bar taps: replacement, learning, pick log),
`CandidatesRow.kt` (marks a commit as a tap, so auto-commits on space are not learned),
`HomeScreen.kt` (collector and usage-log entries), `AndroidManifest.xml`, `build.gradle.kts`
(onnxruntime, ARM-only native libs).

Settings and defaults: `HomeScreen.kt` is regrouped (Typing / Look & feel / Help improve swipe
typing / More), with rarely used screens moved to the new `MoreScreen.kt` (route `Settings.More`).
`GesturesScreen.kt` shows the glide switch again (upstream had commented it out). `TypingScreen.kt`
drops the non-functional spelling group and offensive-word filter and links the suggestion bar and
dictionary. Defaults in `AppPrefs.kt`: glide typing and suggestions on. `SubtypeManager` adds
German (Germany, QWERTZ) when no language is configured.

### User words

Every word tapped in the suggestion bar (swipe alternatives and ordinary suggestions, not
auto-commits, not in incognito mode) goes into FlorisBoard's own user dictionary, with strength 128
and +16 per further tap (max 255). Capitals that only come from the sentence start or shift are
undone first when the word list knows the word in lower case ("Der" → "der"). The words can be
reviewed and removed in Settings → Dictionary.

The decoder reads both enabled user dictionaries (entries with a German locale or none) at load
time, right after a tap, and when a request finds them older than a minute (edits in the settings).
The re-reads run on a background thread, so a swipe never waits for the database; the request that
triggers one still uses the words read before. Each word gets a bonus of
`2.5 × strength / 255` log units on the final score and in the shortlist ranking, and it is exempt
from the novel-word penalty. Words missing from `lexicon.bin` go into a small extra trie
(`LexiconTrie.fromWords`) that is searched alongside it. This part is Kotlin-only. With no user
words the decoder is unchanged, so the golden test still applies.

### Word completion while tapping

`LatinLanguageProvider.suggest` (FlorisBoard's stock provider, empty upstream) asks
`NeuralGlide.complete` for the composing word when the subtype is German. `SwipeDecoder.complete`
walks the key-sequence trie to the typed prefix and takes the 20 most frequent words below it
(`LexiconTrie.topWordsUnder`, best-first over per-node subtree maxima), plus matching user words. It
keeps words whose folded spelling starts with the folded input, so "scho" also offers "schön"; a
typed umlaut must match exactly. Then it applies the typed case and ranks by the language model given
the text before the word, plus the user-word bonus. A request overtaken by a newer keystroke or
a swipe skips the LM. The LM scores of one word's earlier keystrokes are
kept (`completionLmScores`), so only words new to the shortlist are scored. It needs the composing
region, i.e. the "Suggestions" switch on. Glide alternatives take precedence in the bar
(`NlpManager.assembleCandidates`). The shortlist size is `completionShortlist` (40 until 2026-12-01,
then about 20–45 ms per keystroke on the desktop JVM). This part is Kotlin-only and not covered by
Python parity.

Power: the thread counts of the two ONNX sessions and whether their worker threads spin between
runs (`session.intra_op.allow_spinning`) are settings under Swipe typing & gestures
(`prefs.glide.neuralLmThreads`, `neuralEncoderThreads`, `neuralThreadSpinning`; defaults 2, 2, off;
before 2026-12-01 fixed at 4, 2, on). A change rebuilds only the sessions
(`NeuralGlide.onThreadSettingsChanged`) and is noted in `timing.log`. `timing.log` is written in batches
(8 KB, 60 s, or when the keyboard closes); its first line per start names the thread settings, and
`complete` lines carry `scored=` (words the LM scored for that keystroke).

### Next-word prediction

When no word is being typed (after a space or line break, or right after a word picked from the bar),
the bar shows the words the language model expects next instead of the quick actions.
`SwipeDecoder.predictNext` lets the model read the text before the cursor once
(`LanguageModel.start`), takes the 8 most likely word-starting tokens from its next-token output
`last_lp`, looks up the 3 most frequent words that begin with each (`wordsByFirstToken`, built at
load from the 20,000 most frequent listed words, plus capitalised forms of the first 3,000 for
sentence starts) and scores those words in full on the cached context (`scoreAfter`), plus the
user-word bonus. Desktop JVM, one thread: 60–120 ms.

It needs a model bundle whose `lm.onnx` has the `last_lp` output: **v4n** or later.
`scripts/add_next_token_output.py export/neural_v4s export/neural_v4n` adds it to an older bundle
without re-exporting (the other outputs stay bit-identical, so `golden.json` still applies); new
exports have it. With an older bundle the app works as before and predicts nothing.

Predictions are only made in ordinary text fields with suggestions on
(`NlpManager.isNextWordPredictionAllowed`), with text before the cursor, and not inside a word or
with a selection (`LatinLanguageProvider.predictNextWord`). Swipe alternatives keep precedence
right after a swipe. A tapped prediction (`NextWordCandidate`) is not added to the user dictionary.
Kotlin-only; `NextWordTest` checks it against the bundled model.

UI strings of the fork are in `res/values/strings_swipe.xml` (English) and
`res/values-de/strings_swipe.xml` (German).

### Usage log: learning from normal typing

Settings home → "Usage log". Off by default. While on, the keyboard appends to
`Android/data/<app id>/files/usage-log/usage-<session>.jsonl`. "Share log" sends a gzipped copy
through the Android share sheet; "Delete log" deletes it and starts a new session id. Nothing is
recorded in password, number or phone fields, raw editors, incognito mode, or while the Swipe
Collector runs. The app package name of each field is logged.

Record types (all have `v`, `type`, `seq`, `ts`, `session`):

| type | fields |
|---|---|
| `layout` | key geometry, same as the collector's (written once per layout and process) |
| `field_start` / `field_end` | `field` (counter), `package` |
| `swipe` | `field`, `layout_id`, `points` [[x, y, ms]], `max_pointers`, `context` (≤ 300 chars before the cursor), `model` (CRC32 of the model files), `decoder` (`neural` / `failed`), `candidates` [[word, ctc, lm, score]] top 10, `committed`, `joined` [prev, joined] if offered |
| `pick` | `swipe` (seq of the swipe), `replaced`, `chosen`, `ok` (replacement worked) |
| `suggestion_pick` | `text`, `context`, `auto` (committed by space rather than tapped) |
| `text` | `field`, `before`, `after` (the editor's cached window around the cursor), `reason`: `idle` (2 s after the last change) or `before_drop` (just before the text shrank by > 15 chars, e.g. a sent message) |

`scripts/prep_usage.py` turns the logs into labelled swipes. A swipe's label is the word that
finally stood where it put its word, found in later text snapshots: `kept`, `picked`, `joined`,
`retyped`, `extended`, or `unknown` (see the script's docstring). It also prints how often the
committed word was right. The labels are heuristic. `kept` assumes the user saw and accepted the word.

---

## Where to change what

| I want to… | Change | Also update |
|---|---|---|
| Support a new layout that only relabels keys | `LAYOUT_RELABEL` in `swipedec/layouts.py` | `KeyFold.keySequence` (Kotlin), `ROW_SETS` in `prep_own.py`, `KeyGeometry.from` |
| Change which characters fold to which keys | `layouts.fold` | `KeyFold.fold` (Kotlin), then re-export (lexicon and golden change) |
| Change encoder input features | `model.featurize` | `EncoderExport.forward` in `export_neural.py` (has its own copy, written without in-place ops). Retrain. |
| Change encoder architecture or size | `model.Encoder`, `train_encoder.py --d/--layers` | `EncoderExport` if layers are called by hand there |
| Change training data or augmentation | `--train` spec; `model.augment`, `model.geo_relabel` | — |
| Change touch resampling (60 Hz, 256 frames) | `prep_futo.resample`, `prep_own.resample` | `Trace.resample` (Kotlin) |
| Change the beam search or compound rules | `swipedec/lexicon.py` | `LexiconTrie.decode` (Kotlin). Must give the same scores. |
| Change the lexicon file format | `write_lexicon` in `export_neural.py` | `LexiconTrie.load` (Kotlin) |
| Change lexicon contents or size | `build_lexicon_de.py` filters; `--vocab-size` at export | — |
| Change compound modifiers and heads | `build_compounds_de.py` (`MIN_TYPES`, `HEAD_MIN_FREQ`, `LINKS`); `--open-heads` | — |
| Change LM size or context | `lm.LM`, `train_lm.py` args | `LMStepExport` in `export_neural.py`, `OrtLanguageModel` |
| Change the tokenizer | `build_lm_data.make_tokenizer` | `BpePort` in `export_neural.py` and `BpeTokenizer` (Kotlin). Retrain the LM. |
| Tune decoder weights, beam, shortlist, context length | constants at the top of `export_neural.py` | the defaults in `SwipeDecoder` (Kotlin, `SwipeDecoderCore.kt` ~l.695) |
| Change the collector's prompt sentences | `make_collect_prompts.py` → `assets/swipe_collect/sentences_de.txt` | re-run `prep_lm_text_de.py` so they stay out of the LM's training text |
| Change how alternatives appear in the bar | `NlpManager.kt` (`[swipe-neural]` blocks), `GlideAlternativeCandidate.kt` | — |
| Change what happens after a glide | `GlideTypingManager.onGlideComplete` | — |
| Change what the usage log records | `UsageLog.kt` (and the privacy text in `UsageLogActivity.kt`) | `prep_usage.py`, the record table above |
| Change how picked words are learned or weighted | `NeuralGlide.learnPickedWord` / `PICK_FREQ_*`; `SwipeDecoder.buildUserWords` (`maxBonus`) | `UserWordsTest` |
| Add a simulator | new module in `swipedec/` with `synth(seq, rng) -> (xy, aspect)` | a `--sim` choice in `synth_dataset.py` |

### Python↔Kotlin parity: change both sides

These pairs must stay identical. `SwipeDecoderGoldenTest` catches drift, but only after a
re-export:

| Python | Kotlin (`SwipeDecoderCore.kt` / `OrtModels.kt`) |
|---|---|
| `layouts.fold`, `key_sequence` | `KeyFold` |
| `prep_own.Geometry`, `resample` | `KeyGeometry`, `Trace` |
| `Lexicon.decode` | `LexiconTrie.decode` |
| `export_neural.write_lexicon` | `LexiconTrie.load` |
| `export_neural.BpePort` (mirrors `tokenizers`) | `BpeTokenizer` |
| `WordScorer` / `LMStepExport` | `OrtLanguageModel.scoreWords` |
| decoder constants in `export_neural.py` | `SwipeDecoder` fields |

---

## Environment notes

- The build needs JDK 17, the Android SDK/NDK, Rust and a Gradle home; their paths and the app
  checkout are set in `tools/local.env`. Nothing needs admin rights.
- On the development server the project folder is on a network drive that sometimes drops out
  briefly, so training scripts retry their I/O, and the GPU is shared, so scripts wait for free memory
  rather than fail.
