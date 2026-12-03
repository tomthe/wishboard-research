# Wishboard swipe decoder: model files

Files: `encoder.onnx` (trace encoder, CNN + BiGRU, CTC over 26 key slots), `lm.onnx` (small causal
transformer language model, one step with a key/value cache), `lexicon.bin` (German word list as a trie
over key sequences, with compound parts), `tokenizer.txt` (BPE vocabulary and merges of the LM),
`golden.json` (reference results of the Python pipeline for the app's unit test). Made with
`scripts/export_neural.py` of the wishboard-research repository; see its README for the pipeline.

Licence of these files: MIT (see LICENSE), as chosen by the author.

## Training data

| Data | Used for | Source | Licence as published by the source |
|---|---|---|---|
| FUTO swipe dataset | encoder (real swipes, mostly English) | FUTO | MIT |
| Simulated German swipes | encoder | made from the FUTO swipes and German word lists | derived |
| Own swipes (Swipe Collector) | encoder fine-tuning, `golden.json` | the author's phone; prompts from Tatoeba | the author's; Tatoeba sentences CC BY 2.0 FR |
| Leipzig Corpora Collection (news 2024, newscrawl 2019, Wikipedia 2021, web 2021; German, 1M sentences each) | word list, word frequencies, LM | Leipzig University | CC BY (download corpora; checked via the archived Wortschatz terms of usage, 2026-12-03) |
| OpenSubtitles (German) | LM | OPUS | see OPUS / OpenSubtitles terms |
| Tatoeba (German sentences) | LM | tatoeba.org | CC BY 2.0 FR |

Attribution: contains data derived from the Leipzig Corpora Collection (Universität Leipzig,
https://wortschatz.uni-leipzig.de), CC BY, and from Tatoeba (https://tatoeba.org), CC BY 2.0 FR.

OpenSubtitles (via OPUS) has no clear licence. It is kept in the LM's training data for now; if F-Droid
or the rights holders object, the LM is retrained without it.
