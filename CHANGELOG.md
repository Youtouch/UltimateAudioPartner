# Changelog

Changes are grouped by capability, newest first within each group. Dates and commit IDs come from the repository history. Each release lists what it adds on top of the dated history below.

## Unreleased

- Identify reads 75 more tagger labels: sounds the tagger names often but the official UCS mapping left out
  (vacuum cleaner, toothbrush, airplane, rooster crowing, dog bow-wow, train wagon, engine idling, laughs and
  more) now count toward their categories (`tagging/audioset_more.json`). A broad label such as Vehicle, which
  names a family rather than the sound, now counts less than a label that names it, and ties go to the audio.
  In replay of logged readings: ESC-50 first answer 65% to 70%, top three 78% to 85%; layered scenes first
  answer 85% to 88%, wrong extra layers 18% to 16%.

- Identify: a clip with several sounds now names each of them ("Also heard: Human > Cough"; `also_heard` in AUDIO_IDENTITY.csv). On 300 layered test scenes the share of sounds named went from 28% to 54%, and wrong extra layers fell from 29% to 17%.
- Identify: an answer that only the audio fingerprint supports, for a family the tagger did not hear at all, now gives way to what the tagger did hear. First answers on layered scenes went from 71% to 85% right, and single ESC-50 sounds from 62% to 65% (sure answers 85% to 87%; picks 89% to 93%).
- Search: a long description that names several sounds ("rain, with a dog barking and a door creaking") is split into its sounds, and each one ranks files by what the tagger heard in them. On the layered scenes, the right scene came first 19% of the time instead of 8%, in the top 5 48% instead of 33%, and in the top 20 84% instead of 74%.
- Picks: a pick for a layered brief must hold every sound the brief names; one that is missing a sound is rejected with the reason.
- Categories: everyday phrases are read by their main noun ("a dog barks in the distance", "an alarm going off", "someone vacuuming"); 93 of 93 test phrases now land in the right family, from 70.
- Accuracy: `tools/bench/scene_bench.py` builds 300 layered scenes from ESC-50 with long descriptions and scores identify, search and picks with file names hidden; the ESC-50 score also gives every clip a misleading file name (it fools identify on 2% of clips).
- Models: the tool loads its models only from its own `models` folder and never contacts a website while it runs (no account, no sign-in, no terms). `tools/fetch_models.py` builds the folder once; `model_store.py status` shows what is installed.
- Reliability: when a model is missing, tagging, identify, search and picks now stop with a clear message. Before, a failed model load silently marked every file unreadable, and identify then worked from file names alone.
- Categories: a leftover word that names a sibling subcategory now narrows the match, so "car horn" is VEHICLES › HORN (not CAR), "glass breaking" is GLASS › BREAK and "door wood knock" is DOORS › KNOCK. On ESC-50 these classes scored near zero before.
- Picks: everyday words whose category words are shared (airplane, cow, siren, train, sneezing) now give the pick checks a category to verify against. Search keeps its exact category mode for these words.
- Identify: a "likely" answer now names the family first ("Most likely Doors, perhaps Wood or Knock"), and in search it vouches for the whole family. On ESC-50, likely answers had the right family 91% of the time and the right subcategory 13%.
- Making: `audio_make.py loop` makes a seamless loop from a sound that does not loop, and `vary` makes checked variations of a one-shot; agents use `make_loop` and `make_variations`, and `pick_sounds` lists them as next steps when the right sound does not loop or too few takes passed.
- Accuracy: the workflow also compares the search model (LAION CLAP) with GLAP on ESC-50 (`tools/bench/embed_compare.py`): zero-shot labelling and search precision. Measured on all 2000 clips: GLAP labels 86% right against CLAP's 83%, search precision at 10 is a tie (91% and 92%), and GLAP is a 3.2 GB download with vectors twice the size, so CLAP stays the search model.
- Export: files are grouped into game events (`--event`); SOUND_EVENTS.json lists each event's variations, and `--engine godot` writes a Godot 4 AudioStreamRandomizer resource per event.
- Agents: `audio_pick.py --list` and the `pick_sound_list` tool pick a whole scene or cue list at once, one checked brief per line, without using a file twice.
- Search: `audio_search.py like --file` and the `find_similar` tool find library sounds that sound like a clip from outside the library.
- Agents: `audio_pick.py` and the `pick_sounds` tool choose sounds with no listening step. Each candidate is re-identified, measured and checked against the brief (category, the audio itself, measured words, length, loop, audibility, clipping, avoided words, near-copies); failures are dropped with the reason, the search retries with the category's own descriptions, and every pick carries a high, medium or low confidence with reasons. Sounds a person rejected are never picked.
- Identification: `audio_identify.py --root <library> --all` identifies every file at once into AUDIO_IDENTITY.csv (about 12 s for 35,000 files); the category catalogue uses its sure and likely rows as an "identify" source; the browser shows a **What is it** line; the `identify_library` tool runs both steps.
- Accuracy: a GitHub Actions workflow scores identification and automatic picks with the real models on ESC-50, including how often each confidence level is right (`tools/bench/pick_bench.py`, `accuracy_summary.py`).
- Docs: the category catalogue command no longer shows a `--prompts` flag that `build` does not accept.
- Agents: `mcp_server.py` makes the toolkit an MCP server with eight tools, including a listen page that shows the user only the agent's shortlist and reads back their likes.
- Browser: `?listen=<id>` shows a shortlist with a banner explaining how to like or reject.
- Identification: `audio_identify.py` says what a sound probably is in one sentence, with a confidence word backed by agreement between the audio, the tagger's labels and the file name.
- Speed: a local warm search service makes repeat searches about 0.5 s instead of 9 to 13 s on a 35,000-file library; search loads only CLAP's text model and no tagger.
- Browser: the file list is cached on disk and waveforms load as you scroll; reopening a 35,000-file library went from 16 s to about 0.01 s.

## 1.0.0 · 2026-10-15

First tagged release. It includes everything in the dated history below, plus:

- Browser: cached waveform previews, a seekable playhead, spectrograms, keyboard review and side-by-side loudness-matched comparisons.
- Getting started: a generated demo library, browser screenshots and complete command-line help.
- Documentation: a measurement-and-evidence walkthrough and user-facing category limits.
- Categories: UCS search, aliases, a model-free source catalogue and local Y/N checks.
- Reliability: explicit unreadable, short and silent rows; separate caches for read-only libraries.
- Publication: research tools, private benchmarks and datasets stay local.

## Search and library browsing

- **2026-10-12 · `8c1f291`** — Collapse duplicate copies into one search-result row.
- **2026-10-12 · `e55a713`** — Add measured descriptive words, duplicate groups, variation sets and effect export.
- **2026-10-12 · `67a7ca9`** — Add full-file library metadata, a fresh-copy smoke test and retrieval from saved approval and rejection verdicts.
- **2026-10-11 · `b0cf5fe`** — Search by approved and rejected audio examples.
- **2026-10-11 · `d6f5c99`** — Show canonical tags with agreement between name, model labels and audio evidence.
- **2026-10-11 · `e722263`** — Fuse independently ranked audio, cleaned names and label evidence.
- **2026-10-10 · `461a86f`** — Introduce the audio toolkit, tagger and local sound browser.

## Measurement, recognition and evaluation

- **2026-10-12 · `e55a713`** — Measure envelope, brightness, pitch, loudness, silence, onsets and loop seams; add short-effect benchmarks and game-oriented vocabulary.
- **2026-10-12 · `67a7ca9`** — Preserve full-duration metadata in a resumable ledger and record skipped-file reasons.
- **2026-10-11 · `3416bf3`** — Correct full-library tagging behavior and add mix measurements.
- **2026-10-11 · `3fdea02`** — Fit per-tag label rules using held-out packs.
- **2026-10-11 · `3be768b`** — Adopt CED-base for AudioSet labels and silence-pad short CLAP fingerprints.

## Rendering and mix checks

- **2026-10-12 · `67a7ca9`** — Calibrate mix thresholds from approved aligned stems; add crossfaded cue loops and peak alignment.
- **2026-10-11 · `b0cf5fe`** — Warn on short ambience where a reliable measurement is unavailable.
- **2026-10-11 · `d2b52b0`** — Render cue sheets to aligned stems and a checked final mix; calibrate mix checking against approved mixes.
- **2026-10-11 · `3416bf3`** — Introduce the stem and final-mix checker.

## Distribution and documentation

- **2026-10-12 · `67a7ca9`** — Add portable launchers, pinned dependencies, privacy checks and one test runner for source and publication copies.
- **2026-10-12 · `ee9ac65`** — Update renderer documentation and use consistent text-file line endings.
- **2026-10-11 · `b4d6818`** — Refuse publication when the staged copy fails self-tests.
- **2026-10-11 · `b3c8b1d`** — Restore the finished tagging self-test.
- **2026-10-11 · `bc8e828`** — Package launchers, requirements and the first project README.
- **2026-10-10 · `4f08d18`** — Create the repository.
