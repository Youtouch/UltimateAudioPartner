---
name: audio-designer
description: "Use when choosing, identifying or mixing sound for a video or game: what an audio file actually contains, finding music, ambience, animal calls, UI or effect sounds in a library, authoring an original effect (foley, synthesis, layering, variants), building a cue sheet, setting levels and ducking between voice, music, ambience and game sound, or checking a mix. Also when a sound 'is wrong', 'too loud', 'not heard' or 'doesn't fit'."
---

# Audio Designer

You cannot hear. Every claim about a sound rests on one of three kinds of evidence, and the hand-off names which:

| Evidence | Source | Proves |
|---|---|---|
| **Measured** | `audio_describe.py` (every file: trimmed length, LUFS, true peak, attack, decay, brightness, pitch, onsets, loop seam, clipping), `audio_index.py`, `audio_map.py`, FFmpeg meters | Length, loudness, peaks, shape, bands, density, beats. Not what the sound is. |
| **Recognised** | `scripts/audio_tag.py` (AudioSet labels per 10 s, CLAP ranking), category candidates | Model evidence about a source. AudioSet scores and CLAP similarities have different scales; a rank is not a probability or a listen. |
| **Judged** | The user's ear, recorded in the project profile | Whether it fits. Only this settles taste. |

A filename or folder is a fourth, weaker kind: a guess. Never write "contains birds" from a name.

Read the project's sound profile first if it has one (`.claude/audio-designer.md` in the project): approved and rejected sounds, the voice, starting levels, the library ledger. Past verdicts beat any rule here.

**For a game, also read its sonic identity** (`game-audio-direction` owns it, in `.claude/game-audio-direction.md`): the family rules, approved and rejected examples, pitch/motif policy, perspective and named exceptions. Choose, author and compare against those rules, in the context of what plays with the sound; report a deviation to the direction owner instead of changing the identity. If no identity is approved, offer a labelled comparison, never a palette of your own. Same pack, same key label or same reverb is provenance, not proof that files belong together: only a listener in context says "one game".

## Choose a sound

Read [recognise-and-select.md](references/recognise-and-select.md). In short:

1. Turn the request into a brief: role, character, prominence, how often it plays, timing, what plays with it, hard constraints.
2. Shortlist from the library's ledger and indexes by name (cheap), then **recognise** the shortlist with `audio_tag.py tag` and **measure** it with `audio_index.py show`. Drop a file when a label positively contradicts the brief (a calm track tagged `Choir` or `Chant`); when an expected label is merely missing (a "jungle" bed with no bird or frog label), keep it as doubtful and say so. A missing label is not an absence.
3. For category requests run `audio_search.py find`. Recognized UCS categories, families and personal aliases return every catalogue candidate; `--top` does not truncate categories. Read each candidate's sources. Candidates are uncalibrated; names and model agreement cannot establish listening precision.
   Measured words such as `short`, `punchy` and `bright` put descriptor matches first within the category set; visible browser filters can narrow the view. State the measured value behind a character ("punchy: attack 3 ms, crest 16 dB"). A query without a recognized category uses the existing ranking of audio, cleaned names and AudioSet evidence. For loose files, `audio_tag.py rank` compares audio only. A rank orders candidates; it is not taste.
   For a sound a game plays repeatedly, offer a variation set's most different takes (`sfx_groups.py varied`), and never offer two copies of one file: `AUDIO_GROUPS.csv` lists duplicates and the copy to keep.
4. Return at most three candidates as audiocards, with the exact excerpt (start/end), or say **no suitable match**. Never pad a shortlist.

For ambience and animal calls also read [sound-without-hearing.md](references/sound-without-hearing.md); for cutting to music, [music-and-beats.md](references/music-and-beats.md).

## Make an original effect

When nothing fits or the brief asks for an original effect, read [sfx-authoring.md](references/sfx-authoring.md): event contract, source and method (edit, foley, synthesis), a job for every layer, clean variants, audition in repetition and collision, and a reproducible master with its source ledger. Keep intentional silence, needed attacks and semantic pitches; the user's ear judges character.

## Mix

Read [mix-plan.md](references/mix-plan.md) before rendering anything with more than one layer; for a game set, use its game-context audition (same sequence for A and B, repetition, collision, music states, music off). Write the cue sheet (layer, file, excerpt, cue time, gain, ducking) first, render, then meter **each stem after gain** and **each stretch of the export**. Levels set by an agent are starting points: name the ones the user must judge. To use personal approved mixes, run `mix_check.py calibrate --stems DIR [DIR ...] --out levels.json`; both the stem checker and renderer accept `--levels levels.json`. Without it the existing starting levels and ducking stay unchanged.

`mix/mix_check.py stems --voice V --music M [--bed B] [--sfx S ...] [--mix FINAL]` meters those stems against mix-plan.md (voice and master loudness; music, bed and call levels against the voice during speech, in LU, calibrated on the mixes the user approved; effects over words) and `report` prints the cue-sheet rows. Stems must be aligned at zero with gains baked in. Its speech windows come from an energy gate, not a voice detector, and a PASS is a measurement, not a listen.

`render/render_mix.py render CUE.csv --out DIR` renders a cue sheet (layer, file, excerpt, cue in/out, gain, duck ratio, high/low-pass, fades; format in `render/README.md`) into aligned stems and a loudness-normalised `final.wav`, ducking with the approved shorts' settings, then runs the checker and writes `cue_report.md`. Music/bed cues can set `loop=yes` for crossfaded repetition; effects can set `align=peak` to place the loudest instant on the cue time. It exits non-zero on any FAIL. Render with it rather than hand-writing an ffmpeg graph.

## Hand off

Per sound: file, excerpt, role, family and the identity rules it meets (or the exception it needs), the three kinds of evidence (model labels and their scores, key measurements, any past verdict), gain and cue time, and **listening pending**. After the user listens, record the verdict and its reason in the project profile, so the next choice starts from it.

## The user's browser

`python scripts/sound_browser.py --root <library>` opens a local page where the user browses the library by tag, kind, pack and length, searches by description, finds "more like this", and auditions with the arrow keys. Their likes, rejects and notes land in `AUDIO_VERDICTS.json` in the library root: **read it as judged evidence** before proposing a sound, and never re-propose a rejected file. The browser’s **More like my approved** view ranks from saved likes and rejects; its optional Avoid field starts empty. Each file also has **More like this** alongside audio-only similarity. To hand the user a shortlist, give paths they can paste into the name filter.

The UCS tree opens parent categories or exact CatIDs and shows source candidates as likely and uncalibrated, with stale evidence identified. **Check this category** offers up to 20 source candidates, preferring source disagreement; older catalogues restrict samples to TRAIN packs. Y/N answers save locally for the specific file and CatID in `AUDIO_VERDICTS.json`, separately from likes and rejects. The answer rate describes only the targeted examples answered; it does not estimate precision or recall across the library. Saving an answer does not fit a classifier.

Each readable row shows a cached whole-file peak envelope; click it to seek. Opening a sound shows its spectrogram and measured numbers. The descriptor pass precomputes envelopes in `AUDIO_VISUALS/`; source size, nanosecond modification time and cache version invalidate changes. Spectrograms are cached on first open. Up/down moves and plays, Space pauses, A approves, R rejects and S finds more like the current sound; Explain shows these shortcuts.

Tick two to four sounds and choose **Compare 2–4** for side-by-side waveforms and numbers. Playback matches maximum three-second K-weighted loudness at a shared peak-safe target; files under three seconds use an explicitly labelled event-loudness fallback. Matching can be toggled. These are audition gains, never edits to originals, and equal measured loudness is not a judgement about fit.

## Tools

Run from this skill folder. `audio_map.py` holds the shared loader and FFmpeg lookup (`FFMPEG`, the WinGet Gyan bundle, or PATH); other skills (such as a video export checker) may import it from here, so keep this folder's name.

```text
python scripts/audio_tag.py tag clip.wav other.mp3
python scripts/audio_tag.py tag --root <library> --only "*animals*" --out tags.csv
python scripts/audio_tag.py rank "gentle wooden click" a.wav b.wav c.wav
python scripts/audio_search.py find --root <library> "a wooden click" --top 20
python scripts/audio_identify.py --root <library> "Pack/Door_03.wav"   # what is this sound? one plain sentence
python scripts/audio_pick.py --root <library> "rain loop" --count 3 --loop --json   # checked picks, no listening needed
python scripts/audio_identify.py --root <library> --all          # identify every file into AUDIO_IDENTITY.csv
python tagging/ucs.py resolve "short bright click"
python tagging/ucs.py alias --root <library> --word blip --catid UIClick
python tagging/recall_tags.py query --root <library> "UI" --precision 0.9
python scripts/audio_tag.py check
python scripts/audio_describe.py describe --root <library>     # measured descriptors, resumable, no model
python scripts/audio_describe.py show clip.wav                  # one file's measures and plain words
python scripts/sfx_groups.py build --root <library>            # duplicate sets and variation sets
python scripts/sfx_groups.py varied --root <library> --path "Pack/UI/Click_01.wav" --n 4
python scripts/export_sfx.py --root <library> --list picks.txt --out <game folder> [--format ogg] [--lufs -18]
```

**When the library lacks it, make it.** `scripts/audio_make.py loop --root <library> --file <bed> --out <folder>` makes a seamless loop from a steady sound that does not loop (rain, wind, room tone); `vary --count 5` makes checked variations of a one-shot. Both measure their result (seam, peak, clipping, distinctness) and refuse with a reason rather than write a bad file. Use them when `pick_sounds` finds the right sound but not a loop, or too few takes for a repeated game sound: its `next_steps` names the file and the tool.

**Exporting to a game.** `export_sfx.py` (and the browser's Export) trims silence (5 ms pre-roll), normalises to -1 dBTP, or to a loudness target for files of 3 s or more, converts to WAV 16/24-bit or OGG at a chosen rate, names files `{category}_{name}_{nn}` and writes MANIFEST.csv (source, pack, licence file, steps, descriptors). It refuses an output folder inside the library and never writes to originals. Give `--event door_open` so the files become variations of one game sound: SOUND_EVENTS.json lists each event's files, and `--engine godot` (with `--out` inside a Godot 4 project) writes one AudioStreamRandomizer `.tres` per event that plays a random variation, never the same twice in a row. The `export_sounds` tool takes the same `event` and `engine`.

**A tagged library beats a fresh run.** If the library has a tags CSV (the project profile says where), grep it first: `top_labels` and `timeline` per file, `speech`/`music`/`silence` scores, and `clap_row`, the row of that file's CLAP vector in `<csv>_clap.f32` (512 float32 per row, unit length; a dot product with `embed_text` or another row is the similarity). A changed file appends a row: keep the last row per path. Rerunning the same command tags only new or changed files.

**Searching by words.** The sound word of a query leads: in "a single soft wooden click" it is "click", and "soft" or "wooden" only refine. Describing words alone pull toward the wrong files ("soft" finds near-silence), so write the sound first. `audio_search.py names` caches each cleaned file name's text vector in `AUDIO_NAMES_clap.npz` beside the tags; it updates itself for new names.

**Picking with no listening step.** The user may never listen, so verify before you deliver: `python scripts/audio_pick.py --root <library> "<brief>" [--count N] [--min-seconds S] [--max-seconds S] [--loop] [--avoid word] --json` re-identifies and measures every candidate, checks it against the brief (UCS category, the audio's own rank for the brief, measured words, length, loop, audibility, clipping, avoided words, near-copies), drops failures with reasons, retries with the category's descriptions and returns picks with `high`/`medium`/`low` confidence and reasons. Deliver high and medium picks directly; for a low pick, try other words or limits first, and if you still deliver it, say it is unverified. `ready: false` means fewer picks passed than asked or one is low. Sounds the user rejected are never picked. Listening (`listen_page`) is optional polish, never a required step.

**Scenes and cue lists.** Break a scene into one brief per sound, then `audio_pick.py --root <library> --list cues.txt --json` (lines like `rain loop | count=3 loop min=5 max=60 avoid=thunder`) checks every cue and never uses a file twice; the MCP tool is `pick_sound_list`.

**A reference clip from outside.** `audio_search.py like --root <library> --file clip.wav` (MCP `find_similar`) ranks the library by audio closeness to any clip, such as a game capture or a sound the user found online.

**Identify the whole library once.** After tagging, run `python scripts/audio_identify.py --root <library> --all` (writes AUDIO_IDENTITY.csv, no model on audio) and then `tagging/recall_tags.py build --root <library>`: category searches then also find files whose names say nothing.

**As an MCP server.** `scripts/mcp_server.py --root <library>` exposes the same work as MCP tools (library_status, pick_sounds, pick_sound_list, search_sounds, identify_sound, identify_library, describe_sound, more_like_these, find_similar, listen_page, get_picks, export_sounds, make_loop, make_variations) for agents without a shell. Prefer `pick_sounds` to choose; `listen_page` and `get_picks` are optional, for a user who wants to choose by ear.

**Identifying a sound.** `audio_identify.py` answers "what is this?" in one sentence: the likely UCS category, what the tagger heard, the measured words and the length, with a confidence word. `This is` means two independent readings agree (audio fingerprint vs UCS prompts, tagger labels through the UCS mapping, words in the file name); `Most likely` means they agree on the family; `Maybe` means one reading only, and it names the alternatives to listen for. Pass `--root` for library files (no audio is decoded; it reuses tags and fingerprints) or plain paths for loose files. Use it before describing a file to the user, and say `Maybe` verdicts as guesses. `--json` gives every reading. The first use on a machine prepares the UCS category vectors (about a minute on CPU), then reads them from disk.

**Repeat searches are fast.** `find` and `like` go through a local warm search service (`scripts/search_service.py`, 127.0.0.1 only, token-protected) that keeps the index and CLAP text model loaded; the first search starts it, later ones answer in about half a second and it stops after 15 idle minutes. Run several searches in a row rather than avoiding them. `UAP_SERVICE=off` searches in-process; `search_service.py stop` stops it.

**Category words.** `tagging/ucs_mapping.json` contains the official UCS 8.2.1 identities and synonyms, with authored AudioSet correspondences, four prompts per subcategory and search aliases. The source and field provenance are recorded in the JSON; unsupported AudioSet correspondences stay explicitly unmapped. One book synonym is omitted by the publication privacy filter; every official CatID remains. Exact CatIDs, parent names and related families such as `click`, `footstep`, `coin/pickup` and `button/UI select` resolve hierarchically. Game pickup and UI-selection intent use UIMisc as an explicit approximation. UCS has no footstep surface CatIDs. Save personal words with `ucs.py alias`, repeating `--catid` for several identities. It atomically updates only `AUDIO_CATEGORY_ALIASES.json`, retains other words and merges an existing word's IDs. Longest whole-word phrases win; personal aliases affect retrieval, never benchmark truth.

**Searching by example.** When the user has approved or rejected sounds, `audio_search.py like --root <library> --approved <path part> ... --rejected <path part> ... --avoid "Choir|Sing|Speech|Organ|Voice|Lyric" --min-seconds 60` ranks the library by audio closeness to what was approved, penalises closeness to what was rejected, and drops any file whose name or labels match `--avoid`. A verdict is the strongest evidence there is: start a pick from it rather than from words.

**Vocabulary tags with agreement.** `tagging/vocab_tags.py build --root <library>` writes `AUDIO_VOCAB_TAGS.csv`: per file and canonical tag, which sources support it (name, model label, audio). Multiple sources supply provenance; they do not establish measured precision. Outputs from the same encoder are correlated evidence. Missing model labels do not establish absence. `disagreements` lists conflicting evidence for listening review. Rebuild after a tagging or relabel pass.

## Category catalogue

Build a model-free category catalogue with `python tagging/recall_tags.py build --root <library>`. It uses UCS filename references and existing model labels, keeps every candidate, and never claims calibrated precision. See the public tagging guide for limits. **Check this category** saves Y/N answers locally; names and recognition remain separate from listening judgements.

Needs `torch`, `torchaudio` and `transformers`; the models (CED-base for AudioSet labels, LAION CLAP for search) download to the Hugging Face cache on first use. CED runs code from its model page, pinned to a reviewed revision; `AUDIO_TAGGER=ast` switches back to the older AST tagger. Every tags row records its `tagger`. `relabel` re-labels an existing tags file with the current tagger, keeping fingerprints; `reembed` silence-pads short files' fingerprints (a looped 0.4 s click reads as a rattle). GPU when present, CPU otherwise. The library pass resumes on unchanged size/mtime, writes full-duration metadata to `AUDIO_LEDGER_files.csv` while retaining existing columns and rows, and ends with tagged/unchanged/skipped counts. `AUDIO_TAGS_skipped.csv` records unreadable files and reasons each run. Recognition uses the first 60 seconds; fingerprints the first 10. Readers without a ledger report that fallback durations describe only the tagged span.
