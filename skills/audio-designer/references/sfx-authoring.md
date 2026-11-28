# Authoring an original sound effect

Use this when no library file fits the brief ("no suitable match"), or when the brief asks for an original effect: made by editing owned material, recording foley, synthesis, or a justified mix of these. Selection, mixing and runtime import stay where they are: [recognise-and-select.md](recognise-and-select.md), [mix-plan.md](mix-plan.md), and `optimize-audio` for Unity import settings.

You cannot hear, so authoring produces a reproducible recipe, measured files and a listening request, never a verdict on character. Evidence stays split as in the main skill: measured, recognised, judged.

This is a trial reference (from the studio's audio skill audit of 2026-11-26). The method follows common practitioner teaching: combining recorded or library foley with instruments, gathering complementary source components and arranging them to the action, and shaping sounds with amplitude envelopes and pitch, level and spectrum modulation (Native Instruments, "Video game sound design 101", sections 2-4, https://www.native-instruments.com/blogs/blog/video-game-sound-design, and "Sound design 101", sections 3-4, https://www.native-instruments.com/blogs/blog/sound-design). Those are teaching examples, not evidence that a result fits a given game; no paid product is required.

## 1. Event contract

Write it before making anything. Do not invent the project's style: take the palette and references from the project profile or the style brief, and ask when they are missing.

| Field | Resolve |
|---|---|
| Meaning | What the player or viewer must understand from it (confirm, reject, reward, material contact) |
| Palette / reference | An approved sound or the style brief entry it must sit with |
| Contact time | Where the loudest instant or attack must land relative to the action |
| Usable duration | Longest it may ring before the next event; tail allowed |
| Repetition | Once, every few seconds, rapid and overlapping |
| Overlaps | What else plays at the same moment (voice, music, other effects) |
| Semantic pitch | Pitches or intervals that carry meaning (a reward motif, a rising "correct") and must stay fixed |
| Intentional silence | Where the right answer is no sound, or a gap before the sound |

## 2. Source and method

Choose one, or a combination with a reason for each part:

- **Existing material plus editing:** a library or owned file trimmed, layered or processed. Record its source and licence from the library ledger.
- **Original recording / foley:** name what was recorded, where, by whom, and the rights.
- **Synthesis:** name the tool and keep the patch or script so it can be re-rendered.

Name the provenance of every part and the tools actually available. A synthesized timbre does not prove a recognisable material: that it reads as wood, cloth or a dog needs a listener's confirmation (or recorded material of that source).

## 3. Construction plan

- Split the sound into parts only where they help: **transient** (the attack that marks contact), **body** (the material or tone), **tail** (the decay into silence). Give every layer a job; if a layer has no job, drop it.
- Use the fewest layers that communicate the event. More layers do not by themselves make a clearer sound; each can add masking, phase risk and repetition cost.
- Record for each layer: envelope (attack, decay, release), filter, pitch, processing, and the purpose of each choice ("high-pass at 300 Hz so the body leaves the voice band").
- Keep the attack the brief needs: a soft brief can still need a defined start so the event is heard on time.
- Check a layered cue in mono (sum the channels) for cancellation. If it weakens, investigate the phase or timing of the layers rather than adding more.

## 4. Clean variants

- Edit boundaries cleanly: start at or just before the transient, end after the tail reaches the noise floor, short fades where a cut would click. Choose fade lengths per sound; there is no universal value.
- For repeated events, make variants that keep the same identity and meaning: small changes of timing, layer balance, filter or pitch that a listener still hears as the same action.
- Fixed musical intervals and semantic pitches stay stable: do not randomize what carries meaning (a tuned reward sequence keeps its motif).
- There is no universal layer count, pitch jitter or fade duration; record the values chosen and why.

## 5. Audition in context

1. **Isolated:** compare the variants and any reference at a shared, safe audition level (the browser's Compare loudness-matches them; those are audition gains, not edits). Measure with `scripts/audio_describe.py show`: duration, attack, decay, true peak, time of the loudest instant, brightness, clipping.
2. **In context:** render the real sequence at intended mix levels: the rapid repeat (for example ten triggers at the fastest expected rate), the collision with what plays with it (voice, music, the other tier 1 sound), and an interruption (the event cut by navigation or skip). Check that tails and levels do not stack into a jump, nothing clicks when cut, and the important event stays separate.
3. **Name each measurement and its window.** For a short event, integrated LUFS is unreliable: report true peak plus the loudest instant, or a named short window (momentary 400 ms, short-term 3 s) and say which. True peak alone does not describe how loud an event sounds. Do not normalize every short cue to one programme LUFS value.
4. Keep measured, recognised and judged evidence apart. Automated checks establish duration, peak, boundaries, deterministic reproduction and file delivery; they cannot certify material identity, emotional fit, fatigue or intelligibility. Ask for a listen and record the verdict in the project profile.

## 6. Reproducible handoff

- Lossless master (for example WAV) and the dry layers that matter, so a revision changes one layer.
- Source ledger: every layer's origin, licence and the processing steps.
- The recipe or session (synthesis script, patch, DAW session, ffmpeg command) that rebuilds the master from the sources.
- The variant set, named so the set is obvious.
- Intended relative levels against the main game sound or the voice, kept separate from audition gains.
- **Listening pending** until the user's verdict is recorded.

Export to the game with `scripts/export_sfx.py` (manifest included); runtime import settings go to `optimize-audio`.

## Review cases

Use these to check an authored effect (they are review cases, not product specifications):

| Case | Check |
|---|---|
| Quiet UI response from a synthesis recipe | Recipe reproduces the master; event and boundary measurements recorded; listener judges character and clarity |
| Material effect from owned or cleared foley | Every layer has provenance and a purpose; a listener can tell the material and action without the filename |
| Rapid repeated touch, and a layered cue that weakens in mono | Variants keep one meaning; tails and levels do not accumulate; cancellation investigated, not covered with layers; listener assesses fatigue |
| Tuned reward sequence | The specified musical relationships survive; randomization does not change the motif |
| Collision plus immediate navigation or skip | The important event stays legible; no queued burst or cut click (runtime and device checks need an implementation task) |

Record failures and what was revised.
