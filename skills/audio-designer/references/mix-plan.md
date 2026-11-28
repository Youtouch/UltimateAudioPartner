# Mix plan

Write the plan before rendering. Most mix failures so far were planning failures you could have measured: a bed too loud, a call from another biome, music silent for a third of the export.

**Scope.** The levels, ducking settings and render steps below are defaults for narrated shorts and voiceless adverts, taken from approved videos. A game's in-game mix follows its own cue sheet and identity (`game-audio-direction`); for auditioning game sounds use [Game-context audition](#game-context-audition) at the end.

## Layers and priority

| Layer | Carries | Priority | Starting level (before final loudnorm) |
|---|---|---|---|
| Voice | Meaning | 1, never masked | Reference: about -16 LUFS integrated |
| Game / UI sound | Proof that the action happened | 2 on its action | Measure; keep taps audible, not punchy enough to startle |
| Effect / spot call | Punctuation | 2, in a voice pause | Peak about 6-14 dB under the voice's peaks (an approved owl call: 9; a reference monkey call: 7) |
| Music | Shape and energy | 3; lead only in voiceless adverts | Under voice, during speech: about 7-8 LU in two narrated shorts a listener approved. Common practice for dense dialogue sits lower (10-20); calm pads tolerate less gap |
| Ambience bed | Place | 4, under everything | About 30 LU or more under the voice during speech (approved: 35.5 and 31.9). In the cutter that is the bed at about -47 LUFS before the final loudnorm |

The starting levels come from measured mixes a listener accepted, and from common practice; they are not standards. Gaps are K-weighted (the LUFS filter) levels during speech, which is what `mix/mix_check.py` measures: plain RMS reads beds about 10 dB quieter and music about 4 dB quieter than this. Meter the actual stem after gain; the listener's ear moves them. A project profile's own levels win.

**Voiceless advert:** music leads, game sounds sit over it on their actions, nothing else. **Narrated short:** voice leads, one bed, music optional and low, one call per joke at most.

## Coherence

For a video scene:

- One place per scene: one biome, one source pack. A call belongs to its bed. (A video rule; in a game, a shared pack is provenance, and coherence comes from the identity's family rules, checked in context.)
- One music track per piece unless the edit marks a change.
- Recognise every layer with `audio_tag.py` before mixing: a bed with a music loop inside, or a "silence" file, ruins the mix silently.

## Keep the voice clear

- **Duck by sidechain.** The requirement is the gap during speech; ducking is how to hold it without burying the music in the pauses. The approved shorts dip the music about 3 LU between speech and pauses. The approved cutter's settings: music 3:1, threshold about 3.8 dB under the voice's integrated LUFS, attack 20 ms, release 400 ms; beds 8:1, threshold about 13.3 dB under, attack 10 ms, release 350 ms (`sidechaincompress`; `render/render_mix.py` uses exactly these). A threshold is an absolute level: keep it relative to the voice, or a hotter voice ducks harder. Deeper ducking (lower threshold, 6:1 and up on music) pumps between words.
- **Pad the key.** `sidechaincompress` stops when its key ends: pad it (`apad=whole_dur=TOTAL`). Unpadded, one export went out with the music silent for its last third.
- **Carve frequencies, not only gain.** High-pass a bed at about 120-150 Hz under a voice; if music still competes, a gentle 2-4 dB dip around 2-4 kHz on the music while voice plays. Compare the voice's and bed's band shares (`audio_index.py show`): two layers peaking in the same band mask each other.
- **Bright beds** (most energy above 3.5 kHz: insects, crickets, rain) read louder than plain RMS says, so measure in LUFS, not RMS (an approved cricket bed, 77% bright, sat 32 LU under). LUFS does not predict masking or fatigue, and brightness does not set a gain by itself: a bright bed is a reason to review its band shares against the voice and ask for a listen, not an automatic extra cut.
- **Bursts in a bed** (LRA near 18) collide with lines. Map the bursts and cap them, or move the bed.

## Place effects

- Align each effect's **loudest instant** (measure it; files rarely start on it) to the visual contact.
- Calls and stingers go in pauses, never under a line.
- Short fades on every cut sound (5-20 ms in, longer out) to avoid clicks.
- Repetitive game taps: vary nothing you did not record, but check a fast sequence does not stack into a level jump.

## Gain staging and render

- Sum with `amix=normalize=0` (normalising divides every layer silently).
- One `loudnorm` at the end, two-pass, on the whole edited audio. About -16 LUFS integrated and -1.5 dBTP is the voice-led short starting point; check the destination's current requirement.
- No layer clips before the final stage: check each stem's true peak after gain.

## Check the render (you cannot listen)

1. Each stem after gain: integrated LUFS (long layers) or true peak (short ones), recorded in the cue sheet.
2. The export in stretches: `volumedetect` per section (`-ss A -to B`). A stretch near -91 dB is silence; a jump of more than about 6 dB between neighbouring stretches with no story reason is an error.
3. Voice against music: compare the **same aligned voice material** after each processing path (the voice stem after gain, ducking and EQ), not a voice-only passage against a different voice-plus-music passage. Adding music does not lower the isolated voice stem, and a change in the summed level does not prove or disprove intelligibility. Check the music-under-voice gap and the ducking depth on the post-gain stems (`mix_check.py`). A number such as a 1-2 dB voice change is a review trigger to calibrate per project, not a pass/fail rule.
4. `audio_tag.py tag` on the final export flags spans to review, never a verdict: scores are independent and uncalibrated and do not measure loudness or prominence ([recognise-and-select.md](recognise-and-select.md)). A window where `Music` scores above `Speech` during a line is a reason to inspect that span's stems and ducking and to ask for a listen there. Only a listener establishes that the words are clear.
5. Report what is still a guess, and **listening pending**.

## Cue sheet

```text
| Layer | File | Excerpt | Cue in/out | Gain | Duck / EQ | Measured after gain | Listening |
| Voice | ep04/voice.wav | whole | 0.0-41.2 | 0 | - | -16.2 LUFS, -2.1 dBTP | pending |
| Bed   | ...           | 0-45 s | 0.0-43.0 | -31 dB | HP 140 Hz, duck 8:1 | -47.3 LUFS | pending |
| Call  | ...           | 4.0-7.5 | 21.3 | -12 dB | in pause | peak -14 dBTP | pending |
```

Keep it in the episode or advert's folder, so a revision changes one line, not the whole mix.

## Accessibility

Short videos are often watched muted: captions carry every spoken line and no key point is carried by sound alone. Avoid sudden loud events: cap bursts and stingers, especially in the first second.

## Game-context audition

For game sounds, inherit the direction contract (identity matrix, cue sheet, transition contracts; `game-audio-direction`, `references/sonic-identity-and-review.md`) rather than the video defaults above. A studio proposal under trial since 2026-11-27:

1. **Same sequence for every candidate.** Render or capture one representative sequence (ordinary play, a quiet stretch, a collision, an outcome, the return to play) with candidate A, then B. Record the seed or path, build and asset versions.
2. **Matched first, then in the mix.** Compare at a declared, peak-safe audition gain, then at the intended runtime gain; keep the two gains apart in the cue sheet. A louder audition never stands in for a better fit.
3. **Repetition at the real rate.** Trigger at the game's measured input rate; meter tail and peak accumulation over the burst (a level jump of a stack, not of one file), check no-repeat and that tuned cues keep their authored pitch.
4. **Collisions and music states.** Play the cue over each music state it can meet and with music off, beside its companions (neighbouring UI, ambience, voice). Check mono and phone output for cancellation and lost content.
5. **Log beside capture.** Pair the event log (requested, scheduled, played, cancelled, expired) with the capture: a request does not prove audibility, and a peak in the mix does not say which source played.
6. **Report in three classes.** Contract checks (missing field, wrong file, broken concurrency, wrong interval), measured flags with timestamps (outlier attack, tail, level, register, density), and questions for the listener (one game? distinguishable meanings? tiring? right thing heard?). Never write "coherent", "pleasant" or "intelligible" from a measurement; the verdict is `listening pending` until a named-context listen.
