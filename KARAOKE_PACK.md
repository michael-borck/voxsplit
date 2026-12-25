# Karaoke pack format

What VoxSplit writes and what a player such as
[Karaoke Stage](https://github.com/retroverse-studios/karaoke-stage) can do with it.
All files in a pack share the same `<Title>`, in a ZIP or a plain folder.

| File | In the pack | Contents |
|---|---|---|
| `<Title>.mp3` | always | The track to play |
| `<Title>.lrc` | always | Enhanced LRC, usually with word times |
| `<Title>.melody.json` | when a melody could be tracked | The sung pitch, for scoring |
| `<Title>.vocals.mp3` | `vocal_slider` style only | The lead vocal on its own |
| `<Title>.chords.json` | when a play-along sheet was made | Chords and beats |

The last three are optional. A player that does not know them can ignore them, and must
not list `<Title>.vocals.mp3` as a song.

## Vocal level: `<Title>.vocals.mp3`

When this file is present, `<Title>.mp3` has no lead vocal (backing singers may remain).
Both files start at the same moment and have the same length and sample rate.

- Playing both at full volume gives back the original song. 0% is a plain instrumental.
- They must start, pause and seek together. A few milliseconds of drift is audible, so
  play both from one clock (for example two `AudioBufferSourceNode`s in one `AudioContext`)
  rather than two independent media elements.
- When the file is absent, the vocals cannot be adjusted: hide or disable the control.

## Scoring: `<Title>.melody.json`

```json
{"format": "karaoke-melody", "version": 1, "step": 0.02, "midi": [null, null, 62.1, 62.0]}
```

- `midi[i]` is the pitch the lead sings at `i * step` seconds into the track.
- Pitches are MIDI note numbers with a decimal part: 69.0 is A4 (440 Hz), 1.0 is a semitone.
  `hz = 440 * 2 ** ((midi - 69) / 12)`.
- `null` means nothing is being sung, so do not score that moment.
- Reject a `format` or `version` you do not know, and carry on as if the file were absent.

To score, compare the microphone pitch with `midi[round(t / step)]`, where `t` is the
playback position. The microphone runs late (output, input and analysis delay), so take the
best match over roughly the last 0.2 s instead of one instant. Treat octaves as equal so
anyone can sing any song.

The melody is measured from the recording, so it includes slides, vibrato and ad-libs, and
has occasional wrong notes. A tolerance of about one semitone suits it.

## Chords: `<Title>.chords.json`

```json
{"format": "karaoke-chords", "version": 1, "tuning_cents": 0,
 "beats": [0.52, 1.41], "downbeats": [0.52],
 "chords": [{"time": 0.52, "chord": "C"}, {"time": 4.1, "chord": "Am"}, {"time": 210.0, "chord": null}]}
```

- Each chord lasts until the next entry's `time`, in seconds into the track. `null` means no chord.
- A chord is a root (`C C# D Eb E F F# G Ab A Bb B`) followed by nothing (major), `m` or `7`.
- `beats` are the times to strum, and `downbeats` the first beat of each bar.
- `tuning_cents` is how far the recording is from standard tuning (-36 is 36 cents flat). When it
  is not 0, a guitar in standard tuning sounds out against `<Title>.mp3`. Correct the playback
  pitch by `-tuning_cents`, or tell the player.
- Reject a `format` or `version` you do not know, and carry on as if the file were absent.
