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

The last two are optional. A player that does not know them can ignore them, and must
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
