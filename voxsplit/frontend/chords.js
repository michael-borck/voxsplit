/* Guitar chord logic for play-along sheets: shapes, capo, key changes and easier swaps.
 * Chords are names such as "C", "F#m" or "B7". A shape is six frets from the low E string,
 * null for a string that is not played.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.VoxChords = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
  const LETTERS = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  const OPEN_STRINGS = [40, 45, 50, 55, 59, 64]; // MIDI notes, low E to high E
  const MAX_CAPO = 7;

  const EASY_SHAPES = {
    C: "x32010", A: "x02220", G: "320003", E: "022100", D: "xx0232",
    Am: "x02210", Em: "022000", Dm: "xx0231",
    E7: "020100", A7: "x02020", D7: "xx0212", G7: "320001", C7: "x32310", B7: "x21202",
    Fmaj7: "xx3210",
  };
  const BARRE_E = { "": [0, 2, 2, 1, 0, 0], m: [0, 2, 2, 0, 0, 0], 7: [0, 2, 0, 1, 0, 0] };
  const BARRE_A = { "": [null, 0, 2, 2, 2, 0], m: [null, 0, 2, 2, 1, 0], 7: [null, 0, 2, 0, 2, 0] };

  const mod12 = (n) => ((n % 12) + 12) % 12;

  function parse(name) {
    const m = /^([A-G])([#b]?)(m|7)?$/.exec(name || "");
    if (!m) return null;
    const accidental = m[2] === "#" ? 1 : m[2] === "b" ? -1 : 0;
    return { root: mod12(LETTERS[m[1]] + accidental), kind: m[3] || "" };
  }

  function transpose(name, semitones) {
    const chord = parse(name);
    return chord ? NAMES[mod12(chord.root + semitones)] + chord.kind : name;
  }

  const isEasy = (name) => name in EASY_SHAPES;

  /* A beginner's stand-in for a hard chord, or the chord itself if there is none. */
  function easier(name) {
    if (isEasy(name)) return name;
    if (name === "F") return "Fmaj7";
    const chord = parse(name);
    if (chord && chord.kind === "m") {
      const relative = NAMES[mod12(chord.root + 3)]; // shares two of its three notes
      if (isEasy(relative)) return relative;
    }
    return name;
  }

  function shape(name) {
    if (isEasy(name)) return [...EASY_SHAPES[name]].map((c) => (c === "x" ? null : Number(c)));
    const chord = parse(name);
    if (!chord) return null;
    const onE = mod12(chord.root - 4);
    const onA = mod12(chord.root - 9);
    const [fret, barre] = onE <= onA ? [onE, BARRE_E] : [onA, BARRE_A];
    return barre[chord.kind].map((f) => (f === null ? null : f + fret));
  }

  /* MIDI notes heard when a shape is played, or null where a string is silent. */
  function notes(name, capo = 0) {
    const frets = shape(name);
    return frets && frets.map((f, i) => (f === null ? null : OPEN_STRINGS[i] + f + capo));
  }

  /* What to play for a chord in the song, given the key change and capo. */
  function toPlay(name, { key = 0, capo = 0, easy = true } = {}) {
    const played = transpose(name, key - capo);
    return easy ? easier(played) : played;
  }

  /* The capo position with the most time on easy shapes, preferring real chords and low frets. */
  function bestCapo(changes, key = 0, easy = true) {
    const seconds = {};
    let total = 0;
    changes.forEach((c, i) => {
      const next = changes[i + 1];
      if (!c.chord || !next) return;
      seconds[c.chord] = (seconds[c.chord] || 0) + next.time - c.time;
      total += next.time - c.time;
    });
    let best = 0;
    let bestScore = -Infinity;
    for (let capo = 0; capo <= MAX_CAPO; capo++) {
      let score = -0.02 * capo;
      for (const [chord, time] of Object.entries(seconds)) {
        const played = transpose(chord, key - capo);
        const value = isEasy(played) ? 1 : easy && isEasy(easier(played)) ? 0.6 : 0;
        score += (value * time) / total;
      }
      if (score > bestScore + 1e-9) {
        best = capo;
        bestScore = score;
      }
    }
    return best;
  }

  return { MAX_CAPO, parse, transpose, isEasy, easier, shape, notes, toPlay, bestCapo };
});
