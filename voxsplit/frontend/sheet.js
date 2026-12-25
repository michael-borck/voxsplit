/* Play-along sheet page: chords over timed lyrics, practice audio and a strummed guitar. */
const $ = (id) => document.getElementById(id);
const audio = $("audio");
const partSelect = $("part");
const guitarSlider = $("guitar");
const speedSelect = $("speed");
const keySelect = $("key");
const capoSelect = $("capo");
const easyToggle = $("easy");

const MAX_KEY = 6;
const GAP_SECONDS = 5; // a longer pause between sung lines gets its own row of chords
const jobId = new URLSearchParams(location.search).get("job") || "";
const apiBase = `/api/jobs/${encodeURIComponent(jobId)}/play-along`;
const settingsKey = `voxsplit-sheet-${jobId}`;

let sheet = null; // API response
let changes = []; // [{time, chord}] in the song's own key
let rows = []; // [{time, el}]
let activeRow = null;
let shownChord = null;
let resume = null; // {time, playing} to restore once new audio has loaded

const options = () => ({
  key: Number(keySelect.value),
  capo: Number(capoSelect.value),
  easy: easyToggle.checked,
});
const played = (chord) => VoxChords.toPlay(chord, options());

function changeAt(seconds) {
  let lo = 0;
  let hi = changes.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (changes[mid].time <= seconds) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

/* ---------- drawing ---------- */

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function diagram(name) {
  const frets = VoxChords.shape(name);
  const pressed = frets.filter((f) => f);
  const low = Math.max(...pressed) > 4 ? Math.min(...pressed) : 1;
  const spoken = frets.map((f) => (f === null ? "not played" : f)).join(", ");
  let svg = `<svg width="86" height="96" viewBox="0 0 86 96" role="img" aria-label="${name} frets: ${spoken}" stroke="currentColor" fill="currentColor">`;
  for (let s = 0; s < 6; s++) svg += `<path d="M${16 + s * 12} 18V90"/>`;
  for (let f = 0; f < 5; f++) {
    svg += `<path d="M16 ${18 + f * 18}H76" stroke-width="${f === 0 && low === 1 ? 4 : 1}"/>`;
  }
  frets.forEach((f, s) => {
    const x = 16 + s * 12;
    svg += f
      ? `<circle cx="${x}" cy="${27 + (f - low) * 18}" r="5"/>`
      : `<text x="${x}" y="12" font-size="11" text-anchor="middle" stroke="none">${f === 0 ? "o" : "x"}</text>`;
  });
  if (low > 1) svg += `<text x="0" y="31" font-size="11" stroke="none">${low}</text>`;
  return `${svg}</svg>`;
}

function drawCard(node, label, chord) {
  node.textContent = "";
  if (label) node.append(el("small", "", label));
  const name = chord ? played(chord) : null;
  node.append(el("b", "", name || "–"));
  if (name) node.insertAdjacentHTML("beforeend", diagram(name)); // names come from a fixed set
}

function addWord(row, chordText, word, held = false) {
  const box = el("span", "sheet-word");
  box.append(el("span", held ? "sheet-chord held" : "sheet-chord", chordText), word);
  row.append(box);
}

function addRow(start, end, words) {
  const inRow = changes.filter((c) => c.chord && c.time >= start - 0.15 && c.time < end - 0.15);
  const row = el("button", "sheet-line");
  row.type = "button";
  const heldFrom = changes[changeAt(start)]?.chord;
  let used = 0;
  words.forEach((word, i) => {
    const until = words[i + 1]?.time ?? word.time + 1.5;
    const names = [];
    while (used < inRow.length && inRow[used].time < until - 0.12) names.push(played(inRow[used++].chord));
    const held = !names.length && i === 0 && heldFrom;
    addWord(row, held ? played(heldFrom) : names.join(" "), word.text, Boolean(held));
  });
  for (const change of inRow.slice(used)) addWord(row, played(change.chord), "♪");
  if (!row.childNodes.length) return;
  row.addEventListener("click", () => playFrom(start));
  $("lines").append(row);
  rows.push({ time: start, el: row });
}

function lyricLines() {
  if (!sheet.lrc) return [];
  return VoxLrc.parseLrc(sheet.lrc)
    .lines.filter((line) => !line.isBreak && String(line.text || "").trim())
    .map((line) => ({
      time: line.time,
      words: line.words?.length ? line.words : [{ time: line.time, text: line.text }],
    }));
}

function draw() {
  const { key, capo, easy } = options();
  const distinct = [...new Set(changes.map((c) => c.chord).filter(Boolean))];
  const shapes = $("shapes");
  shapes.textContent = "";
  for (const name of new Set(distinct.map(played))) {
    const card = el("div", "chord-card");
    card.append(el("b", "", name));
    card.insertAdjacentHTML("beforeend", diagram(name));
    shapes.append(card);
  }

  const swaps = distinct
    .map((c) => [VoxChords.transpose(c, key - capo), played(c)])
    .filter(([real, easier]) => easy && real !== easier)
    .map(([real, easier]) => `${easier} instead of ${real}`);
  $("howto").textContent = [
    capo ? `Put the capo on fret ${capo}, then play these shapes.` : "No capo needed.",
    swaps.length ? `To keep it easy, this uses ${swaps.join(" and ")}.` : "",
  ].join(" ");

  $("lines").textContent = "";
  rows = [];
  activeRow = null;
  const songEnd = changes[changes.length - 1].time;
  const lines = lyricLines();
  if (!lines.length) {
    // No lyrics: one row per four bars, or per 16 seconds if the bars are unknown.
    const bars = (sheet.downbeats || []).filter((_, i) => i % 4 === 0);
    const starts = bars.length > 1 ? bars : Array.from({ length: Math.ceil(songEnd / 16) }, (_, i) => i * 16);
    if (starts[0] > 0.5) starts.unshift(0);
    starts.forEach((start, i) => addRow(start, starts[i + 1] ?? songEnd, []));
  } else {
    if (lines[0].time > 1) addRow(0, lines[0].time, []);
    lines.forEach((line, i) => {
      const next = lines[i + 1]?.time ?? songEnd;
      const sungUntil = line.words[line.words.length - 1].time + 1.5;
      if (next - sungUntil > GAP_SECONDS) {
        addRow(line.time, sungUntil, line.words);
        addRow(sungUntil, next, []);
      } else {
        addRow(line.time, next, line.words);
      }
    });
  }
  shownChord = null;
}

function follow() {
  const t = audio.currentTime;
  const index = changeAt(t);
  if (index !== shownChord) {
    shownChord = index;
    drawCard($("now"), "Now", changes[index]?.chord);
    drawCard($("next"), "Next", changes.slice(index + 1).find((c) => c.chord)?.chord);
  }
  let current = null;
  for (const row of rows) if (row.time <= t + 0.05) current = row.el;
  if (current !== activeRow) {
    activeRow?.classList.remove("active");
    activeRow = current;
    current?.classList.add("active");
    if (current && !audio.paused) current.scrollIntoView({ block: "center", behavior: "smooth" });
  }
  requestAnimationFrame(follow);
}

/* ---------- guitar ---------- */

const guitar = {
  context: null,
  volume: null,
  strings: new Map(),
  voices: new Set(),
  nextBeat: 0,

  start() {
    if (!this.context) {
      this.context = new AudioContext();
      this.volume = this.context.createGain();
      this.volume.connect(this.context.destination);
      this.setVolume();
    }
    this.context.resume();
  },

  setVolume() {
    if (this.volume) this.volume.gain.value = (Number(guitarSlider.value) / 100) * 0.35;
  },

  /* A plucked string (Karplus-Strong): a burst of noise going round a decaying loop. */
  string(midi) {
    if (this.strings.has(midi)) return this.strings.get(midi);
    const rate = this.context.sampleRate;
    const period = rate / (440 * 2 ** ((midi - 69) / 12)) - 0.5; // the averaging adds half a sample
    const whole = Math.floor(period);
    const part = period - whole;
    const buffer = this.context.createBuffer(1, Math.floor(rate * 2.5), rate);
    const out = buffer.getChannelData(0);
    let previous = 0;
    for (let i = 0; i <= whole + 1; i++) {
      previous = 0.5 * previous + 0.5 * (Math.random() * 2 - 1);
      out[i] = previous;
    }
    for (let i = whole + 2; i < out.length; i++) {
      const a = out[i - whole] * (1 - part) + out[i - whole - 1] * part;
      const b = out[i - whole - 1] * (1 - part) + out[i - whole - 2] * part;
      out[i] = 0.9965 * 0.5 * (a + b);
    }
    this.strings.set(midi, buffer);
    return buffer;
  },

  strum(chord, when, accent) {
    const { capo } = options();
    // One strum rings until the next, as on a real guitar.
    this.silence(when);
    VoxChords.notes(played(chord), capo).forEach((midi, i) => {
      if (midi === null) return;
      const source = this.context.createBufferSource();
      const gain = this.context.createGain();
      source.buffer = this.string(midi);
      gain.gain.value = accent ? 1 : 0.6;
      source.connect(gain).connect(this.volume);
      source.start(when + i * 0.012);
      const voice = { source, gain };
      this.voices.add(voice);
      source.onended = () => this.voices.delete(voice);
    });
  },

  silence(when = this.context?.currentTime ?? 0) {
    for (const { source, gain } of this.voices) {
      gain.gain.setTargetAtTime(0, when, 0.015);
      source.stop(when + 0.1);
    }
  },

  /* Jump to the right beat after a seek, key change or pause. */
  resync() {
    if (!this.context) return;
    this.silence();
    const from = audio.currentTime - 0.02;
    this.nextBeat = beats.findIndex((b) => b.time >= from);
    if (this.nextBeat < 0) this.nextBeat = beats.length;
  },

  /* Runs often and queues the strums due in the next moment, so timing is exact. */
  schedule() {
    if (!this.context || audio.paused || audio.seeking || audio.readyState < 3) return;
    const now = this.context.currentTime;
    while (this.nextBeat < beats.length) {
      const beat = beats[this.nextBeat];
      const wait = (beat.time - audio.currentTime) / audio.playbackRate;
      if (wait > 0.15) break;
      if (wait > -0.05) {
        if (beat.chord) this.strum(beat.chord, now + Math.max(0, wait), beat.accent);
        else this.silence(now + Math.max(0, wait));
      }
      this.nextBeat++;
    }
  },
};

let beats = []; // [{time, chord, accent}]

function buildBeats() {
  const times = sheet.beats?.length > 1 ? sheet.beats : changes.map((c) => c.time);
  let sinceChange = 0;
  beats = times.map((time, i) => {
    const chord = changes[changeAt(time + 0.05)]?.chord || null;
    const before = i ? changes[changeAt(times[i - 1] + 0.05)]?.chord || null : undefined;
    sinceChange = chord === before ? sinceChange + 1 : 0;
    return { time, chord, accent: sinceChange % 2 === 0 };
  });
}

/* ---------- controls ---------- */

function loadAudio() {
  const part = partSelect.value === "off" ? "backing" : partSelect.value;
  const url = `${apiBase}/audio/${part}?key=${keySelect.value}`;
  audio.muted = partSelect.value === "off";
  if (audio.getAttribute("src") === url) return;
  // Kept until something loads, so a second change meanwhile doesn't lose the place.
  resume ??= { time: audio.currentTime, playing: !audio.paused };
  $("audio-status").textContent = "Preparing the audio…";
  $("audio-status").hidden = false;
  audio.src = url;
}

function audioLoaded() {
  audio.playbackRate = Number(speedSelect.value);
  $("audio-status").hidden = true;
  const { time, playing } = resume || { time: 0, playing: false };
  resume = null;
  audio.currentTime = time;
  if (playing) audio.play().catch(() => {});
}

function playFrom(seconds) {
  if (resume) {
    resume = { time: seconds, playing: true };
    return;
  }
  audio.currentTime = seconds;
  audio.play().catch(() => {});
}

function saveSettings() {
  const { key, capo, easy } = options();
  try {
    localStorage.setItem(settingsKey, JSON.stringify({ key, capo, easy }));
  } catch {
    // Private browsing: the sheet still works, it just starts fresh next time.
  }
}

function savedSettings() {
  try {
    return JSON.parse(localStorage.getItem(settingsKey)) || {};
  } catch {
    return {};
  }
}

function changed({ pickCapo = false } = {}) {
  if (pickCapo) capoSelect.value = VoxChords.bestCapo(changes, Number(keySelect.value), easyToggle.checked);
  saveSettings();
  draw();
  loadAudio();
  guitar.resync();
}

for (let key = -MAX_KEY; key <= MAX_KEY; key++) {
  const label = key === 0 ? "Original" : `${Math.abs(key)} ${key > 0 ? "higher" : "lower"}`;
  keySelect.add(new Option(label, key));
}
for (let capo = 0; capo <= VoxChords.MAX_CAPO; capo++) capoSelect.add(new Option(capo || "None", capo));

keySelect.addEventListener("change", () => changed({ pickCapo: true }));
easyToggle.addEventListener("change", () => changed({ pickCapo: true }));
capoSelect.addEventListener("change", () => changed());
partSelect.addEventListener("change", loadAudio);
speedSelect.addEventListener("change", () => {
  audio.playbackRate = Number(speedSelect.value);
  guitar.resync();
});
guitarSlider.addEventListener("input", () => guitar.setVolume());
$("print").addEventListener("click", () => window.print());
audio.addEventListener("play", () => {
  guitar.start();
  guitar.resync();
});
audio.addEventListener("pause", () => guitar.silence());
audio.addEventListener("loadedmetadata", audioLoaded);
audio.addEventListener("seeked", () => guitar.resync());
audio.addEventListener("error", () => {
  $("audio-status").textContent = "The audio could not be loaded. The chords below still work.";
  $("audio-status").hidden = false;
});

async function init() {
  try {
    const res = await fetch(apiBase);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || res.statusText);
    if (body.format !== "karaoke-chords" || body.version !== 1) throw new Error("Unknown chord file version");
    sheet = body;
  } catch (err) {
    $("message").textContent = `Could not open this sheet: ${err.message}`;
    return;
  }
  changes = sheet.chords;
  $("title").textContent = sheet.title;
  $("artist").textContent = sheet.artist || "";
  $("artist").hidden = !sheet.artist;
  document.title = `${sheet.title} — Play-along sheet`;
  if (!sheet.has_vocals) partSelect.value = "backing";

  const saved = savedSettings();
  easyToggle.checked = saved.easy ?? true;
  keySelect.value = saved.key ?? 0;
  capoSelect.value = saved.capo ?? VoxChords.bestCapo(changes, Number(keySelect.value), easyToggle.checked);

  buildBeats();
  $("message").hidden = true;
  $("sheet").hidden = false;
  $("bar").hidden = false;
  draw();
  loadAudio();
  setInterval(() => guitar.schedule(), 40);
  follow();
}

init();
