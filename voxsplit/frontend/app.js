const fileInput = document.getElementById("file-input");
const browseBtn = document.getElementById("browse");
const dropzone = document.getElementById("dropzone");
const fileName = document.getElementById("file-name");
const uploadError = document.getElementById("upload-error");
const modelSelect = document.getElementById("model-select");
const formatSelect = document.getElementById("format-select");
const splitBtn = document.getElementById("split-btn");
const karaokeToggle = document.getElementById("karaoke-toggle");
const playAlongToggle = document.getElementById("play-along-toggle");
const playAlongHint = document.getElementById("play-along-hint");
const karaokeOptions = document.getElementById("karaoke-options");
const karaokeHint = document.getElementById("karaoke-hint");
const karaokeTitleInput = document.getElementById("karaoke-title");
const karaokeArtistInput = document.getElementById("karaoke-artist");
const whisperModelSelect = document.getElementById("whisper-model");
const karaokeLangInput = document.getElementById("karaoke-lang");
const karaokeStyleSelect = document.getElementById("karaoke-style");
const karaokeLyricsInput = document.getElementById("karaoke-lyrics");
const karaokeLookupToggle = document.getElementById("karaoke-lookup");
const lrclibSearchBtn = document.getElementById("lrclib-search-btn");
const lrclibStatus = document.getElementById("lrclib-status");
const lrclibResults = document.getElementById("lrclib-results");
const jobList = document.getElementById("job-list");
const statusBar = document.getElementById("status-bar");
const warningBanner = document.getElementById("warning-banner");

const ALLOWED_EXTENSIONS = new Set([
  ".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".wma", ".webm", ".mp4", ".mkv", ".mov",
]);

let selectedFile = null;
let modelsLoaded = false;
let uploading = false;
let maxUploadBytes = 500 * 1024 * 1024;
let karaokeTranscriber = null;
let karaokeAligner = null;
let chordDetector = null;
let defaultKaraokeModel = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt";
let dragDepth = 0;
const pollers = new Map();

function showUploadError(msg) {
  if (!msg) {
    uploadError.hidden = true;
    uploadError.textContent = "";
    return;
  }
  uploadError.textContent = msg;
  uploadError.hidden = false;
}

function updateSplitButton() {
  splitBtn.disabled = uploading || !selectedFile || !modelsLoaded || !modelSelect.value;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDuration(seconds) {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return "";
  const s = Math.round(seconds);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}m ${rem}s`;
}

function fileExtension(name) {
  const idx = name.lastIndexOf(".");
  return idx >= 0 ? name.slice(idx).toLowerCase() : "";
}

function defaultSongTitle(filename) {
  return String(filename || "")
    .replace(/\.(?:wav|mp3|flac|ogg|opus|m4a|aac|wma|webm|mp4|mkv|mov)$/i, "")
    .replace(/\s*\[[A-Za-z0-9_-]{8,15}\]\s*$/, "")
    .replace(
      /\s*[(\[](?:official\s+(?:music\s+)?(?:video|audio|lyric\s+video|visualizer)|lyric\s+video|lyrics|audio|hd|4k|hq|remastered(?:\s+\d{4})?)[)\]]\s*/gi,
      " "
    )
    .replace(/\s+/g, " ")
    .trim();
}

function selectFile(file) {
  showUploadError("");
  if (!file) {
    selectedFile = null;
    fileName.textContent = "";
    updateSplitButton();
    return;
  }
  const ext = fileExtension(file.name);
  if (!ALLOWED_EXTENSIONS.has(ext)) {
    selectedFile = null;
    fileName.textContent = "";
    showUploadError(
      `Unsupported file type (${ext || "unknown"}). Use WAV, MP3, FLAC, OGG, OPUS, M4A, AAC, WMA, WEBM, MP4, MKV, or MOV.`
    );
    updateSplitButton();
    return;
  }
  if (file.size === 0) {
    selectedFile = null;
    fileName.textContent = "";
    showUploadError("Selected file is empty.");
    updateSplitButton();
    return;
  }
  if (file.size > maxUploadBytes) {
    selectedFile = null;
    fileName.textContent = "";
    const limitMb = Math.round(maxUploadBytes / (1024 * 1024));
    showUploadError(`File is too large (${formatBytes(file.size)}). Limit is ${limitMb} MB.`);
    updateSplitButton();
    return;
  }
  selectedFile = file;
  fileName.textContent = `${file.name} (${formatBytes(file.size)})`;
  if (!karaokeTitleInput.value.trim()) {
    karaokeTitleInput.placeholder = defaultSongTitle(file.name) || "Auto from filename";
  }
  updateSplitButton();
}

karaokeToggle.addEventListener("change", () => {
  karaokeOptions.hidden = !karaokeToggle.checked;
  if (karaokeToggle.checked) {
    if (formatSelect.value !== "MP3") formatSelect.value = "MP3";
    // Auto-switch to the SOTA karaoke model (removes lead vocal while keeping harmonies/melody).
    if (modelSelect.value && !modelSelect.value.toLowerCase().includes("kara")) {
      const hasDefault = Array.from(modelSelect.options).some((o) => o.value === defaultKaraokeModel);
      if (hasDefault) modelSelect.value = defaultKaraokeModel;
    }
  }
});

playAlongToggle.addEventListener("change", () => {
  // The karaoke step finds the lyrics that the chords go over.
  if (playAlongToggle.checked && !karaokeToggle.checked) {
    karaokeToggle.checked = true;
    karaokeToggle.dispatchEvent(new Event("change"));
  }
});

async function runLrclibSearch({ query, resultsEl, lyricsEl, titleEl, artistEl, statusEl }) {
  const q = (query || "").trim();
  if (!q) {
    if (statusEl) {
      statusEl.hidden = false;
      statusEl.textContent = "Enter a song title (or select a file) before searching LRCLIB.";
    }
    return;
  }
  resultsEl.hidden = false;
  resultsEl.innerHTML = '<p class="muted" style="margin:0.25rem 0">Searching lrclib.net…</p>';
  try {
    const res = await fetch(`/api/karaoke/lrclib?q=${encodeURIComponent(q)}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const items = await res.json();
    if (!items.length) {
      resultsEl.innerHTML = '<p class="muted" style="margin:0.25rem 0">No matches found on LRCLIB — try simplifying the title.</p>';
      return;
    }
    resultsEl.innerHTML = "";
    for (const item of items.slice(0, 6)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "lrclib-item";
      const dur = item.duration ? ` · ${formatDuration(item.duration)}` : "";
      const badge = item.has_synced
        ? '<span class="pill accel-mps">Synced .lrc</span>'
        : '<span class="pill">Plain lyrics</span>';
      btn.innerHTML = `
        <span class="lrclib-item-text">
          <strong>${escapeHtml(item.track_name)}</strong>
          <span class="muted">${escapeHtml(item.artist_name)}${escapeHtml(dur)}</span>
        </span>
        ${badge}
      `;
      btn.addEventListener("click", () => {
        if (item.has_synced && item.synced_lyrics) {
          lyricsEl.value = item.synced_lyrics;
          if (statusEl) {
            statusEl.hidden = false;
            statusEl.textContent =
              karaokeAligner
                ? "Loaded synced .lrc — word timings will be added from the vocals."
                : "Loaded synced .lrc (tip: if your video has a long intro, use Shift all in Edit Lyrics).";
          }
        } else if (item.plain_lyrics) {
          lyricsEl.value = item.plain_lyrics;
          if (statusEl) {
            statusEl.hidden = false;
            statusEl.textContent = karaokeAligner
              ? `Loaded plain lyrics — ${karaokeAligner} will forced-align them to the vocals.`
              : "Loaded plain lyrics to guide Whisper transcription.";
          }
        }
        if (titleEl && !titleEl.value.trim() && item.track_name) titleEl.value = item.track_name;
        if (artistEl && !artistEl.value.trim() && item.artist_name) artistEl.value = item.artist_name;
        resultsEl.hidden = true;
      });
      resultsEl.appendChild(btn);
    }
  } catch (err) {
    resultsEl.innerHTML = `<p class="job-error" style="margin:0.25rem 0">${escapeHtml(err.message)}</p>`;
  }
}

lrclibSearchBtn.addEventListener("click", () => {
  const titleVal = karaokeTitleInput.value.trim() || (selectedFile ? defaultSongTitle(selectedFile.name) : "");
  const artistVal = karaokeArtistInput.value.trim();
  const q = [artistVal, titleVal].filter(Boolean).join(" ");
  runLrclibSearch({
    query: q,
    resultsEl: lrclibResults,
    lyricsEl: karaokeLyricsInput,
    titleEl: karaokeTitleInput,
    artistEl: karaokeArtistInput,
    statusEl: lrclibStatus,
  });
});

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const info = await res.json();
    if (info.max_upload_mb) {
      maxUploadBytes = info.max_upload_mb * 1024 * 1024;
    }
    if (Array.isArray(info.formats) && info.formats.length > 0) {
      const current = formatSelect.value;
      formatSelect.innerHTML = "";
      for (const fmt of info.formats) {
        const opt = document.createElement("option");
        opt.value = fmt;
        opt.textContent = fmt;
        formatSelect.appendChild(opt);
      }
      if (info.formats.includes(current)) formatSelect.value = current;
    }
    karaokeTranscriber = info.karaoke_transcriber || null;
    karaokeAligner = info.karaoke_aligner || null;
    chordDetector = info.chord_detector || null;
    playAlongToggle.disabled = !chordDetector;
    playAlongHint.innerHTML = "Play-along sheets need <code>pip install 'voxsplit[chords]'</code>.";
    playAlongHint.hidden = Boolean(chordDetector);
    if (info.default_karaoke_model) {
      defaultKaraokeModel = info.default_karaoke_model;
    }
    if (!karaokeTranscriber) {
      karaokeHint.innerHTML =
        "Auto-transcription needs <code>pip install 'voxsplit[karaoke]'</code> (faster-whisper + stable-ts). " +
        "Without it, use <strong>Search LRCLIB</strong> or paste timed <code>.lrc</code> lyrics below.";
      karaokeHint.hidden = false;
    } else {
      karaokeHint.hidden = true;
    }

    const accel = String(info.accelerator || "cpu").toUpperCase();
    statusBar.innerHTML = "";
    const accelPill = document.createElement("span");
    accelPill.className = `pill accel-${escapeHtml(String(info.accelerator || "cpu").toLowerCase())}`;
    accelPill.textContent = `Accelerator: ${accel}`;
    statusBar.appendChild(accelPill);

    if (karaokeTranscriber) {
      const kPill = document.createElement("span");
      kPill.className = "pill accel-mps";
      kPill.textContent = karaokeAligner
        ? `Lyrics AI: ${karaokeTranscriber} + ${karaokeAligner}`
        : `Lyrics AI: ${karaokeTranscriber}`;
      statusBar.appendChild(kPill);
    }

    if (info.version) {
      const verPill = document.createElement("span");
      verPill.className = "pill";
      verPill.textContent = `v${info.version}`;
      statusBar.appendChild(verPill);
    }

    if (info.ffmpeg === false) {
      warningBanner.textContent =
        "ffmpeg was not found on PATH — non-WAV input, MP3/FLAC output, and Karaoke MP3 encoding require ffmpeg.";
      warningBanner.hidden = false;
    }
  } catch {
    // Non-fatal
  }
}

async function loadModels() {
  try {
    const res = await fetch("/api/models");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const models = await res.json();
    modelSelect.innerHTML = "";

    const byFamily = new Map();
    for (const m of models) {
      const fam = m.family || "Models";
      if (!byFamily.has(fam)) byFamily.set(fam, []);
      byFamily.get(fam).push(m);
    }

    for (const [family, items] of byFamily.entries()) {
      const group = document.createElement("optgroup");
      group.label = family;
      for (const m of items) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = `${m.id} — ${m.note} (${m.stems} stems)`;
        group.appendChild(opt);
      }
      modelSelect.appendChild(group);
    }

    modelSelect.disabled = false;
    modelsLoaded = true;
    updateSplitButton();
  } catch (err) {
    modelSelect.innerHTML = '<option value="">Failed to load models</option>';
    showUploadError(`Could not load model list (${err.message}). Check that the VoxSplit server is running.`);
  }
}

browseBtn.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  selectFile(fileInput.files[0] || null);
});

dropzone.addEventListener("dragenter", (e) => {
  e.preventDefault();
  dragDepth += 1;
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
});

dropzone.addEventListener("dragleave", (e) => {
  e.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) selectFile(file);
});

splitBtn.addEventListener("click", async () => {
  if (!selectedFile || !modelsLoaded) return;
  uploading = true;
  showUploadError("");
  updateSplitButton();
  splitBtn.textContent = "Uploading…";
  try {
    const form = new FormData();
    form.append("file", selectedFile);
    form.append("model", modelSelect.value);
    form.append("output_format", formatSelect.value);
    if (karaokeToggle.checked) {
      form.append("karaoke", "true");
      if (karaokeTitleInput.value.trim()) form.append("title", karaokeTitleInput.value.trim());
      if (karaokeArtistInput.value.trim()) form.append("artist", karaokeArtistInput.value.trim());
      if (karaokeLyricsInput.value.trim()) form.append("lyrics", karaokeLyricsInput.value.trim());
      form.append("whisper_model", whisperModelSelect.value);
      form.append("backing_style", karaokeStyleSelect.value);
      form.append("lyrics_lookup", karaokeLookupToggle.checked ? "true" : "false");
      if (karaokeLangInput.value.trim()) form.append("language", karaokeLangInput.value.trim());
    }
    if (playAlongToggle.checked) form.append("play_along", "true");
    const res = await fetch("/api/jobs", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Upload failed");
    }
    const job = await res.json();
    addJobCard(job, { append: false });
    pollJob(job.id);
    selectedFile = null;
    fileInput.value = "";
    fileName.textContent = "";
    karaokeTitleInput.value = "";
    karaokeTitleInput.placeholder = "Auto from filename";
    karaokeArtistInput.value = "";
    karaokeLyricsInput.value = "";
    lrclibResults.hidden = true;
    lrclibStatus.hidden = true;
  } catch (err) {
    showUploadError(err.message || "Upload failed");
  } finally {
    uploading = false;
    splitBtn.textContent = "Split";
    updateSplitButton();
  }
});

function stemLabel(path) {
  const base = String(path || "").split(/[/\\]/).pop() || "";
  const paren = base.match(/_\(([^)]+)\)(?:_|\.)/);
  if (paren) return paren[1].replace(/_/g, " ");
  const plain = base.match(/_(vocals|instrumental|drums|bass|other|no_vocals|dry|noise|no_noise)\.[^.]+$/i);
  if (plain) return plain[1].replace(/_/g, " ");
  return base;
}

function ensureEmptyState() {
  if (!jobList.querySelector(".job") && !jobList.querySelector(".empty")) {
    const p = document.createElement("p");
    p.className = "empty";
    p.textContent = "No jobs yet — split your first song above.";
    jobList.appendChild(p);
  }
}

async function deleteJob(jobId, card) {
  stopPolling(jobId);
  try {
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
    if (!res.ok && res.status !== 404) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Delete failed");
    }
    card.remove();
    ensureEmptyState();
  } catch (err) {
    showUploadError(`Could not delete job: ${err.message}`);
  }
}

function addJobCard(job, { append = false } = {}) {
  const empty = jobList.querySelector(".empty");
  if (empty) empty.remove();

  const existing = document.getElementById(`job-${job.id}`);
  if (existing) {
    renderJobBody(existing, job);
    return;
  }

  const div = document.createElement("div");
  div.className = "job";
  div.id = `job-${job.id}`;
  const fmt = job.output_format ? ` · ${escapeHtml(job.output_format)}` : "";
  div.innerHTML = `
    <div class="job-head">
      <div class="job-meta">
        <span class="job-title">${escapeHtml(job.filename)}</span>
        <span class="job-model">${escapeHtml(job.model)}${fmt}</span>
      </div>
      <div class="job-actions">
        <span class="job-duration"></span>
        <span class="status ${escapeHtml(job.status)}">${escapeHtml(job.status)}</span>
        <button type="button" class="delete-btn" title="Delete job" aria-label="Delete job">&times;</button>
      </div>
    </div>
    <div class="job-body"></div>
  `;
  div.querySelector(".delete-btn").addEventListener("click", () => deleteJob(job.id, div));

  if (append) {
    jobList.appendChild(div);
  } else {
    jobList.prepend(div);
  }
  renderJobBody(div, job);
}

const PHASE_LABELS = {
  queued: "Waiting in queue…",
  loading_model: "Loading model (downloads on first use)…",
  separating: "Separating stems…",
  writing: "Finalizing stems…",
  synthesizing_melody: "Synthesizing guide melody from vocals…",
  transcribing: "Transcribing vocals to word-timed .lrc…",
  tracking_melody: "Tracking the melody for scoring…",
  finding_lyrics: "Looking up lyrics on lrclib.net…",
  aligning: "Forced-aligning lyrics to vocals (stable-ts)…",
  finding_chords: "Finding the chords and beats…",
  packaging: "Building Karaoke Stage pack (.mp3 + .lrc)…",
};

const BACKING_STYLE_LABELS = {
  dulled: "Dulled Vocals",
  synth_melody: "Synth Guide Melody",
  vocal_slider: "Vocal Slider",
  sing_along: "Sing-Along",
  pure: "Pure Instrumental",
  guide_soft: "Soft Vocal Guide",
  guide_medium: "Clear Vocal Guide",
  guide_custom: "Custom Guide",
};

function buildKaraokePanel(card, job) {
  const panel = document.createElement("div");
  panel.className = "karaoke-panel";

  if (job.karaoke_files) {
    const kf = job.karaoke_files;
    const base = `/api/jobs/${encodeURIComponent(job.id)}/files`;
    const cacheBust = job.finished_at ? `?v=${Math.round(job.finished_at)}` : "";
    const zipUrl = `${base}/${encodeURIComponent(kf.zip)}${cacheBust}`;
    const mp3Url = `${base}/${encodeURIComponent(kf.mp3)}${cacheBust}`;
    const lrcUrl = `${base}/${encodeURIComponent(kf.lrc)}${cacheBust}`;
    const matchHint = kf.lyrics_match ? ` title="Lyrics matched on LRCLIB: ${escapeHtml(kf.lyrics_match)}"` : "";
    const sourceBadge = kf.lrc_source ? `<span class="pill"${matchHint}>${escapeHtml(kf.lrc_source)}</span>` : "";
    const styleName = BACKING_STYLE_LABELS[kf.backing_style] || (
      kf.guide_vocal > 0 ? `Guide ${Math.round(kf.guide_vocal * 100)}%` : "Pure Instrumental"
    );
    const styleBadge = `<span class="pill accel-mps">${escapeHtml(styleName)}</span>`;

    panel.innerHTML = `
      <div class="karaoke-panel-head">
        <div class="karaoke-panel-title">
          <strong>Karaoke Stage Pack</strong>
          <span class="muted">${escapeHtml(kf.title)}${kf.artist ? ` — ${escapeHtml(kf.artist)}` : ""}</span>
          ${styleBadge}${sourceBadge}
        </div>
        <div class="karaoke-panel-links">
          <a class="btn-chip primary" href="${zipUrl}" download>Download ZIP</a>
          <a class="btn-chip" href="${mp3Url}" download>.mp3</a>
          <a class="btn-chip" href="${lrcUrl}" download>.lrc</a>
          ${kf.vocals ? `<a class="btn-chip" href="${base}/${encodeURIComponent(kf.vocals)}${cacheBust}" download>.vocals.mp3</a>` : ""}
          ${kf.chords ? `<a class="btn-chip" href="${base}/${encodeURIComponent(kf.chords)}${cacheBust}" download>.chords.json</a>` : ""}
          ${kf.melody ? `<a class="btn-chip" href="${base}/${encodeURIComponent(kf.melody)}${cacheBust}" download>.melody.json</a>` : ""}
          <button type="button" class="btn-chip edit-lrc-btn">Edit Lyrics</button>
          <button type="button" class="btn-chip reprep-karaoke-btn">Re-prep</button>
        </div>
      </div>
      <div class="karaoke-mp3-preview">
        <span class="muted">Karaoke MP3</span>
        <audio controls preload="none" src="${mp3Url}"></audio>
      </div>
      <div class="post-karaoke-form reprep-form" hidden></div>
      <div class="lrc-editor" hidden>
        <div class="lrc-player-bar">
          <div class="lrc-track-tabs">
            <button type="button" class="btn-chip track-btn active" data-track="vocals">Vocals</button>
            <button type="button" class="btn-chip track-btn" data-track="mp3">Instrumental</button>
            <button type="button" class="btn-chip speed-btn" title="Toggle playback speed">1.0&times;</button>
          </div>
          <audio controls preload="metadata" class="lrc-audio"></audio>
        </div>
        <div class="karaoke-preview" aria-live="off">
          <span class="preview-placeholder">Press Play or click any timestamp to preview sync…</span>
        </div>
        <div class="lrc-toolbar">
          <div class="lrc-mode-tabs">
            <button type="button" class="btn-chip mode-btn active" data-mode="visual">Visual (Sync-Safe)</button>
            <button type="button" class="btn-chip mode-btn" data-mode="raw">Raw LRC</button>
          </div>
          <div class="lrc-shift-controls">
            <span class="muted">Shift all:</span>
            <button type="button" class="btn-chip shift-all-btn" data-delta="-0.25">&minus;250ms</button>
            <button type="button" class="btn-chip shift-all-btn" data-delta="-0.05">&minus;50ms</button>
            <button type="button" class="btn-chip shift-all-btn" data-delta="0.05">+50ms</button>
            <button type="button" class="btn-chip shift-all-btn" data-delta="0.25">+250ms</button>
            <button type="button" class="btn-chip add-line-btn" title="Add line at current audio time">+ Line</button>
          </div>
        </div>
        <div class="lrc-visual-hint muted">
          Edit words safely without touching timestamps. Click <strong>▶</strong> to play a line, <strong>Alt+Click</strong> a word to jump to it, or <strong>⏱</strong> to snap a line to the current audio time.
        </div>
        <div class="lrc-lines"></div>
        <textarea class="lrc-textarea" rows="10" spellcheck="false" hidden></textarea>
        <div class="lrc-editor-actions">
          <span class="lrc-status muted"></span>
          <button type="button" class="primary save-lrc-btn">Save &amp; Rebuild ZIP</button>
        </div>
      </div>
    `;

    const editBtn = panel.querySelector(".edit-lrc-btn");
    const editor = panel.querySelector(".lrc-editor");
    const audioEl = panel.querySelector(".lrc-audio");
    const previewEl = panel.querySelector(".karaoke-preview");
    const linesEl = panel.querySelector(".lrc-lines");
    const visualHintEl = panel.querySelector(".lrc-visual-hint");
    const textarea = panel.querySelector(".lrc-textarea");
    const statusEl = panel.querySelector(".lrc-status");
    const saveBtn = panel.querySelector(".save-lrc-btn");
    const speedBtn = panel.querySelector(".speed-btn");
    const vocalsBtn = panel.querySelector('.track-btn[data-track="vocals"]');
    const mp3Btn = panel.querySelector('.track-btn[data-track="mp3"]');
    const visualModeBtn = panel.querySelector('.mode-btn[data-mode="visual"]');
    const rawModeBtn = panel.querySelector('.mode-btn[data-mode="raw"]');
    const addLineBtn = panel.querySelector(".add-line-btn");

    let doc = { meta: [], lines: [] };
    let mode = "visual";
    let loaded = false;
    let trackUrls = { vocals: null, mp3: mp3Url };
    let activeTrack = "mp3";
    let rafId = null;
    let lastActiveKey = "";

    function setTrack(which) {
      const url = trackUrls[which] || trackUrls.mp3;
      if (!url) return;
      const wasPlaying = !audioEl.paused;
      const prevTime = audioEl.currentTime || 0;
      activeTrack = which;
      vocalsBtn.classList.toggle("active", which === "vocals");
      mp3Btn.classList.toggle("active", which === "mp3");
      if (audioEl.getAttribute("src") !== url) {
        audioEl.src = url;
        audioEl.addEventListener(
          "loadedmetadata",
          () => {
            if (prevTime > 0 && prevTime < audioEl.duration) {
              audioEl.currentTime = prevTime;
            }
            if (wasPlaying) audioEl.play().catch(() => {});
          },
          { once: true }
        );
      }
    }

    function seekAndPlay(seconds) {
      const target = Math.max(0, Number(seconds) || 0);
      if (!audioEl.getAttribute("src")) setTrack(activeTrack);
      audioEl.currentTime = target;
      audioEl.play().catch(() => {});
      updateSyncHighlight();
    }

    function sizeWordInput(input) {
      const len = Math.max(2, Math.min(28, (input.value || "").length + 1));
      input.style.width = `${len + 0.6}ch`;
    }

    function renderVisualLines() {
      linesEl.innerHTML = "";
      if (doc.lines.length === 0) {
        linesEl.innerHTML = '<p class="muted" style="margin:0.5rem 0">No timed lines yet — click + Line or switch to Raw LRC.</p>';
        return;
      }

      doc.lines.forEach((line, lineIdx) => {
        const row = document.createElement("div");
        row.className = line.isBreak ? "lrc-row lrc-break-row" : "lrc-row";
        row.dataset.lineIndex = String(lineIdx);

        if (line.isBreak) {
          row.innerHTML = `
            <button type="button" class="lrc-seek-btn" title="Jump to break">&#9654; ${VoxLrc.formatTimestamp(line.time)}</button>
            <span class="lrc-break-label">— instrumental break —</span>
            <button type="button" class="lrc-icon-btn remove-line-btn" title="Remove break">&times;</button>
          `;
          row.querySelector(".lrc-seek-btn").addEventListener("click", () => seekAndPlay(line.time));
          row.querySelector(".remove-line-btn").addEventListener("click", () => {
            doc.lines.splice(lineIdx, 1);
            renderVisualLines();
          });
          linesEl.appendChild(row);
          return;
        }

        const seekBtn = document.createElement("button");
        seekBtn.type = "button";
        seekBtn.className = "lrc-seek-btn";
        seekBtn.title = "Play from this line";
        seekBtn.innerHTML = `&#9654; ${VoxLrc.formatTimestamp(line.time)}`;
        seekBtn.addEventListener("click", () => seekAndPlay(line.time));
        row.appendChild(seekBtn);

        const content = document.createElement("div");
        content.className = "lrc-row-content";

        if (Array.isArray(line.words) && line.words.length > 0) {
          line.words.forEach((word, wordIdx) => {
            const input = document.createElement("input");
            input.type = "text";
            input.className = "word-chip";
            input.value = word.text;
            input.dataset.wordIndex = String(wordIdx);
            input.title = `${VoxLrc.formatTimestamp(word.time)} — Alt+Click to play from this word`;
            sizeWordInput(input);
            input.addEventListener("input", () => {
              word.text = input.value;
              line.text = line.words.map((w) => w.text.trim()).filter(Boolean).join(" ");
              input.classList.toggle("word-empty", !input.value.trim());
              sizeWordInput(input);
            });
            input.addEventListener("click", (e) => {
              if (e.altKey) {
                e.preventDefault();
                seekAndPlay(word.time);
              }
            });
            content.appendChild(input);
          });
        } else {
          const lineInput = document.createElement("input");
          lineInput.type = "text";
          lineInput.className = "line-text-input";
          lineInput.value = line.text;
          lineInput.addEventListener("input", () => {
            line.text = lineInput.value;
          });
          content.appendChild(lineInput);
        }
        row.appendChild(content);

        const tools = document.createElement("div");
        tools.className = "lrc-row-tools";

        const backBtn = document.createElement("button");
        backBtn.type = "button";
        backBtn.className = "lrc-icon-btn";
        backBtn.textContent = "−.1s";
        backBtn.title = "Shift this line 100ms earlier";
        backBtn.addEventListener("click", () => {
          VoxLrc.shiftLine(line, -0.1);
          doc.lines.sort((a, b) => a.time - b.time);
          renderVisualLines();
        });

        const fwdBtn = document.createElement("button");
        fwdBtn.type = "button";
        fwdBtn.className = "lrc-icon-btn";
        fwdBtn.textContent = "+.1s";
        fwdBtn.title = "Shift this line 100ms later";
        fwdBtn.addEventListener("click", () => {
          VoxLrc.shiftLine(line, 0.1);
          doc.lines.sort((a, b) => a.time - b.time);
          renderVisualLines();
        });

        const snapBtn = document.createElement("button");
        snapBtn.type = "button";
        snapBtn.className = "lrc-icon-btn";
        snapBtn.textContent = "⏱";
        snapBtn.title = "Snap this line's start time to current audio position";
        snapBtn.addEventListener("click", () => {
          VoxLrc.retimeLine(line, audioEl.currentTime || 0);
          doc.lines.sort((a, b) => a.time - b.time);
          renderVisualLines();
          statusEl.textContent = `Line retimed to ${VoxLrc.formatTimestamp(line.time)}`;
        });

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "lrc-icon-btn remove-line-btn";
        delBtn.innerHTML = "&times;";
        delBtn.title = "Delete this line";
        delBtn.addEventListener("click", () => {
          doc.lines.splice(lineIdx, 1);
          renderVisualLines();
        });

        tools.append(backBtn, fwdBtn, snapBtn, delBtn);
        row.appendChild(tools);
        linesEl.appendChild(row);
      });
    }

    function updateSyncHighlight() {
      const t = audioEl.currentTime || 0;
      const { lineIndex, wordIndex } = VoxLrc.findActivePosition(doc.lines, t);
      const key = `${lineIndex}:${wordIndex}`;
      if (key === lastActiveKey) return;
      lastActiveKey = key;

      linesEl.querySelectorAll(".lrc-row.active").forEach((el) => el.classList.remove("active"));
      linesEl.querySelectorAll(".word-chip.active").forEach((el) => el.classList.remove("active"));

      if (lineIndex < 0 || !doc.lines[lineIndex]) {
        previewEl.innerHTML = '<span class="preview-placeholder">♪ Waiting for lyrics…</span>';
        return;
      }

      const activeLine = doc.lines[lineIndex];
      const activeRow = linesEl.querySelector(`.lrc-row[data-line-index="${lineIndex}"]`);
      if (activeRow) {
        activeRow.classList.add("active");
        if (wordIndex >= 0) {
          const activeWord = activeRow.querySelector(`.word-chip[data-word-index="${wordIndex}"]`);
          if (activeWord) activeWord.classList.add("active");
        }
      }

      if (activeLine.isBreak) {
        previewEl.innerHTML = '<span class="preview-placeholder">♪ Instrumental break ♪</span>';
        return;
      }

      if (Array.isArray(activeLine.words) && activeLine.words.length > 0) {
        previewEl.innerHTML = activeLine.words
          .map((w, idx) => {
            const cls = idx < wordIndex ? "pv-sung" : idx === wordIndex ? "pv-current" : "pv-upcoming";
            return `<span class="${cls}">${escapeHtml(w.text)}</span>`;
          })
          .join(" ");
      } else {
        previewEl.innerHTML = `<span class="pv-current">${escapeHtml(activeLine.text)}</span>`;
      }
    }

    function stopRaf() {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
    }

    function startRaf() {
      stopRaf();
      const step = () => {
        if (!editor.isConnected || editor.hidden || audioEl.paused) {
          rafId = null;
          return;
        }
        updateSyncHighlight();
        rafId = requestAnimationFrame(step);
      };
      rafId = requestAnimationFrame(step);
    }

    audioEl.addEventListener("play", startRaf);
    audioEl.addEventListener("pause", () => {
      stopRaf();
      updateSyncHighlight();
    });
    audioEl.addEventListener("seeked", updateSyncHighlight);
    audioEl.addEventListener("timeupdate", updateSyncHighlight);

    vocalsBtn.addEventListener("click", () => setTrack("vocals"));
    mp3Btn.addEventListener("click", () => setTrack("mp3"));
    speedBtn.addEventListener("click", () => {
      const nextRate = audioEl.playbackRate < 0.9 ? 1.0 : 0.75;
      audioEl.playbackRate = nextRate;
      speedBtn.textContent = `${nextRate.toFixed(2).replace(/0$/, "")}×`;
    });

    function switchMode(nextMode) {
      if (nextMode === mode) return;
      if (nextMode === "raw") {
        textarea.value = VoxLrc.serializeLrc(doc);
        linesEl.hidden = true;
        visualHintEl.hidden = true;
        textarea.hidden = false;
      } else {
        doc = VoxLrc.parseLrc(textarea.value);
        renderVisualLines();
        textarea.hidden = true;
        linesEl.hidden = false;
        visualHintEl.hidden = false;
      }
      mode = nextMode;
      visualModeBtn.classList.toggle("active", mode === "visual");
      rawModeBtn.classList.toggle("active", mode === "raw");
      lastActiveKey = "";
      updateSyncHighlight();
    }

    visualModeBtn.addEventListener("click", () => switchMode("visual"));
    rawModeBtn.addEventListener("click", () => switchMode("raw"));

    panel.querySelectorAll(".shift-all-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (mode === "raw") doc = VoxLrc.parseLrc(textarea.value);
        const delta = parseFloat(btn.dataset.delta);
        VoxLrc.shiftAll(doc, delta);
        if (mode === "raw") {
          textarea.value = VoxLrc.serializeLrc(doc);
        } else {
          renderVisualLines();
        }
        lastActiveKey = "";
        updateSyncHighlight();
        const ms = Math.round(delta * 1000);
        statusEl.textContent = `Shifted all lines by ${ms > 0 ? `+${ms}` : ms}ms (unsaved)`;
      });
    });

    addLineBtn.addEventListener("click", () => {
      if (mode === "raw") switchMode("visual");
      const t = audioEl.currentTime || 0;
      doc.lines.push({ id: Date.now(), time: t, isBreak: false, text: "New line", words: null });
      doc.lines.sort((a, b) => a.time - b.time);
      renderVisualLines();
      statusEl.textContent = `Added line at ${VoxLrc.formatTimestamp(t)}`;
    });

    editBtn.addEventListener("click", async () => {
      if (!editor.hidden) {
        audioEl.pause();
        stopRaf();
        editor.hidden = true;
        return;
      }
      editor.hidden = false;
      if (loaded) return;
      statusEl.textContent = "Loading .lrc…";
      try {
        const res = await fetch(`/api/jobs/${encodeURIComponent(job.id)}/karaoke/lrc`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        trackUrls = {
          vocals: data.vocals_file ? `${base}/${encodeURIComponent(data.vocals_file)}` : null,
          mp3: data.mp3_file ? `${base}/${encodeURIComponent(data.mp3_file)}` : mp3Url,
        };
        vocalsBtn.hidden = !trackUrls.vocals;
        setTrack(trackUrls.vocals ? "vocals" : "mp3");
        doc = VoxLrc.parseLrc(data.lrc || "");
        textarea.value = data.lrc || "";
        renderVisualLines();
        loaded = true;
        statusEl.textContent = `Editing ${data.filename} (${doc.lines.filter((l) => !l.isBreak).length} lines)`;
      } catch (err) {
        statusEl.textContent = `Could not load LRC: ${err.message}`;
      }
    });

    saveBtn.addEventListener("click", async () => {
      saveBtn.disabled = true;
      statusEl.textContent = "Saving & rebuilding ZIP…";
      try {
        const lrcText = mode === "visual" ? VoxLrc.serializeLrc(doc) : textarea.value;
        const res = await fetch(`/api/jobs/${encodeURIComponent(job.id)}/karaoke/lrc`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ lrc: lrcText }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(err.detail || "Save failed");
        }
        doc = VoxLrc.parseLrc(lrcText);
        textarea.value = VoxLrc.serializeLrc(doc);
        if (mode === "visual") renderVisualLines();
        statusEl.textContent = "Saved! ZIP rebuilt and ready for Karaoke Stage.";
      } catch (err) {
        statusEl.textContent = `Error: ${err.message}`;
      } finally {
        saveBtn.disabled = false;
      }
    });

    const reprepBtn = panel.querySelector(".reprep-karaoke-btn");
    const reprepForm = panel.querySelector(".reprep-form");
    mountPostKaraokeForm(reprepForm, card, job, kf.title, kf.artist || "", {
      hasExistingLrc: true,
      initialStyle: kf.backing_style || "dulled",
    });
    reprepBtn.addEventListener("click", () => {
      reprepForm.hidden = !reprepForm.hidden;
    });
  } else {
    const errHtml = job.karaoke_error
      ? `<p class="job-error karaoke-err">${escapeHtml(job.karaoke_error)}</p>`
      : "";
    panel.innerHTML = `
      ${errHtml}
      <div class="karaoke-panel-head">
        <span class="muted">Want a matched <code>.mp3</code> + <code>.lrc</code> pair for Karaoke Stage?</span>
        <button type="button" class="btn-chip prep-karaoke-btn">Prep Karaoke Pack</button>
      </div>
      <div class="post-karaoke-form" hidden></div>
    `;

    const toggleBtn = panel.querySelector(".prep-karaoke-btn");
    const formEl = panel.querySelector(".post-karaoke-form");
    mountPostKaraokeForm(formEl, card, job, defaultSongTitle(job.filename), "", {
      hasExistingLrc: false,
      initialStyle: "dulled",
    });

    toggleBtn.addEventListener("click", () => {
      formEl.hidden = !formEl.hidden;
    });
  }

  return panel;
}

function buildPlayAlongPanel(card, job) {
  const panel = document.createElement("div");
  panel.className = "play-along-panel";
  const errHtml = job.chords_error ? `<p class="job-error">${escapeHtml(job.chords_error)}</p>` : "";
  if (job.chords) {
    const note = job.karaoke_files ? "" : " Prep a karaoke pack to add the lyrics.";
    panel.innerHTML = `
      ${errHtml}
      <div class="karaoke-panel-head">
        <span class="muted">Guitar chords for this song.${note}</span>
        <a class="btn-chip primary" href="/sheet.html?job=${encodeURIComponent(job.id)}" target="_blank" rel="noopener">Open Play-Along Sheet</a>
      </div>
    `;
    return panel;
  }
  panel.innerHTML = `
    ${errHtml}
    <div class="karaoke-panel-head">
      <span class="muted">Want to play guitar along with this song?</span>
      <button type="button" class="btn-chip make-sheet-btn">Make Play-Along Sheet</button>
    </div>
    <p class="muted sheet-status" role="status"></p>
  `;
  const button = panel.querySelector(".make-sheet-btn");
  const status = panel.querySelector(".sheet-status");
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(job.id)}/play-along`, { method: "POST" });
      const body = await res.json().catch(() => ({ detail: res.statusText }));
      if (!res.ok) throw new Error(body.detail || "Could not start");
      renderJobBody(card, body);
      pollJob(job.id);
    } catch (err) {
      status.textContent = `Error: ${err.message}`;
      button.disabled = false;
    }
  });
  return panel;
}

function mountPostKaraokeForm(
  formEl,
  card,
  job,
  initialTitle,
  initialArtist,
  { hasExistingLrc = false, initialStyle = "dulled" } = {}
) {
  const reuseHtml = hasExistingLrc
    ? `<label class="checkbox-label" style="margin-top:0.5rem;font-size:0.82rem">
         <input type="checkbox" class="pk-reuse-lrc" checked />
         <span>Keep existing <code>.lrc</code> lyrics (fast backing-style switch)</span>
       </label>`
    : "";

  formEl.innerHTML = `
    <div class="karaoke-grid">
      <label>
        <span>Song title</span>
        <input type="text" class="pk-title" value="${escapeHtml(initialTitle)}" />
      </label>
      <label>
        <span>Artist (optional)</span>
        <input type="text" class="pk-artist" value="${escapeHtml(initialArtist)}" placeholder="For [ar:] tag" />
      </label>
      <label>
        <span>Whisper model</span>
        <select class="pk-whisper">
          <option value="tiny">tiny</option>
          <option value="base">base</option>
          <option value="small" selected>small</option>
          <option value="medium">medium</option>
          <option value="large-v3">large-v3</option>
        </select>
      </label>
      <label>
        <span>Language (optional)</span>
        <input type="text" class="pk-lang" placeholder="auto" maxlength="10" />
      </label>
      <label>
        <span>Backing track style</span>
        <select class="pk-style">
          <option value="dulled">Dulled vocals (Recommended — warm melody)</option>
          <option value="vocal_slider">Vocal slider (Set the vocal level in Karaoke Stage)</option>
          <option value="sing_along">Sing-along (Original song, vocals kept)</option>
          <option value="synth_melody">Synth guide melody (No singer — flute/piano)</option>
          <option value="pure">Pure instrumental (No lead vocal)</option>
          <option value="guide_soft">Quiet original vocal</option>
          <option value="guide_medium">Clear original vocal</option>
        </select>
      </label>
    </div>
    ${reuseHtml}
    <label class="checkbox-label" style="margin-top:0.5rem;font-size:0.82rem">
      <input type="checkbox" class="pk-lookup" checked />
      <span>With no lyrics below, look them up on lrclib.net (sends the title and artist) before transcribing</span>
    </label>
    <div class="lyrics-field">
      <div class="lyrics-label-row">
        <span>Optional synced <code>.lrc</code> or plain lyrics (auto-aligned with stable-ts)</span>
        <button type="button" class="btn-chip pk-lrclib-btn">Search LRCLIB</button>
      </div>
      <div class="lrclib-results pk-lrclib-results" hidden></div>
      <textarea class="pk-lyrics" rows="3" placeholder="[00:12.50]Paste timed .lrc, plain lyrics, or click Search LRCLIB…"></textarea>
    </div>
    <div class="lrc-editor-actions">
      <span class="pk-status muted"></span>
      <button type="button" class="primary pk-submit-btn">Build Karaoke Pack</button>
    </div>
  `;

  const titleEl = formEl.querySelector(".pk-title");
  const artistEl = formEl.querySelector(".pk-artist");
  const styleEl = formEl.querySelector(".pk-style");
  const reuseEl = formEl.querySelector(".pk-reuse-lrc");
  const lyricsEl = formEl.querySelector(".pk-lyrics");
  const statusEl = formEl.querySelector(".pk-status");
  const lrclibBtn = formEl.querySelector(".pk-lrclib-btn");
  const lrclibResEl = formEl.querySelector(".pk-lrclib-results");
  const submitBtn = formEl.querySelector(".pk-submit-btn");

  if (Array.from(styleEl.options).some((o) => o.value === initialStyle)) {
    styleEl.value = initialStyle;
  }

  lrclibBtn.addEventListener("click", () => {
    const q = [artistEl.value.trim(), titleEl.value.trim()].filter(Boolean).join(" ");
    runLrclibSearch({
      query: q,
      resultsEl: lrclibResEl,
      lyricsEl,
      titleEl,
      artistEl,
      statusEl,
    });
  });

  submitBtn.addEventListener("click", async () => {
    submitBtn.disabled = true;
    statusEl.textContent = "Queuing karaoke prep…";
    try {
      const pastedLyrics = lyricsEl.value.trim() || null;
      const payload = {
        title: titleEl.value.trim() || null,
        artist: artistEl.value.trim() || null,
        whisper_model: formEl.querySelector(".pk-whisper").value,
        language: formEl.querySelector(".pk-lang").value.trim() || null,
        backing_style: styleEl.value,
        reuse_lrc: Boolean(reuseEl && reuseEl.checked && !pastedLyrics),
        lyrics: pastedLyrics,
        lyrics_lookup: formEl.querySelector(".pk-lookup").checked,
      };
      const res = await fetch(`/api/jobs/${encodeURIComponent(job.id)}/karaoke`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Karaoke prep failed");
      }
      const updated = await res.json();
      const body = card.querySelector(".job-body");
      body.dataset.state = "";
      renderJobBody(card, updated);
      pollJob(job.id);
    } catch (err) {
      statusEl.textContent = `Error: ${err.message}`;
      submitBtn.disabled = false;
    }
  });
}

function renderJobBody(card, job) {
  const body = card.querySelector(".job-body");
  const status = card.querySelector(".status");
  const durationEl = card.querySelector(".job-duration");
  status.textContent = job.status;
  status.className = `status ${job.status}`;

  if (job.started_at && job.finished_at) {
    durationEl.textContent = formatDuration(job.finished_at - job.started_at);
  } else if (job.started_at && job.status === "processing") {
    durationEl.textContent = formatDuration(Date.now() / 1000 - job.started_at);
  } else {
    durationEl.textContent = "";
  }

  if (job.status === "failed") {
    if (body.dataset.state !== "failed") {
      body.dataset.state = "failed";
      body.innerHTML = `<p class="job-error">${escapeHtml(job.error || "Unknown error")}</p>`;
    }
  } else if (job.status === "completed") {
    const completedSig = [
      "completed",
      Boolean(job.karaoke_files),
      job.karaoke_error || "",
      job.karaoke_files?.lrc_source || "",
      job.karaoke_files?.backing_style || "",
      job.chords || "",
      job.chords_error || "",
      job.finished_at || "",
    ].join(":");
    if (body.dataset.state !== completedSig) {
      body.dataset.state = completedSig;
      const ul = document.createElement("ul");
      ul.className = "stems";
      for (const f of job.files || []) {
        const name = String(f).split(/[/\\]/).pop();
        const url = `/api/jobs/${encodeURIComponent(job.id)}/files/${encodeURIComponent(name)}`;
        const li = document.createElement("li");
        li.innerHTML = `
          <span class="stem-name">${escapeHtml(stemLabel(name))}</span>
          <audio controls preload="none" src="${url}"></audio>
          <a class="download" href="${url}" download>download</a>
        `;
        ul.appendChild(li);
      }
      body.innerHTML = "";
      body.appendChild(ul);
      body.appendChild(buildKaraokePanel(card, job));
      if (job.chords || job.chords_error || chordDetector) body.appendChild(buildPlayAlongPanel(card, job));
    }
  } else {
    const baseLabel = PHASE_LABELS[job.phase] || (job.status === "queued" ? "Waiting in queue…" : "Processing…");
    const hasPct = job.progress != null && Number.isFinite(Number(job.progress));
    const pct = hasPct ? Math.min(100, Math.max(0, Number(job.progress))) : null;
    const phaseText = hasPct ? `${baseLabel} ${Math.round(pct)}%` : baseLabel;

    if (body.dataset.state !== "active") {
      body.dataset.state = "active";
      body.innerHTML = `<p class="phase"></p><div class="bar"><div class="bar-fill"></div></div>`;
    }
    const phaseEl = body.querySelector(".phase");
    const fillEl = body.querySelector(".bar-fill");
    phaseEl.textContent = phaseText;
    if (hasPct) {
      fillEl.classList.remove("indeterminate");
      fillEl.style.width = `${pct}%`;
    } else {
      fillEl.style.width = "";
      fillEl.classList.add("indeterminate");
    }
  }
}

function stopPolling(jobId) {
  const entry = pollers.get(jobId);
  if (entry) {
    clearTimeout(entry.timer);
    pollers.delete(jobId);
  }
}

function pollJob(jobId) {
  if (pollers.has(jobId)) return;
  const state = { timer: null, failures: 0 };
  pollers.set(jobId, state);

  const tick = async () => {
    if (!pollers.has(jobId)) return;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (res.status === 404) {
        stopPolling(jobId);
        return;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const job = await res.json();
      state.failures = 0;
      const card = document.getElementById(`job-${jobId}`);
      if (card) renderJobBody(card, job);
      if (job.status === "completed" || job.status === "failed") {
        stopPolling(jobId);
        return;
      }
    } catch {
      state.failures += 1;
      if (state.failures >= 5) {
        stopPolling(jobId);
        return;
      }
    }
    if (pollers.has(jobId)) {
      const delay = state.failures > 0 ? Math.min(8000, 1500 * (state.failures + 1)) : 1500;
      state.timer = setTimeout(tick, delay);
    }
  };

  state.timer = setTimeout(tick, 1000);
}

async function loadExistingJobs() {
  try {
    const res = await fetch("/api/jobs");
    if (!res.ok) return;
    const jobs = await res.json();
    for (const job of jobs.slice(0, 50)) {
      addJobCard(job, { append: true });
      if (job.status === "queued" || job.status === "processing") pollJob(job.id);
    }
  } catch {
    // Offline
  }
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

// Job cards depend on what the server can do, so ask that first.
loadHealth().then(loadExistingJobs);
loadModels();
