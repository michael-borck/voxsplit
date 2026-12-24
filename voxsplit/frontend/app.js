const fileInput = document.getElementById("file-input");
const browseBtn = document.getElementById("browse");
const dropzone = document.getElementById("dropzone");
const fileName = document.getElementById("file-name");
const uploadError = document.getElementById("upload-error");
const modelSelect = document.getElementById("model-select");
const formatSelect = document.getElementById("format-select");
const splitBtn = document.getElementById("split-btn");
const karaokeToggle = document.getElementById("karaoke-toggle");
const karaokeOptions = document.getElementById("karaoke-options");
const karaokeHint = document.getElementById("karaoke-hint");
const karaokeTitleInput = document.getElementById("karaoke-title");
const karaokeArtistInput = document.getElementById("karaoke-artist");
const whisperModelSelect = document.getElementById("whisper-model");
const karaokeLangInput = document.getElementById("karaoke-lang");
const karaokeLyricsInput = document.getElementById("karaoke-lyrics");
const jobList = document.getElementById("job-list");
const statusBar = document.getElementById("status-bar");
const warningBanner = document.getElementById("warning-banner");

const ALLOWED_EXTENSIONS = new Set([".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"]);

let selectedFile = null;
let modelsLoaded = false;
let uploading = false;
let maxUploadBytes = 500 * 1024 * 1024;
let karaokeTranscriber = null;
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
  return String(filename || "").replace(/\.(?:wav|mp3|flac|ogg|m4a|aac|wma)$/i, "").trim();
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
    showUploadError(`Unsupported file type (${ext || "unknown"}). Use WAV, MP3, FLAC, OGG, M4A, AAC, or WMA.`);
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
  if (karaokeToggle.checked && formatSelect.value !== "MP3") {
    formatSelect.value = "MP3";
  }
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
    if (!karaokeTranscriber) {
      karaokeHint.innerHTML =
        "Auto-transcription needs <code>pip install 'voxsplit[karaoke]'</code> (faster-whisper). " +
        "Without it, you can still paste timed <code>.lrc</code> lyrics below to bundle a Karaoke Stage pack.";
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
      kPill.textContent = `Lyrics AI: ${karaokeTranscriber}`;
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
      if (karaokeLangInput.value.trim()) form.append("language", karaokeLangInput.value.trim());
    }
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
  transcribing: "Transcribing vocals to word-timed .lrc…",
  packaging: "Building Karaoke Stage pack (.mp3 + .lrc)…",
};

function buildKaraokePanel(card, job) {
  const panel = document.createElement("div");
  panel.className = "karaoke-panel";

  if (job.karaoke_files) {
    const kf = job.karaoke_files;
    const base = `/api/jobs/${encodeURIComponent(job.id)}/files`;
    const zipUrl = `${base}/${encodeURIComponent(kf.zip)}`;
    const mp3Url = `${base}/${encodeURIComponent(kf.mp3)}`;
    const lrcUrl = `${base}/${encodeURIComponent(kf.lrc)}`;
    const sourceBadge = kf.lrc_source ? `<span class="pill">${escapeHtml(kf.lrc_source)}</span>` : "";

    panel.innerHTML = `
      <div class="karaoke-panel-head">
        <div class="karaoke-panel-title">
          <strong>Karaoke Stage Pack</strong>
          <span class="muted">${escapeHtml(kf.title)}${kf.artist ? ` — ${escapeHtml(kf.artist)}` : ""}</span>
          ${sourceBadge}
        </div>
        <div class="karaoke-panel-links">
          <a class="btn-chip primary" href="${zipUrl}" download>Download ZIP</a>
          <a class="btn-chip" href="${mp3Url}" download>.mp3</a>
          <a class="btn-chip" href="${lrcUrl}" download>.lrc</a>
          <button type="button" class="btn-chip edit-lrc-btn">Edit LRC</button>
        </div>
      </div>
      <div class="lrc-editor" hidden>
        <textarea class="lrc-textarea" rows="8" spellcheck="false"></textarea>
        <div class="lrc-editor-actions">
          <span class="lrc-status muted"></span>
          <button type="button" class="primary save-lrc-btn">Save &amp; Rebuild ZIP</button>
        </div>
      </div>
    `;

    const editBtn = panel.querySelector(".edit-lrc-btn");
    const editor = panel.querySelector(".lrc-editor");
    const textarea = panel.querySelector(".lrc-textarea");
    const statusEl = panel.querySelector(".lrc-status");
    const saveBtn = panel.querySelector(".save-lrc-btn");

    editBtn.addEventListener("click", async () => {
      if (!editor.hidden) {
        editor.hidden = true;
        return;
      }
      editor.hidden = false;
      statusEl.textContent = "Loading .lrc…";
      try {
        const res = await fetch(`/api/jobs/${encodeURIComponent(job.id)}/karaoke/lrc`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        textarea.value = data.lrc || "";
        statusEl.textContent = `Editing ${data.filename}`;
      } catch (err) {
        statusEl.textContent = `Could not load LRC: ${err.message}`;
      }
    });

    saveBtn.addEventListener("click", async () => {
      saveBtn.disabled = true;
      statusEl.textContent = "Saving & rebuilding ZIP…";
      try {
        const res = await fetch(`/api/jobs/${encodeURIComponent(job.id)}/karaoke/lrc`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ lrc: textarea.value }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(err.detail || "Save failed");
        }
        statusEl.textContent = "Saved! ZIP rebuilt and ready for Karaoke Stage.";
      } catch (err) {
        statusEl.textContent = `Error: ${err.message}`;
      } finally {
        saveBtn.disabled = false;
      }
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
      <div class="post-karaoke-form" hidden>
        <div class="karaoke-grid">
          <label>
            <span>Song title</span>
            <input type="text" class="pk-title" value="${escapeHtml(defaultSongTitle(job.filename))}" />
          </label>
          <label>
            <span>Artist (optional)</span>
            <input type="text" class="pk-artist" placeholder="For [ar:] tag" />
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
        </div>
        <label class="lyrics-field">
          <span>Optional timed <code>.lrc</code> or plain lyrics hint</span>
          <textarea class="pk-lyrics" rows="3" placeholder="[00:12.50]Paste timed .lrc or plain lyrics…"></textarea>
        </label>
        <div class="lrc-editor-actions">
          <span class="pk-status muted"></span>
          <button type="button" class="primary pk-submit-btn">Build Karaoke Pack</button>
        </div>
      </div>
    `;

    const toggleBtn = panel.querySelector(".prep-karaoke-btn");
    const formEl = panel.querySelector(".post-karaoke-form");
    const submitBtn = panel.querySelector(".pk-submit-btn");
    const statusEl = panel.querySelector(".pk-status");

    toggleBtn.addEventListener("click", () => {
      formEl.hidden = !formEl.hidden;
    });

    submitBtn.addEventListener("click", async () => {
      submitBtn.disabled = true;
      statusEl.textContent = "Queuing karaoke prep…";
      try {
        const payload = {
          title: panel.querySelector(".pk-title").value.trim() || null,
          artist: panel.querySelector(".pk-artist").value.trim() || null,
          whisper_model: panel.querySelector(".pk-whisper").value,
          language: panel.querySelector(".pk-lang").value.trim() || null,
          lyrics: panel.querySelector(".pk-lyrics").value.trim() || null,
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

  return panel;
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
    const completedSig = `completed:${Boolean(job.karaoke_files)}:${job.karaoke_error || ""}:${job.karaoke_files?.lrc_source || ""}`;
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

loadHealth();
loadModels();
loadExistingJobs();
