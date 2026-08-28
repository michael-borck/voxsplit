const fileInput = document.getElementById("file-input");
const browseBtn = document.getElementById("browse");
const dropzone = document.getElementById("dropzone");
const fileName = document.getElementById("file-name");
const modelSelect = document.getElementById("model-select");
const splitBtn = document.getElementById("split-btn");
const jobList = document.getElementById("job-list");

let selectedFile = null;
const pollers = new Map();

async function loadModels() {
  const res = await fetch("/api/models");
  const models = await res.json();
  for (const m of models) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.id} — ${m.note} (${m.stems} stems)`;
    modelSelect.appendChild(opt);
  }
}

browseBtn.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  selectedFile = fileInput.files[0] || null;
  fileName.textContent = selectedFile ? selectedFile.name : "";
  splitBtn.disabled = !selectedFile;
});

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);

["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);

dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) {
    selectedFile = file;
    fileName.textContent = file.name;
    splitBtn.disabled = false;
  }
});

splitBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  splitBtn.disabled = true;
  splitBtn.textContent = "Uploading…";
  try {
    const form = new FormData();
    form.append("file", selectedFile);
    form.append("model", modelSelect.value);
    const res = await fetch("/api/jobs", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Upload failed");
    }
    const job = await res.json();
    addJobCard(job);
    pollJob(job.id);
    selectedFile = null;
    fileInput.value = "";
    fileName.textContent = "";
  } catch (err) {
    alert(err.message);
  } finally {
    splitBtn.disabled = !selectedFile;
    splitBtn.textContent = "Split";
  }
});

function stemLabel(path) {
  const base = path.split("/").pop();
  const m = base.match(/_(vocals|instrumental|drums|bass|other|no_vocals)\./i);
  return m ? m[1].replace("_", " ") : base;
}

function addJobCard(job) {
  const empty = jobList.querySelector(".empty");
  if (empty) empty.remove();

  const div = document.createElement("div");
  div.className = "job";
  div.id = `job-${job.id}`;
  div.innerHTML = `
    <div class="job-head">
      <span class="job-title">${escapeHtml(job.filename)}</span>
      <span class="job-model">${escapeHtml(job.model)}</span>
      <span class="status ${job.status}">${job.status}</span>
    </div>
    <div class="job-body"></div>
  `;
  jobList.prepend(div);
  renderJobBody(div, job);
}

const PHASE_LABELS = {
  loading_model: "Loading model…",
  separating: "Separating…",
  writing: "Writing stems…",
};

function renderJobBody(card, job) {
  const body = card.querySelector(".job-body");
  const status = card.querySelector(".status");
  status.textContent = job.status;
  status.className = `status ${job.status}`;

  if (job.status === "failed") {
    body.innerHTML = `<p class="job-error">${escapeHtml(job.error || "Unknown error")}</p>`;
  } else if (job.status === "completed") {
    const ul = document.createElement("ul");
    ul.className = "stems";
    for (const f of job.files) {
      const name = f.split("/").pop();
      const li = document.createElement("li");
      li.innerHTML = `
        <span class="stem-name">${escapeHtml(stemLabel(name))}</span>
        <audio controls preload="none" src="/api/jobs/${job.id}/files/${encodeURIComponent(name)}"></audio>
        <a class="download" href="/api/jobs/${job.id}/files/${encodeURIComponent(name)}" download>download</a>
      `;
      ul.appendChild(li);
    }
    body.innerHTML = "";
    body.appendChild(ul);
  } else {
    const phase = PHASE_LABELS[job.phase] || (job.status === "queued" ? "Waiting…" : "Processing…");
    let bar;
    if (job.progress != null) {
      bar = `<div class="bar"><div class="bar-fill" style="width:${job.progress}%"></div></div>`;
    } else {
      bar = `<div class="bar"><div class="bar-fill indeterminate"></div></div>`;
    }
    body.innerHTML = `<p class="phase">${escapeHtml(phase)}</p>${bar}`;
  }
}

function pollJob(jobId) {
  if (pollers.has(jobId)) return;
  const timer = setInterval(async () => {
    const res = await fetch(`/api/jobs/${jobId}`);
    if (!res.ok) {
      clearInterval(timer);
      pollers.delete(jobId);
      return;
    }
    const job = await res.json();
    const card = document.getElementById(`job-${jobId}`);
    if (card) renderJobBody(card, job);
    if (job.status === "completed" || job.status === "failed") {
      clearInterval(timer);
      pollers.delete(jobId);
    }
  }, 1500);
  pollers.set(jobId, timer);
}

async function loadExistingJobs() {
  const res = await fetch("/api/jobs");
  const jobs = await res.json();
  for (const job of jobs.slice(0, 20)) {
    addJobCard(job);
    if (job.status === "queued" || job.status === "processing") pollJob(job.id);
  }
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

loadModels();
loadExistingJobs();
