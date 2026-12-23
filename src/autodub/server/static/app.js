const state = {
  file: null,
  mediaPath: "",
  browsePath: "",
  jobs: [],
  activeJob: null,
};

const STAGE_LABELS = [
  "Extract",
  "Transcribe",
  "Speakers",
  "Translate",
  "Synthesize",
  "Mux",
  "Lip-sync",
];

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || res.statusText);
  }
  const type = res.headers.get("content-type") || "";
  if (type.includes("application/json")) return res.json();
  return res;
}

function $(id) { return document.getElementById(id); }

async function refreshHealth() {
  try {
    const data = await api("/api/health");
    $("health").textContent = `${data.device} · backend ${data.backend}`;
  } catch (err) {
    $("health").textContent = "API unavailable";
  }
}

async function browse(path = "") {
  const data = await api(`/api/browse?path=${encodeURIComponent(path)}`);
  state.browsePath = data.path || "";
  $("browse-path").textContent = "/" + (data.path || "");
  $("browse-up").onclick = () => browse(data.parent || "");
  const list = $("browser");
  list.innerHTML = "";
  for (const entry of data.entries) {
    const li = document.createElement("li");
    li.innerHTML = `<span>${entry.type === "dir" ? "📁" : "🎬"} ${entry.name}</span><span class="muted">${entry.type}</span>`;
    li.onclick = () => {
      if (entry.type === "dir") browse(entry.path);
      else {
        state.mediaPath = entry.path;
        state.file = null;
        $("picked").textContent = `Volume file: ${entry.path}`;
      }
    };
    list.appendChild(li);
  }
}

function bindUpload() {
  const drop = $("drop");
  const file = $("file");
  drop.addEventListener("click", () => file.click());
  drop.addEventListener("dragover", (e) => { e.preventDefault(); });
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
  });
  file.addEventListener("change", () => {
    if (file.files[0]) setFile(file.files[0]);
  });
}

function setFile(f) {
  state.file = f;
  state.mediaPath = "";
  $("picked").textContent = f.name;
}

function formConfig() {
  const form = $("job-form");
  const data = new FormData(form);
  return data;
}

async function startJob(event) {
  event.preventDefault();
  const data = formConfig();
  if (state.file) data.set("video", state.file);
  else if (state.mediaPath) data.set("media_path", state.mediaPath);
  else {
    alert("Upload a video or pick one from the mounted volume.");
    return;
  }
  const subtitle = $("subtitle");
  if (subtitle && subtitle.files && subtitle.files[0]) data.set("subtitle", subtitle.files[0]);
  const useSubtitles = document.querySelector('input[name="use_subtitles"]');
  data.set("use_subtitles", useSubtitles && useSubtitles.checked ? "true" : "false");
  const subtitleFirst = document.querySelector('input[name="subtitle_first"]');
  data.set("subtitle_first", subtitleFirst && subtitleFirst.checked ? "true" : "false");
  const cinemaBlend = document.querySelector('input[name="cinema_blend"]');
  data.set("cinema_blend", cinemaBlend && cinemaBlend.checked ? "true" : "false");
  const oneShot = document.querySelector('input[name="one_shot_llm"]');
  data.set("one_shot_llm", oneShot && oneShot.checked ? "true" : "false");
  const lipSync = document.querySelector('input[name="lip_sync"]');
  data.set("lip_sync", lipSync && lipSync.checked ? "true" : "false");
  const emotionRef = document.querySelector('input[name="use_line_emotion_ref"]');
  data.set("use_line_emotion_ref", emotionRef && emotionRef.checked ? "true" : "false");
  const job = await api("/api/jobs", { method: "POST", body: data });
  state.activeJob = job.id;
  await refreshJobs();
  watchJob(job.id);
}

async function refreshJobs() {
  const data = await api("/api/jobs");
  state.jobs = data.jobs || [];
  renderJobs();
}

function renderJobs() {
  const root = $("jobs");
  if (!state.jobs.length) {
    root.innerHTML = `<p class="muted">No jobs yet.</p>`;
    return;
  }
  root.innerHTML = "";
  for (const job of state.jobs) {
    const el = document.createElement("article");
    el.className = "job";
    const pct = Math.round((job.progress || 0) * 100);
    const chips = STAGE_LABELS.map((label, i) => {
      const n = i + 1;
      const cls = job.stage > n || job.status === "completed" ? "done" : job.stage === n ? "active" : "";
      return `<span class="chip ${cls}">${n}. ${label}</span>`;
    }).join("");
    el.innerHTML = `
      <header>
        <strong>${job.id}</strong>
        <span>${job.status}</span>
      </header>
      <div class="muted">${job.message || ""}</div>
      <div class="bar"><span style="width:${pct}%"></span></div>
      <div class="stages">${chips}</div>
    `;
    el.onclick = () => openJob(job.id);
    root.appendChild(el);
  }
}

function watchJob(jobId) {
  const src = new EventSource(`/api/jobs/${jobId}/events`);
  src.onmessage = async (ev) => {
    const job = JSON.parse(ev.data);
    await refreshJobs();
    if (job.status === "completed" || job.status === "failed") {
      src.close();
      if (job.status === "completed") openJob(jobId);
    }
  };
}

async function openJob(jobId) {
  const job = await api(`/api/jobs/${jobId}`);
  state.activeJob = jobId;
  if (job.status !== "completed") return;
  $("audit-panel").hidden = false;
  const report = job.sync_report || {};
  $("job-summary").textContent = `Subtitles: ${report.subtitle_mode || "none"} · ${report.subtitle_cue_count || 0} cues`;
  const tbody = $("audit").querySelector("tbody");
  tbody.innerHTML = "";
  const segments = (job.sync_report && job.sync_report.segments) || [];
  for (const seg of segments) {
    const tr = document.createElement("tr");
    const status = seg.rewrite_count > 0 && seg.status !== "capped" ? "rewritten" : seg.status;
    const original = (seg.original_text || "").replace(/</g, "&lt;");
    const rewritten = (seg.rewritten_text || "").replace(/</g, "&lt;");
    tr.innerHTML = `
      <td>${seg.segment_id}</td>
      <td>${seg.speaker}</td>
      <td>${seg.layer || seg.role || "foreground"}</td>
      <td>${seg.original_duration.toFixed(2)}s</td>
      <td>${(seg.raw_duration || seg.tts_duration).toFixed(2)}s</td>
      <td>${seg.speed_factor.toFixed(2)}×</td>
      <td>${seg.rewrite_count}</td>
      <td>${(seg.original_db ?? 0).toFixed(1)} → ${(seg.target_db ?? 0).toFixed(1)}</td>
      <td>${seg.emotion || "neutral"} ${(seg.emotion_intensity ?? 0).toFixed(2)}</td>
      <td><span class="badge ${status}">${status}</span></td>
      <td>${rewritten || original}</td>
    `;
    tbody.appendChild(tr);
  }
  $("player").src = `/api/jobs/${jobId}/download/video`;
  $("downloads").innerHTML = `
    <a href="/api/jobs/${jobId}/download/video">Download dubbed video</a>
    <a href="/api/jobs/${jobId}/download/original_srt">Original SRT</a>
    <a href="/api/jobs/${jobId}/download/dubbed_srt">Dubbed SRT</a>
    <a href="/api/jobs/${jobId}/download/sync_report">sync_report.json</a>
  `;
}

function init() {
  bindUpload();
  $("job-form").addEventListener("submit", startJob);
  refreshHealth();
  browse("");
  refreshJobs();
  setInterval(refreshJobs, 4000);
}

init();
