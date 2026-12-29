const state = {
  file: null,
  mediaPath: "",
  browsePath: "",
  jobs: [],
  activeJob: null,
  token: "",
};

const STAGE_LABELS = [
  "Extract",
  "Transcribe",
  "Speakers",
  "Translate",
  "Synthesize",
  "Mux",
];

function authHeaders(extra) {
  const headers = new Headers(extra || {});
  if (state.token) headers.set("Authorization", `Bearer ${state.token}`);
  return headers;
}

async function promptForToken() {
  const entered = window.prompt("This AutoDub server requires an API token.");
  if (!entered) throw new Error("Unauthorized");
  const res = await fetch("/api/auth", {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token: entered }),
  });
  if (!res.ok) throw new Error("Unauthorized");
  state.token = entered;
}

async function api(path, options, retried) {
  const opts = Object.assign({ credentials: "include" }, options || {});
  opts.headers = authHeaders(opts.headers);
  const res = await fetch(path, opts);
  if (res.status === 401 && !retried) {
    await promptForToken();
    return api(path, options, true);
  }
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
  list.replaceChildren();
  for (const entry of data.entries) {
    const li = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = `${entry.type === "dir" ? "📁" : "🎬"} ${entry.name}`;
    const kind = document.createElement("span");
    kind.className = "muted";
    kind.textContent = entry.type;
    li.appendChild(label);
    li.appendChild(kind);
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
  const glossary = $("glossary");
  if (glossary && glossary.files && glossary.files[0]) data.set("glossary", glossary.files[0]);
  const speakerOverrides = $("speaker-overrides");
  if (speakerOverrides && speakerOverrides.files && speakerOverrides.files[0]) data.set("speaker_overrides", speakerOverrides.files[0]);
  const useSubtitles = document.querySelector('input[name="use_subtitles"]');
  data.set("use_subtitles", useSubtitles && useSubtitles.checked ? "true" : "false");
  const subtitleFirst = document.querySelector('input[name="subtitle_first"]');
  data.set("subtitle_first", subtitleFirst && subtitleFirst.checked ? "true" : "false");
  const cinemaBlend = document.querySelector('input[name="cinema_blend"]');
  data.set("cinema_blend", cinemaBlend && cinemaBlend.checked ? "true" : "false");
  const dialogueVariants = document.querySelector('input[name="dialogue_variants"]');
  data.set("dialogue_variants", dialogueVariants && dialogueVariants.checked ? "true" : "false");
  const oneShot = document.querySelector('input[name="one_shot_llm"]');
  data.set("one_shot_llm", oneShot && oneShot.checked ? "true" : "false");
  const llmVerify = document.querySelector('[name="llm_verify"]');
  data.set("llm_verify", llmVerify && llmVerify.value ? llmVerify.value : "auto");
  const audioOnly = document.querySelector('input[name="audio_only"]');
  const audioOnlyOn = Boolean(audioOnly && audioOnly.checked);
  data.set("audio_only", audioOnlyOn ? "true" : "false");
  const emotionRef = document.querySelector('input[name="use_line_emotion_ref"]');
  data.set("use_line_emotion_ref", emotionRef && emotionRef.checked ? "true" : "false");
  const hybridExpressive = document.querySelector('input[name="hybrid_expressive"]');
  data.set("hybrid_expressive", hybridExpressive && hybridExpressive.checked ? "true" : "false");
  const preserveBg = document.querySelector('input[name="preserve_bg_vocals"]');
  data.set("preserve_bg_vocals", preserveBg && preserveBg.checked ? "true" : "false");
  for (const name of ["context_translate", "frame_snap", "length_from_original", "scene_cuts", "neural_gender", "face_gender", "age_estimation", "whisper_draft", "dialogue_anchor"]) {
    const box = document.querySelector(`input[name="${name}"]`);
    data.set(name, box && box.checked ? "true" : "false");
  }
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
  root.replaceChildren();
  if (!state.jobs.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No jobs yet.";
    root.appendChild(empty);
    return;
  }
  for (const job of state.jobs) {
    const card = document.createElement("article");
    card.className = "job";
    const pct = Math.round((job.progress || 0) * 100);
    const audioOnlyJob = Boolean(job.config && job.config.audio_only);
    const labels = audioOnlyJob
      ? ["Extract", "Transcribe", "Speakers", "Translate", "Synthesize", "Audio"]
      : STAGE_LABELS;
    const header = document.createElement("header");
    const idEl = document.createElement("strong");
    idEl.textContent = job.id;
    const statusEl = document.createElement("span");
    statusEl.textContent = job.status;
    header.appendChild(idEl);
    header.appendChild(statusEl);
    const message = document.createElement("div");
    message.className = "muted";
    message.textContent = job.message || "";
    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("span");
    fill.style.width = `${pct}%`;
    bar.appendChild(fill);
    const stages = document.createElement("div");
    stages.className = "stages";
    labels.forEach((label, i) => {
      const n = i + 1;
      const chip = document.createElement("span");
      const cls = job.stage > n || job.status === "completed" ? "done" : job.stage === n ? "active" : "";
      chip.className = `chip ${cls}`.trim();
      chip.textContent = `${n}. ${label}`;
      stages.appendChild(chip);
    });
    card.appendChild(header);
    card.appendChild(message);
    card.appendChild(bar);
    card.appendChild(stages);
    card.onclick = () => openJob(job.id);
    root.appendChild(card);
  }
}

function watchJob(jobId) {
  const src = new EventSource(`/api/jobs/${jobId}/events`, { withCredentials: true });
  src.onmessage = async (ev) => {
    const job = JSON.parse(ev.data);
    await refreshJobs();
    if (job.status === "completed" || job.status === "failed") {
      src.close();
      if (job.status === "completed") openJob(jobId);
    }
  };
  src.onerror = async () => {
    src.close();
    try {
      await api(`/api/jobs/${jobId}`);
      watchJob(jobId);
    } catch (err) {
      /* auth prompt already handled by api() */
    }
  };
}

function addCell(tr, text) {
  const td = document.createElement("td");
  td.textContent = text == null ? "" : String(text);
  tr.appendChild(td);
}

async function openJob(jobId) {
  const job = await api(`/api/jobs/${jobId}`);
  state.activeJob = jobId;
  if (job.status !== "completed") return;
  $("audit-panel").hidden = false;
  const report = job.sync_report || {};
  const review = (report.speakers_needing_review || []).map((r) => `${r.speaker} (${r.gender || "?"}/${r.age_group || "?"})`);
  $("job-summary").textContent =
    `Subtitles: ${report.subtitle_mode || "none"} · ${report.subtitle_cue_count || 0} cues` +
    (review.length ? ` · Check speakers: ${review.join(", ")}` : "");
  const tbody = $("audit").querySelector("tbody");
  tbody.replaceChildren();
  const segments = (job.sync_report && job.sync_report.segments) || [];
  for (const seg of segments) {
    const tr = document.createElement("tr");
    const status = seg.rewrite_count > 0 && seg.status !== "capped" ? "rewritten" : seg.status;
    addCell(tr, seg.segment_id);
    addCell(tr, seg.speaker);
    addCell(tr, seg.layer || seg.role || "foreground");
    addCell(tr, `${Number(seg.original_duration || 0).toFixed(2)}s`);
    addCell(tr, `${Number(seg.raw_duration || seg.tts_duration || 0).toFixed(2)}s`);
    addCell(tr, `${Number(seg.speed_factor || 0).toFixed(2)}×`);
    addCell(tr, seg.rewrite_count);
    addCell(tr, `${Number(seg.original_db ?? 0).toFixed(1)} → ${Number(seg.target_db ?? 0).toFixed(1)}`);
    addCell(tr, `${seg.emotion || "neutral"} ${Number(seg.emotion_intensity ?? 0).toFixed(2)}`);
    const statusTd = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = `badge ${status || ""}`.trim();
    badge.textContent = status || "";
    statusTd.appendChild(badge);
    tr.appendChild(statusTd);
    addCell(tr, seg.rewritten_text || seg.original_text || "");
    tbody.appendChild(tr);
  }
  const audioOnly = Boolean((job.config && job.config.audio_only) || (job.outputs && (job.outputs.dubbed_audio || job.outputs.audio_only) && !job.outputs.video));
  const player = $("player");
  const audioPlayer = $("audio-player");
  const downloads = $("downloads");
  downloads.replaceChildren();
  const addDownload = (href, label) => {
    const a = document.createElement("a");
    a.href = href;
    a.textContent = label;
    downloads.appendChild(a);
  };
  if (audioOnly) {
    player.hidden = true;
    player.removeAttribute("src");
    audioPlayer.hidden = false;
    audioPlayer.src = `/api/jobs/${jobId}/download/audio`;
    addDownload(`/api/jobs/${jobId}/download/audio`, "Download dubbed audio");
    addDownload(`/api/jobs/${jobId}/download/mixed_wav`, "Download dubbed WAV");
    addDownload(`/api/jobs/${jobId}/download/original_srt`, "Original SRT");
    addDownload(`/api/jobs/${jobId}/download/dubbed_srt`, "Dubbed SRT");
    addDownload(`/api/jobs/${jobId}/download/sync_report`, "sync_report.json");
  } else {
    audioPlayer.hidden = true;
    audioPlayer.removeAttribute("src");
    player.hidden = false;
    player.src = `/api/jobs/${jobId}/download/video`;
    addDownload(`/api/jobs/${jobId}/download/video`, "Download dubbed video");
    addDownload(`/api/jobs/${jobId}/download/original_srt`, "Original SRT");
    addDownload(`/api/jobs/${jobId}/download/dubbed_srt`, "Dubbed SRT");
    addDownload(`/api/jobs/${jobId}/download/sync_report`, "sync_report.json");
  }
}

function syncAudioOnlyUi() {
  const audioOnly = document.querySelector('input[name="audio_only"]');
  const help = $("audio-only-help");
  if (help) {
    const on = Boolean(audioOnly && audioOnly.checked);
    help.textContent = on
      ? "Audio only: the job writes the mixed dubbed audio track and does not mux or encode video."
      : "Dubbed audio and subtitles are muxed into the video with stream copy.";
  }
}

async function loadVoiceBank() {
  const path = ($("voice-bank-path") && $("voice-bank-path").value) || "";
  const root = $("voice-bank-list");
  if (!path) {
    root.textContent = "Enter a voice_bank.json path.";
    return;
  }
  const bank = await api(`/api/voice-bank?path=${encodeURIComponent(path)}`);
  root.replaceChildren();
  const chars = bank.characters || [];
  if (!chars.length) {
    root.textContent = "Voice bank is empty.";
    return;
  }
  for (const ch of chars) {
    const row = document.createElement("div");
    row.className = "voice-row";
    const label = document.createElement("span");
    label.textContent = `${ch.display_name || ch.character_id} · ${ch.gender || "?"} / ${ch.age || "?"} · ${ch.anchor_voice || "unlocked"}`;
    const input = document.createElement("input");
    input.placeholder = "replacement voice id";
    input.value = ch.anchor_voice || "";
    const swap = document.createElement("button");
    swap.type = "button";
    swap.textContent = ch.locked ? "Locked" : "Swap and lock";
    swap.onclick = async () => {
      await api("/api/voice-bank/swap", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          path,
          character_id: ch.character_id,
          anchor_voice: input.value,
          locked: true,
        }),
      });
      await loadVoiceBank();
    };
    row.appendChild(label);
    row.appendChild(input);
    row.appendChild(swap);
    root.appendChild(row);
  }
}

function init() {
  bindUpload();
  $("job-form").addEventListener("submit", startJob);
  const audioOnly = document.querySelector('input[name="audio_only"]');
  if (audioOnly) audioOnly.addEventListener("change", syncAudioOnlyUi);
  const loadVoices = $("voice-bank-load");
  if (loadVoices) loadVoices.addEventListener("click", () => loadVoiceBank().catch((err) => {
    $("voice-bank-list").textContent = String(err);
  }));
  syncAudioOnlyUi();
  refreshHealth();
  browse("");
  refreshJobs();
  setInterval(refreshJobs, 4000);
}

init();
