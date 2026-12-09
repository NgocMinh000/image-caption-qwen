// Caption lab: upload images, follow each run, read caption, boxes and JSON, browse history.
// Server text only ever goes through textContent; nothing is parsed as HTML.

const $ = (id) => document.getElementById(id);

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch { /* not JSON */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return response.json();
}

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "text") el.textContent = value;
    else if (key === "style") for (const [p, v] of Object.entries(value)) el.style.setProperty(p, v);
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

// ------------------------------------------------------------------ vocabulary
const STATUS_VI = {
  confirmed: "xác nhận", uncertain: "chưa chắc", rejected: "bị loại", duplicate: "trùng",
  not_checked: "không kiểm",
};
const JOB_VI = { queued: "Đang chờ", running: "Đang chạy", ok: "Xong", error: "Lỗi", cancelled: "Đã huỷ" };
const STAGE_VI = {
  queued: "Đang chờ tới lượt", normalize: "Chuẩn hoá ảnh", load_caption: "Nạp Qwen",
  gate: "Cổng ảnh", detect: "Detector", ground: "Qwen tìm vùng chữ", select: "Chọn vùng",
  verify: "Kiểm chứng từng vật", write: "Viết caption", done: "Xong",
};
const LISTS = [
  ["objects", "Đối tượng"],
  ["text_regions", "Vùng chữ"],
  ["traces", "Dấu vết"],
];
const SCENE_SHOWN = ["image_type", "indoor_outdoor", "place", "lighting", "weather", "image_quality", "infrared", "backlit", "scene_disturbed"];

// ------------------------------------------------------------------ state
const state = {
  config: null,
  jobs: [],
  current: null,     // the job id shown
  detail: null,      // its /api/jobs/<id> body
  picked: [],        // files waiting to be sent
  mode: "output",
  jsonMode: "scope",
  groupsOff: new Set(),
  selected: null,    // object id pinned in the list
  filter: "all",
  query: "",
  online: true,
};

const fmtMs = (ms) => (ms == null ? "" : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);
const fmtTime = (t) => {
  if (!t) return "";
  const d = new Date(t * 1000), now = new Date();
  const time = d.toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" });
  return d.toDateString() === now.toDateString() ? time : `${d.toLocaleDateString("vi-VN")} ${time}`;
};
const groupColor = (g) => state.config?.groups?.[g]?.color || "#9ca3af";
const groupTitle = (g) => state.config?.groups?.[g]?.title || g;
const classTitle = (c) => state.config?.classes?.[c]?.title || c;
const groupOf = (c) => state.config?.classes?.[c]?.group;
const active = (job) => job && (job.status === "queued" || job.status === "running");

let toastTimer;
function toast(text) {
  const el = $("toast");
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 2600);
}

async function copy(text, done) {
  try { await navigator.clipboard.writeText(text); toast(done); }
  catch { toast("Trình duyệt không cho sao chép"); }
}

// ------------------------------------------------------------------ server status
async function pollServer() {
  const dot = document.querySelector(".pill__dot");
  try {
    const s = await api("/api/status");
    state.online = true;
    let text, st;
    if (s.busy) { text = s.queued ? `Đang chạy · ${s.queued} ảnh chờ` : "Đang chạy"; st = "busy"; }
    else if (s.caption_loaded) { text = "Sẵn sàng · model đã nạp"; st = "ready"; }
    else { text = "Sẵn sàng · model nạp ở lượt đầu"; st = "idle"; }
    if (s.gpu_memory) text += ` · GPU trống ${(s.gpu_memory.free_mb / 1024).toFixed(1)}/${(s.gpu_memory.total_mb / 1024).toFixed(0)} GB`;
    $("server-text").textContent = text;
    dot.dataset.state = st;
  } catch {
    state.online = false;
    $("server-text").textContent = "Mất kết nối server, đang thử lại…";
    dot.dataset.state = "down";
  }
}

// ------------------------------------------------------------------ upload
const MAX_MB = () => (state.config?.max_upload_bytes || 20e6) / 1e6;

function addFiles(files) {
  const errors = [];
  for (const file of files) {
    if (!/^image\/(jpeg|png|webp)$/.test(file.type)) { errors.push(`${file.name}: không phải JPEG/PNG/WebP`); continue; }
    if (file.size > (state.config?.max_upload_bytes || Infinity)) { errors.push(`${file.name}: quá ${MAX_MB().toFixed(0)} MB`); continue; }
    state.picked.push({ file, url: URL.createObjectURL(file) });
  }
  showUploadError(errors.join("\n"));
  renderPicked();
}

function renderPicked() {
  $("picked").replaceChildren(...state.picked.map((p, i) => h("li", { title: p.file.name },
    h("img", { src: p.url, alt: p.file.name }),
    h("button", { type: "button", "aria-label": `Bỏ ${p.file.name}`, text: "×", onclick: () => {
      URL.revokeObjectURL(p.url); state.picked.splice(i, 1); renderPicked();
    } }))));
  const n = state.picked.length;
  $("run").disabled = n === 0;
  $("run").textContent = n === 0 ? "Chọn ảnh để chạy" : n === 1 ? "Chạy caption" : `Chạy ${n} ảnh`;
}

function showUploadError(text) {
  $("upload-error").textContent = text;
  $("upload-error").hidden = !text;
}

async function submit(event) {
  event?.preventDefault();
  if (!state.picked.length) return;
  const button = $("run");
  button.disabled = true;
  button.textContent = "Đang gửi…";
  const created = [];
  const errors = [];
  for (const p of [...state.picked]) {
    const body = new FormData();
    body.append("image", p.file, p.file.name);
    body.append("profiles", state.config?.default_profile || "v4");
    try {
      const reply = await api("/api/jobs", { method: "POST", body });
      created.push(...reply.jobs);
      URL.revokeObjectURL(p.url);
      state.picked.splice(state.picked.indexOf(p), 1);
    } catch (e) { errors.push(`${p.file.name}: ${e.message}`); }
  }
  showUploadError(errors.join("\n"));
  renderPicked();
  await refreshJobs();
  if (created.length) open(created[0].id);
}

function setupUpload() {
  const drop = $("drop");
  $("files").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
  for (const name of ["dragenter", "dragover"]) drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.add("is-over"); });
  for (const name of ["dragleave", "drop"]) drop.addEventListener(name, () => drop.classList.remove("is-over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); addFiles(e.dataTransfer.files); });
  document.addEventListener("paste", (e) => {
    const files = [...(e.clipboardData?.files || [])].filter((f) => f.type.startsWith("image/"));
    if (files.length) addFiles(files);
  });
  $("upload").addEventListener("submit", submit);
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") submit();
  });
}

// ------------------------------------------------------------------ history
async function refreshJobs() {
  try {
    const { jobs } = await api("/api/jobs?limit=500");
    state.jobs = jobs;
    renderJobs();
  } catch { /* the status pill says the server is down */ }
}

function matches(job) {
  if (state.filter === "ok" && job.status !== "ok") return false;
  if (state.filter === "error" && !(job.status === "error" || job.status === "cancelled")) return false;
  if (state.filter === "active" && !active(job)) return false;
  if (!state.query) return true;
  const q = state.query.toLowerCase();
  return (job.image?.name || "").toLowerCase().includes(q) || (job.caption || "").toLowerCase().includes(q);
}

function jobLine(job) {
  if (job.status === "ok") {
    const c = job.counts || {};
    const parts = [`${c.objects ?? 0} vật`];
    if (c.text_regions) parts.push(`${c.text_regions} chữ`);
    if (c.traces) parts.push(`${c.traces} dấu vết`);
    return `${fmtTime(job.created)} · ${parts.join(", ")} · ${fmtMs(job.total_ms)}`;
  }
  if (job.status === "running") return `${fmtTime(job.created)} · ${STAGE_VI[job.stage] || job.stage}`;
  return `${fmtTime(job.created)} · ${JOB_VI[job.status] || job.status}`;
}

function renderJobs() {
  const shown = state.jobs.filter(matches);
  $("history-count").textContent = state.jobs.length ? `${state.jobs.length} ảnh` : "";
  $("jobs-empty").hidden = shown.length > 0;
  $("jobs-empty").textContent = state.jobs.length ? "Không có ảnh nào khớp." : "Chưa có ảnh nào. Tải ảnh lên để bắt đầu.";
  const list = $("jobs");
  const existing = new Map([...list.children].map((li) => [li.dataset.id, li]));
  const items = shown.map((job) => {
    const key = `${job.status}|${job.stage}|${job.caption || ""}|${job.id === state.current}`;
    const old = existing.get(job.id);
    if (old && old.dataset.key === key) return old;
    const caption = job.status === "ok" ? (job.caption || "Không có caption")
      : job.status === "error" ? (job.message || job.error || "Lỗi") : JOB_VI[job.status];
    return h("li", { "data-id": job.id, "data-key": key },
      h("button", { type: "button", class: "job-card", "aria-current": job.id === state.current ? "true" : "false", onclick: () => open(job.id) },
        h("span", { class: "job-card__thumb" },
          h("img", { src: `/api/jobs/${job.id}/image?size=thumb`, alt: "", loading: "lazy", onerror: (e) => { e.target.remove(); } }),
          h("span", { class: "job-card__state", "data-status": job.status, title: JOB_VI[job.status] })),
        h("span", {},
          h("div", { class: "job-card__name", text: job.image?.name || job.id }),
          h("div", { class: "job-card__cap", text: caption }),
          h("div", { class: "job-card__meta", text: jobLine(job) }))));
  });
  list.replaceChildren(...items);
}

function setupHistory() {
  $("search").addEventListener("input", (e) => { state.query = e.target.value.trim(); renderJobs(); });
  $("history-filter").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-filter]");
    if (!b) return;
    state.filter = b.dataset.filter;
    for (const x of $("history-filter").children) x.setAttribute("aria-pressed", String(x === b));
    renderJobs();
  });
}

// ------------------------------------------------------------------ one job
function open(id) {
  if (location.hash !== `#/job/${id}`) location.hash = `#/job/${id}`;
  else show(id);
}

async function show(id) {
  if (state.current !== id) {
    state.current = id;
    state.detail = null;
    state.selected = null;
    $("welcome").hidden = true;
    $("job").hidden = false;
    $("stage-loading").hidden = false;
    $("boxes").replaceChildren();
    for (const img of [$("img-input"), $("img-output")]) img.removeAttribute("src");
    renderJobs();
  }
  await loadDetail();
}

function showWelcome() {
  state.current = null;
  state.detail = null;
  $("job").hidden = true;
  $("welcome").hidden = false;
  renderJobs();
}

let detailTimer;
async function loadDetail() {
  clearTimeout(detailTimer);
  const id = state.current;
  if (!id) return;
  try {
    const detail = await api(`/api/jobs/${id}`);
    if (state.current !== id) return;
    const changed = !state.detail || state.detail.status !== detail.status || state.detail.stage !== detail.stage;
    state.detail = detail;
    if (changed) renderJob();
    if (active(detail)) detailTimer = setTimeout(loadDetail, 1200);
  } catch (e) {
    if (state.current !== id) return;
    if (/Không có job/.test(e.message)) {
      toast("Lượt chạy này không còn trong lịch sử");
      location.hash = "#/";
      return;
    }
    detailTimer = setTimeout(loadDetail, 3000); // the server may be restarting
  }
}

const resultOf = (d) => d?.response?.result || null;

function renderJob() {
  const d = state.detail;
  const result = resultOf(d);
  $("job-title").textContent = d.image?.name || d.id;
  const meta = [fmtTime(d.created), JOB_VI[d.status]];
  if (result?.image) meta.push(`${result.image.width}×${result.image.height}`);
  if (result?.total_ms) meta.push(fmtMs(result.total_ms));
  $("job-meta").textContent = meta.filter(Boolean).join(" · ");
  $("open-source").href = `/api/jobs/${d.id}/source`;
  $("download-json").disabled = !result;
  $("delete-job").textContent = active(d) ? "Huỷ" : "Xoá";
  $("delete-job").disabled = d.status === "running";

  renderProgress(d);
  const err = $("job-error");
  err.hidden = d.status !== "error";
  err.textContent = d.status === "error" ? `Không chạy xong (${d.error || "lỗi"}): ${d.message || ""}` : "";

  renderImages(d, result);
  renderSummary(result);
  renderJson();
}

function renderProgress(d) {
  const box = $("progress");
  box.hidden = !active(d);
  if (box.hidden) return;
  const stages = (state.config?.stages || []).filter((s) => s !== "queued" && s !== "done");
  const i = stages.indexOf(d.stage);
  const share = d.status === "queued" ? 2 : Math.max(5, Math.round(((i + 0.5) / stages.length) * 100));
  $("progress-fill").style.width = `${share}%`;
  const since = d.started || d.created;
  const elapsed = since ? ` · ${Math.round(Date.now() / 1000 - since)} s` : "";
  $("progress-text").textContent = d.status === "queued"
    ? `Đang chờ tới lượt${d.queue_position ? ` (thứ ${d.queue_position})` : ""}`
    : `${STAGE_VI[d.stage] || d.stage}${i >= 0 ? ` · bước ${i + 1}/${stages.length}` : ""}${elapsed}`;
}

// ------------------------------------------------------------------ images and boxes
function renderImages(d, result) {
  const large = `/api/jobs/${d.id}/image?size=large`;
  for (const img of [$("img-input"), $("img-output")]) {
    if (img.dataset.src !== large) {
      img.dataset.src = large;
      img.onload = () => {
        $("stage-loading").hidden = true;
        if (!resultOf(state.detail)) setAspect(img.naturalWidth, img.naturalHeight);
      };
      img.onerror = () => { $("stage-loading").hidden = true; };
      img.src = large;
    }
  }
  if (result?.image) setAspect(result.image.width, result.image.height);
  applyMode();
  renderGroupFilter(result);
  renderBoxes();
}

function setAspect(w, h2) {
  if (!w || !h2) return;
  for (const f of [$("frame-input"), $("frame-output")]) f.style.setProperty("--ar", String(w / h2));
}

function applyMode() {
  const mode = state.mode;
  $("frame-input").hidden = mode === "output";
  $("frame-output").hidden = mode === "input";
  $("stage").classList.toggle("is-split", mode === "split");
  for (const b of $("view-mode").children) b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
}

// Every box of the run: the scope's lists, then rejected or duplicate candidates.
function entries(result) {
  if (!result) return [];
  const out = [];
  for (const [list] of LISTS) {
    for (const o of result[list] || []) out.push({ ...o, list, group: o.group || groupOf(o.class) });
  }
  for (const c of result.candidates || []) {
    if (c.status !== "rejected" && c.status !== "duplicate") continue;
    const cls = c.class || c.detector_class;
    out.push({ ...c, class: cls, group: groupOf(cls), list: "candidates" });
  }
  return out;
}

function visible(e) {
  if (state.groupsOff.has(e.group)) return false;
  if (e.status === "uncertain" && !$("opt-uncertain").checked) return false;
  if ((e.status === "rejected" || e.status === "duplicate") && !$("opt-rejected").checked) return false;
  return e.status !== "not_checked";
}

function renderGroupFilter(result) {
  const counts = {};
  for (const e of entries(result)) if (e.status === "confirmed") counts[e.group] = (counts[e.group] || 0) + 1;
  const groups = Object.keys(state.config?.groups || {}).filter((g) => counts[g]);
  $("group-filter").replaceChildren(...groups.map((g) => h("button", {
    type: "button", class: "chip", style: { "--c": groupColor(g) },
    "aria-pressed": String(!state.groupsOff.has(g)),
    onclick: () => {
      if (state.groupsOff.has(g)) state.groupsOff.delete(g); else state.groupsOff.add(g);
      renderGroupFilter(resultOf(state.detail));
      renderBoxes();
    },
  }, h("i"), groupTitle(g), h("b", { text: counts[g] }))));
}

function renderBoxes() {
  const result = resultOf(state.detail);
  const layer = $("boxes");
  layer.classList.toggle("no-tags", !$("opt-labels").checked);
  if (!result?.image) { layer.replaceChildren(); return; }
  const W = result.image.width, H = result.image.height;
  const shown = entries(result).filter(visible);
  // big boxes first, so small ones stay on top and clickable
  shown.sort((a, b) => area(b.bbox) - area(a.bbox));
  layer.replaceChildren(...shown.map((e) => {
    const [x1, y1, x2, y2] = e.bbox;
    const el = h("div", {
      class: `box${y1 / H < 0.04 ? " tag-inside" : ""}`,
      "data-id": e.id, "data-status": e.status,
      style: {
        "--c": groupColor(e.group),
        left: `${(x1 / W) * 100}%`, top: `${(y1 / H) * 100}%`,
        width: `${((x2 - x1) / W) * 100}%`, height: `${((y2 - y1) / H) * 100}%`,
      },
      title: `${e.id} · ${classTitle(e.class)} · ${STATUS_VI[e.status] || e.status}`,
      onmouseenter: () => hot(e.id, true), onmouseleave: () => hot(e.id, false),
      onclick: () => select(e.id, true),
    }, h("span", { class: "box__tag", text: `${shortId(e.id)} ${e.label_vi || classTitle(e.class)}` }));
    return el;
  }));
  markSelected();
}

const area = (b) => (b[2] - b[0]) * (b[3] - b[1]);
const shortId = (id) => id.replace(/^obj-q?0*/, "#");

function hot(id, on) {
  for (const el of document.querySelectorAll(`[data-id="${CSS.escape(id)}"]`)) el.classList.toggle("is-hot", on);
}

function select(id, fromImage) {
  state.selected = state.selected === id ? null : id;
  if (state.selected) setTab("summary");
  markSelected();
  if (fromImage && state.selected) {
    document.querySelector(`.det[data-id="${CSS.escape(id)}"]`)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
}

function markSelected() {
  const id = state.selected;
  for (const el of $("boxes").children) el.classList.toggle("is-dim", Boolean(id) && el.dataset.id !== id);
  for (const el of document.querySelectorAll(".det")) {
    const on = el.dataset.id === id;
    el.classList.toggle("is-selected", on);
    el.querySelector(".det__more")?.toggleAttribute("hidden", !on);
  }
}

// ------------------------------------------------------------------ summary
function renderSummary(result) {
  const d = state.detail;
  const cap = $("caption");
  if (result) {
    cap.textContent = result.caption || "Không có caption.";
    cap.classList.toggle("is-empty", !result.caption);
  } else {
    cap.textContent = active(d) ? "Caption sẽ hiện ở đây khi chạy xong." : "Không có kết quả.";
    cap.classList.add("is-empty");
  }
  const check = result?.caption_check;
  const note = $("caption-note");
  note.hidden = !check?.rewritten;
  note.textContent = check?.rewritten ? "Bản nháp có chỗ không khớp JSON nên đã được viết lại." : "";
  $("copy-caption").disabled = !result?.caption;

  const scene = result?.scene || {};
  $("scene").replaceChildren(...SCENE_SHOWN
    .filter((f) => scene[`${f}_vi`] && scene[f] !== "unknown")
    .map((f) => h("span", { class: "tag" }, h("span", { text: state.config?.fields?.[f] || f }), scene[`${f}_vi`])));

  const all = entries(result);
  const sections = [];
  for (const [list, title] of LISTS) {
    const items = all.filter((e) => e.list === list);
    if (!result) break;
    sections.push(h("section", { class: "det-group" },
      h("div", { class: "det-group__head" },
        h("h3", { class: "section-title", text: title }),
        h("span", { class: "muted", style: { "font-size": "12px" }, text: items.length ? `${items.filter((e) => e.status === "confirmed").length} xác nhận${items.some((e) => e.status === "uncertain") ? ` · ${items.filter((e) => e.status === "uncertain").length} chưa chắc` : ""}` : "" })),
      items.length ? items.map(detRow) : h("p", { class: "det-empty", text: "Không có." })));
  }
  const dropped = all.filter((e) => e.list === "candidates");
  if (dropped.length) {
    sections.push(h("details", { class: "det-group" },
      h("summary", { class: "section-title", style: { cursor: "pointer" }, text: `Bị loại hoặc trùng (${dropped.length})` }),
      dropped.map(detRow)));
  }
  $("detections").replaceChildren(...sections);
  markSelected();
}

// Fields the scope nests or adds; the rest are named by /api/config.
const FIELD_EXTRA = { upper: "áo", lower: "quần, váy", doc_form: "loại giấy tờ", rider_count: "số người trên xe" };
// The class already says these.
const SAME_AS_CLASS = new Set(["vehicle_type", "asset_type", "region_type", "shape_group", "trace_type", "device_type", "crop", "needs_ocr"]);

function attributesText(e) {
  const vi = e.attributes_vi || {};
  const raw = e.attributes || {};
  const fields = { ...(state.config?.fields || {}), ...FIELD_EXTRA };
  const parts = [];
  for (const [field, value] of Object.entries(vi)) {
    if (!value || value === "không rõ" || SAME_AS_CLASS.has(field)) continue;
    if (field === "headwear_color" && (raw.headwear === "none" || raw.headwear === "unknown")) continue;
    parts.push(`${fields[field] || field}: ${value}`);
  }
  return parts.join(" · ");
}

function detRow(e) {
  const more = [
    ["bbox", e.bbox.map((v) => Math.round(v)).join(", ")],
    ["nhãn detector", e.label],
    ["điểm detector", e.score != null ? Number(e.score).toFixed(3) : null],
    ["nguồn", [e.source, e.score_source].filter(Boolean).join(" / ")],
    ["P(lớp)", e.class_p != null ? Number(e.class_p).toFixed(3) : null],
    ["P(kiểm tra)", e.verification?.check_p != null ? Number(e.verification.check_p).toFixed(3) : null],
    ["vị trí", e.region_vi],
    ["thuộc về", e.parent_id],
    ["lý do", e.reason || e.verification?.reason || null],
    ["trùng với", e.duplicate_of],
  ].filter(([, v]) => v);
  const attrs = attributesText(e);
  return h("div", {
    class: "det", "data-id": e.id, "data-status": e.status, style: { "--c": groupColor(e.group) },
    tabindex: "0", role: "button",
    onmouseenter: () => hot(e.id, true), onmouseleave: () => hot(e.id, false),
    onclick: () => select(e.id, false),
    onkeydown: (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); select(e.id, false); } },
  },
  h("span", { class: "det__bar" }),
  h("div", {},
    h("div", { class: "det__name" }, e.label_vi || classTitle(e.class), h("small", { text: shortId(e.id) })),
    attrs ? h("div", { class: "det__attrs", text: attrs }) : null),
  h("div", {},
    h("span", { class: "badge", "data-status": e.status, text: STATUS_VI[e.status] || e.status }),
    e.needs_review ? h("span", { class: "badge badge--review", text: "cần xem" }) : null),
  h("dl", { class: "det__more", hidden: true }, more.flatMap(([k, v]) => [h("dt", { text: k }), h("dd", { text: String(v) })])));
}

// ------------------------------------------------------------------ JSON
function scopeJson(result) {
  if (!result) return null;
  const keys = ["scene", "objects", "text_regions", "traces", "caption"];
  return Object.fromEntries(keys.filter((k) => k in result).map((k) => [k, result[k]]));
}

function currentJson() {
  const result = resultOf(state.detail);
  if (state.jsonMode === "full") return state.detail?.response || null;
  return scopeJson(result);
}

// JSON with arrays of plain values (bbox, lists of words) kept on one line.
function pretty(data) {
  return JSON.stringify(data, null, 2).replace(/\[\s*\n\s*([^\[\]{}]*?)\s*\n\s*\]/g,
    (m, inner) => `[${inner.replace(/,\s*\n\s*/g, ", ")}]`);
}

function highlight(text) {
  // tokens of JSON.stringify output: keys, strings, numbers, true/false/null
  const re = /("(?:\\.|[^"\\])*")(\s*:)?|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|\b(true|false|null)\b/g;
  const out = document.createDocumentFragment();
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.append(text.slice(last, m.index));
    if (m[1]) {
      out.append(h("span", { class: m[2] ? "k" : "s", text: m[1] }));
      if (m[2]) out.append(m[2]);
    } else if (m[3]) out.append(h("span", { class: "n", text: m[3] }));
    else out.append(h("span", { class: "b", text: m[4] }));
    last = re.lastIndex;
  }
  out.append(text.slice(last));
  return out;
}

function renderJson() {
  const data = currentJson();
  const pre = $("json");
  if (!data) { pre.textContent = active(state.detail) ? "JSON sẽ hiện khi chạy xong." : "Không có JSON."; return; }
  pre.replaceChildren(highlight(pretty(data)));
  for (const b of $("json-mode").children) b.setAttribute("aria-pressed", String(b.dataset.json === state.jsonMode));
}

function setTab(name) {
  const json = name === "json";
  $("tab-summary").setAttribute("aria-selected", String(!json));
  $("tab-json").setAttribute("aria-selected", String(json));
  $("pane-summary").hidden = json;
  $("pane-json").hidden = !json;
}

// ------------------------------------------------------------------ actions
function setupJob() {
  $("view-mode").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-mode]");
    if (!b) return;
    state.mode = b.dataset.mode;
    localStorage.setItem("caption-lab:mode", state.mode);
    applyMode();
  });
  for (const id of ["opt-labels", "opt-uncertain", "opt-rejected"]) {
    $(id).addEventListener("change", () => {
      localStorage.setItem(`caption-lab:${id}`, String($(id).checked));
      renderBoxes();
    });
  }
  $("tab-summary").addEventListener("click", () => setTab("summary"));
  $("tab-json").addEventListener("click", () => setTab("json"));
  $("json-mode").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-json]");
    if (!b) return;
    state.jsonMode = b.dataset.json;
    renderJson();
  });
  $("copy-caption").addEventListener("click", () => copy(resultOf(state.detail)?.caption || "", "Đã sao chép caption"));
  $("copy-json").addEventListener("click", () => copy(pretty(currentJson()), "Đã sao chép JSON"));
  $("download-json").addEventListener("click", () => {
    const data = state.detail?.response;
    if (!data) return;
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const a = h("a", { href: URL.createObjectURL(blob), download: `${(state.detail.image?.name || state.detail.id).replace(/\.[^.]+$/, "")}.json` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  $("delete-job").addEventListener("click", async () => {
    const d = state.detail;
    if (!d) return;
    const cancelling = d.status === "queued";
    if (!cancelling && !confirm(`Xoá "${d.image?.name || d.id}" và kết quả của nó khỏi lịch sử?`)) return;
    try {
      await api(`/api/jobs/${d.id}`, { method: "DELETE" });
      toast(cancelling ? "Đã huỷ" : "Đã xoá");
      await refreshJobs();
      if (cancelling) loadDetail(); else location.hash = "#/";
    } catch (e) { toast(e.message); }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && state.selected) select(state.selected);
  });
}

function restorePrefs() {
  const mode = localStorage.getItem("caption-lab:mode");
  if (["output", "input", "split"].includes(mode)) state.mode = mode;
  for (const id of ["opt-labels", "opt-uncertain", "opt-rejected"]) {
    const v = localStorage.getItem(`caption-lab:${id}`);
    if (v !== null) $(id).checked = v === "true";
  }
}

function route() {
  const m = location.hash.match(/^#\/job\/([\w-]+)/);
  if (m) show(m[1]); else showWelcome();
}

// ------------------------------------------------------------------ start
async function start() {
  restorePrefs();
  setupUpload();
  setupHistory();
  setupJob();
  pollServer();
  setInterval(pollServer, 5000);
  for (;;) {
    try { state.config = await api("/api/config"); break; }
    catch { $("server-text").textContent = "Đang chờ server…"; await new Promise((r) => setTimeout(r, 2000)); }
  }
  $("welcome-legend").replaceChildren(...Object.entries(state.config.groups).map(([g, v]) =>
    h("span", { class: "chip chip--static", style: { "--c": v.color } }, h("i"), v.title)));
  await refreshJobs();
  window.addEventListener("hashchange", route);
  route();
  // history refresh: fast while something runs, slow otherwise
  const tick = async () => {
    await refreshJobs();
    setTimeout(tick, state.jobs.some(active) ? 2500 : 15000);
  };
  setTimeout(tick, 2500);
}

start();
