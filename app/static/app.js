// Caption lab: upload, run profiles, inspect boxes, statuses and captions.
// All server text goes through textContent; nothing is parsed as HTML.

const $ = (id) => document.getElementById(id);
const api = async (path, options) => {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch { /* not JSON */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return response.json();
};

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "style") {
      for (const [prop, v] of Object.entries(value)) {
        if (prop.startsWith("--")) el.style.setProperty(prop, v);
        else el.style[prop] = v;
      }
    }
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "text") el.textContent = value;
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

const STATUS = {
  confirmed: "Xác nhận",
  corrected: "Đã sửa",
  uncertain: "Chưa chắc",
  rejected: "Loại",
  duplicate: "Trùng",
  not_captioned: "Không đưa vào",
  not_checked: "Không kiểm",
};
const HIDDEN = new Set(["not_captioned", "not_checked"]);
const STAGE = {
  queued: "Chờ",
  normalize: "Chuẩn hoá",
  detect: "Detection",
  select: "Chọn vùng",
  load_caption: "Nạp Qwen",
  gate: "Cổng ảnh",
  ground: "Qwen grounding",
  verify: "Kiểm chứng vùng",
  describe: "Mô tả vùng",
  relate: "Tương tác",
  write: "Viết caption",
  check: "Soát caption",
  done: "Xong",
};
const STAGE_COLOR = {
  queued: "#cfccc3", normalize: "#94a3b8", detect: "#0d6b5e", select: "#64748b",
  load_caption: "#a8a29e", gate: "#be185d", ground: "#ca8a04",
  verify: "#2563eb", describe: "#b45309", relate: "#7c3aed", write: "#0e7490", check: "#15803d",
};
const PROFILE_DESC = {
  v3: "Kiểm chứng từng vùng bằng chấm điểm đáp án, mô tả từng vùng, tương tác theo cặp, caption viết sau cùng rồi soát lại.",
  v4: "Cổng ảnh, detector + Qwen grounding, mỗi vật một JSON có ràng buộc (lớp và thuộc tính), caption viết từ JSON rồi soát bằng code.",
};
const FILTERS = {
  all: { label: "Tất cả", keep: () => true },
  kept: { label: "Giữ", keep: (o) => o.status === "confirmed" || o.status === "corrected" },
  review: { label: "Cần xem", keep: (o) => o.status === "uncertain" || o.status === "rejected" || o.status === "duplicate" },
  needs_review: { label: "needs_review", keep: (o) => !!o.needs_review, v4: true },
  needs_ocr: { label: "needs_ocr", keep: (o) => !!o.attributes?.needs_ocr, v4: true },
};
const FINAL = new Set(["ok", "error", "cancelled"]);

const state = {
  config: null,
  files: [],
  dirty: new Set(),
  jobs: [],
  current: null,
  detail: null,
  groups: new Set(),
  filter: "all",
  focus: null,
  timers: {},
};

const fmtMs = (ms) => ms == null ? "–" : ms >= 10000 ? `${(ms / 1000).toFixed(1)} s` : ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;
const fmtNum = (n) => n == null ? "–" : Number(n).toLocaleString("vi-VN");
const groupOf = (name) => state.config.groups[name] || { title: name, color: "#6b7280" };
const statusColor = (s) => `var(--s-${s || "not_captioned"})`;

// ---------------------------------------------------------------- setup

async function init() {
  state.config = await api("/api/config");
  for (const name of Object.keys(state.config.groups)) state.groups.add(name);
  renderProfiles();
  renderDetectors();
  renderLegend();
  resetTuning();
  bindForm();
  bindViewer();
  pollStatus();
  await refreshJobs();
  const fromHash = location.hash.slice(1);
  if (fromHash && state.jobs.some((j) => j.id === fromHash)) select(fromHash);
}

function renderProfiles() {
  const wrap = $("profiles");
  wrap.replaceChildren();
  for (const [name, profile] of Object.entries(state.config.profiles)) {
    wrap.append(h("label", { class: "profile" },
      h("input", { type: "checkbox", name: "profile", value: name, checked: name === state.config.default_profile, onchange: updateRunButton }),
      h("span", { class: "profile__name", text: profile.title }),
      h("span", { class: "profile__desc", text: PROFILE_DESC[name] || "" }),
    ));
  }
}

function renderDetectors() {
  $("t-detector").replaceChildren(...Object.entries(state.config.detectors).map(([name, title]) =>
    h("option", { value: name }, title)));
}

function renderLegend() {
  $("legend-groups").replaceChildren(...Object.values(state.config.groups).map((g) =>
    h("span", { class: "chip" }, h("span", { class: "swatch", style: { background: g.color } }), g.title)));
}

const chosenProfiles = () => [...document.querySelectorAll('input[name="profile"]:checked')].map((i) => i.value);

function resetTuning() {
  const first = chosenProfiles()[0] || state.config.default_profile;
  const p = state.config.profiles[first];
  const defaults = { ...p.thresholds, max_regions: p.max_regions, seed: p.seed, detector: p.detector };
  for (const input of document.querySelectorAll("[data-key]")) {
    const key = input.dataset.key;
    if (input.type === "checkbox") input.checked = !!defaults[key];
    else input.value = defaults[key];
    const out = $(`o-${key}`);
    if (out) out.value = Number(input.value).toFixed(2);
  }
  state.dirty.clear();
  $("tune-badge").hidden = true;
}

function overrides() {
  const values = {};
  for (const key of state.dirty) {
    const input = document.querySelector(`[data-key="${key}"]`);
    values[key] = input.type === "checkbox" ? input.checked
      : input.tagName === "SELECT" ? input.value : Number(input.value);
  }
  const out = {};
  for (const name of chosenProfiles()) out[name] = { ...values };
  return out;
}

function updateRunButton() {
  const profiles = chosenProfiles();
  const runs = state.files.length * profiles.length;
  const button = $("run");
  button.disabled = runs === 0;
  button.textContent = !state.files.length ? "Chọn ảnh để chạy"
    : !profiles.length ? "Chọn ít nhất một profile"
    : `Chạy ${runs} lượt`;
  $("compare-note").textContent = profiles.length > 1
    ? "Mỗi ảnh chạy cả hai profile; xem cạnh nhau ở mục So sánh."
    : "Chọn cả hai để so sánh trên cùng ảnh.";
}

function addFiles(list) {
  const accepted = [...list].filter((f) => /^image\/(jpeg|png|webp)$/.test(f.type));
  const tooBig = accepted.filter((f) => f.size > state.config.max_upload_bytes);
  for (const file of accepted) {
    if (file.size > state.config.max_upload_bytes) continue;
    if (state.files.some((f) => f.file.name === file.name && f.file.size === file.size)) continue;
    state.files.push({ file, url: URL.createObjectURL(file) });
  }
  showFormError(tooBig.length ? `${tooBig.length} ảnh vượt giới hạn dung lượng nên không được thêm.` : "");
  renderThumbs();
}

function renderThumbs() {
  $("thumbs").replaceChildren(...state.files.map((item, index) =>
    h("li", { class: "thumb" },
      h("img", { src: item.url, alt: item.file.name }),
      h("button", {
        type: "button", "aria-label": `Bỏ ảnh ${item.file.name}`, text: "×",
        onclick: () => { URL.revokeObjectURL(item.url); state.files.splice(index, 1); renderThumbs(); },
      }))));
  updateRunButton();
}

function showFormError(message) {
  $("form-error").hidden = !message;
  $("form-error").textContent = message;
}

function bindForm() {
  const drop = $("drop");
  $("files").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
  for (const type of ["dragenter", "dragover"]) drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add("is-over"); });
  for (const type of ["dragleave", "drop"]) drop.addEventListener(type, () => drop.classList.remove("is-over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); addFiles(e.dataTransfer.files); });
  window.addEventListener("paste", (e) => { if (e.clipboardData?.files?.length) addFiles(e.clipboardData.files); });

  for (const input of document.querySelectorAll("[data-key]")) {
    input.addEventListener("input", () => {
      state.dirty.add(input.dataset.key);
      $("tune-badge").hidden = false;
      const out = $(`o-${input.dataset.key}`);
      if (out) out.value = Number(input.value).toFixed(2);
    });
  }
  $("reset").addEventListener("click", resetTuning);
  $("run-form").addEventListener("submit", (e) => { e.preventDefault(); submit(); });
  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !$("run").disabled) submit();
    if (e.key === "Escape") closeDrawer();
  });
}

async function submit() {
  const button = $("run");
  const profiles = chosenProfiles();
  if (!state.files.length || !profiles.length) return;
  button.disabled = true;
  button.textContent = "Đang gửi…";
  showFormError("");
  let first = null;
  try {
    for (const item of state.files) {
      const body = new FormData();
      body.append("image", item.file, item.file.name);
      body.append("profiles", profiles.join(","));
      body.append("overrides", JSON.stringify(overrides()));
      const { jobs } = await api("/api/jobs", { method: "POST", body });
      first ??= jobs[0].id;
    }
    for (const item of state.files) URL.revokeObjectURL(item.url);
    state.files = [];
    renderThumbs();
    await refreshJobs();
    if (first) select(first);
  } catch (error) {
    showFormError(`Không gửi được: ${error.message}`);
  } finally {
    updateRunButton();
  }
}

// ---------------------------------------------------------------- status and history

async function pollStatus() {
  clearTimeout(state.timers.status);
  const dot = document.querySelector("#status .dot");
  try {
    const s = await api("/api/status");
    const device = s.device || "CPU";
    const models = s.caption_loaded ? "model đã nạp" : s.detectors_loaded ? "detector đã nạp" : "model nạp ở lượt đầu";
    $("status-text").textContent = `${device} · ${models}${s.queued ? ` · ${s.queued} chờ` : ""}`;
    dot.dataset.state = s.busy || s.queued ? "busy" : "ready";
  } catch {
    $("status-text").textContent = "Mất kết nối server";
    dot.dataset.state = "down";
  }
  state.timers.status = setTimeout(pollStatus, 4000);
}

async function refreshJobs() {
  clearTimeout(state.timers.jobs);
  try {
    state.jobs = (await api("/api/jobs")).jobs;
    renderJobs();
  } catch { /* status pill shows the outage */ }
  const active = state.jobs.some((j) => !FINAL.has(j.status));
  state.timers.jobs = setTimeout(refreshJobs, active ? 1500 : 6000);
}

function jobSubtitle(job) {
  if (job.status === "ok") return job.caption || "Không có caption";
  if (job.status === "error") return `Lỗi: ${job.error}`;
  if (job.status === "cancelled") return "Đã huỷ";
  return STAGE[job.stage] || job.stage;
}

function renderJobs() {
  $("history-count").textContent = state.jobs.length ? `${state.jobs.length} lượt` : "";
  if (!state.jobs.length) {
    $("jobs").replaceChildren(h("li", { class: "note", style: { padding: "4px 8px 8px" }, text: "Chưa có lượt nào." }));
    return;
  }
  $("jobs").replaceChildren(...state.jobs.map((job) => h("li", {},
    h("button", {
      type: "button", class: "jobitem", "aria-current": job.id === state.current ? "true" : "false",
      onclick: () => select(job.id),
    },
    h("img", { src: `/api/jobs/${job.id}/source`, alt: "", loading: "lazy" }),
    h("span", { style: { minWidth: 0 } },
      h("span", { class: "jobitem__name", text: job.image?.name || job.id }),
      h("span", { class: "jobitem__sub", text: jobSubtitle(job) })),
    h("span", { style: { display: "grid", gap: "4px", justifyItems: "end" } },
      h("span", { class: "chip chip--profile", text: job.profile }),
      statusChip(job))))));
}

function statusChip(job) {
  const label = { ok: "Xong", error: "Lỗi", running: "Đang chạy", queued: "Chờ", cancelled: "Huỷ" }[job.status] || job.status;
  return h("span", { class: `chip chip--${job.status}`, text: label });
}

// ---------------------------------------------------------------- job view

function select(id) {
  state.current = id;
  state.focus = null;
  history.replaceState(null, "", `#${id}`);
  closeDrawer();
  renderJobs();
  $("empty").hidden = true;
  $("job").hidden = false;
  if (matchMedia("(max-width: 900px)").matches) {
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    $("main").scrollIntoView({ behavior: still ? "auto" : "smooth", block: "start" });
  }
  loadDetail();
}

async function loadDetail() {
  clearTimeout(state.timers.detail);
  const id = state.current;
  try {
    const detail = await api(`/api/jobs/${id}`);
    if (id !== state.current) return;
    const changed = !state.detail || state.detail.id !== id || state.detail.status !== detail.status
      || state.detail.stage !== detail.stage;
    state.detail = detail;
    if (changed) renderDetail();
    else renderStepper();
    if (!FINAL.has(detail.status)) state.timers.detail = setTimeout(loadDetail, 700);
  } catch (error) {
    $("job-error").hidden = false;
    $("job-error").textContent = `Không đọc được lượt chạy: ${error.message}`;
  }
}

function siblings() {
  const d = state.detail;
  return state.jobs.filter((j) => j.batch === d.batch).sort((a, b) => a.profile.localeCompare(b.profile)).reverse();
}

function resultOf(detail) {
  if (detail.response?.status === "ok") return detail.response.result;
  return null;
}

const isV4 = (result) => result?.result_layout === "v4";
const groupOfClass = (cls) => state.config.classes?.[cls]?.group;

function attributesText(o) {
  // "nam, người lớn; áo: áo khoác, đen; ..." from attributes_vi, unknown values left out.
  const parts = [];
  for (const [field, value] of Object.entries(o.attributes_vi || {})) {
    if (value == null || value === "" || value === "không rõ") continue;
    parts.push(`${state.config.fields?.[field] || field}: ${value}`);
  }
  return parts.join(" · ");
}

function objectsOf(detail) {
  const result = resultOf(detail);
  if (isV4(result)) {
    const kept = ["objects", "text_regions", "traces"].flatMap((key) => (result[key] || []).map((o) => ({
      ...o, category: o.group, bbox_2d: o.bbox, name_vi: o.label_vi, description_vi: attributesText(o),
      score: o.class_p,
    })));
    const others = (result.candidates || []).map((o) => ({
      ...o, category: groupOfClass(o.class || o.detector_class), bbox_2d: o.bbox,
      name_vi: state.config.classes?.[o.class || o.detector_class]?.title || o.label,
    }));
    return [...kept, ...others];
  }
  // Checked objects, then unchecked detections with their detector group as category.
  if (result) return [...(result.objects || []), ...(result.candidates || []).map((o) => ({ ...o, category: o.detector_category ?? o.category }))];
  return (detail.detection?.objects || []).map((o) => ({ ...o, status: null }));
}

function renderDetail() {
  const d = state.detail;
  const profile = state.config.profiles[d.profile];
  $("job-title").textContent = d.image?.name || d.id;
  const when = new Date(d.created * 1000).toLocaleString("vi-VN");
  $("job-meta").textContent = `${profile?.title || d.profile} · ${when}`;
  renderTabs();
  renderStepper();

  const error = $("job-error");
  if (d.status === "error") {
    error.hidden = false;
    error.replaceChildren(h("strong", { text: "Lượt chạy lỗi. " }), h("code", { text: d.error }), " ", d.message || "");
  } else if (d.status === "cancelled") {
    error.hidden = false;
    error.textContent = "Lượt này đã bị huỷ trước khi chạy.";
  } else error.hidden = true;

  const photo = $("photo");
  const hasImage = d.detection?.image || resultOf(d);
  const src = hasImage ? `/api/jobs/${d.id}/file?path=normalized.png` : `/api/jobs/${d.id}/source`;
  if (photo.dataset.src !== src) {
    photo.dataset.src = src;
    photo.src = src;
  }
  renderResult();
  renderCompare();
}

function renderTabs() {
  const list = siblings();
  $("job-tabs").hidden = list.length < 2;
  $("job-tabs").replaceChildren(...list.map((job) => h("button", {
    type: "button", role: "tab", class: "tab", "data-status": job.status,
    "aria-selected": job.id === state.current ? "true" : "false",
    onclick: () => select(job.id),
  }, h("span", { class: "mini" }), state.config.profiles[job.profile]?.title || job.profile)));
}

function stageTimes(detail) {
  const events = detail.events || [];
  const end = detail.finished || Date.now() / 1000;
  return events.map((e, i) => ({ stage: e.stage, ms: ((events[i + 1]?.t ?? end) - e.t) * 1000, details: e }));
}

function renderStepper() {
  const d = state.detail;
  const times = stageTimes(d);
  const seen = new Map(times.map((t) => [t.stage, t]));
  const stages = state.config.profile_stages?.[d.profile] || state.config.stages;
  const order = stages.filter((s) => s !== "queued" || d.status === "queued");
  const finalStage = d.status === "ok" ? "done" : d.stage;
  $("stepper").replaceChildren(...order.map((stage) => {
    let status = "todo";
    if (seen.has(stage)) status = "done";
    if (stage === finalStage && d.status !== "ok") status = d.status === "error" ? "failed" : "current";
    if (stage === "done" && d.status === "ok") status = "done";
    const t = seen.get(stage);
    return h("li", { "data-state": status },
      STAGE[stage] || stage,
      t && stage !== "done" && status !== "todo" ? h("span", { class: "time", text: fmtMs(t.ms) }) : null);
  }));
  $("stepper").hidden = d.status === "ok" && !d.events?.length;
}

function renderResult() {
  const d = state.detail;
  const result = resultOf(d);
  const objects = objectsOf(d);
  $("caption").textContent = result?.caption || "";
  const counts = {};
  for (const o of objects) if (o.status) counts[o.status] = (counts[o.status] || 0) + 1;
  $("counts").replaceChildren(...Object.keys(STATUS).filter((s) => counts[s]).map((s) =>
    h("span", { class: "badge", style: { "--sc": statusColor(s) } }, `${STATUS[s]} ${counts[s]}`)));
  if (!result && objects.length) {
    $("counts").append(h("span", { class: "note", text: `${objects.length} box từ detection, chưa kiểm chứng.` }));
  }
  renderScene(result);
  renderGroupChips(objects);
  renderStatusFilter();
  renderObjects();
  renderRelations(result);
  renderTech(result);
}

function renderScene(result) {
  const scene = isV4(result) ? result.scene : null;
  $("scene-wrap").hidden = !scene;
  if (!scene) return;
  const confidence = result.gate?.confidence || {};
  $("scene").replaceChildren(...state.config.scene_fields.filter((f) => scene[f] != null).map((f) =>
    h("div", { class: scene[f] === "unknown" ? "is-unknown" : null },
      h("dt", { text: state.config.fields?.[f] || f }),
      h("dd", { title: confidence[f] != null ? `p = ${confidence[f].toFixed(2)}` : null, text: scene[`${f}_vi`] ?? scene[f] }))));
}

function renderGroupChips(objects) {
  // A finished result counts only accepted objects per group; detections count every box.
  const result = resultOf(state.detail);
  const groups = result?.groups;
  const counts = {};
  if (isV4(result)) for (const o of objects) { if (o.status === "confirmed") counts[o.category] = (counts[o.category] || 0) + 1; }
  else if (groups) for (const [name, ids] of Object.entries(groups)) counts[name] = ids.length;
  else for (const o of objects) counts[o.category] = (counts[o.category] || 0) + 1;
  $("group-filter").replaceChildren(...Object.entries(state.config.groups).map(([name, g]) =>
    h("button", {
      type: "button", class: "gchip", "aria-pressed": state.groups.has(name) ? "true" : "false",
      title: `${g.labels} nhãn`,
      onclick: () => { state.groups.has(name) ? state.groups.delete(name) : state.groups.add(name); renderResult(); },
    }, h("span", { class: "swatch", style: { background: g.color } }), g.title, h("b", { text: counts[name] || 0 }))));
}

function renderStatusFilter() {
  const v4 = isV4(resultOf(state.detail));
  if (!v4 && FILTERS[state.filter].v4) state.filter = "all";
  $("status-filter").replaceChildren(...Object.entries(FILTERS).filter(([, f]) => v4 || !f.v4).map(([key, f]) => h("button", {
    type: "button", "aria-pressed": state.filter === key ? "true" : "false", text: f.label,
    onclick: () => { state.filter = key; renderResult(); },
  })));
}

function visibleObjects() {
  const showHidden = $("show-hidden").checked;
  return objectsOf(state.detail).filter((o) =>
    state.groups.has(o.category)
    && (!HIDDEN.has(o.status) || showHidden)
    && (!o.status || HIDDEN.has(o.status) || FILTERS[state.filter].keep(o)));
}

function renderObjects() {
  const list = visibleObjects().slice().sort((a, b) => (b.score || 0) - (a.score || 0));
  if (!list.length) {
    $("object-list").replaceChildren(h("li", { class: "note", style: { padding: "8px" }, text: "Không có đối tượng khớp bộ lọc." }));
  } else {
    $("object-list").replaceChildren(...list.map((o) => {
      const g = groupOf(o.category);
      return h("li", {},
        h("button", {
          type: "button", class: "obj", "data-id": o.id, style: { "--c": g.color },
          onmouseenter: () => setFocus(o.id), onmouseleave: () => setFocus(null),
          onfocus: () => setFocus(o.id), onblur: () => setFocus(null),
          onclick: () => openDrawer(o.id),
        },
        h("span", { class: "obj__bar" }),
        h("span", {},
          h("span", { class: "obj__name", text: o.name_vi || o.label }),
          o.description_vi ? h("span", { class: "obj__desc", style: { display: "block" }, text: o.description_vi }) : null,
          h("span", { class: "obj__meta", style: { display: "block" }, text: [o.id, o.label, g.title, o.region_vi, o.source && o.source !== "detector" ? o.source : null, o.needs_review ? "needs_review" : null, o.attributes?.needs_ocr ? "needs_ocr" : null].filter(Boolean).join(" · ") })),
        h("span", { class: "obj__side" },
          o.status ? h("span", { class: "badge", style: { "--sc": statusColor(o.status) }, text: STATUS[o.status] || o.status }) : null,
          h("span", { class: "score", text: o.score != null ? o.score.toFixed(2) : "" }))));
    }));
  }
  renderBoxes();
}

function renderBoxes() {
  const d = state.detail;
  const image = resultOf(d)?.image || d.detection?.image;
  const boxes = $("boxes");
  if (!image) { boxes.replaceChildren(); return; }
  const { width, height } = image;
  boxes.replaceChildren(...visibleObjects().map((o) => {
    const [x1, y1, x2, y2] = o.bbox_2d;
    const g = groupOf(o.category);
    const box = h("div", {
      class: `box${y1 / height < 0.06 ? " is-low" : ""}`,
      "data-id": o.id, "data-status": o.status || "none",
      style: {
        "--c": g.color, left: `${(x1 / width) * 100}%`, top: `${(y1 / height) * 100}%`,
        width: `${((x2 - x1) / width) * 100}%`, height: `${((y2 - y1) / height) * 100}%`,
      },
      onmouseenter: () => setFocus(o.id), onmouseleave: () => setFocus(null),
      onclick: () => openDrawer(o.id),
    }, h("span", { class: "box__tag", text: `${o.name_vi || o.label}${o.score != null ? ` ${o.score.toFixed(2)}` : ""}` }));
    return box;
  }));
  boxes.classList.toggle("hide-labels", !$("show-labels").checked);
  placeBoxes();
}

function placeBoxes() {
  const photo = $("photo");
  const boxes = $("boxes");
  Object.assign(boxes.style, {
    left: `${photo.offsetLeft}px`, top: `${photo.offsetTop}px`,
    width: `${photo.clientWidth}px`, height: `${photo.clientHeight}px`,
  });
}

function setFocus(id) {
  state.focus = id;
  $("boxes").classList.toggle("has-focus", !!id);
  for (const el of document.querySelectorAll(".box, .obj")) el.classList.toggle("is-focus", el.dataset.id === id);
}

function bindViewer() {
  $("photo").addEventListener("load", placeBoxes);
  new ResizeObserver(placeBoxes).observe($("canvas"));
  $("show-labels").addEventListener("change", renderBoxes);
  $("show-hidden").addEventListener("change", renderResult);
  $("drawer-close").addEventListener("click", closeDrawer);
}

function renderRelations(result) {
  const relations = result?.relations || [];
  $("relations-wrap").hidden = !result || isV4(result);
  if (!relations.length) {
    $("relations").replaceChildren(h("li", { class: "note", text: "Không có tương tác được ghi nhận." }));
    return;
  }
  const byId = Object.fromEntries([...(result.objects || []), ...(result.candidates || [])].map((o) => [o.id, o]));
  const ref = (id) => h("button", {
    type: "button", class: "ref", text: byId[id]?.name_vi || id,
    onmouseenter: () => setFocus(id), onmouseleave: () => setFocus(null), onclick: () => openDrawer(id),
  });
  $("relations").replaceChildren(...relations.map((r) => h("li", { class: "relation" },
    h("span", { class: "relation__line" }, ref(r.subject_id), h("span", { class: "relation__pred", text: r.predicate_vi }), ref(r.object_id),
      h("span", { class: "badge", style: { "--sc": statusColor(r.status) }, text: STATUS[r.status] || r.status })),
    r.evidence_vi ? h("span", { class: "relation__ev", text: r.evidence_vi }) : null)));
}

function renderTech(result) {
  const d = state.detail;
  const usage = result?.usage || {};
  const timing = result?.timing || {};
  const blocks = result?.visual_blocks || {};
  const v4 = isV4(result);
  const steps = v4 ? ["gate", "detect", "ground", "check", "caption"].map((k) => [`${STAGE[k === "check" ? "verify" : k === "caption" ? "write" : k]}`, fmtMs(timing[`${k}_ms`])]) : [];
  const calls = v4 ? Object.entries(usage).map(([k, n]) => [`Lượt gọi ${k}`, fmtNum(n)]) : [];
  const items = v4 ? [
    ["Tổng", fmtMs(result?.total_ms)],
    ...steps,
    ...calls,
    ["Box detector", fmtNum(result.detection_summary?.detector_objects)],
    ["Box Qwen", fmtNum(result.detection_summary?.qwen_objects)],
    ["Vùng kiểm chứng", fmtNum(result.detection_summary?.selected)],
    ["Dtype", result.runtime?.dtype || "–"],
  ] : [
    ["Tổng", fmtMs(result?.total_ms)],
    ["Detection", fmtMs(d.detection?.latency_ms)],
    ["Forward detector", fmtNum(d.detection?.forwards)],
    ["Detector theo chữ", d.detection ? state.config.detectors[d.detection.grounding] || d.detection.grounding : "–"],
    ["Sinh", fmtMs(timing.generation_ms)],
    ["Token vào", fmtNum(usage.prompt_tokens)],
    ["Token ra", fmtNum(usage.completion_tokens)],
    ["Token/giây", timing.tokens_per_second ? timing.tokens_per_second.toFixed(1) : "–"],
    ["Vùng gửi Qwen", fmtNum(blocks.regions?.length ?? blocks.mapping?.length)],
    ["Token/crop tối đa", fmtNum(blocks.crop_max_tokens)],
    ["VRAM đỉnh", timing.cuda_peak_allocated_bytes ? `${(timing.cuda_peak_allocated_bytes / 2 ** 30).toFixed(2)} GB` : "–"],
  ];
  $("metrics").replaceChildren(...items.map(([k, v]) => h("div", {}, h("dt", { text: k }), h("dd", { text: v }))));

  const times = stageTimes(d).filter((t) => t.stage !== "done" && t.stage !== "queued");
  const total = times.reduce((sum, t) => sum + t.ms, 0) || 1;
  $("timeline").replaceChildren(...times.map((t) => h("span", {
    title: `${STAGE[t.stage]}: ${fmtMs(t.ms)}`, style: { width: `${(t.ms / total) * 100}%`, background: STAGE_COLOR[t.stage] || "#999" },
  })));
  $("timeline-legend").replaceChildren(...times.filter((t) => t.ms / total > 0.01).map((t) =>
    h("span", {}, h("i", { style: { background: STAGE_COLOR[t.stage] || "#999" } }), `${STAGE[t.stage]} ${fmtMs(t.ms)}`)));

  const attempt = result?.archive?.attempt_id;
  const file = (path) => `/api/jobs/${d.id}/file?path=${encodeURIComponent(path)}`;
  const links = [["JSON kết quả", file("response.json")], ["JSON detection", file("detection/response.json")]];
  if (attempt) {
    links.push(["Nhật ký các lượt gọi Qwen", file(`caption/${attempt}/calls.jsonl`)]);
  }
  $("tech-links").replaceChildren(...links.map(([label, href]) => h("a", { class: "link", href, target: "_blank", rel: "noopener", text: label })));
  const check = result?.caption_check;
  const repairs = [
    ...(check?.problems || []).map(([kind, phrase]) => `soát caption: ${kind} “${phrase}”`),
    ...(result?.repairs || []),
    ...(check?.checks || []).map((c) => `soát caption: “${c.phrase}” P(có)=${c.p_yes.toFixed(2)}`),
    ...(check?.rewritten ? [`caption viết lại; bản nháp: ${check.draft}`] : []),
    ...(check?.dropped || []).map((s) => `bỏ câu: ${s}`),
    ...(check?.read_text_removed || []).map((t) => `bỏ chữ đọc từ ảnh: ${t}`),
  ];
  $("repairs").replaceChildren(repairs.length
    ? h("div", {}, h("p", { class: "eyebrow", text: `Sửa và soát (${repairs.length})` }), ...repairs.map((r) => h("div", { text: r })))
    : h("p", { class: "note", text: result ? "Không có gì phải sửa." : "" }));
}

function renderCompare() {
  const list = siblings();
  $("compare").hidden = list.length < 2;
  $("compare-grid").replaceChildren(...list.map((job) => {
    const s = job.statuses || {};
    const kept = (s.confirmed || 0) + (s.corrected || 0);
    const review = (s.uncertain || 0) + (s.rejected || 0) + (s.duplicate || 0);
    return h("button", { type: "button", class: "ccard", "aria-current": job.id === state.current ? "true" : "false", onclick: () => select(job.id) },
      h("span", { class: "ccard__head" }, h("span", { class: "chip chip--profile", text: state.config.profiles[job.profile]?.title || job.profile }), statusChip(job)),
      h("span", { class: "ccard__cap", text: job.caption || jobSubtitle(job) }),
      h("span", { class: "ccard__nums", text: job.status === "ok" ? `giữ ${kept} · cần xem ${review} · bỏ ${s.not_captioned || 0} · ${fmtMs(job.total_ms)}` : "" }));
  }));
}

// ---------------------------------------------------------------- detail drawer

function openDrawer(id) {
  const d = state.detail;
  const o = objectsOf(d).find((x) => x.id === id);
  if (!o) return;
  const g = groupOf(o.category);
  $("drawer-title").textContent = o.name_vi || o.label;
  const crop = h("canvas", { width: 320, height: 320, "aria-label": "Vùng trên ảnh" });
  drawCrop(crop, o.bbox_2d);
  const attempt = resultOf(d)?.archive?.attempt_id;
  const seen = attempt
    ? h("figure", {}, h("img", { src: `/api/jobs/${d.id}/file?path=${encodeURIComponent(`caption/${attempt}/crops/${o.id}.jpg`)}`, alt: "Ảnh crop Qwen nhận", onerror: (e) => e.target.closest("figure").remove() }), h("figcaption", { text: "Qwen nhận (đã resize)" }))
    : null;
  const sources = (o.sources || []).map((s) => `${s.detector} ${Number(s.score).toFixed(2)} “${s.label}”`).join(" · ");
  const rows = [
    ["ID", h("code", { text: o.id })],
    ["Trạng thái", o.status ? h("span", { class: "badge", style: { "--sc": statusColor(o.status) }, text: STATUS[o.status] || o.status }) : "chưa kiểm chứng"],
    ["Nhóm", h("span", { style: { display: "inline-flex", gap: "6px", alignItems: "center" } }, h("span", { class: "swatch", style: { background: g.color } }), g.title)],
    ["Detector", o.label],
    ["Score", o.score != null ? o.score.toFixed(3) : "–"],
    ["Nguồn", sources || "–"],
    ["Bbox", h("code", { text: o.bbox_2d.map((v) => Math.round(v)).join(", ") })],
    o.description_vi ? ["Mô tả", o.description_vi] : null,
    o.verification?.open_name ? ["Tên tự gọi", o.verification.open_name.text] : null,
    o.verification?.options ? ["Kiểm chứng", [...o.verification.options].sort((a, b) => b.p - a.p).slice(0, 4).map((x) => `${x.text} ${x.p.toFixed(2)}`).join(" · ")] : null,
    o.verification?.agreement != null ? ["Đồng thuận thứ tự", `${Math.round(o.verification.agreement * 100)}%`] : null,
    o.duplicate_of ? ["Trùng với", o.duplicate_of] : null,
    o.not_captioned ? ["Lý do bỏ", o.not_captioned.reason] : null,
    o.region_vi ? ["Vùng 3×3", o.region_vi] : null,
    o.parent_id ? ["Thuộc về", h("button", { type: "button", class: "ref", text: o.parent_id, onclick: () => openDrawer(o.parent_id) })] : null,
    o.class_p != null ? ["Lớp", `${o.class} (p = ${o.class_p.toFixed(2)}; ứng viên: ${(o.verification?.candidates || []).join(", ")})`] : null,
    o.needs_review ? ["needs_review", "có"] : null,
    ...Object.entries(o.attributes_vi || {}).map(([field, value]) => [state.config.fields?.[field] || field, value ?? "–"]),
    o.attributes?.needs_ocr != null ? ["needs_ocr", o.attributes.needs_ocr ? "có" : "không"] : null,
    o.reason && !o.class_p ? ["Lý do", o.reason] : null,
  ].filter(Boolean);
  $("drawer-body").replaceChildren(
    h("div", { class: "pair" }, h("figure", {}, crop, h("figcaption", { text: "Vùng trên ảnh" })), seen),
    h("dl", { class: "kv" }, ...rows.flatMap(([k, v]) => [h("dt", { text: k }), h("dd", {}, v)])));
  $("drawer").hidden = false;
  setFocus(id);
}

function drawCrop(canvas, box) {
  const img = $("photo");
  const ctx = canvas.getContext("2d");
  const draw = () => {
    const [x1, y1, x2, y2] = box;
    const pad = Math.max((x2 - x1), (y2 - y1)) * 0.15;
    const sx = Math.max(0, x1 - pad), sy = Math.max(0, y1 - pad);
    const sw = Math.min(img.naturalWidth, x2 + pad) - sx, sh = Math.min(img.naturalHeight, y2 + pad) - sy;
    const scale = Math.min(canvas.width / sw, canvas.height / sh);
    const w = sw * scale, h2 = sh * scale;
    ctx.fillStyle = "#1b1c1e";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, sx, sy, sw, sh, (canvas.width - w) / 2, (canvas.height - h2) / 2, w, h2);
  };
  if (img.complete && img.naturalWidth) draw(); else img.addEventListener("load", draw, { once: true });
}

function closeDrawer() {
  $("drawer").hidden = true;
}

init().catch((error) => {
  $("status-text").textContent = `Không khởi động được: ${error.message}`;
});
