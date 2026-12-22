"use strict";
const $ = id => document.getElementById(id);
const token = location.hash.slice(1) || sessionStorage.getItem("annotationToken") || "";
if (token) sessionStorage.setItem("annotationToken", token);
history.replaceState(null, "", "/");
let rows = [], state, labels, index = 0, dirty = false, busy = true, objectURL;
let undo = [], redo = [], drawing = false, previousPoint, strokeChanged = false;
let proposalMask = null, proposalReference = null;
let annotationTask = "skin-defects";
const canvas = $("mask"), context = canvas.getContext("2d");
const statusNames = {draft: "Черновик", reviewed: "Завершено", rejected: "Исключён"};
function message(text, error = false) { $("status").textContent = text; $("status").classList.toggle("error", error); }
function controls(value) {
  busy = value;
  document.querySelectorAll("aside button, aside select, aside input, aside textarea").forEach(e => e.disabled = value);
  if (!value) {
    $("undo").disabled = !undo.length; $("redo").disabled = !redo.length;
    $("loadProposal").disabled = !rows[index]?.proposal_available;
    $("importProposal").disabled = !proposalMask;
  }
}
async function request(path, options = {}) {
  const response = await fetch(path, {...options, headers: {...options.headers, Authorization: "Bearer " + token}});
  if (!response.ok) {
    let detail = "Ошибка " + response.status;
    try { detail = (await response.json()).detail || detail; } catch (_) { /* no JSON body */ }
    throw new Error(detail);
  }
  return response;
}
function runsToLabels(runs) {
  const result = new Uint8Array(state.width * state.height);
  for (const [start, count, value] of runs) result.fill(value, start, start + count);
  return result;
}
function encodeRuns() {
  const result = [];
  for (let i = 0; i < labels.length;) {
    const value = labels[i], start = i++;
    while (i < labels.length && labels[i] === value) i++;
    if (value) result.push([start, i - start, value]);
  }
  return result;
}
function render(x = 0, y = 0, width = state.width, height = state.height) {
  const pixels = context.createImageData(width, height);
  for (let j = 0; j < height; j++) for (let i = 0; i < width; i++) {
    const value = labels[(y + j) * state.width + x + i], p = (j * width + i) * 4;
    if (value) {
      pixels.data[p] = value === 1 ? 255 : 66;
      pixels.data[p + 1] = value === 1 ? 105 : 215;
      pixels.data[p + 2] = value === 1 ? 88 : 218;
      pixels.data[p + 3] = 155;
    } else if (proposalMask && $("showProposal").checked && proposalMask[(y + j) * state.width + x + i]) {
      pixels.data[p] = 184; pixels.data[p + 1] = 108; pixels.data[p + 2] = 255; pixels.data[p + 3] = 145;
    }
  }
  context.putImageData(pixels, x, y);
}
function zoom() {
  if (!state) return;
  const view = $("viewport"), value = $("zoom").value;
  const scale = value === "fit" ? Math.min((view.clientWidth - 4) / state.width, (view.clientHeight - 4) / state.height) : Number(value);
  $("stage").style.width = Math.max(1, state.width * scale) + "px";
  $("stage").style.height = Math.max(1, state.height * scale) + "px";
}
function statistics() {
  let defect = 0, protectedCount = 0;
  for (const value of labels) { if (value === 1) defect++; if (value === 2) protectedCount++; }
  const positiveName = annotationTask === "partial-vessels" ? "сосуд" : annotationTask === "partial-skin-defects" ? "кандидат" : "дефект";
  const unknown = annotationTask.startsWith("partial-") ? ` · неизвестно: ${labels.length - defect - protectedCount} px` : "";
  $("statistics").textContent = `${state.width} × ${state.height} · ${positiveName}: ${defect} px · сохранить: ${protectedCount} px${unknown} · ревизия ${state.revision}`;
}
function changed() {
  dirty = true; $("complete").checked = false; $("negative").checked = false;
  message("Есть несохранённые изменения. После правок проверьте весь снимок.");
}
async function load(next) {
  if (busy && state) return;
  if (dirty && !confirm("Изменения не сохранены. Перейти без сохранения?")) { $("imageSelect").value = String(index); return; }
  controls(true);
  try {
    const row = rows[next];
    const loaded = await (await request("/api/items/" + row.id)).json();
    const blob = await (await request("/api/items/" + row.id + "/image")).blob();
    const url = URL.createObjectURL(blob);
    try { $("photo").src = url; await $("photo").decode(); }
    catch (error) { URL.revokeObjectURL(url); throw error; }
    if (objectURL) URL.revokeObjectURL(objectURL);
    objectURL = url; state = loaded; index = next; labels = runsToLabels(state.runs);
    proposalMask = null; proposalReference = null;
    $("proposalControls").hidden = !row.proposal_available;
    canvas.width = state.width; canvas.height = state.height;
    undo = []; redo = []; dirty = false;
    $("reviewer").value = state.reviewer || sessionStorage.getItem("annotationReviewer") || "";
    $("note").value = state.note; $("complete").checked = state.complete; $("negative").checked = state.confirmed_negative;
    $("imageSelect").value = String(index);
    $("position").textContent = `${index + 1} / ${rows.length} · ${statusNames[state.status]}`;
    $("sourceCredit").replaceChildren(); $("sourceCredit").hidden = !row.attribution;
    if (row.attribution) {
      $("sourceCredit").append(document.createTextNode(row.attribution.author + " · " + row.attribution.license + " "));
      for (const [name, url] of [["Источник", row.attribution.source_page], ["Условия", row.attribution.license_url]]) {
        try {
          const parsed = new URL(url);
          if (!["http:", "https:"].includes(parsed.protocol)) continue;
          const link = document.createElement("a"); link.href = parsed.href; link.textContent = name + " ";
          link.target = "_blank"; link.rel = "noopener noreferrer"; $("sourceCredit").append(link);
        } catch (_) { /* Omit invalid attribution URLs. */ }
      }
    }
    render(); zoom(); statistics(); message("Можно размечать. Фотография остаётся неизменной.");
  } catch (error) { message(error.message, true); }
  finally { controls(!state); }
}
function point(event) {
  const rect = canvas.getBoundingClientRect();
  return [(event.clientX - rect.left) * state.width / rect.width, (event.clientY - rect.top) * state.height / rect.height];
}
function paint(from, to) {
  const radius = Number($("radius").value), value = Number($("tool").value);
  const x0 = Math.max(0, Math.floor(Math.min(from[0], to[0]) - radius));
  const y0 = Math.max(0, Math.floor(Math.min(from[1], to[1]) - radius));
  const x1 = Math.min(state.width, Math.ceil(Math.max(from[0], to[0]) + radius + 1));
  const y1 = Math.min(state.height, Math.ceil(Math.max(from[1], to[1]) + radius + 1));
  const steps = Math.max(1, Math.ceil(Math.hypot(to[0] - from[0], to[1] - from[1]) / Math.max(1, radius / 3)));
  for (let step = 0; step <= steps; step++) {
    const cx = from[0] + (to[0] - from[0]) * step / steps, cy = from[1] + (to[1] - from[1]) * step / steps;
    for (let y = Math.max(y0, Math.floor(cy - radius)); y < Math.min(y1, Math.ceil(cy + radius)); y++) {
      for (let x = Math.max(x0, Math.floor(cx - radius)); x < Math.min(x1, Math.ceil(cx + radius)); x++) {
        if ((x + .5 - cx) ** 2 + (y + .5 - cy) ** 2 <= radius ** 2) {
          const p = y * state.width + x;
          if (labels[p] !== value) { labels[p] = value; strokeChanged = true; }
        }
      }
    }
  }
  if (x1 > x0 && y1 > y0) render(x0, y0, x1 - x0, y1 - y0);
}
canvas.addEventListener("pointerdown", event => {
  if (busy || !state || event.button !== 0 || !$("overlay").checked) return;
  canvas.setPointerCapture(event.pointerId); drawing = true; strokeChanged = false;
  rememberUndo();
  previousPoint = point(event); paint(previousPoint, previousPoint);
});
function rememberUndo() {
  undo.push(labels.slice());
  const limit = Math.max(1, Math.min(20, Math.floor(64 * 1024 ** 2 / labels.length)));
  if (undo.length > limit) undo.shift();
}
canvas.addEventListener("pointermove", event => {
  if (!drawing) return;
  const next = point(event); paint(previousPoint, next); previousPoint = next;
});
function endStroke() {
  if (!drawing) return;
  drawing = false;
  if (strokeChanged) { redo = []; changed(); } else undo.pop();
  statistics(); controls(false);
}
canvas.addEventListener("pointerup", endStroke); canvas.addEventListener("pointercancel", endStroke);
canvas.addEventListener("lostpointercapture", endStroke);
$("undo").onclick = () => { if (!undo.length) return; redo.push(labels); labels = undo.pop(); render(); changed(); statistics(); controls(false); };
$("redo").onclick = () => { if (!redo.length) return; undo.push(labels); labels = redo.pop(); render(); changed(); statistics(); controls(false); };
$("radius").oninput = () => $("radiusValue").textContent = $("radius").value;
$("zoom").onchange = zoom; window.addEventListener("resize", zoom);
$("overlay").onchange = () => canvas.style.visibility = $("overlay").checked ? "visible" : "hidden";
$("imageSelect").onchange = () => load(Number($("imageSelect").value));
$("previous").onclick = () => load((index - 1 + rows.length) % rows.length);
$("next").onclick = () => load((index + 1) % rows.length);
$("proposalThreshold").oninput = () => {
  $("proposalThresholdValue").textContent = (Number($("proposalThreshold").value) / 100).toFixed(2);
  proposalMask = null; proposalReference = null; render(); controls(false);
};
$("showProposal").onchange = () => render();
$("loadProposal").onclick = async () => {
  if (busy || drawing) return;
  controls(true);
  try {
    const threshold = Number($("proposalThreshold").value) / 100;
    const proposal = await (await request(`/api/items/${state.id}/proposal?threshold=${threshold}`)).json();
    proposalMask = runsToLabels(proposal.runs); proposalReference = proposal.reference;
    $("showProposal").checked = true; $("overlay").checked = true; canvas.style.visibility = "visible";
    render(); message("Фиолетовые участки предложены сетью. Разметка и статус проверки не изменены.");
  } catch (error) { message(error.message, true); }
  finally { controls(false); }
};
$("importProposal").onclick = () => {
  if (busy || drawing || !proposalMask) return;
  let count = 0;
  for (let i = 0; i < labels.length; i++) if (!labels[i] && proposalMask[i]) count++;
  if (!count) { message("Нет новых свободных пикселей для добавления."); return; }
  rememberUndo();
  for (let i = 0; i < labels.length; i++) if (!labels[i] && proposalMask[i]) labels[i] = 1;
  state.model_assistance = state.model_assistance || [];
  if (!state.model_assistance.some(item => JSON.stringify(item) === JSON.stringify(proposalReference))) {
    state.model_assistance.push(proposalReference);
  }
  redo = []; changed(); render(); statistics(); controls(false);
  message(`В черновик добавлено ${count} px. Проверьте каждую область и весь снимок; родинки и особенности сохраняйте.`);
};
for (const id of ["reviewer", "note", "complete", "negative"]) $(id).addEventListener("input", () => { dirty = true; });
async function save(status) {
  if (busy || drawing) return;
  controls(true);
  try {
    const payload = {...state, runs: encodeRuns(), status, reviewer: $("reviewer").value,
      note: $("note").value, complete: $("complete").checked, confirmed_negative: $("negative").checked};
    const response = await request("/api/items/" + state.id, {method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
    state = await response.json(); dirty = false;
    sessionStorage.setItem("annotationReviewer", state.reviewer);
    $("complete").checked = state.complete;
    rows[index].status = state.status;
    $("imageSelect").options[index].textContent = state.id + " · " + statusNames[state.status];
    $("position").textContent = `${index + 1} / ${rows.length} · ${statusNames[state.status]}`;
    statistics(); message("Сохранено локально · " + statusNames[state.status] + " · ревизия " + state.revision);
  } catch (error) { message(error.message, true); }
  finally { controls(false); }
}
$("saveDraft").onclick = () => save("draft"); $("saveReviewed").onclick = () => save("reviewed"); $("reject").onclick = () => save("rejected");
window.addEventListener("beforeunload", event => { if (dirty) { event.preventDefault(); event.returnValue = ""; } });
(async () => {
  controls(true);
  try {
    const workspace = await (await request("/api/workspace")).json(); rows = workspace.samples;
    annotationTask = workspace.task || "skin-defects";
    if (annotationTask === "partial-vessels") {
      $("taskTitle").textContent = "Сосуды · частичная разметка";
      $("taskHelp").textContent = "Коралловым отметьте видимые сосудистые линии, бирюзовым — уверенно сохраняемые участки склеры, радужки и бликов. Пустое место означает «неизвестно»; ластик возвращает это состояние. Сомнительные участки оставляйте без меток.";
      $("tool").options[0].textContent = "Коралловый · сосуд";
      $("tool").options[2].textContent = "Ластик · неизвестно";
      $("completeLabel").textContent = "Просмотрен весь кроп; все нанесённые метки проверены";
      $("negativeLabel").textContent = "Подтверждаю: на этом кропе нет сосудистых линий";
      $("taskFooter").textContent = "Исходные метки — черновик ассистента, не экспертный эталон. Завершение требует явной проверки; пустые пиксели остаются неизвестными и после экспорта. Черновики экспортируются только отдельной исследовательской командой.";
      canvas.setAttribute("aria-label", "Сосуды, сохраняемые области и неизвестные пиксели");
      $("radius").value = "1"; $("radiusValue").textContent = "1";
    }
    if (annotationTask === "partial-skin-defects") {
      $("taskTitle").textContent = "Кожа · частичная разметка";
      $("taskHelp").textContent = "Коралловым отметьте выбранные кандидаты на ретушь, бирюзовым — участки, которые нужно сохранить. Это решение о ретуши, не медицинский диагноз. Сомнительные участки и непроверенные границы оставляйте без меток: они означают «неизвестно».";
      $("tool").options[0].textContent = "Коралловый · кандидат";
      $("tool").options[2].textContent = "Ластик · неизвестно";
      $("completeLabel").textContent = "Просмотрен весь кроп; все нанесённые метки проверены";
      $("negative").checked = false;
      $("negative").closest("label").style.display = "none";
      $("taskFooter").textContent = "Исходные метки — черновик ассистента, не экспертный эталон. Пустые пиксели остаются неизвестными. Завершение требует явной проверки; черновики доступны для обучения только в отдельном исследовательском режиме.";
      canvas.setAttribute("aria-label", "Кандидаты на ретушь, сохраняемые области и неизвестные пиксели");
      $("radius").value = "3"; $("radiusValue").textContent = "3";
    }
    $("workspaceName").textContent = workspace.dataset.id + " · " + workspace.dataset.license;
    rows.forEach((row, i) => { const option = new Option(row.id + " · " + statusNames[row.status], String(i)); $("imageSelect").add(option); });
    await load(0);
  } catch (error) { message(error.message, true); }
})();
