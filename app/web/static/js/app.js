/* ============================================================
   Naruto Hand Signs — Computer Control · Dashboard client
   ============================================================ */
"use strict";

/* ---------------- i18n ---------------- */
const I18N = {
  fa: {
    appTitle: "علائم دست ناروتو", appSub: "کنترل کامپیوتر با ژست دست",
    navLive: "پخش زنده", navGuide: "راهنمای ژست‌ها", navCalibrate: "کالیبراسیون",
    navCustom: "ژست‌های سفارشی", navProfiles: "پروفایل‌ها",
    statusOnline: "در حال ردیابی", statusOffline: "آفلاین", statusError: "خطا",
    btnStart: "شروع ردیابی", btnStop: "توقف",
    mirrorBtn: "نمای آینه‌ای روشن/خاموش",
    camErrorTitle: "دوربین در دسترس نیست",
    camErrorBody: "اتصال وب‌کم را بررسی کنید یا دوباره تلاش کنید.",
    btnRetry: "تلاش مجدد",
    settingsMode: "حالت تنظیمات",
    mirrorLabel: "نمای آینه‌ای", mouseLabel: "موس",
    rightHand: "دست راست", leftHand: "دست چپ", noHand: "دستی نیست",
    volume: "صدا", brightness: "روشنایی",
    naWin: "فقط روی ویندوز (pycaw)",
    virtualDim: "کنترل مجازی — بدون تغییر واقعی",
    guideTitle: "ژست‌ها و عملکردها",
    calibTitle: "کالیبراسیون برای دست شما",
    calibWhyTitle: "چرا کالیبراسیون؟",
    calibWhyBody: "دست‌ها متفاوت‌اند. با رکورد چهار ژست پایه، آستانه‌ی تشخیص هر انگشت برای دست خودتان تنظیم می‌شود و مشت/دست‌باز/پینچ دقیق‌تر تشخیص داده می‌شود.",
    poseOpen: "دست باز", poseFist: "مشت", posePinch: "پینچ", poseSpread: "باز کردن شست و اشاره",
    btnStartCalib: "شروع کالیبراسیون",
    thresholdsTitle: "آستانه‌های فعلی",
    thOn: "زاویه روشن‌شدن (deg)", thOff: "زاویه خاموش‌شدن (deg)",
    thPinchOn: "آستانه پینچ ON", thPinchOff: "آستانه پینچ OFF",
    btnApply: "اعمال دستی",
    customTitle: "ژست‌های سفارشی",
    recordCustomTitle: "ثبت ژست جدید",
    recordCustomBody: "یک اسم انتخاب کنید، بعد ژست را حدود ۳ ثانیه نگه دارید. می‌توانید بعداً یک کامند به آن وصل کنید.",
    customNamePh: "اسم ژست (انگلیسی، مثل call_me)",
    btnRecord: "رکورد ژست",
    bindTitle: "اتصال کامند به ژست",
    bindBody: "هر ژست (سفارشی یا «دست باز») می‌تواند یک کامند سیستم را اجرا کند.",
    btnBind: "اتصال",
    myGestures: "ژست‌های ثبت‌شده",
    customEmpty: "هنوز ژست سفارشی ثبت نشده — از تب «ژست‌های سفارشی» اولین ژست را بسازید!",
    profilesTitle: "پروفایل‌ها",
    saveProfileTitle: "ذخیره پروفایل", loadProfileTitle: "بارگذاری پروفایل",
    btnSave: "ذخیره",
    resetTitle: "بازنشانی کارخانه",
    resetBody: "همه‌ی کالیبراسیون‌ها، ژست‌های سفارشی و اتصال‌های کامند پاک می‌شوند.",
    btnReset: "بازنشانی کامل",
    wizardTitle: "کالیبراسیون در جریان است",
    wizardHint: "ژست را ثابت نگه دارید…",
    noHandVisible: "دستی دیده نمی‌شود — دست را جلوی دوربین بگیرید",
    confirmReset: "مطمئنی؟ همه‌ی کالیبراسیون‌ها و ژست‌های سفارشی پاک می‌شوند!",
    gestureNames: { NONE: "خنثی", POINT: "انگشت اشاره (کرسر)", PINCH: "پینچ (کلیک/درگ)",
      PEACE: "سلام (اسکرول)", FIST: "مشت", "OPEN_PALM": "دست باز", CUSTOM: "سفارشی" },
    gestureEmojis: { NONE: "✋", POINT: "☝️", PINCH: "🤏", PEACE: "✌️",
      FIST: "✊", OPEN_PALM: "🖐", CUSTOM: "⭐" },
    saved: "ذخیره شد", loaded: "بارگذاری شد", applied: "اعمال شد",
    started: "ردیابی شروع شد", stopped: "ردیابی متوقف شد",
    confirmExitSettings: "از حالت تنظیمات خارج شدی",
    calibStarted: "کالیبراسیون شروع شد — ژست‌ها را نگه دار!",
    recordStarted: "رکورد ژست شروع شد",
    bindDone: "کامند به ژست وصل شد",
    connectionLost: "اتصال قطع شد — تلاش مجدد…",
    connected: "متصل شد",
    needName: "اول یک اسم برای ژست بنویس!",
    loadBtn: "بارگذاری",
  },
  en: {
    appTitle: "Naruto Hand Signs", appSub: "Control your PC by hand gestures",
    navLive: "Live", navGuide: "Gesture Guide", navCalibrate: "Calibration",
    navCustom: "Custom Gestures", navProfiles: "Profiles",
    statusOnline: "Tracking", statusOffline: "Offline", statusError: "Error",
    btnStart: "Start tracking", btnStop: "Stop",
    mirrorBtn: "Toggle mirror view",
    camErrorTitle: "Camera unavailable",
    camErrorBody: "Check your webcam connection and try again.",
    btnRetry: "Retry",
    settingsMode: "Settings mode",
    mirrorLabel: "Mirror view", mouseLabel: "Mouse",
    rightHand: "Right hand", leftHand: "Left hand", noHand: "No hand",
    volume: "Volume", brightness: "Brightness",
    naWin: "Windows only (pycaw)",
    virtualDim: "Virtual dimming — no real change",
    guideTitle: "Gestures & actions",
    calibTitle: "Calibrate for your hand",
    calibWhyTitle: "Why calibrate?",
    calibWhyBody: "Every hand is different. Record four base poses once and the per-finger detection thresholds are derived for YOUR hand — fists, open palms and pinches get recognised far more accurately.",
    poseOpen: "Open palm", poseFist: "Fist", posePinch: "Pinch", poseSpread: "Thumb & index spread",
    btnStartCalib: "Start calibration",
    thresholdsTitle: "Current thresholds",
    thOn: "Extend ON angle (deg)", thOff: "Extend OFF angle (deg)",
    thPinchOn: "Pinch ON ratio", thPinchOff: "Pinch OFF ratio",
    btnApply: "Apply manually",
    customTitle: "Custom gestures",
    recordCustomTitle: "Record a new gesture",
    recordCustomBody: "Pick a name, then hold your pose for ~3 seconds. You can bind a command to it afterwards.",
    customNamePh: "gesture name, e.g. call_me",
    btnRecord: "Record gesture",
    bindTitle: "Bind command to gesture",
    bindBody: "Any gesture (custom or Open Palm) can trigger a system command.",
    btnBind: "Bind",
    myGestures: "Recorded gestures",
    customEmpty: "No custom gestures yet — record your first one here!",
    profilesTitle: "Profiles",
    saveProfileTitle: "Save profile", loadProfileTitle: "Load profile",
    btnSave: "Save",
    resetTitle: "Factory reset",
    resetBody: "All calibration data, custom gestures and command bindings will be erased.",
    btnReset: "Reset everything",
    wizardTitle: "Calibration in progress",
    wizardHint: "Hold the pose steady…",
    noHandVisible: "No hand visible — show your hand to the camera",
    confirmReset: "Are you sure? All calibration data and custom gestures will be erased!",
    gestureNames: { NONE: "Neutral", POINT: "Point (cursor)", PINCH: "Pinch (click/drag)",
      PEACE: "Peace (scroll)", FIST: "Fist", OPEN_PALM: "Open palm", CUSTOM: "Custom" },
    gestureEmojis: { NONE: "✋", POINT: "☝️", PINCH: "🤏", PEACE: "✌️",
      FIST: "✊", OPEN_PALM: "🖐", CUSTOM: "⭐" },
    saved: "Saved", loaded: "Loaded", applied: "Applied",
    started: "Tracking started", stopped: "Tracking stopped",
    confirmExitSettings: "Left settings mode",
    calibStarted: "Calibration started — hold the poses!",
    recordStarted: "Gesture recording started",
    bindDone: "Command bound to gesture",
    connectionLost: "Connection lost — reconnecting…",
    connected: "Connected",
    needName: "Enter a gesture name first!",
    loadBtn: "Load",
  },
};

let lang = localStorage.getItem("hs-lang") || "fa";
const t = (key) => (I18N[lang] && I18N[lang][key]) ?? I18N.fa[key] ?? key;

/* ---------------- guide data ---------------- */
const GUIDE = [
  { emoji: "☝️", nameKey: "gPoint", tag: "", desc: { fa: "حرکت کرسر موس با نوک انگشت اشاره", en: "Move the cursor with your index fingertip" }, kind: "POINT" },
  { emoji: "🤏", nameKey: "gPinch", tag: "", desc: { fa: "کلیک چپ — کوتاه = کلیک، طولانی = درگ", en: "Left click — short = click, long = drag" }, kind: "PINCH" },
  { emoji: "✌️", nameKey: "gPeace", tag: "", desc: { fa: "اسکرول با بالا/پایین بردن دست", en: "Scroll by moving your hand up/down" }, kind: "PEACE" },
  { emoji: "✊", nameKey: "gFistL", tag: "hand", desc: { fa: "مشت دست چپ + درگ افقی = کم/زیاد کردن صدا", en: "Left fist + horizontal drag = volume down/up" }, kind: "FIST" },
  { emoji: "✊", nameKey: "gFistR", tag: "hand", desc: { fa: "مشت دست راست + درگ افقی = کم/زیاد کردن روشنایی", en: "Right fist + horizontal drag = brightness down/up" }, kind: "FIST" },
  { emoji: "🖐", nameKey: "gPalm", tag: "", desc: { fa: "حالت خنثی — یا کامند دلخواه شما (قابل اتصال)", en: "Neutral pose — or any command you bind to it" }, kind: "OPEN_PALM" },
  { emoji: "⭐", nameKey: "gCustom", tag: "custom", desc: { fa: "هر ژستی که خودتان ثبت و کامندی به آن وصل کنید", en: "Any pose you record and bind a command to" }, kind: "CUSTOM" },
];
const GUIDE_NAMES = {
  fa: { gPoint: "اشاره", gPinch: "پینچ", gPeace: "سلام", gFistL: "مشت (چپ)", gFistR: "مشت (راست)", gPalm: "دست باز", gCustom: "سفارشی" },
  en: { gPoint: "Point", gPinch: "Pinch", gPeace: "Peace", gFistL: "Fist (left)", gFistR: "Fist (right)", gPalm: "Open palm", gCustom: "Custom" },
};
const TAGS = { fa: { "": "موس", hand: "صدا / روشنایی", custom: "سفارشی" },
               en: { "": "Mouse", hand: "Volume / Brightness", custom: "Custom" } };

/* ---------------- state ---------------- */
const $ = (id) => document.getElementById(id);
const state = {
  running: false, error: null, fps: 0,
  hands: { Right: null, Left: null },
  colors: {}, profile: {}, volume: {}, brightness: {}, subsystems: {},
  settings: { active: false, state: "menu" },
};
let commandsCache = [];
let sliderDragging = { volume: false, brightness: false };

/* ---------------- toasts ---------------- */
function toast(msg, type = "info", ms = 3200) {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = msg;
  $("toastContainer").appendChild(el);
  setTimeout(() => { el.style.opacity = "0"; el.style.transition = "opacity .4s"; }, ms);
  setTimeout(() => el.remove(), ms + 450);
}

/* ---------------- REST helpers ---------------- */
async function api(path, body) {
  const url = new URL(path, location.origin);
  if (body) for (const [k, v] of Object.entries(body)) url.searchParams.set(k, v);
  const res = await fetch(url, { method: "POST" });
  return res.json().catch(() => ({ ok: false, error: "bad response" }));
}

/* ---------------- i18n apply ---------------- */
function applyI18n() {
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "fa" ? "rtl" : "ltr";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    el.textContent = t(el.dataset.i18n);
  });
  document.querySelectorAll("[data-i18n-ph]").forEach((el) => {
    el.placeholder = t(el.dataset.i18nPh);
  });
  document.querySelectorAll("[data-i18n-title]").forEach((el) => {
    el.title = t(el.dataset.i18nTitle);
  });
  document.querySelectorAll(".lang-opt").forEach((el) =>
    el.classList.toggle("active", el.dataset.lang === lang));
  renderGuide();
  renderCustomList();
  renderProfiles();
  renderHandCards();
  updateTrackBtn();
  updateWizard(state.settings);
}

/* ---------------- navigation ---------------- */
document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    $(`view-${btn.dataset.view}`).classList.add("active");
  });
});

/* ---------------- language switch ---------------- */
$("langSwitch").addEventListener("click", (e) => {
  const opt = e.target.closest(".lang-opt");
  if (!opt) return;
  lang = opt.dataset.lang;
  localStorage.setItem("hs-lang", lang);
  applyI18n();
});

/* ---------------- guide ---------------- */
function renderGuide() {
  const grid = $("guideGrid");
  grid.innerHTML = "";
  for (const g of GUIDE) {
    const card = document.createElement("div");
    card.className = "card glass guide-card";
    const color = state.colors[g.kind] || "#9a9ab0";
    card.innerHTML = `
      <span class="guide-emoji">${g.emoji}</span>
      <span class="guide-name" style="color:${color}">${GUIDE_NAMES[lang][g.nameKey]}</span>
      <span class="guide-desc">${g.desc[lang]}</span>
      <span class="guide-tag ${g.tag}">${TAGS[lang][g.tag] || ""}</span>`;
    grid.appendChild(card);
  }
}

/* ---------------- top bar ---------------- */
function updateTrackBtn() {
  const btn = $("trackBtn");
  btn.classList.toggle("stop", state.running);
  $("trackBtnIco").textContent = state.running ? "⏸" : "▶";
  $("trackBtnText").textContent = t(state.running ? "btnStop" : "btnStart");
}

function renderStatus() {
  const pill = $("statusPill");
  const dot = $("statusDot");
  const txt = $("statusText");
  if (state.running) {
    pill.classList.add("on");
    txt.textContent = t("statusOnline");
  } else {
    pill.classList.remove("on");
    txt.textContent = t(state.error ? "statusError" : "statusOffline");
  }
  $("fpsValue").textContent = state.fps ? Math.round(state.fps) : 0;
  const p = state.profile || {};
  $("profileName").textContent = p.name || "default";
  $("profileChip").title = p.calibrated ? "✓ " + (p.name || "") : (p.name || "");
  $("mirrorState").textContent = state.mirror ? "ON" : "OFF";
  $("mouseState").textContent = state.subsystems.mouse
    ? (state.error && !state.running ? "—" : "ON") : "OFF";
  const errBox = $("videoError");
  if (state.error && !state.running) {
    errBox.hidden = false;
    $("videoErrorDetail").textContent = state.error;
  } else {
    errBox.hidden = true;
  }
  $("settingsBadge").hidden = !state.settings.active;
  updateTrackBtn();
}

/* ---------------- hand cards ---------------- */
const GESTURE_LABELS = { RIGHT_EMOJI: "🤚", LEFT_EMOJI: "👋" };
function renderHandCards() {
  for (const [side, elId] of [["Right", "Right"], ["Left", "Left"]]) {
    const card = $(`hand${elId}`);
    const info = state.hands[side];
    const alive = !!(info && state.running);
    card.classList.toggle("alive", alive);
    if (info) {
      const kind = info.kind || "NONE";
      const color = state.colors[kind] || "#9a9ab0";
      card.style.setProperty("--gc", color);
      $(`hand${elId}Emoji`).textContent =
        (t("gestureEmojis") || {})[kind] || (I18N[lang].gestureEmojis[kind] ?? "✋");
      $(`hand${elId}Name`).textContent =
        info.gesture && info.gesture !== "NONE" ? info.gesture : t("noHand");
    } else {
      card.style.setProperty("--gc", "#9a9ab0");
      $(`hand${elId}Emoji`).textContent = "–";
      $(`hand${elId}Name`).textContent = t("noHand");
    }
  }
}

/* ---------------- sliders ---------------- */
function setSlider(el, value, noteEl, note) {
  el.value = Math.round(value);
  el.style.setProperty("--fill", `${Math.round(value)}%`);
  if (noteEl) noteEl.textContent = note || "";
}
function renderSliders() {
  const v = state.volume, b = state.brightness;
  const vs = $("volumeSlider"), bs = $("brightnessSlider");
  vs.disabled = !v.available;
  bs.disabled = false;
  if (!sliderDragging.volume) {
    setSlider(vs, v.percent ?? 50, $("volumeValue"),
              v.available ? `${v.percent}%` : "—");
    $("volumeValue").textContent = v.available ? `${v.percent}%` : "N/A";
  }
  if (!sliderDragging.brightness) {
    setSlider(bs, b.percent ?? 100, $("brightnessValue"), `${b.percent}%`);
    $("brightnessValue").textContent = `${b.percent}%`;
  }
  $("volumeNote").textContent = v.available
    ? (v.enabled ? "" : t("virtualDim"))
    : t("naWin");
  $("brightnessNote").textContent = b.available
    ? (b.enabled ? "" : t("virtualDim"))
    : t("virtualDim");
}

function wireSlider(id, endpoint, key) {
  const el = $(id);
  const apply = () => api(endpoint, { percent: el.value });
  el.addEventListener("pointerdown", () => { sliderDragging[key] = true; });
  el.addEventListener("pointerup", () => {
    sliderDragging[key] = false;
    el.style.setProperty("--fill", `${el.value}%`);
    apply();
  });
  el.addEventListener("input", () => {
    el.style.setProperty("--fill", `${el.value}%`);
    $(key === "volume" ? "volumeValue" : "brightnessValue").textContent = `${el.value}%`;
  });
}
wireSlider("volumeSlider", "/api/volume", "volume");
wireSlider("brightnessSlider", "/api/brightness", "brightness");

/* ---------------- toggles ---------------- */
function wireToggle(id, name) {
  $(id).addEventListener("change", (e) => {
    api(`/api/subsystem/${name}`, { enabled: e.target.checked });
  });
}
wireToggle("toggleMouse", "mouse");
wireToggle("toggleVolume", "volume");
wireToggle("toggleBrightness", "brightness");

function renderToggles() {
  const s = state.subsystems || {};
  $("toggleMouse").checked = !!s.mouse;
  $("toggleVolume").checked = !!s.volume;
  $("toggleBrightness").checked = !!s.brightness;
}

/* ---------------- tracking control ---------------- */
$("trackBtn").addEventListener("click", async () => {
  if (state.running) {
    await api("/api/control/stop");
    toast(t("stopped"), "info");
  } else {
    const r = await api("/api/control/start");
    if (r.ok) toast(t("started"), "ok");
    else toast(r.error || "error", "err", 5000);
  }
  refreshState();
});
$("retryBtn").addEventListener("click", async () => {
  const r = await api("/api/control/restart");
  if (!r.ok) toast(r.error || "error", "err", 5000);
  refreshState();
});
$("mirrorBtn").addEventListener("click", async () => {
  await api("/api/control/mirror", { enabled: !state.mirror });
  refreshState();
});

/* ---------------- calibration ---------------- */
$("startCalibBtn").addEventListener("click", async () => {
  const r = await api("/api/settings/calibrate");
  if (r.ok) toast(t("calibStarted"), "ok");
  else toast(r.error || "error", "err");
  refreshState();
});

$("applyThBtn").addEventListener("click", async () => {
  const r = await api("/api/settings/manual", {
    on: $("thOn").value, off: $("thOff").value,
    pinch_on: $("thPinchOn").value, pinch_off: $("thPinchOff").value,
  });
  if (r.ok) toast(t("applied"), "ok");
  else toast(r.error || "error", "err", 5000);
  refreshState();
  loadDescribe();
});

/* ---------------- wizard overlay ---------------- */
const STEP_EMOJI = { open: "🖐", fist: "✊", pinch_closed: "🤏", pinch_open: "✌️", custom: "⭐" };
const STEP_I18N = { open: "poseOpen", fist: "poseFist", pinch_closed: "posePinch",
                    pinch_open: "poseSpread", custom: "poseOpen" };

function updateWizard(s) {
  const overlay = $("wizardOverlay");
  const active = s && s.active && (s.state === "prep" || s.state === "rec");
  overlay.hidden = !active;
  if (!active) { updateCalibSteps(null); return; }

  $("wizardStep").textContent = `${s.step_index}/${s.step_count}`;
  $("wizardEmoji").textContent = STEP_EMOJI[s.step_id] || "🖐";
  $("wizardPose").textContent =
    s.step_id === "custom" ? (s.pose || "CUSTOM") : t(STEP_I18N[s.step_id] || "poseOpen");
  $("wizardCount").textContent = s.state === "prep" ? (s.countdown ?? "") : "";
  $("wizardProgress").style.width =
    s.state === "rec" ? `${Math.round((s.progress || 0) * 100)}%` : "0%";
  $("wizardNoHand").hidden = !s.no_hand;
  updateCalibSteps(s);
}

function updateCalibSteps(s) {
  const steps = document.querySelectorAll(".calib-step");
  const order = ["open", "fist", "pinch_closed", "pinch_open"];
  steps.forEach((el) => {
    const id = el.dataset.step;
    el.classList.remove("active", "done");
    if (!s || !s.step_id) return;
    const cur = order.indexOf(s.step_id);
    const my = order.indexOf(id);
    if (my < cur) el.classList.add("done");
    else if (my === cur && s.state !== "menu") el.classList.add("active");
  });
}

$("wizardClose").addEventListener("click", async () => {
  await api("/api/settings/exit");
  toast(t("confirmExitSettings"), "info");
  refreshState();
});

/* ---------------- custom gestures ---------------- */
$("recordCustomBtn").addEventListener("click", async () => {
  const name = $("customName").value.trim();
  if (!name) { toast(t("needName"), "err"); return; }
  const r = await api("/api/settings/custom", { name });
  if (r.ok) { toast(t("recordStarted"), "ok"); $("customName").value = ""; }
  else toast(r.error || "error", "err", 5000);
  refreshState();
});

$("bindBtn").addEventListener("click", async () => {
  const gesture = $("bindGesture").value;
  const command = $("bindCommand").value;
  if (!gesture || !command) return;
  const r = await api("/api/settings/bind", { gesture, command });
  if (r.ok) toast(t("bindDone"), "ok");
  else toast(r.error || "error", "err", 5000);
  refreshState();
});

function renderCustomList() {
  const list = $("customList");
  if (!list) return;
  const gestures = (state.profile && state.profile.custom_gestures) || [];
  list.innerHTML = "";
  if (!gestures.length) {
    const el = document.createElement("div");
    el.className = "custom-empty";
    el.textContent = t("customEmpty");
    list.appendChild(el);
  }
  for (const g of gestures) {
    const el = document.createElement("div");
    el.className = "custom-item";
    el.innerHTML = `
      <span class="ci-name">⭐ ${g.name}</span>
      <span class="ci-pattern">${g.pattern || ""}</span>
      <span class="ci-cmd">${g.command || "—"}</span>`;
    list.appendChild(el);
  }
  // bind dropdowns
  const gs = $("bindGesture");
  if (gs) {
    const current = gs.value;
    gs.innerHTML = "";
    for (const g of gestures) {
      const opt = document.createElement("option");
      opt.value = g.name; opt.textContent = `⭐ ${g.name}`;
      gs.appendChild(opt);
    }
    const palm = document.createElement("option");
    palm.value = "Open Palm"; palm.textContent = "🖐 Open Palm";
    gs.appendChild(palm);
    if ([...gs.options].some((o) => o.value === current)) gs.value = current;
  }
  const cs = $("bindCommand");
  if (cs && commandsCache.length) {
    const current = cs.value;
    cs.innerHTML = "";
    for (const c of commandsCache) {
      const opt = document.createElement("option");
      opt.value = c.name; opt.textContent = c.name; opt.title = c.description;
      cs.appendChild(opt);
    }
    if (current) cs.value = current;
  }
}

async function loadCommands() {
  try {
    const res = await fetch("/api/commands");
    const data = await res.json();
    commandsCache = data.commands || [];
    renderCustomList();
  } catch { /* offline */ }
}

/* ---------------- profiles ---------------- */
let profilesCache = [];
$("saveProfileBtn").addEventListener("click", async () => {
  const name = $("saveProfileName").value.trim() || "default";
  const r = await api("/api/profile/save", { name });
  if (r.ok) { toast(t("saved") + ` → ${name}`, "ok"); loadProfiles(); }
  else toast(r.error || "error", "err");
  refreshState();
});

$("resetProfileBtn").addEventListener("click", async () => {
  if (!confirm(t("confirmReset"))) return;
  const r = await api("/api/profile/reset");
  if (r.ok) toast(t("applied"), "ok");
  else toast(r.error || "error", "err");
  refreshState();
  loadDescribe();
  loadProfiles();
});

function renderProfiles() {
  const list = $("profileList");
  if (!list) return;
  list.innerHTML = "";
  if (!profilesCache.length) {
    const el = document.createElement("div");
    el.className = "custom-empty";
    el.textContent = "—";
    list.appendChild(el);
    return;
  }
  for (const name of profilesCache) {
    const el = document.createElement("div");
    el.className = "profile-item" +
      (state.profile && state.profile.name === name ? " current" : "");
    const btn = document.createElement("button");
    btn.className = "pi-btn";
    btn.textContent = t("loadBtn");
    btn.addEventListener("click", async () => {
      const r = await api("/api/profile/load", { name });
      if (r.ok) { toast(`${t("loaded")}: ${name}`, "ok"); loadDescribe(); }
      else toast(r.error || "error", "err", 5000);
      refreshState();
    });
    el.append(`👤 ${name}`, btn);
    list.appendChild(el);
  }
}

async function loadProfiles() {
  try {
    const res = await fetch("/api/profiles");
    const data = await res.json();
    profilesCache = data.profiles || [];
    renderProfiles();
  } catch { /* offline */ }
}

async function loadDescribe() {
  try {
    const res = await fetch("/api/profile/describe");
    const data = await res.json();
    $("profileDescribe").textContent = data.describe || "";
  } catch { /* offline */ }
}

/* ---------------- websocket ---------------- */
let ws = null;
let wsRetry = 800;

function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => { wsRetry = 800; };
  ws.onmessage = (ev) => {
    try { renderState(JSON.parse(ev.data)); } catch { /* ignore */ }
  };
  ws.onclose = () => {
    setTimeout(connectWS, wsRetry);
    wsRetry = Math.min(wsRetry * 1.6, 8000);
  };
}

function renderState(data) {
  if (data.type !== "state") return;
  state.running = data.running;
  state.error = data.error;
  state.fps = data.fps;
  state.hands = data.hands || {};
  state.colors = data.gesture_colors || {};
  state.profile = data.profile || {};
  state.volume = data.volume || {};
  state.brightness = data.brightness || {};
  state.subsystems = data.subsystems || {};
  state.settings = data.settings || {};
  state.mirror = data.mirror;

  renderStatus();
  renderHandCards();
  renderSliders();
  renderToggles();
  renderCustomList();
  updateWizard(state.settings);
}

async function refreshState() {
  try {
    const res = await fetch("/api/state");
    renderState(await res.json());
  } catch { /* offline */ }
}

/* ---------------- boot ---------------- */
applyI18n();
renderGuide();
loadCommands();
loadProfiles();
loadDescribe();
refreshState();
connectWS();
