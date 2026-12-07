/* =========================================================
   مِداد · UI actions, settings, tokenizer onboarding, boot
   ========================================================= */
(() => {
  "use strict";
  const M = (window.Midad = window.Midad || {});
  const { $, $$, icon } = M;
  const state = M.state;
  const actions = (M.actions = {});
  const DEFAULTS = M.DEFAULTS;

  let stickToBottom = true;
  let confirmResolver = null;
  let menuConvId = null;
  let expectedSha = "";

  /* ================================================================ helpers */
  function openLayer(el) {
    if (!el) return;
    el.hidden = false;
    requestAnimationFrame(() => el.classList.add("open"));
  }

  function closeLayer(el) {
    if (!el || el.hidden) return;
    el.classList.remove("open");
    setTimeout(() => {
      if (!el.classList.contains("open")) el.hidden = true;
    }, 210);
  }

  function positionPopover(pop, anchor, above) {
    const r = anchor.getBoundingClientRect();
    pop.hidden = false;
    pop.style.visibility = "hidden";
    const w = pop.offsetWidth || 250;
    const h = pop.offsetHeight || 160;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let left = above ? r.left : r.right - w;
    left = M.clamp(left, 8, vw - w - 8);
    let top = above ? r.top - h - 8 : r.bottom + 6;
    if (!above && top + h > vh - 8) top = r.top - h - 8;
    top = M.clamp(top, 8, vh - h - 8);
    pop.style.left = left + "px";
    pop.style.top = top + "px";
    pop.style.visibility = "";
  }

  /* ============================================================== composer */
  actions.resizeComposer = () => {
    const el = $("#composerInput");
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 190) + "px";
  };

  actions.clearComposer = () => {
    const el = $("#composerInput");
    if (!el) return;
    el.value = "";
    actions.resizeComposer();
    M.render.composerState();
    el.focus();
  };

  actions.hideEditChip = () => {
    const chip = $("#editChip");
    if (chip) chip.hidden = true;
  };

  actions.scrollToBottom = (behavior = "auto") => {
    const sc = $("#chatScroll");
    if (!sc) return;
    sc.scrollTo({ top: sc.scrollHeight, behavior });
    stickToBottom = true;
    const btn = $("#scrollBottomBtn");
    if (btn) btn.hidden = true;
  };

  actions.maybeAutoScroll = (force = false) => {
    if (!state.settings.autoScroll && !force) return;
    const sc = $("#chatScroll");
    if (!sc) return;
    if (force || stickToBottom) {
      sc.scrollTop = sc.scrollHeight;
    }
  };

  /* =============================================================== overlays */
  actions.closeConfirm = (result = false) => {
    closeLayer($("#confirmLayer"));
    if (confirmResolver) {
      const fn = confirmResolver;
      confirmResolver = null;
      fn(!!result);
    }
  };

  actions.confirm = (opts = {}) => {
    const {
      title = "تأكيد",
      text = "",
      confirm = "تأكيد",
      cancel = "إلغاء",
      danger = false,
    } = opts;
    if (confirmResolver) {
      const prev = confirmResolver;
      confirmResolver = null;
      prev(false);
    }
    $("#confirmTitle").textContent = title;
    $("#confirmText").textContent = text;
    $("#confirmText").style.whiteSpace = "pre-wrap";
    $("#confirmOkBtn").textContent = confirm;
    const cancelBtn = $("#confirmLayer button[data-close-confirm]");
    if (cancelBtn) cancelBtn.textContent = cancel;
    $("#confirmIcon").classList.toggle("danger", !!danger);
    const use = $("#confirmIcon use");
    if (use) use.setAttribute("href", danger ? "#i-warning" : "#i-info");
    openLayer($("#confirmLayer"));
    return new Promise((resolve) => {
      confirmResolver = resolve;
    });
  };

  actions.openSettings = () => {
    actions.closePopovers();
    syncSettingsUI();
    openLayer($("#settingsLayer"));
    setTimeout(() => $("#tempRange")?.focus({ preventScroll: true }), 240);
  };
  actions.closeSettings = () => closeLayer($("#settingsLayer"));

  actions.openAbout = () => {
    M.render.about();
    openLayer($("#aboutLayer"));
  };
  actions.closeAbout = () => closeLayer($("#aboutLayer"));

  actions.openTokenizer = () => {
    actions.closePopovers();
    renderTokState();
    hideMismatch();
    openLayer($("#tokenizerLayer"));
    setTimeout(() => $("#tokDropzone")?.focus({ preventScroll: true }), 240);
  };
  actions.closeTokenizer = () => closeLayer($("#tokenizerLayer"));

  actions.closePopovers = () => {
    $("#modeMenu").hidden = true;
    $("#convMenu").hidden = true;
    $("#modeBtn")?.classList.remove("open");
  };

  actions.showErrorDetails = () => {
    const s = state.status || {};
    const lines = [];
    if (s.error) lines.push(s.error);
    if (Array.isArray(s.error_detail) && s.error_detail.length) {
      lines.push("", ...s.error_detail);
    }
    if (!lines.length) lines.push("لا توجد تفاصيل إضافية.");
    actions.confirm({
      title: "تفاصيل الخطأ",
      text: lines.join("\n"),
      confirm: "إغلاق",
      cancel: "",
      danger: true,
    });
  };

  /* ================================================================ toasts? */
  function toastError(msg) {
    M.toast(msg, "error", 6000);
  }

  /* ============================================================== tokenizer */
  function renderTokState() {
    const host = $("#tokState");
    if (!host) return;
    const tok = state.status?.tokenizer;
    if (tok && tok.valid) {
      const verified = !!tok.verified;
      host.innerHTML = `
        <div class="${verified ? "state-ok" : "state-warn"}">
          ${icon(verified ? "check" : "warning")}
          <div>
            <b>${verified ? "المُرمِّز مثبَّت ومُتحقَّق منه" : "مُرمِّز غير مطابق للبصمة"}</b>
            <div>${M.escapeHtml(tok.name || "tokenizer.json")} · مفردات ${M.fmt.int(tok.vocab || 32768)} · EOS ${tok.eos_id ?? "—"}</div>
            <code>${M.escapeHtml(tok.sha256 || "")}</code>
          </div>
        </div>`;
      return;
    }
    host.innerHTML = `
      <div class="state-warn">
        ${icon("warning")}
        <div><b>لم يُثبَّت المُرمِّز بعد</b><div>النموذج محمَّل، لكن تحويل النص إلى رموز يحتاج ملف tokenizer.json المطابق.</div></div>
      </div>`;
  }

  function showMismatch(payload) {
    const panel = $("#tokMismatch");
    if (!panel) return;
    panel.hidden = false;
    $("#tokActualSha").textContent = payload?.actual_sha256 || "—";
    const btn = $("#tokForceBtn");
    btn.disabled = !payload?.can_force;
  }

  function hideMismatch() {
    const panel = $("#tokMismatch");
    if (panel) panel.hidden = true;
  }

  async function afterTokenizerReady(message) {
    hideMismatch();
    state.pendingForceFile = null;
    M.toast(message || "تم تثبيت المُرمِّز بنجاح.", "ok");
    await refreshStatus(true);
    renderTokState();
    setTimeout(() => actions.closeTokenizer(), 700);
  }

  async function uploadTokenizer(file, force = false) {
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file, file.name || "tokenizer.json");
    if (force) fd.append("force", "1");
    const url = "/api/tokenizer" + (force ? "?force=1" : "");
    try {
      const res = await fetch(url, { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        if (data.code === "tokenizer_mismatch" || data.can_force) {
          state.pendingForceFile = file;
          showMismatch(data);
          M.toast(data.error || "بصمة الملف لا تطابق النموذج.", "warn", 6000);
          return;
        }
        throw new Error(data.error || "تعذّر تحميل المُرمِّز.");
      }
      await afterTokenizerReady(
        data.tokenizer?.verified
          ? "تم التحقق من المُرمِّز وتثبيته."
          : "ثُبِّت المُرمِّز (بصمة غير مطابقة) على مسؤوليتك."
      );
    } catch (err) {
      toastError(err.message || "فشل تحميل المُرمِّز.");
    }
  }

  async function autoTokenizer() {
    const btn = $("#tokAutoBtn");
    if (btn) btn.disabled = true;
    try {
      const res = await fetch("/api/tokenizer/auto", { method: "POST" });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || "لم يُعثر على مُرمِّز مطابق.");
      await afterTokenizerReady("عُثر على المُرمِّز وتِم تثبيته.");
    } catch (err) {
      toastError(err.message || "البحث التلقائي لم يجد الملف.");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function loadTokenizerPath(pathValue) {
    const path = String(pathValue || "").trim();
    if (!path) {
      M.toast("أدخل مسار الملف أولًا.", "warn");
      return;
    }
    try {
      const res = await fetch("/api/tokenizer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        if (data.code === "tokenizer_mismatch" || data.can_force) {
          showMismatch(data);
          M.toast(data.error || "بصمة الملف لا تطابق النموذج.", "warn", 6000);
          return;
        }
        throw new Error(data.error || "تعذّر تحميل المُرمِّز من المسار.");
      }
      await afterTokenizerReady("تم تثبيت المُرمِّز من المسار.");
    } catch (err) {
      toastError(err.message || "فشل تحميل المُرمِّز.");
    }
  }

  /* ================================================================= status */
  async function refreshStatus(silent = false) {
    clearTimeout(state.pollTimer);
    try {
      const res = await fetch("/api/status", { cache: "no-store" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const s = await res.json();
      const prev = state.status?.state;
      state.status = s;
      state.statusError = "";
      if (s.expected_tokenizer_sha256 && !expectedSha) {
        expectedSha = s.expected_tokenizer_sha256;
        applyExpectedSha();
      }
      M.render.status();
      M.render.storage();
      if (!$("#tokenizerLayer").hidden) renderTokState();

      if (prev && prev !== s.state) {
        if (s.state === "ready") {
          M.toast("النموذج جاهز — يمكنك بدء المحادثة الآن.", "ok");
          actions.maybeAutoScroll(true);
        } else if (s.state === "error" && !silent) {
          toastError("فشل تحميل النموذج. افتح التفاصيل من الشريط العلوي.");
        }
      }
      if (s.state === "needs_tokenizer" && !state.tokenizerAutoOpened) {
        state.tokenizerAutoOpened = true;
        setTimeout(() => {
          if (state.status?.state === "needs_tokenizer" && $("#tokenizerLayer").hidden) {
            actions.openTokenizer();
            M.toast("خطوة أخيرة: أضف ملف tokenizer.json لبدء المحادثة.", "info", 6500);
          }
        }, 650);
      }
    } catch (err) {
      if (!state.statusError) {
        state.statusError = err.message;
        if (!silent) {
          toastError("تعذّر الوصول إلى خادم النموذج. تأكد أن التطبيق يعمل في الطرفية.");
        }
      }
    } finally {
      const st = state.status?.state;
      const delay =
        state.statusError ? 5000
          : st === "ready" ? 20000
            : st === "needs_tokenizer" ? 12000
              : st === "error" ? 30000
                : 1100;
      state.pollTimer = setTimeout(() => refreshStatus(true), delay);
    }
  }

  actions.refreshStatus = async () => {
    await refreshStatus();
    M.toast("حُدِّثت الحالة.", "info", 1600);
  };

  /* =============================================================== settings */
  function setRangeFill(el) {
    if (!el) return;
    const min = Number(el.min) || 0;
    const max = Number(el.max) || 100;
    const val = Number(el.value) || 0;
    const pct = ((val - min) / (max - min)) * 100;
    el.style.setProperty("--p", pct + "%");
  }

  function fmtTemp(v) { return M.fmt.two(v); }
  function fmtTopP(v) { return M.fmt.two(v); }
  function fmtRep(v) { return M.fmt.two(v); }

  function syncSettingsUI() {
    const s = state.settings;

    const fields = [
      ["tempRange", "tempVal", s.temperature, fmtTemp],
      ["topPRange", "topPVal", s.topP, fmtTopP],
      ["topKRange", "topKVal", s.topK, (v) => M.fmt.int(v)],
      ["repRange", "repVal", s.repPenalty, fmtRep],
      ["maxRange", "maxVal", s.maxNewTokens, (v) => M.fmt.int(v) + " رمزًا"],
      ["ngramRange", "ngramVal", s.noRepeatNgram, (v) => (Number(v) ? M.fmt.int(v) + "-gram" : "معطّل")],
      ["fontRange", "fontVal", s.fontSize, (v) => M.fmt.int(v) + "px"],
    ];
    for (const [rangeId, outId, value, fmt] of fields) {
      const range = $("#" + rangeId);
      const out = $("#" + outId);
      if (range) {
        range.value = String(value);
        setRangeFill(range);
      }
      if (out) out.textContent = fmt(value);
    }

    const seed = $("#seedInput");
    if (seed) seed.value = s.seed || "";
    const mode = $("#defaultModeSelect");
    if (mode) mode.value = s.defaultMode;
    const system = $("#systemInput");
    if (system) system.value = s.system || "";
    const auto = $("#autoScrollToggle");
    if (auto) auto.checked = !!s.autoScroll;
    const stats = $("#showStatsToggle");
    if (stats) stats.checked = !!s.showStats;

    markPreset();
  }

  function markPreset() {
    const s = state.settings;
    let active = null;
    for (const [key, p] of Object.entries(M.PRESETS)) {
      if (
        Math.abs(s.temperature - p.temperature) < 1e-6 &&
        Math.abs(s.topP - p.topP) < 1e-6 &&
        s.topK === p.topK &&
        Math.abs(s.repPenalty - p.repPenalty) < 1e-6 &&
        s.noRepeatNgram === p.noRepeatNgram
      ) {
        active = key;
        break;
      }
    }
    $$(".preset-row button").forEach((b) => b.classList.toggle("active", b.dataset.preset === active));
  }

  function bindRange(rangeId, outId, key, fmt, int = false) {
    const el = $("#" + rangeId);
    if (!el) return;
    el.addEventListener("input", () => {
      const v = int ? parseInt(el.value, 10) : parseFloat(el.value);
      state.settings[key] = v;
      setRangeFill(el);
      const out = $("#" + outId);
      if (out) out.textContent = fmt(v);
      markPreset();
      M.store.saveSettings();
    });
  }

  /* ================================================================ confirm */
  actions.selectConversation = (id) => {
    if (state.streaming) {
      M.toast("أوقف الرد الجاري قبل تبديل المحادثة.", "warn");
      return;
    }
    if (state.edit) M.chat.cancelEdit();
    if (!M.store.setActive(id)) return;
    stickToBottom = true;
    M.render.convList();
    M.render.messages();
    M.render.context();
    M.render.mode();
    M.render.storage();
    actions.closeSidebar();
    actions.maybeAutoScroll(true);
  };

  actions.newConversation = (options = {}) => {
    if (state.streaming) {
      M.toast("أوقف الرد الجاري قبل إنشاء محادثة جديدة.", "warn");
      return;
    }
    if (state.edit) M.chat.cancelEdit();
    const active = M.store.active();
    if (active && !active.messages.length && !options.force) {
      // Reuse the empty conversation instead of stacking blanks.
    } else {
      M.store.newConversation();
    }
    stickToBottom = true;
    actions.hideEditChip();
    actions.clearComposer();
    M.render.all();
    actions.closeSidebar();
  };

  actions.openConvMenu = (id, anchor) => {
    menuConvId = id;
    const conv = M.store.get(id);
    if (!conv) return;
    const pop = $("#convMenu");
    actions.closePopovers();
    positionPopover(pop, anchor, false);
    pop.dataset.id = id;
  };

  actions.renameConv = (id) => {
    actions.closePopovers();
    M.render.rename(id);
  };

  function safeFilename(name) {
    return (
      String(name || "conversation")
        .replace(/[\\/:*?"<>|]+/g, "-")
        .replace(/\s+/g, " ")
        .trim()
        .slice(0, 60) || "conversation"
    );
  }

  actions.exportConversation = (id) => {
    const conv = M.store.get(id || state.activeId);
    if (!conv || !conv.messages.length) {
      M.toast("لا توجد رسائل لتصديرها.", "warn");
      return;
    }
    const lines = [
      `# ${conv.title}`,
      "",
      `> مِداد · Arabic GPT Studio — ${new Date(conv.updatedAt).toLocaleString("ar-EG-u-nu-latn")}`,
      "",
    ];
    for (const m of conv.messages) {
      lines.push(m.role === "user" ? "## المستخدم" : "## مِداد", "", m.content, "");
    }
    M.download(safeFilename(conv.title) + ".md", lines.join("\n"), "text/markdown");
    M.toast("صُدِّرت المحادثة بصيغة Markdown.", "ok");
  };

  actions.exportAll = () => {
    if (!state.convs.length) {
      M.toast("لا توجد محادثات للتصدير.", "warn");
      return;
    }
    const payload = {
      app: "midad",
      version: 1,
      exportedAt: new Date().toISOString(),
      settings: state.settings,
      conversations: state.convs,
    };
    M.download(
      "midad-backup-" + new Date().toISOString().slice(0, 10) + ".json",
      JSON.stringify(payload, null, 2)
    );
    M.toast("صُدِّر أرشيف المحادثات.", "ok");
  };

  function sanitizeImported(raw) {
    const arr = Array.isArray(raw) ? raw : Array.isArray(raw?.conversations) ? raw.conversations : null;
    if (!arr) throw new Error("صيغة الملف غير معروفة.");
    const out = [];
    for (const c of arr) {
      if (!c || typeof c !== "object") continue;
      const messages = [];
      for (const m of Array.isArray(c.messages) ? c.messages : []) {
        if (!m || typeof m !== "object") continue;
        if (m.role !== "user" && m.role !== "assistant") continue;
        const content = typeof m.content === "string" ? m.content.slice(0, 24000) : "";
        if (!content.trim()) continue;
        messages.push({
          id: M.uid(),
          role: m.role,
          content,
          ts: Number(m.ts) || Date.now(),
          stats: m.stats && typeof m.stats === "object" ? m.stats : null,
          stopped: !!m.stopped,
          error: "",
        });
      }
      if (!messages.length) continue;
      out.push({
        id: M.uid(),
        title: typeof c.title === "string" && c.title.trim() ? c.title.trim().slice(0, 120) : "محادثة مستوردة",
        mode: ["chat", "complete", "qa"].includes(c.mode) ? c.mode : "chat",
        createdAt: Number(c.createdAt) || Date.now(),
        updatedAt: Number(c.updatedAt) || Date.now(),
        messages,
      });
    }
    return out;
  }

  actions.importFile = async (file) => {
    if (!file) return;
    try {
      const text = await file.text();
      const imported = sanitizeImported(JSON.parse(text));
      if (!imported.length) throw new Error("لم يحتوِ الملف على محادثات صالحة.");
      state.convs = [...imported, ...state.convs].sort((a, b) => b.updatedAt - a.updatedAt);
      state.activeId = imported[0].id;
      M.store.save();
      M.render.all();
      M.toast(`استُوردت ${M.fmt.int(imported.length)} محادثة.`, "ok");
    } catch (err) {
      toastError("تعذّر الاستيراد: " + (err.message || "ملف غير صالح"));
    }
  };

  actions.clearAll = async () => {
    if (state.streaming) {
      M.toast("أوقف التوليد أولًا.", "warn");
      return;
    }
    const ok = await actions.confirm({
      title: "مسح كل المحادثات",
      text: "ستُحذف كل المحادثات المحفوظة في هذا المتصفح نهائيًا. لا يمكن التراجع.",
      confirm: "مسح الكل",
      danger: true,
    });
    if (!ok) return;
    M.store.clearAll();
    stickToBottom = true;
    M.render.all();
    M.toast("مُسحت كل المحادثات.", "ok");
  };

  actions.resetSettings = async () => {
    const ok = await actions.confirm({
      title: "استعادة الإعدادات الافتراضية",
      text: "سيعود أسلوب التوليد والمظهر إلى القيم الأصلية. المحادثات لن تتأثر.",
      confirm: "استعادة",
    });
    if (!ok) return;
    state.settings = { ...DEFAULTS };
    M.store.saveSettings();
    syncSettingsUI();
    M.render.applyTheme();
    M.render.applyFontSize();
    M.render.mode();
    M.render.composerState();
    M.toast("استُعيدت الإعدادات الافتراضية.", "ok");
  };

  /* ================================================================= layout */
  actions.openSidebar = () => {
    $("#sidebar")?.classList.add("mobile-open");
    const scrim = $("#sidebarScrim");
    if (scrim) scrim.hidden = false;
  };
  actions.closeSidebar = () => {
    $("#sidebar")?.classList.remove("mobile-open");
    const scrim = $("#sidebarScrim");
    if (scrim) scrim.hidden = true;
  };

  actions.openModeMenu = () => {
    const pop = $("#modeMenu");
    if (!pop.hidden) {
      actions.closePopovers();
      return;
    }
    actions.closePopovers();
    positionPopover(pop, $("#modeBtn"), true);
    $("#modeBtn")?.classList.add("open");
  };

  function setMode(mode) {
    if (!["chat", "complete", "qa"].includes(mode)) return;
    const conv = M.store.active();
    if (conv) {
      conv.mode = mode;
      M.store.touch(conv);
      M.store.save();
    }
    state.settings.defaultMode = mode;
    M.store.saveSettings();
    M.render.mode();
    actions.closePopovers();
  }

  /* ================================================================== boot */
  function applyExpectedSha() {
    const el = $("#tokExpectedSha");
    if (el) el.textContent = expectedSha ? expectedSha.slice(0, 16) + "…" : "غير متاح";
  }

  function bind() {
    /* ---- composer ---- */
    const form = $("#composerForm");
    const input = $("#composerInput");
    if (form && input) {
      form.addEventListener("submit", (ev) => {
        ev.preventDefault();
        if (M.chat.send(input.value)) {
          input.value = "";
          actions.resizeComposer();
          M.render.composerState();
        }
      });
      input.addEventListener("input", () => {
        actions.resizeComposer();
        M.render.composerState();
      });
      input.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
          ev.preventDefault();
          form.requestSubmit ? form.requestSubmit() : form.dispatchEvent(new Event("submit", { cancelable: true }));
        }
      });
    }
    $("#stopBtn")?.addEventListener("click", () => M.chat.stop());
    $("#cancelEditBtn")?.addEventListener("click", () => M.chat.cancelEdit());

    /* ---- messages ---- */
    $("#messages")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-action]");
      if (!btn) return;
      const id = btn.dataset.id;
      const action = btn.dataset.action;
      if (action === "copy") M.chat.copy(id);
      else if (action === "edit") M.chat.startEdit(id);
      else if (action === "regen" || action === "retry") M.chat.regenerate(id);
      else if (action === "delete") M.chat.remove(id);
    });

    /* ---- sidebar ---- */
    $("#newChatBtn")?.addEventListener("click", () => actions.newConversation());
    $("#brandHome")?.addEventListener("click", (ev) => {
      ev.preventDefault();
      actions.newConversation();
    });
    $("#menuBtn")?.addEventListener("click", actions.openSidebar);
    $("#sidebarClose")?.addEventListener("click", actions.closeSidebar);
    $("#sidebarScrim")?.addEventListener("click", actions.closeSidebar);

    const search = $("#searchInput");
    const runSearch = M.debounce(() => {
      state.search = search.value;
      $("#clearSearch").hidden = !search.value;
      M.render.convList();
    }, 120);
    search?.addEventListener("input", runSearch);
    $("#clearSearch")?.addEventListener("click", () => {
      search.value = "";
      state.search = "";
      $("#clearSearch").hidden = true;
      M.render.convList();
      search.focus();
    });

    /* ---- welcome ---- */
    $$(".suggestion-card[data-prompt]").forEach((card) => {
      card.addEventListener("click", () => {
        if (state.status?.state !== "ready") {
          if (state.status?.state === "needs_tokenizer") {
            M.toast("أضف المُرمِّز أولًا لبدء المحادثة.", "warn");
            actions.openTokenizer();
          } else {
            M.toast("النموذج غير جاهز بعد.", "info");
          }
          return;
        }
        input.value = card.dataset.prompt;
        actions.resizeComposer();
        M.render.composerState();
        if (M.chat.send(input.value)) {
          input.value = "";
          actions.resizeComposer();
          M.render.composerState();
        }
      });
    });
    $("#dismissBaseNote")?.addEventListener("click", () => {
      M.store.setBaseNoteDismissed();
      $("#baseNote").hidden = true;
    });
    $("#welcome")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-setup]");
      if (!btn) return;
      const kind = btn.dataset.setup;
      if (kind === "open-tokenizer") actions.openTokenizer();
      else if (kind === "auto-tokenizer") autoTokenizer();
      else if (kind === "reload") window.location.reload();
    });

    /* ---- status ---- */
    $("#topStatusDot")?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      actions.showErrorDetails();
    });
    $("#miniStatusRefresh")?.addEventListener("click", actions.refreshStatus);
    $("#recheckStatusBtn")?.addEventListener("click", actions.refreshStatus);
    const bannerBtn = $("#setupBannerBtn");
    bannerBtn?.addEventListener("click", () => {
      if (bannerBtn.dataset.action === "tokenizer") actions.openTokenizer();
      else actions.showErrorDetails();
    });
    $(".model-chip")?.addEventListener("click", actions.openAbout);

    /* ---- settings ---- */
    $("#openSettingsBtn")?.addEventListener("click", actions.openSettings);
    $("#openSettingsBtn2")?.addEventListener("click", actions.openSettings);
    $("#openAboutBtn")?.addEventListener("click", actions.openAbout);
    $("#openAboutBtn2")?.addEventListener("click", actions.openAbout);
    $$("[data-close-settings]").forEach((el) => el.addEventListener("click", actions.closeSettings));
    $$("[data-close-about]").forEach((el) => el.addEventListener("click", actions.closeAbout));
    $$("[data-close-tokenizer]").forEach((el) => el.addEventListener("click", actions.closeTokenizer));
    $$("[data-close-confirm]").forEach((el) => el.addEventListener("click", () => actions.closeConfirm(false)));
    $("#confirmOkBtn")?.addEventListener("click", () => actions.closeConfirm(true));

    $("#openTokenizerFromSettings")?.addEventListener("click", () => {
      actions.closeSettings();
      setTimeout(() => actions.openTokenizer(), 180);
    });

    /* ---- settings: generation ---- */
    bindRange("tempRange", "tempVal", "temperature", fmtTemp);
    bindRange("topPRange", "topPVal", "topP", fmtTopP);
    bindRange("topKRange", "topKVal", "topK", (v) => M.fmt.int(v), true);
    bindRange("repRange", "repVal", "repPenalty", fmtRep);
    bindRange("maxRange", "maxVal", "maxNewTokens", (v) => M.fmt.int(v) + " رمزًا", true);
    bindRange("ngramRange", "ngramVal", "noRepeatNgram", (v) => (Number(v) ? M.fmt.int(v) + "-gram" : "معطّل"), true);
    bindRange("fontRange", "fontVal", "fontSize", (v) => M.fmt.int(v) + "px", true);

    $("#fontRange")?.addEventListener("input", () => M.render.applyFontSize());

    $$(".preset-row button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = M.PRESETS[btn.dataset.preset];
        if (!p) return;
        Object.assign(state.settings, p);
        M.store.saveSettings();
        syncSettingsUI();
      });
    });

    $("#seedInput")?.addEventListener("input", (ev) => {
      state.settings.seed = ev.target.value.trim();
      M.store.saveSettings();
    });
    $("#defaultModeSelect")?.addEventListener("change", (ev) => {
      state.settings.defaultMode = ev.target.value;
      const conv = M.store.active();
      if (conv && !conv.messages.length) conv.mode = ev.target.value;
      M.store.save();
      M.store.saveSettings();
      M.render.mode();
    });
    $("#systemInput")?.addEventListener(
      "input",
      M.debounce((ev) => {
        state.settings.system = ev.target.value.slice(0, 2000);
        M.store.saveSettings();
      }, 300)
    );
    $("#autoScrollToggle")?.addEventListener("change", (ev) => {
      state.settings.autoScroll = ev.target.checked;
      M.store.saveSettings();
    });
    $("#showStatsToggle")?.addEventListener("change", (ev) => {
      state.settings.showStats = ev.target.checked;
      M.store.saveSettings();
      M.render.messages();
    });

    /* ---- settings: appearance ---- */
    $("#themeBtn")?.addEventListener("click", () => {
      const resolved = document.documentElement.dataset.theme;
      state.settings.theme = resolved === "dark" ? "light" : "dark";
      M.store.saveSettings();
      M.render.applyTheme();
    });
    $$("#themeSegmented button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.settings.theme = btn.dataset.theme;
        M.store.saveSettings();
        M.render.applyTheme();
      });
    });

    /* ---- settings: data ---- */
    $("#exportAllBtn")?.addEventListener("click", actions.exportAll);
    $("#importAllBtn")?.addEventListener("click", () => $("#importFile")?.click());
    $("#importFile")?.addEventListener("change", async (ev) => {
      const file = ev.target.files?.[0];
      ev.target.value = "";
      await actions.importFile(file);
    });
    $("#clearAllBtn")?.addEventListener("click", actions.clearAll);
    $("#resetSettingsBtn")?.addEventListener("click", actions.resetSettings);

    /* ---- tokenizer modal ---- */
    const drop = $("#tokDropzone");
    const fileInput = $("#tokFile");
    drop?.addEventListener("click", () => fileInput?.click());
    drop?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        fileInput?.click();
      }
    });
    fileInput?.addEventListener("change", async (ev) => {
      const file = ev.target.files?.[0];
      ev.target.value = "";
      await uploadTokenizer(file);
    });
    drop?.addEventListener("dragover", (ev) => {
      ev.preventDefault();
      drop.classList.add("dragover");
    });
    drop?.addEventListener("dragleave", () => drop.classList.remove("dragover"));
    drop?.addEventListener("drop", async (ev) => {
      ev.preventDefault();
      drop.classList.remove("dragover");
      const file = ev.dataTransfer?.files?.[0];
      if (file) await uploadTokenizer(file);
    });
    $("#tokAutoBtn")?.addEventListener("click", autoTokenizer);
    $("#tokPathBtn")?.addEventListener("click", () => loadTokenizerPath($("#tokPathInput")?.value));
    $("#tokPathInput")?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") loadTokenizerPath(ev.target.value);
    });
    $("#tokForceBtn")?.addEventListener("click", async () => {
      if (state.pendingForceFile) await uploadTokenizer(state.pendingForceFile, true);
      else M.toast("أعد اختيار الملف أولًا.", "warn");
    });
    $("#copyShaBtn")?.addEventListener("click", async () => {
      const ok = await M.copyText(expectedSha || $("#tokExpectedSha").textContent || "");
      M.toast(ok ? "نُسخت البصمة." : "تعذّر النسخ.", ok ? "ok" : "error");
    });

    /* ---- mode menu ---- */
    $("#modeBtn")?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      actions.openModeMenu();
    });
    $$("#modeMenu button").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        setMode(btn.dataset.mode);
      });
    });

    /* ---- conv menu ---- */
    $$("#convMenu button").forEach((btn) => {
      btn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        const id = menuConvId;
        const conv = id && M.store.get(id);
        const action = btn.dataset.menuAction;
        actions.closePopovers();
        if (!conv) return;
        if (action === "rename") actions.renameConv(id);
        else if (action === "export") actions.exportConversation(id);
        else if (action === "delete") {
          const ok = await actions.confirm({
            title: "حذف المحادثة",
            text: `ستُحذف «${conv.title}» بكل رسائلها. لا يمكن التراجع.`,
            confirm: "حذف",
            danger: true,
          });
          if (!ok) return;
          M.store.deleteConversation(id);
          M.render.all();
          M.toast("حُذفت المحادثة.", "ok");
        }
      });
    });

    /* ---- scroll ---- */
    const sc = $("#chatScroll");
    sc?.addEventListener("scroll", () => {
      const nearBottom = sc.scrollHeight - sc.scrollTop - sc.clientHeight < 120;
      stickToBottom = nearBottom;
      const btn = $("#scrollBottomBtn");
      if (btn) btn.hidden = nearBottom || sc.scrollTop < 200;
    });
    $("#scrollBottomBtn")?.addEventListener("click", () => actions.scrollToBottom("smooth"));

    /* ---- outside click ---- */
    document.addEventListener("click", (ev) => {
      if (ev.target.closest("#modeMenu") || ev.target.closest("#modeBtn")) return;
      if (ev.target.closest("#convMenu") || ev.target.closest("[data-more]")) return;
      actions.closePopovers();
    });

    /* ---- keyboard ---- */
    document.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
        ev.preventDefault();
        actions.newConversation();
        return;
      }
      if (ev.key === "Escape") {
        const anyOpen = ["#tokenizerLayer", "#aboutLayer", "#settingsLayer", "#confirmLayer"].find(
          (sel) => !$(sel).hidden
        );
        if (anyOpen) {
          if (anyOpen === "#confirmLayer") actions.closeConfirm(false);
          else if (anyOpen === "#tokenizerLayer") actions.closeTokenizer();
          else if (anyOpen === "#aboutLayer") actions.closeAbout();
          else actions.closeSettings();
          return;
        }
        if (!$("#modeMenu").hidden || !$("#convMenu").hidden) {
          actions.closePopovers();
          return;
        }
        if (state.edit) M.chat.cancelEdit();
        actions.closeSidebar();
      }
    });

    /* ---- auto theme ---- */
    try {
      const mq = window.matchMedia("(prefers-color-scheme: light)");
      const onChange = () => {
        if (state.settings.theme === "auto") M.render.applyTheme();
      };
      mq.addEventListener ? mq.addEventListener("change", onChange) : mq.addListener(onChange);
    } catch (_e) { /* ignore */ }

    /* ---- storage note ---- */
    window.addEventListener("resize", () => actions.resizeComposer());
  }

  function init() {
    M.store.load();
    M.render.all();
    syncSettingsUI();
    bind();
    actions.resizeComposer();
    actions.maybeAutoScroll(true);
    applyExpectedSha();
    refreshStatus();

    fetch("/api/tokenizer/example")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.expected_sha256) {
          expectedSha = data.expected_sha256;
          applyExpectedSha();
        }
      })
      .catch(() => { /* ignore */ });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
