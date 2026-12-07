/* =========================================================
   مِداد · DOM rendering
   ========================================================= */
(() => {
  "use strict";
  const M = (window.Midad = window.Midad || {});
  const { $, icon } = M;
  const state = M.state;

  const render = (M.render = {});
  let renamingId = null;

  /* ---------------------------------------------------------------- theme */
  render.applyTheme = () => {
    const pref = state.settings.theme;
    const dark =
      pref === "auto"
        ? !window.matchMedia || !window.matchMedia("(prefers-color-scheme: light)").matches
        : pref === "dark";
    const resolved = dark ? "dark" : "light";
    document.documentElement.dataset.theme = resolved;
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", dark ? "#07100d" : "#f4f1e8");
    const use = $("#themeIcon use");
    if (use) use.setAttribute("href", dark ? "#i-sun" : "#i-moon");
    M.$$("#themeSegmented button").forEach((b) => {
      b.classList.toggle("active", b.dataset.theme === pref);
    });
    $("#themeBtn")?.setAttribute(
      "aria-label",
      dark ? "التبديل إلى المظهر الفاتح" : "التبديل إلى المظهر الداكن"
    );
  };

  render.applyFontSize = () => {
    document.documentElement.style.setProperty("--reading-size", state.settings.fontSize + "px");
    const out = $("#fontVal");
    if (out) out.textContent = state.settings.fontSize + "px";
  };

  /* --------------------------------------------------------------- status */
  const STATE_LABEL = {
    starting: "بدء التشغيل",
    loading: "جارٍ التحميل",
    ready: "جاهز",
    needs_tokenizer: "بانتظار المُرمِّز",
    error: "تعذّر التحميل",
  };
  const STATE_DOT = {
    starting: "is-loading",
    loading: "is-loading",
    ready: "is-ready",
    needs_tokenizer: "is-warning",
    error: "is-error",
  };

  function dotClass(stateName) {
    return "status-dot " + (STATE_DOT[stateName] || "");
  }

  render.status = () => {
    const s = state.status;
    const engineState = s?.state || "loading";
    const model = s?.model || {};
    const params = model.params ? M.fmt.params(model.params) : "34.5M";

    ["miniStatusDot", "topStatusDot"].forEach((id) => {
      const dot = $("#" + id);
      if (dot) dot.className = dotClass(engineState);
    });

    const title = $("#miniStatusTitle");
    const sub = $("#miniStatusSub");
    if (title) title.textContent = STATE_LABEL[engineState] || "غير معروف";
    if (sub) {
      if (engineState === "ready") {
        sub.textContent = `${params} · CPU · ${s?.threads || "—"} خيوط`;
      } else if (engineState === "loading" || engineState === "starting") {
        sub.textContent = s?.stage || "تجهيز النموذج…";
      } else if (engineState === "needs_tokenizer") {
        sub.textContent = "أضف tokenizer.json للمتابعة";
      } else {
        sub.textContent = "راجع التفاصيل في الإعدادات";
      }
      sub.title = sub.textContent;
    }

    const chip = $(".model-chip .chip-label b");
    if (chip) chip.textContent = params;

    const headingSub = $("#chatSub");
    if (headingSub && engineState === "ready") {
      headingSub.textContent = `نموذج عربي محلي · ${params} معامل · سياق ${M.fmt.int(model.context || 1024)}`;
    }

    render.banner();
    render.setupCard();
    render.composerState();
    render.systemKv();
    render.about();
  };

  render.banner = () => {
    const s = state.status;
    const banner = $("#setupBanner");
    if (!banner) return;
    const st = s?.state || "loading";
    const title = $("#setupBannerTitle");
    const text = $("#setupBannerText");
    const btn = $("#setupBannerBtn");

    if (st === "needs_tokenizer") {
      banner.hidden = false;
      banner.classList.remove("error");
      title.textContent = "مُرمِّز النموذج مطلوب";
      text.textContent = "أضف ملف tokenizer.json لبدء المحادثة — لن يعمل النموذج بدونه.";
      btn.textContent = "إضافة المُرمِّز";
      btn.dataset.action = "tokenizer";
    } else if (st === "error") {
      banner.hidden = false;
      banner.classList.add("error");
      title.textContent = "تعذّر تحميل النموذج";
      text.textContent = (s?.error || "خطأ غير معروف").slice(0, 160);
      btn.textContent = "التفاصيل";
      btn.dataset.action = "details";
    } else {
      banner.hidden = true;
    }
  };

  function setupLoadingCard(stage) {
    return `
      <div class="setup-card loading">
        <div class="setup-card-head">
          <span class="setup-ico">${icon("cpu")}</span>
          <div><strong>جارٍ تجهيز النموذج…</strong><small>${M.escapeHtml(stage || "لحظات من فضلك")}</small></div>
        </div>
        <p>يُحمَّل ملف <code>model_final_main.pt</code> (≈137MB) في ذاكرة الجهاز. قد يستغرق التحميل الأول نصف دقيقة.</p>
      </div>`;
  }

  render.setupCard = () => {
    const host = $("#setupState");
    if (!host) return;
    const s = state.status;
    const st = s?.state || "loading";
    if (st === "starting" || st === "loading") {
      host.hidden = false;
      host.innerHTML = setupLoadingCard(s?.stage);
      return;
    }
    if (st === "needs_tokenizer") {
      host.hidden = false;
      host.innerHTML = `
        <div class="setup-card">
          <div class="setup-card-head">
            <span class="setup-ico">${icon("file")}</span>
            <div><strong>خطوة واحدة قبل المحادثة</strong><small>مُرمِّز النموذج (tokenizer.json) غير موجود</small></div>
          </div>
          <p>الـ tokenizer هو القاموس الذي يحوّل النص العربي إلى رموز يفهمها النموذج. بدونه تُحمَّل الأوزان لكن لا يمكن توليد نص.</p>
          <div class="setup-steps">
            <span>1 · افتح arabic_gpt_export.zip</span>
            <span>2 · استخرج tokenizer.json</span>
            <span>3 · أضفه من هنا</span>
          </div>
          <div class="setup-actions">
            <button class="mini-btn" data-setup="open-tokenizer">إضافة المُرمِّز</button>
            <button class="ghost-btn" data-setup="auto-tokenizer">${icon("search")} بحث تلقائي</button>
          </div>
        </div>`;
      return;
    }
    if (st === "error") {
      host.hidden = false;
      const detail = (s?.error_detail || []).join("\n");
      host.innerHTML = `
        <div class="setup-card error">
          <div class="setup-card-head">
            <span class="setup-ico">${icon("warning")}</span>
            <div><strong>فشل تحميل النموذج</strong><small>${M.escapeHtml((s?.error || "خطأ غير معروف").slice(0, 140))}</small></div>
          </div>
          <p>تأكد من وجود <code>model_final_main.pt</code> داخل مجلد <code>models/</code>، وأن نسخة PyTorch متوافقة، ثم أعد تشغيل الخادم.</p>
          ${detail ? `<pre>${M.escapeHtml(detail)}</pre>` : ""}
          <div class="setup-actions">
            <button class="ghost-btn" data-setup="reload">${icon("refresh")} إعادة تحميل الصفحة</button>
          </div>
        </div>`;
      return;
    }
    host.hidden = true;
    host.innerHTML = "";
  };

  render.composerState = () => {
    const st = state.status?.state || "loading";
    const ready = st === "ready" && !state.streaming;
    const send = $("#sendBtn");
    const input = $("#composerInput");
    if (send) send.disabled = !ready || !(input?.value || "").trim();
    const stop = $("#stopBtn");
    if (stop) stop.hidden = !state.streaming;
    const form = $("#composerForm");
    if (form) form.classList.toggle("is-disabled", !ready);
  };

  /* ---------------------------------------------------------- conversations */
  render.convList = () => {
    const host = $("#convList");
    const empty = $("#convEmpty");
    if (!host) return;
    const q = state.search.trim().toLowerCase();

    const list = state.convs
      .filter((c) => {
        if (!q) return true;
        if (c.title.toLowerCase().includes(q)) return true;
        return c.messages.some((m) => m.content.toLowerCase().includes(q));
      })
      .slice()
      .sort((a, b) => b.updatedAt - a.updatedAt);

    host.innerHTML = "";
    if (!list.length) {
      if (empty) {
        empty.style.display = "flex";
        const p = empty.querySelector("p");
        const span = empty.querySelector("span");
        if (p) p.textContent = q ? "لا نتائج مطابقة" : "لا توجد محادثات بعد";
        if (span) {
          span.textContent = q
            ? "جرّب كلمة أخرى أو امسح البحث."
            : "ابدأ بسؤال أو فكرة، وستُحفظ هنا.";
        }
      }
      return;
    }
    if (empty) empty.style.display = "none";

    const groups = { today: [], yesterday: [], week: [], older: [] };
    for (const c of list) groups[M.groupOf(c.updatedAt)].push(c);

    for (const key of ["today", "yesterday", "week", "older"]) {
      const items = groups[key];
      if (!items.length) continue;
      const label = document.createElement("div");
      label.className = "conv-group-label";
      label.textContent = M.GROUP_LABELS[key];
      host.appendChild(label);

      for (const c of items) {
        const el = document.createElement("div");
        el.className = "conv-item" + (c.id === state.activeId ? " active" : "");
        el.dataset.id = c.id;
        el.tabIndex = 0;
        el.setAttribute("role", "button");

        if (renamingId === c.id) {
          el.classList.add("renaming");
          el.innerHTML = `<input class="conv-rename-input" maxlength="120" value="${M.escapeHtml(c.title)}" aria-label="اسم المحادثة">`;
          const input = el.querySelector("input");
          const commit = () => {
            const v = input.value.trim();
            if (v) c.title = v.slice(0, 120);
            renamingId = null;
            M.store.save();
            render.convList();
            render.heading();
          };
          input.addEventListener("keydown", (ev) => {
            if (ev.key === "Enter") { ev.preventDefault(); commit(); }
            if (ev.key === "Escape") { renamingId = null; render.convList(); }
          });
          input.addEventListener("blur", commit);
          queueMicrotask(() => { input.focus(); input.select(); });
        } else {
          const count = c.messages.filter((m) => m.role === "user").length;
          el.innerHTML = `
            <span class="conv-icon">${icon(c.mode === "complete" ? "feather" : c.mode === "qa" ? "help" : "chat")}</span>
            <div class="conv-main">
              <span class="conv-title">${M.escapeHtml(c.title)}</span>
              <span class="conv-meta">${count ? M.fmt.int(count) + " " + (count === 1 ? "رسالة" : "رسائل") + " · " : ""}${M.relTime(c.updatedAt)}</span>
            </div>
            <button class="conv-more" data-more="${M.escapeHtml(c.id)}" aria-label="خيارات المحادثة">${icon("more")}</button>`;
          el.addEventListener("click", (ev) => {
            if (ev.target.closest("[data-more]")) return;
            M.actions.selectConversation(c.id);
          });
          el.addEventListener("keydown", (ev) => {
            if (ev.key === "Enter" || ev.key === " ") {
              ev.preventDefault();
              M.actions.selectConversation(c.id);
            }
          });
          el.querySelector("[data-more]").addEventListener("click", (ev) => {
            ev.stopPropagation();
            M.actions.openConvMenu(c.id, ev.currentTarget);
          });
        }
        host.appendChild(el);
      }
    }
  };

  render.rename = (id) => {
    renamingId = id;
    render.convList();
  };

  /* -------------------------------------------------------------- messages */
  function statsHtml(msg) {
    const s = msg.stats;
    if (!s || !state.settings.showStats) return "";
    const bits = [];
    if (s.completion_tokens) {
      bits.push(`<span title="رموز الرد المولّدة">${icon("sparkle")}${M.fmt.int(s.completion_tokens)} رمز</span>`);
    }
    if (s.tokens_per_sec) {
      bits.push(`<span title="سرعة التوليد">${icon("zap")}${M.fmt.one(s.tokens_per_sec)} رمز/ث</span>`);
    }
    if (s.elapsed_ms) {
      bits.push(`<span title="الزمن الكلي">${icon("cpu")}${M.fmt.one(s.elapsed_ms / 1000)} ث</span>`);
    }
    if (s.dropped_messages) {
      bits.push(`<span title="حُذفت رسائل قديمة لتلائم السياق">${M.fmt.int(s.dropped_messages)} رسالة مُهملة</span>`);
    }
    if (msg.stopped || s.finish_reason === "stopped") {
      bits.push(`<span class="stat-stop">${icon("stop")}توقف يدويًا</span>`);
    }
    return bits.length ? `<div class="msg-stats">${bits.join("")}</div>` : "";
  }

  function userActions(msg) {
    return `
      <div class="msg-actions">
        <button class="msg-action" data-action="copy" data-id="${msg.id}" title="نسخ" aria-label="نسخ">${icon("copy")}</button>
        <button class="msg-action" data-action="edit" data-id="${msg.id}" title="تعديل" aria-label="تعديل">${icon("edit")}</button>
        <button class="msg-action" data-action="delete" data-id="${msg.id}" title="حذف" aria-label="حذف">${icon("trash")}</button>
      </div>`;
  }

  function assistantActions(msg) {
    return `
      <div class="msg-actions">
        <button class="msg-action" data-action="copy" data-id="${msg.id}" title="نسخ" aria-label="نسخ">${icon("copy")}</button>
        <button class="msg-action" data-action="regen" data-id="${msg.id}" title="إعادة التوليد" aria-label="إعادة التوليد">${icon("refresh")}</button>
        <button class="msg-action" data-action="delete" data-id="${msg.id}" title="حذف" aria-label="حذف">${icon("trash")}</button>
      </div>`;
  }

  function messageEl(msg) {
    const el = document.createElement("div");
    el.dataset.msgId = msg.id;
    if (msg.role === "user") {
      el.className = "msg msg-user";
      el.innerHTML = `
        <div class="msg-body">
          <div class="user-bubble">${M.escapeHtml(msg.content)}</div>
          <div class="msg-foot">
            <span class="msg-time">${M.fmt.time(msg.ts)}</span>
            ${userActions(msg)}
          </div>
        </div>
        <div class="avatar" aria-hidden="true">${icon("user")}</div>`;
      return el;
    }

    el.className = "msg msg-assistant";
    const streaming = !!msg.streaming;
    el.innerHTML = `
      <div class="avatar" aria-hidden="true">${icon("sparkle")}</div>
      <div class="msg-body">
        <div class="msg-head">
          <span class="msg-author">مِداد</span>
          <span class="msg-time">${M.fmt.time(msg.ts)}</span>
          ${streaming ? '<span class="typing-label">يكتب <i></i><i></i><i></i></span>' : ""}
        </div>
        <div class="msg-content${streaming ? " is-streaming plain" : ""}"></div>
        ${msg.error ? errorBlock(msg) : ""}
        <div class="msg-foot">
          ${statsHtml(msg)}
          ${assistantActions(msg)}
        </div>
      </div>`;

    const content = el.querySelector(".msg-content");
    if (streaming) {
      if (msg.content) content.textContent = msg.content;
      else content.innerHTML = '<span class="typing-dots"><span></span><span></span><span></span></span>';
    } else {
      content.innerHTML = M.md(msg.content);
      if (!msg.content && !msg.error && !msg.stats) {
        content.innerHTML =
          '<p style="color:var(--faint)">لم يُنتج النموذج نصًا. جرّب إعادة التوليد أو تغيير الإعدادات.</p>';
      }
    }
    return el;
  }

  function errorBlock(msg) {
    return `
      <div class="msg-error">
        ${icon("warning")}
        <div>${M.escapeHtml(msg.error)}
          <button data-action="retry" data-id="${msg.id}">إعادة المحاولة</button>
        </div>
      </div>`;
  }

  render.messages = () => {
    const host = $("#messages");
    if (!host) return;
    host.innerHTML = "";
    const conv = M.store.active();
    if (conv) for (const msg of conv.messages) host.appendChild(messageEl(msg));
    render.welcome();
  };

  render.welcome = () => {
    const conv = M.store.active();
    const welcome = $("#welcome");
    if (!welcome) return;
    const hasMessages = !!(conv && conv.messages.length);
    welcome.hidden = hasMessages;
    const note = $("#baseNote");
    if (note) note.hidden = state.baseNoteDismissed;
    render.heading();
  };

  render.heading = () => {
    const conv = M.store.active();
    const title = $("#chatTitle");
    const sub = $("#chatSub");
    if (!title) return;
    title.textContent = conv ? conv.title : "مساحة جديدة";
    if (!sub) return;
    const model = state.status?.model || {};
    if (conv && conv.messages.length) {
      const count = conv.messages.filter((m) => m.role === "user").length;
      sub.textContent = `${M.fmt.int(count)} ${count === 1 ? "رسالة" : "رسائل"} · ${M.MODE_LABELS[conv.mode]} · سياق ${M.fmt.int(model.context || 1024)}`;
    } else if (state.status?.state === "ready") {
      sub.textContent = `نموذج عربي محلي · ${model.params ? M.fmt.params(model.params) : "34.5M"} معامل · سياق ${M.fmt.int(model.context || 1024)}`;
    } else {
      sub.textContent = "نموذج عربي محلي · 34.5M معامل";
    }
  };

  render.updateAssistant = (conv, msg, done = false) => {
    const host = $("#messages");
    const old = host?.querySelector(`[data-msg-id="${msg.id}"]`);
    if (!old) {
      render.messages();
      return;
    }
    const next = messageEl(msg);
    old.replaceWith(next);
  };

  /* ---------------------------------------------------------------- context */
  render.context = (exactTokens) => {
    const conv = M.store.active();
    const model = state.status?.model || {};
    const ctx = Number(model.context) || 1024;
    let used = 0;
    if (Number.isFinite(exactTokens)) used = exactTokens;
    else if (conv) {
      for (const m of conv.messages) {
        if (m.streaming) continue;
        used += Math.ceil((m.content || "").length / 3) + 7;
      }
      if (conv.messages.length) used += 9;
    }
    render.contextValue(used, ctx);
  };

  render.contextValue = (used, ctx) => {
    const value = $("#ctxValue");
    const fill = $("#ctxFill");
    const mini = $("#ctxMini");
    const ratio = M.clamp(used / ctx, 0, 1);
    if (value) value.textContent = `${M.fmt.int(used)} / ${M.fmt.int(ctx)}`;
    if (fill) {
      fill.style.width = Math.max(ratio * 100, used ? 1.2 : 0) + "%";
      fill.classList.toggle("warn", ratio >= 0.72 && ratio < 0.92);
      fill.classList.toggle("danger", ratio >= 0.92);
    }
    if (mini) {
      if (!used) mini.textContent = "السياق فارغ";
      else if (ratio >= 0.92) mini.textContent = "السياق شبه ممتلئ — قد تُهمَل رسائل قديمة";
      else if (ratio >= 0.72) mini.textContent = "استُهلك معظم السياق";
      else mini.textContent = `${M.fmt.int(Math.max(0, ctx - used))} رمز متبقٍ`;
    }
  };

  /* ---------------------------------------------------------------- about */
  render.about = () => {
    const s = state.status || {};
    const model = s.model || {};
    const tok = s.tokenizer || {};

    const stats = $("#aboutStats");
    if (stats) {
      const items = [
        { v: model.params ? M.fmt.params(model.params) : "34.5M", l: "المعاملات", accent: true },
        { v: model.step ? M.fmt.int(model.step) : "3,814", l: "خطوات التدريب" },
        { v: model.tokens_seen ? M.fmt.params(model.tokens_seen) : "500M", l: "رموز التدريب" },
        { v: model.best_val ? M.fmt.two(model.best_val) : "4.20", l: "أفضل خسارة تحقق" },
      ];
      stats.innerHTML = items
        .map(
          (it) =>
            `<div class="about-stat${it.accent ? " accent" : ""}"><strong>${it.v}</strong><span>${it.l}</span></div>`
        )
        .join("");
    }

    const arch = $("#aboutArch");
    if (arch) {
      const rows = [
        ["الطبقات", model.layers ?? 6],
        ["البعد", model.embd ?? 512],
        ["الرؤوس", `${model.heads ?? 8} / ${model.kv_heads ?? 4}`],
        ["السياق", M.fmt.int(model.context ?? 1024)],
        ["المفردات", M.fmt.int(model.vocab ?? 32768)],
        ["التضمين", model.tied_embeddings ? "مربوط" : "مستقل"],
      ];
      arch.innerHTML = rows
        .map(([k, v]) => `<div><dt>${k}</dt><dd>${M.escapeHtml(String(v))}</dd></div>`)
        .join("");
    }

    const tk = $("#aboutTokenizer");
    if (tk) {
      const sha = tok.sha256 || "";
      const rows = [
        ["الحالة", tok.valid ? (tok.verified ? "مُتحقَّق" : "غير مطابق") : "غير موجود"],
        ["المفردات", tok.vocab ? M.fmt.int(tok.vocab) : "—"],
        ["EOS", tok.eos_id != null ? tok.eos_id : "—"],
        ["الملف", tok.name || "tokenizer.json"],
        ["SHA-256", sha ? sha.slice(0, 12) + "…" : "—"],
        ["الحجم", tok.size_mb ? tok.size_mb + " MB" : "≈1 MB"],
      ];
      tk.innerHTML = rows
        .map(([k, v]) => `<div><dt>${k}</dt><dd>${M.escapeHtml(String(v))}</dd></div>`)
        .join("");
    }

    const stamp = $("#aboutStamp");
    if (stamp) {
      const t = s.torch || "torch";
      stamp.textContent = `${model.file_mb ? model.file_mb + " MB" : "137 MB"} · ${t} · ${s.device || "CPU"} · PID ${s.pid || "—"}`;
    }
  };

  /* ---------------------------------------------------------------- system */
  render.systemKv = () => {
    const host = $("#systemKv");
    if (!host) return;
    const s = state.status;
    if (!s) {
      host.innerHTML = '<div class="wide"><dt>الحالة</dt><dd>جارٍ الاتصال بالخادم…</dd></div>';
      return;
    }
    const model = s.model || {};
    const tok = s.tokenizer || {};
    const rows = [
      ["الحالة", STATE_LABEL[s.state] || s.state],
      ["الجهاز", s.device || "CPU"],
      ["خيوط الحساب", String(s.threads || "—")],
      ["PyTorch", s.torch || "—"],
      ["المعاملات", model.params ? M.fmt.int(model.params) : "—"],
      ["السياق", model.context ? M.fmt.int(model.context) : "—"],
      ["المُرمِّز", tok.valid ? (tok.verified ? "مُتحقَّق" : "غير مطابق") : "مفقود"],
      ["زمن التحميل", model.load_seconds ? M.fmt.one(model.load_seconds) + " ث" : "—"],
      ["PID", String(s.pid || "—")],
      ["الخادم", "127.0.0.1"],
    ];
    host.innerHTML = rows
      .map(
        ([k, v], i) =>
          `<div${i === rows.length - 1 ? ' class="wide"' : ""}><dt>${k}</dt><dd>${M.escapeHtml(v)}</dd></div>`
      )
      .join("");
  };

  /* --------------------------------------------------------------- storage */
  render.storage = () => {
    const note = $("#storageNote");
    if (!note) return;
    const c = state.convs.length;
    const m = M.store.countMessages();
    const bytes = M.store.storageBytes();
    note.textContent = `${M.fmt.int(c)} محادثة · ${M.fmt.int(m)} رسالة · ${M.fmt.bytes(bytes)} محفوظة في هذا المتصفح فقط.`;
  };

  /* ------------------------------------------------------------------ mode */
  render.mode = () => {
    const conv = M.store.active();
    const mode = conv?.mode || state.settings.defaultMode;
    const label = $("#modeBtnText");
    if (label) label.textContent = M.MODE_LABELS[mode] || "محادثة";
    const use = $("#modeBtn use");
    if (use) use.setAttribute("href", "#i-" + (M.MODE_ICONS[mode] || "chat"));
    const hint = $("#baseHint");
    if (hint) hint.innerHTML = `${icon("zap")} ${M.MODE_HINTS[mode]}`;
    M.$$("#modeMenu button").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === mode);
    });
  };

  render.all = () => {
    render.applyTheme();
    render.applyFontSize();
    render.convList();
    render.messages();
    render.status();
    render.context();
    render.mode();
    render.storage();
  };

  /* ------------------------------------------------------------------ misc */
  render.closeOverlays = () => {
    M.actions?.closeSettings?.();
    M.actions?.closeAbout?.();
    M.actions?.closeTokenizer?.();
    M.actions?.closeConfirm?.();
    M.actions?.closePopovers?.();
  };
})();
