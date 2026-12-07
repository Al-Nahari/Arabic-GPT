/* =========================================================
   مِداد · shared helpers, constants, formatting, markdown
   ========================================================= */
(() => {
  "use strict";
  const M = (window.Midad = window.Midad || {});

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const icon = (name, cls = "") =>
    `<svg class="icon ${cls}" aria-hidden="true"><use href="#i-${name}"></use></svg>`;

  M.$ = $;
  M.$$ = $$;
  M.icon = icon;

  M.LS = {
    convs: "midad_conversations_v1",
    settings: "midad_settings_v1",
    lastId: "midad_last_conversation_v1",
    baseNote: "midad_base_note_dismissed_v1",
  };

  M.DEFAULTS = {
    temperature: 0.85,
    topP: 0.95,
    topK: 50,
    repPenalty: 1.12,
    maxNewTokens: 260,
    noRepeatNgram: 0,
    seed: "",
    defaultMode: "chat",
    system: "",
    autoScroll: true,
    showStats: true,
    theme: "dark",
    fontSize: 17,
  };

  M.PRESETS = {
    precise: { temperature: 0.35, topP: 0.85, topK: 30, repPenalty: 1.08, noRepeatNgram: 4 },
    balanced: { temperature: 0.85, topP: 0.95, topK: 50, repPenalty: 1.12, noRepeatNgram: 0 },
    creative: { temperature: 1.1, topP: 0.98, topK: 80, repPenalty: 1.05, noRepeatNgram: 0 },
  };

  M.MODE_LABELS = { chat: "محادثة", complete: "إكمال نص", qa: "سؤال وجواب" };
  M.MODE_ICONS = { chat: "chat", complete: "feather", qa: "help" };
  M.MODE_HINTS = {
    chat: "نموذج أساسي: أفضل النتائج مع الإكمال والسرد",
    complete: "نمط الإكمال — يستمر النموذج من نهاية نصك",
    qa: "قالب سؤال/جواب — قد يهلوس في الحقائق",
  };

  /* --------------------------------------------------------- numbers / time */
  const nf = new Intl.NumberFormat("ar-EG-u-nu-latn");
  const nf1 = new Intl.NumberFormat("ar-EG-u-nu-latn", { maximumFractionDigits: 1 });
  const nf2 = new Intl.NumberFormat("ar-EG-u-nu-latn", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  const timeFmt = new Intl.DateTimeFormat("ar-EG-u-nu-latn", { hour: "2-digit", minute: "2-digit" });
  const dateFmt = new Intl.DateTimeFormat("ar-EG-u-nu-latn", { day: "numeric", month: "short" });
  const weekdayFmt = new Intl.DateTimeFormat("ar-EG-u-nu-latn", { weekday: "long" });

  M.fmt = {
    int: (n) => nf.format(Number(n) || 0),
    one: (n) => nf1.format(Number(n) || 0),
    two: (n) => nf2.format(Number(n) || 0),
    time: (ts) => timeFmt.format(new Date(ts)),
    date: (ts) => dateFmt.format(new Date(ts)),
    weekday: (ts) => weekdayFmt.format(new Date(ts)),
    bytes(bytes) {
      const n = Number(bytes) || 0;
      if (n < 1024) return n + " B";
      if (n < 1024 * 1024) return nf1.format(n / 1024) + " KB";
      return nf1.format(n / (1024 * 1024)) + " MB";
    },
    params(n) {
      const v = Number(n) || 0;
      if (v >= 1e9) return nf1.format(v / 1e9) + "B";
      if (v >= 1e6) return nf1.format(v / 1e6) + "M";
      if (v >= 1e3) return nf1.format(v / 1e3) + "K";
      return nf.format(v);
    },
  };

  const DAY = 86400000;
  function startOfDay(ts) {
    const d = new Date(ts);
    d.setHours(0, 0, 0, 0);
    return d.getTime();
  }
  M.groupOf = (ts) => {
    const today = startOfDay(Date.now());
    const day = startOfDay(ts);
    if (day === today) return "today";
    if (day === today - DAY) return "yesterday";
    if (today - day < 7 * DAY) return "week";
    return "older";
  };
  M.GROUP_LABELS = { today: "اليوم", yesterday: "أمس", week: "آخر ٧ أيام", older: "أقدم" };
  M.relTime = (ts) => {
    const g = M.groupOf(ts);
    if (g === "today") return timeFmt.format(new Date(ts));
    if (g === "yesterday") return "أمس";
    if (g === "week") return weekdayFmt.format(new Date(ts));
    return dateFmt.format(new Date(ts));
  };

  /* --------------------------------------------------------------- strings */
  M.escapeHtml = (s) =>
    String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");

  M.uid = () => {
    try {
      if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
    } catch (_e) { /* ignore */ }
    return "id-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 9);
  };

  M.debounce = (fn, wait = 250) => {
    let t = 0;
    return function (...args) {
      clearTimeout(t);
      t = setTimeout(() => fn.apply(this, args), wait);
    };
  };

  M.clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));

  M.sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  M.titleFrom = (text) => {
    const t = String(text || "").replace(/\s+/g, " ").trim();
    if (!t) return "محادثة جديدة";
    return t.length > 44 ? t.slice(0, 44).trimEnd() + "…" : t;
  };

  /* --------------------------------------------------------------- markdown */
  M.escapeHtml = M.escapeHtml;

  function inlineMd(s) {
    let out = s;
    out = out.replace(/`([^`]+)`/g, (_m, c) => "<code>" + c + "</code>");
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    out = out.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
    );
    return out;
  }

  M.md = (src) => {
    let text = String(src == null ? "" : src).replace(/\r\n?/g, "\n").trim();
    if (!text) return "";
    const codes = [];
    text = text.replace(/```([\w+-]*)[ \t]*\n?([\s\S]*?)```/g, (_m, lang, code) => {
      codes.push({ lang: lang || "", code });
      return "\u0000C" + (codes.length - 1) + "\u0000";
    });

    const lines = M.escapeHtml(text).split("\n");
    const out = [];
    let para = [];
    let listType = null;
    let quote = [];

    const flushPara = () => {
      if (!para.length) return;
      out.push("<p>" + para.join("<br>") + "</p>");
      para = [];
    };
    const closeList = () => {
      if (!listType) return;
      out.push("</" + listType + ">");
      listType = null;
    };
    const flushQuote = () => {
      if (!quote.length) return;
      out.push("<blockquote>" + quote.join("<br>") + "</blockquote>");
      quote = [];
    };
    const flushAll = () => {
      flushPara();
      closeList();
      flushQuote();
    };

    for (const raw of lines) {
      const line = raw.replace(/\s+$/, "");
      const codeMatch = /^\u0000C(\d+)\u0000$/.exec(line.trim());
      if (codeMatch) {
        flushAll();
        const block = codes[Number(codeMatch[1])] || { code: "" };
        out.push(
          "<pre><code>" + M.escapeHtml(block.code.replace(/\n$/, "")) + "</code></pre>"
        );
        continue;
      }
      if (!line.trim()) {
        flushAll();
        continue;
      }
      if (/^\s*(---|\*\*\*|___)\s*$/.test(line)) {
        flushAll();
        out.push("<hr>");
        continue;
      }
      const h = /^(#{1,4})\s+(.*)$/.exec(line);
      if (h) {
        flushAll();
        const level = h[1].length;
        out.push("<h" + level + ">" + inlineMd(h[2]) + "</h" + level + ">");
        continue;
      }
      const q = /^\s*&gt;\s?(.*)$/.exec(line);
      if (q) {
        flushPara();
        closeList();
        quote.push(inlineMd(q[1]));
        continue;
      }
      const ul = /^\s*[-*+•]\s+(.*)$/.exec(line);
      if (ul) {
        flushPara();
        flushQuote();
        if (listType !== "ul") {
          closeList();
          out.push("<ul>");
          listType = "ul";
        }
        out.push("<li>" + inlineMd(ul[1]) + "</li>");
        continue;
      }
      const ol = /^\s*(\d+)[.)]\s+(.*)$/.exec(line);
      if (ol) {
        flushPara();
        flushQuote();
        if (listType !== "ol") {
          closeList();
          out.push("<ol>");
          listType = "ol";
        }
        out.push("<li>" + inlineMd(ol[2]) + "</li>");
        continue;
      }
      closeList();
      flushQuote();
      para.push(inlineMd(line));
    }
    flushAll();
    return out.join("");
  };

  /* ---------------------------------------------------------------- toasts */
  const TOAST_ICONS = { ok: "check", error: "warning", warn: "warning", info: "info" };

  M.toast = (message, type = "ok", ms = 4200) => {
    const host = $("#toasts");
    if (!host) return;
    while (host.children.length >= 4) host.firstElementChild.remove();
    const el = document.createElement("div");
    el.className = "toast" + (type === "error" ? " error" : type === "warn" ? " warn" : "");
    el.innerHTML =
      icon(TOAST_ICONS[type] || "info") +
      "<span></span>" +
      '<button aria-label="إغلاق">' + icon("close") + "</button>";
    el.querySelector("span").textContent = message;
    host.appendChild(el);
    const kill = () => {
      if (!el.isConnected) return;
      el.classList.add("out");
      setTimeout(() => el.remove(), 220);
    };
    el.querySelector("button").addEventListener("click", kill);
    setTimeout(kill, ms);
  };

  /* ------------------------------------------------------------- clipboard */
  M.copyText = async (text) => {
    const value = String(text || "");
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(value);
        return true;
      }
    } catch (_e) { /* fall through */ }
    try {
      const ta = document.createElement("textarea");
      ta.value = value;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      return ok;
    } catch (_e) {
      return false;
    }
  };

  M.download = (filename, data, mime = "application/json") => {
    const blob = new Blob([data], { type: mime + ";charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  };

  M.last = (arr) => (arr && arr.length ? arr[arr.length - 1] : null);
})();
