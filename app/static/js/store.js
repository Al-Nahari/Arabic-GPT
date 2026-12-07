/* =========================================================
   مِداد · client state + persistence
   ========================================================= */
(() => {
  "use strict";
  const M = (window.Midad = window.Midad || {});
  const { $ } = M;

  const state = (M.state = {
    convs: [],
    activeId: null,
    settings: { ...M.DEFAULTS },
    status: null,
    statusError: "",
    streaming: false,
    streamConvId: null,
    streamMsgId: null,
    edit: null, // { convId, msgId }
    pendingForceFile: null,
    search: "",
    baseNoteDismissed: false,
    pollTimer: 0,
    tokenizerAutoOpened: false,
    storageBroken: false,
  });

  /* ----------------------------------------------------------- sanitizing */
  const str = (v, max = 24000) => (typeof v === "string" ? v.slice(0, max) : "");

  function sanitizeStats(s) {
    if (!s || typeof s !== "object") return null;
    const out = {};
    for (const k of [
      "prompt_tokens", "completion_tokens", "total_tokens", "context",
      "prefill_ms", "decode_ms", "elapsed_ms", "tokens_per_sec",
      "dropped_messages", "truncated_tokens",
    ]) {
      const v = Number(s[k]);
      if (Number.isFinite(v)) out[k] = v;
    }
    out.finish_reason = str(s.finish_reason, 20);
    return out;
  }

  function sanitizeMessage(m) {
    if (!m || typeof m !== "object") return null;
    const role = m.role === "assistant" ? "assistant" : m.role === "user" ? "user" : null;
    if (!role) return null;
    const content = str(m.content);
    const stats = sanitizeStats(m.stats);
    if (!content && !stats && !m.error) return null;
    return {
      id: str(m.id, 64) || M.uid(),
      role,
      content,
      ts: Number(m.ts) || Date.now(),
      stats,
      stopped: !!m.stopped,
      error: str(m.error, 2000),
    };
  }

  function sanitizeConversation(c) {
    if (!c || typeof c !== "object") return null;
    const messages = Array.isArray(c.messages)
      ? c.messages.map(sanitizeMessage).filter(Boolean)
      : [];
    const id = str(c.id, 64) || M.uid();
    return {
      id,
      title: str(c.title, 120) || "محادثة جديدة",
      mode: ["chat", "complete", "qa"].includes(c.mode) ? c.mode : "chat",
      createdAt: Number(c.createdAt) || Date.now(),
      updatedAt: Number(c.updatedAt) || Number(c.createdAt) || Date.now(),
      messages,
    };
  }

  /* ------------------------------------------------------------- settings */
  function sanitizeSettings(raw) {
    const s = { ...M.DEFAULTS };
    if (!raw || typeof raw !== "object") return s;
    const num = (key, lo, hi, int = false) => {
      const v = Number(raw[key]);
      if (Number.isFinite(v)) s[key] = M.clamp(int ? Math.round(v) : v, lo, hi);
    };
    num("temperature", 0, 1.5);
    num("topP", 0.1, 1);
    num("topK", 0, 200, true);
    num("repPenalty", 1, 1.5);
    num("maxNewTokens", 32, 640, true);
    num("noRepeatNgram", 0, 8, true);
    num("fontSize", 15, 21, true);
    if (["chat", "complete", "qa"].includes(raw.defaultMode)) s.defaultMode = raw.defaultMode;
    if (["dark", "light", "auto"].includes(raw.theme)) s.theme = raw.theme;
    if (typeof raw.system === "string") s.system = raw.system.slice(0, 2000);
    if (raw.seed !== undefined && raw.seed !== null) s.seed = String(raw.seed).slice(0, 20);
    s.autoScroll = raw.autoScroll !== false;
    s.showStats = raw.showStats !== false;
    return s;
  }

  /* ----------------------------------------------------------------- load */
  M.store = {
    state,

    load() {
      try {
        const rawConvs = JSON.parse(localStorage.getItem(M.LS.convs) || "[]");
        if (Array.isArray(rawConvs)) {
          state.convs = rawConvs.map(sanitizeConversation).filter(Boolean);
        }
      } catch (_e) {
        state.convs = [];
      }
      try {
        const rawSettings = JSON.parse(localStorage.getItem(M.LS.settings) || "{}");
        state.settings = sanitizeSettings(rawSettings);
      } catch (_e) {
        state.settings = { ...M.DEFAULTS };
      }
      state.convs.sort((a, b) => b.updatedAt - a.updatedAt);
      const lastId = localStorage.getItem(M.LS.lastId);
      if (lastId && state.convs.some((c) => c.id === lastId)) state.activeId = lastId;
      else if (state.convs.length) state.activeId = state.convs[0].id;
      state.baseNoteDismissed = localStorage.getItem(M.LS.baseNote) === "1";
    },

    save() {
      try {
        localStorage.setItem(M.LS.convs, JSON.stringify(state.convs));
        if (state.activeId) localStorage.setItem(M.LS.lastId, state.activeId);
        else localStorage.removeItem(M.LS.lastId);
        state.storageBroken = false;
      } catch (err) {
        if (!state.storageBroken) {
          state.storageBroken = true;
          M.toast("تعذّر حفظ المحادثات في هذا المتصفح (مساحة التخزين ممتلئة).", "error", 6000);
        }
        console.warn("[midad] save failed", err);
      }
    },

    saveSettings() {
      try {
        localStorage.setItem(M.LS.settings, JSON.stringify(state.settings));
      } catch (_e) { /* ignore */ }
    },

    setBaseNoteDismissed() {
      state.baseNoteDismissed = true;
      try {
        localStorage.setItem(M.LS.baseNote, "1");
      } catch (_e) { /* ignore */ }
    },

    /* -------------------------------------------------------- conversations */
    active() {
      return state.convs.find((c) => c.id === state.activeId) || null;
    },

    get(id) {
      return state.convs.find((c) => c.id === id) || null;
    },

    setActive(id) {
      if (!state.convs.some((c) => c.id === id)) return null;
      state.activeId = id;
      M.store.save();
      return M.store.active();
    },

    newConversation(mode) {
      const conv = {
        id: M.uid(),
        title: "محادثة جديدة",
        mode: ["chat", "complete", "qa"].includes(mode) ? mode : state.settings.defaultMode,
        createdAt: Date.now(),
        updatedAt: Date.now(),
        messages: [],
      };
      state.convs.unshift(conv);
      state.activeId = conv.id;
      M.store.save();
      return conv;
    },

    ensureConversation() {
      return M.store.active() || M.store.newConversation();
    },

    touch(conv) {
      conv.updatedAt = Date.now();
      state.convs.sort((a, b) => b.updatedAt - a.updatedAt);
    },

    deleteConversation(id) {
      const i = state.convs.findIndex((c) => c.id === id);
      if (i === -1) return;
      state.convs.splice(i, 1);
      if (state.activeId === id) {
        state.activeId = state.convs.length ? state.convs[0].id : null;
      }
      M.store.save();
    },

    clearAll() {
      state.convs = [];
      state.activeId = null;
      M.store.save();
    },

    addMessage(conv, role, content) {
      const msg = {
        id: M.uid(),
        role,
        content,
        ts: Date.now(),
        stats: null,
        stopped: false,
        error: "",
      };
      conv.messages.push(msg);
      M.store.touch(conv);
      return msg;
    },

    findMessage(conv, id) {
      return conv.messages.find((m) => m.id === id) || null;
    },

    truncateFrom(conv, msgId) {
      const i = conv.messages.findIndex((m) => m.id === msgId);
      if (i === -1) return;
      conv.messages.splice(i);
      M.store.touch(conv);
    },

    deleteMessage(conv, msgId) {
      const i = conv.messages.findIndex((m) => m.id === msgId);
      if (i === -1) return;
      const msg = conv.messages[i];
      const count = msg.role === "user" && conv.messages[i + 1]?.role === "assistant" ? 2 : 1;
      conv.messages.splice(i, count);
      M.store.touch(conv);
    },

    countMessages() {
      return state.convs.reduce((n, c) => n + c.messages.length, 0);
    },

    storageBytes() {
      try {
        return (
          (localStorage.getItem(M.LS.convs) || "").length +
          (localStorage.getItem(M.LS.settings) || "").length
        ) * 2;
      } catch (_e) {
        return 0;
      }
    },
  };

  /* prevent accidental data loss when generating */
  window.addEventListener("beforeunload", (e) => {
    if (!state.streaming) return;
    e.preventDefault();
    e.returnValue = "";
  });
})();
