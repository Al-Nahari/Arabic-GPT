/* =========================================================
   مِداد · conversation flow + SSE streaming
   ========================================================= */
(() => {
  "use strict";
  const M = (window.Midad = window.Midad || {});
  const state = M.state;

  const chat = (M.chat = {});
  let controller = null;
  let paintQueued = false;

  function apiMessages(conv) {
    return conv.messages
      .filter((m) => (m.role === "user" || m.role === "assistant") && m.content.trim())
      .map((m) => ({ role: m.role, content: m.content }));
  }

  function paramsPayload() {
    const s = state.settings;
    return {
      temperature: s.temperature,
      top_p: s.topP,
      top_k: s.topK,
      repetition_penalty: s.repPenalty,
      max_new_tokens: s.maxNewTokens,
      no_repeat_ngram: s.noRepeatNgram,
      seed: s.seed === "" ? null : Number(s.seed),
    };
  }

  function setStreaming(on, convId, msgId) {
    state.streaming = on;
    state.streamConvId = on ? convId : null;
    state.streamMsgId = on ? msgId : null;
    M.render.composerState();
  }

  /* ------------------------------------------------------------ stream read */
  async function readSSE(body, onEvent) {
    const reader = body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) !== -1) {
        const raw = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        let event = "message";
        const data = [];
        for (const line of raw.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
        }
        if (!data.length) continue;
        let payload;
        try {
          payload = JSON.parse(data.join("\n"));
        } catch (_e) {
          continue;
        }
        onEvent(event, payload);
      }
    }
    buf += decoder.decode();
  }

  /* ---------------------------------------------------------------- paint */
  function paint(assistantMsg) {
    if (paintQueued) return;
    paintQueued = true;
    requestAnimationFrame(() => {
      paintQueued = false;
      const host = document.getElementById("messages");
      const node = host?.querySelector(`[data-msg-id="${assistantMsg.id}"] .msg-content`);
      if (!node) return;
      if (!assistantMsg.content) return;
      node.classList.add("plain");
      node.textContent = assistantMsg.content;
      M.actions?.maybeAutoScroll?.();
    });
  }

  /* ---------------------------------------------------------------- send */
  chat.send = (rawText) => {
    const text = String(rawText == null ? "" : rawText).trim();
    if (!text) return false;
    if (state.streaming) {
      M.toast("انتظر انتهاء الرد الحالي أو أوقفه أولًا.", "warn");
      return false;
    }
    const st = state.status?.state;
    if (st !== "ready") {
      if (st === "needs_tokenizer") {
        M.toast("أضف مُرمِّز النموذج أولًا لبدء المحادثة.", "warn");
        M.actions?.openTokenizer?.();
      } else if (st === "error") {
        M.toast("تعذّر تحميل النموذج. راجع التفاصيل في الإعدادات.", "error");
      } else {
        M.toast("النموذج ما زال قيد التحميل — انتظر لحظات.", "info");
      }
      return false;
    }

    const conv = M.store.ensureConversation();
    if (state.edit) {
      const edit = state.edit;
      state.edit = null;
      M.actions?.hideEditChip?.();
      if (edit.convId === conv.id) M.store.truncateFrom(conv, edit.msgId);
    }

    const isFirst = !conv.messages.some((m) => m.role === "user");
    const userMsg = M.store.addMessage(conv, "user", text);
    if (isFirst) conv.title = M.titleFrom(text);

    const assistantMsg = M.store.addMessage(conv, "assistant", "");
    assistantMsg.streaming = true;

    M.store.save();
    M.render.convList();
    M.render.messages();
    M.render.heading();
    M.render.mode();
    M.render.context();
    M.actions?.clearComposer?.();
    M.actions?.scrollToBottom?.("smooth");

    setStreaming(true, conv.id, assistantMsg.id);
    streamReply(conv, assistantMsg);
    return true;
  };

  /* -------------------------------------------------------------- stream */
  async function streamReply(conv, assistantMsg) {
    let serverError = null;
    let sawDone = false;
    controller = new AbortController();

    const body = {
      messages: apiMessages(conv),
      mode: conv.mode,
      system: state.settings.system || "",
      params: paramsPayload(),
    };

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: controller.signal,
      });

      if (!res.ok) {
        let payload = null;
        try {
          payload = await res.json();
        } catch (_e) { /* ignore */ }
        const msg = payload?.error || `تعذّر الاتصال بالخادم (HTTP ${res.status}).`;
        if (payload?.code === "tokenizer_missing") {
          assistantMsg.error = "مُرمِّز النموذج غير موجود. أضفه من لوحة الإعداد ثم أعد المحاولة.";
          M.actions?.openTokenizer?.();
        } else {
          assistantMsg.error = msg;
        }
        throw new Error(msg);
      }
      if (!res.body) throw new Error("الخادم لم يُرجع بثًا صالحًا.");

      await readSSE(res.body, (event, ev) => {
        if (event === "error") {
          serverError = ev?.message || "خطأ أثناء التوليد.";
          assistantMsg.error = serverError;
          return;
        }
        if (ev.type === "meta") {
          assistantMsg.prompt_tokens = ev.prompt_tokens;
          M.render.contextValue(ev.prompt_tokens || 0, ev.context || 1024);
        } else if (ev.type === "delta") {
          assistantMsg.content += ev.text || "";
          paint(assistantMsg);
        } else if (ev.type === "replace") {
          assistantMsg.content = ev.text || "";
          paint(assistantMsg);
        } else if (ev.type === "done") {
          sawDone = true;
          if (typeof ev.text === "string") assistantMsg.content = ev.text;
          assistantMsg.stats = ev.stats || null;
          assistantMsg.stopped = ev.stats?.finish_reason === "stopped";
          if (assistantMsg.stats) {
            M.render.contextValue(
              assistantMsg.stats.total_tokens || ev.stats.prompt_tokens || 0,
              ev.stats.context || 1024
            );
          }
        }
      });
    } catch (err) {
      if (err?.name === "AbortError") {
        assistantMsg.stopped = true;
      } else if (serverError) {
        assistantMsg.error = serverError;
      } else if (!assistantMsg.error) {
        assistantMsg.error = err?.message || "انقطع الاتصال أثناء التوليد.";
      }
    } finally {
      controller = null;
      assistantMsg.streaming = false;
      if (assistantMsg.error && !assistantMsg.content) {
        assistantMsg.content = "";
      }
      setStreaming(false);
      M.store.save();

      M.render.messages();
      M.render.convList();
      M.render.heading();
      M.render.context(assistantMsg.stats?.total_tokens);
      M.actions?.maybeAutoScroll?.(true);

      if (assistantMsg.error) {
        M.toast(assistantMsg.error.slice(0, 180), "error", 6000);
      } else if (!sawDone && !assistantMsg.stopped) {
        M.toast("توقف البث قبل اكتمال الرد.", "warn");
      }
    }
  }

  /* ---------------------------------------------------------------- stop */
  chat.stop = async () => {
    if (!state.streaming) return;
    try {
      await fetch("/api/stop", { method: "POST" });
      M.toast("أُرسل طلب الإيقاف…", "info", 1800);
    } catch (_e) {
      M.toast("تعذّر إرسال طلب الإيقاف.", "error");
    }
  };

  /* ---------------------------------------------------------- regenerate */
  chat.regenerate = (msgId) => {
    if (state.streaming) {
      M.toast("أوقف الرد الحالي أولًا.", "warn");
      return;
    }
    const conv = M.store.active();
    if (!conv) return;
    const idx = conv.messages.findIndex((m) => m.id === msgId);
    if (idx === -1 || conv.messages[idx].role !== "assistant") return;
    if (idx !== conv.messages.length - 1) {
      M.toast("يمكن إعادة توليد الرد الأخير فقط. احذف الرسائل التالية أولًا.", "warn");
      return;
    }
    if (conv.messages[idx - 1]?.role !== "user") {
      M.toast("لا توجد رسالة مستخدم قبل هذا الرد.", "warn");
      return;
    }
    conv.messages.splice(idx, 1);
    const placeholder = M.store.addMessage(conv, "assistant", "");
    placeholder.streaming = true;
    M.store.save();
    M.render.messages();
    setStreaming(true, conv.id, placeholder.id);
    streamReply(conv, placeholder);
  };

  /* ---------------------------------------------------------------- edit */
  chat.startEdit = (msgId) => {
    if (state.streaming) {
      M.toast("لا يمكن التعديل أثناء التوليد.", "warn");
      return;
    }
    const conv = M.store.active();
    if (!conv) return;
    const msg = M.store.findMessage(conv, msgId);
    if (!msg || msg.role !== "user") return;
    state.edit = { convId: conv.id, msgId };
    const input = document.getElementById("composerInput");
    if (input) {
      input.value = msg.content;
      input.focus();
      input.setSelectionRange(input.value.length, input.value.length);
    }
    const chip = document.getElementById("editChip");
    if (chip) chip.hidden = false;
    M.actions?.resizeComposer?.();
  };

  chat.cancelEdit = () => {
    state.edit = null;
    M.actions?.hideEditChip?.();
    M.actions?.clearComposer?.();
  };

  /* -------------------------------------------------------------- delete */
  chat.remove = async (msgId) => {
    const conv = M.store.active();
    if (!conv) return;
    const msg = M.store.findMessage(conv, msgId);
    if (!msg) return;
    if (state.streaming) {
      M.toast("أوقف التوليد قبل حذف الرسائل.", "warn");
      return;
    }
    const ok = await M.actions.confirm({
      title: "حذف الرسالة",
      text:
        msg.role === "user"
          ? "سيُحذف سؤالك والرد التالي له. لا يمكن التراجع."
          : "سيُحذف هذا الرد. لا يمكن التراجع.",
      confirm: "حذف",
      danger: true,
    });
    if (!ok) return;
    M.store.deleteMessage(conv, msgId);
    M.store.save();
    M.render.messages();
    M.render.convList();
    M.render.heading();
    M.render.context();
    render.storage();
  };

  /* ---------------------------------------------------------------- copy */
  chat.copy = async (msgId) => {
    const conv = M.store.active();
    const msg = conv && M.store.findMessage(conv, msgId);
    if (!msg) return;
    const ok = await M.copyText(msg.content);
    M.toast(ok ? "نُسخ النص إلى الحافظة." : "تعذّر النسخ من المتصفح.", ok ? "ok" : "error");
  };

  function renderStorage() {
    M.render.storage();
  }
})();
