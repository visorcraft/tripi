/*
 * TriPi Lightweight Static Web UI Controller (Phase 10 Task D7)
 *
 * Security invariants:
 *   - Credentials remain strictly in closure-private volatile memory and are
 *     wiped on logout, tenant/key switch, and page unload.
 *   - All untrusted model output, file metadata, and server errors are rendered
 *     strictly via textContent / createTextNode DOM APIs (zero HTML parsing).
 *   - Strictly communicates with existing TriPi authenticated HTTP endpoints:
 *     /health, /ready, /v1/models, /v1/chat/completions (SSE), and /v1/files.
 */
(function () {
  "use strict";

  const MAX_UPLOAD_BYTES = 16 * 1024 * 1024; /* 16 MiB client pre-check */
  const MAX_SSE_BUFFER_BYTES = 1024 * 1024; /* 1 MiB cap against unbounded SSE lines */
  const TENANT_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$/;

  /* Volatile closure-private session state (never written to browser persistence) */
  let authToken = "";
  let apiKeyTouched = false;
  let tenantId = "";
  let conversationId = "";
  let messages = [];
  let pendingAttachments = [];
  let lastSubmittedTurn = null;
  let activeStreamController = null;
  let activeUploadController = null;
  let isStreaming = false;

  /* DOM references */
  const elBaseUrl = document.getElementById("base-url-input");
  const elBaseUrlHint = document.getElementById("base-url-hint");
  const elHealthBadge = document.getElementById("health-badge");
  const elReadyBadge = document.getElementById("ready-badge");
  const elCheckStatusBtn = document.getElementById("check-status-btn");

  const elApiKeyInput = document.getElementById("api-key-input");
  const elTenantInput = document.getElementById("tenant-input");
  const elApplyAuthBtn = document.getElementById("apply-auth-btn");
  const elLogoutBtn = document.getElementById("logout-btn");
  const elAuthStateText = document.getElementById("auth-state-text");

  const elModelSelect = document.getElementById("model-select");
  const elRefreshModelsBtn = document.getElementById("refresh-models-btn");
  const elTempInput = document.getElementById("temp-input");
  const elMaxTokensInput = document.getElementById("max-tokens-input");
  const elSystemPrompt = document.getElementById("system-prompt-input");

  const elSessionIdText = document.getElementById("session-id-text");
  const elNewSessionBtn = document.getElementById("new-session-btn");

  const elActiveModelLabel = document.getElementById("active-model-label");
  const elStreamStateLabel = document.getElementById("stream-state-label");
  const elStopBtn = document.getElementById("stop-btn");
  const elRetryBtn = document.getElementById("retry-btn");

  const elErrorBanner = document.getElementById("error-banner");
  const elErrorTitle = document.getElementById("error-title");
  const elErrorDetail = document.getElementById("error-detail");
  const elDismissErrorBtn = document.getElementById("dismiss-error-btn");

  const elChatLog = document.getElementById("chat-log");
  const elAttachmentsBar = document.getElementById("attachments-bar");
  const elChatForm = document.getElementById("chat-form");
  const elFileInput = document.getElementById("file-input");
  const elUploadStatus = document.getElementById("upload-status-text");
  const elPromptInput = document.getElementById("prompt-input");
  const elSendBtn = document.getElementById("send-btn");

  function generateSessionId() {
    const bytes = new Uint8Array(12);
    if (window.crypto && typeof window.crypto.getRandomValues === "function") {
      window.crypto.getRandomValues(bytes);
    } else {
      for (let i = 0; i < bytes.length; i += 1) {
        bytes[i] = Math.floor(Math.random() * 256);
      }
    }
    let hex = "";
    for (let i = 0; i < bytes.length; i += 1) {
      hex += bytes[i].toString(16).padStart(2, "0");
    }
    return "conv-" + hex;
  }

  function isHttpServedOrigin() {
    const proto = window.location && window.location.protocol;
    return proto === "http:" || proto === "https:";
  }

  function defaultBaseUrl() {
    if (isHttpServedOrigin()) {
      return window.location.origin;
    }
    return "http://127.0.0.1:8080";
  }

  function getValidatedBaseUrl() {
    const raw = (elBaseUrl.value || (isHttpServedOrigin() ? window.location.origin : "")).trim().replace(/\/+$/, "");
    let parsed;
    try {
      parsed = new URL(raw);
    } catch (_err) {
      throw new Error("Server Base URL must be a valid http:// or https:// origin.");
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new Error("Blocked unsupported URL scheme: only http:// and https:// are allowed.");
    }
    if (parsed.username || parsed.password) {
      throw new Error("Credentials must never be embedded in Server Base URL.");
    }
    if (isHttpServedOrigin() && parsed.origin !== window.location.origin) {
      throw new Error(
        "Cross-origin Server Base URL is blocked: same-origin (" +
        window.location.origin +
        ") is enforced by server CSP connect-src 'self'."
      );
    }
    return isHttpServedOrigin() ? window.location.origin : parsed.origin;
  }

  function buildAuthHeaders(includeJsonContentType) {
    const headers = {};
    if (includeJsonContentType) {
      headers["Content-Type"] = "application/json";
    }
    if (authToken) {
      headers["Authorization"] = "Bearer " + authToken;
    }
    if (tenantId) {
      headers["X-Tenant-Id"] = tenantId;
    }
    if (conversationId) {
      headers["X-Conversation-Id"] = conversationId;
    }
    return headers;
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function setBadge(el, label, kind) {
    el.textContent = label;
    el.className = "badge " + kind;
  }

  function showErrorBanner(title, detail) {
    elErrorTitle.textContent = title;
    elErrorDetail.textContent = detail;
    elErrorBanner.classList.remove("hidden");
  }

  function hideErrorBanner() {
    elErrorBanner.classList.add("hidden");
    elErrorTitle.textContent = "";
    elErrorDetail.textContent = "";
  }

  function formatStructuredHttpError(status, bodyText, retryAfterHeader) {
    let serverMsg = "";
    let serverType = "";
    let serverCode = "";
    if (bodyText) {
      try {
        const parsed = JSON.parse(bodyText);
        if (parsed && typeof parsed === "object" && parsed.error && typeof parsed.error === "object") {
          if (typeof parsed.error.message === "string") serverMsg = parsed.error.message;
          if (typeof parsed.error.type === "string") serverType = parsed.error.type;
          if (typeof parsed.error.code === "string") serverCode = parsed.error.code;
        } else if (parsed && typeof parsed.message === "string") {
          serverMsg = parsed.message;
        }
      } catch (_err) {
        serverMsg = bodyText.slice(0, 300);
      }
    }

    let title = "HTTP " + String(status) + " Error";
    let hint = "";
    switch (status) {
      case 401:
        title = "401 Unauthorized";
        hint = "Missing or invalid API key. Re-enter a valid Bearer token.";
        break;
      case 403:
        title = "403 Forbidden";
        hint = "Insufficient authorization scope or cross-tenant access denied.";
        break;
      case 408:
        title = "408 Request Timeout";
        hint = "Queue wait or upload deadline expired before completion.";
        break;
      case 413:
        title = "413 Payload Too Large";
        hint = "Request body or uploaded PDF exceeds configured server size limits.";
        break;
      case 429:
        title = "429 Too Many Requests";
        hint = retryAfterHeader
          ? "Tenant rate or quota limit exceeded. Retry after " + retryAfterHeader + "s."
          : "Tenant rate or quota limit exceeded. Retry shortly.";
        break;
      case 503:
        title = "503 Service Unavailable";
        hint = retryAfterHeader
          ? "Server is starting, draining, or saturated. Retry after " + retryAfterHeader + "s."
          : "Server is starting, draining, or saturated.";
        break;
      default:
        hint = "The server rejected the request.";
        break;
    }

    const parts = [hint];
    if (serverMsg) parts.push("Detail: " + serverMsg);
    if (serverType || serverCode) {
      parts.push("Code: " + [serverType, serverCode].filter(Boolean).join(" / "));
    }
    return { title: title, detail: parts.join("\n") };
  }

  function updateControlsState() {
    elStopBtn.disabled = !isStreaming;
    elSendBtn.disabled = isStreaming;
    elRetryBtn.disabled = isStreaming || !lastSubmittedTurn;
    elStreamStateLabel.textContent = isStreaming ? "Streaming response..." : "Idle";
    const selectedModel = elModelSelect.value;
    elActiveModelLabel.textContent = selectedModel ? "Model: " + selectedModel : "No model selected";
  }

  function renderAttachmentsBar() {
    clearNode(elAttachmentsBar);
    if (pendingAttachments.length === 0) {
      elAttachmentsBar.classList.add("hidden");
      return;
    }
    elAttachmentsBar.classList.remove("hidden");

    for (let i = 0; i < pendingAttachments.length; i += 1) {
      const att = pendingAttachments[i];
      const chip = document.createElement("div");
      chip.className = "attachment-chip";

      const label = document.createElement("span");
      label.textContent = att.filename + " (" + att.id + ", " + String(att.bytes) + " B)";
      chip.appendChild(label);

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "btn btn-ghost";
      removeBtn.textContent = "Remove";
      removeBtn.addEventListener("click", (function (attId) {
        return function () {
          pendingAttachments = pendingAttachments.filter(function (item) {
            return item.id !== attId;
          });
          renderAttachmentsBar();
        };
      })(att.id));
      chip.appendChild(removeBtn);

      elAttachmentsBar.appendChild(chip);
    }
  }

  function renderEmptyStateIfNeeded() {
    if (messages.length > 0) return;
    clearNode(elChatLog);
    const empty = document.createElement("div");
    empty.className = "empty-state";
    const p1 = document.createElement("p");
    p1.textContent = "Isolated session ready. Select a model from /v1/models and send a prompt.";
    const p2 = document.createElement("p");
    p2.textContent = "All assistant output and uploaded PDF metadata are rendered strictly as plain text.";
    empty.appendChild(p1);
    empty.appendChild(p2);
    elChatLog.appendChild(empty);
  }

  function createMessageCard(msg) {
    const card = document.createElement("article");
    card.className = "msg-card " + (msg.role === "user" ? "msg-user" : "msg-assistant");
    if (msg.aborted) {
      card.classList.add("msg-aborted");
    }

    const header = document.createElement("div");
    header.className = "msg-header";

    const roleSpan = document.createElement("span");
    roleSpan.className = "msg-role";
    roleSpan.textContent = msg.role;
    header.appendChild(roleSpan);

    const metaSpan = document.createElement("span");
    metaSpan.textContent = msg.meta || "";
    header.appendChild(metaSpan);

    const body = document.createElement("pre");
    body.className = "msg-body";
    body.textContent = msg.content || "";

    card.appendChild(header);
    card.appendChild(body);

    if (msg.attachments && msg.attachments.length > 0) {
      const attWrap = document.createElement("div");
      attWrap.className = "msg-attachments";
      for (let i = 0; i < msg.attachments.length; i += 1) {
        const a = msg.attachments[i];
        const tag = document.createElement("span");
        tag.className = "badge badge-neutral";
        tag.textContent = "file: " + a.filename + " [" + a.id + "]";
        attWrap.appendChild(tag);
      }
      card.appendChild(attWrap);
    }

    return { card: card, body: body, metaSpan: metaSpan };
  }

  function renderFullTranscript() {
    clearNode(elChatLog);
    if (messages.length === 0) {
      renderEmptyStateIfNeeded();
      return;
    }
    for (let i = 0; i < messages.length; i += 1) {
      const built = createMessageCard(messages[i]);
      elChatLog.appendChild(built.card);
    }
    elChatLog.scrollTop = elChatLog.scrollHeight;
  }

  function abortActiveOperations() {
    if (activeStreamController) {
      activeStreamController.abort();
      activeStreamController = null;
    }
    if (activeUploadController) {
      activeUploadController.abort();
      activeUploadController = null;
    }
    isStreaming = false;
  }

  /* Strict session isolation: clears all chat history, attachments, retry state, and conversation ID */
  function resetIsolatedSession(reasonText) {
    abortActiveOperations();
    messages = [];
    pendingAttachments = [];
    lastSubmittedTurn = null;
    conversationId = generateSessionId();
    elSessionIdText.textContent = "Session: " + conversationId;
    elUploadStatus.textContent = reasonText || "";
    elFileInput.value = "";
    hideErrorBanner();
    renderAttachmentsBar();
    renderEmptyStateIfNeeded();
    updateControlsState();
  }

  function clearVolatileSecrets() {
    authToken = "";
    apiKeyTouched = false;
    tenantId = "";
    if (elApiKeyInput) {
      elApiKeyInput.value = "";
      elApiKeyInput.placeholder = "Enter Bearer token";
    }
    if (elTenantInput) elTenantInput.value = "";
    if (elAuthStateText) elAuthStateText.textContent = "Auth: anonymous";
  }

  async function checkHealthAndReady() {
    hideErrorBanner();
    let base;
    try {
      base = getValidatedBaseUrl();
    } catch (err) {
      showErrorBanner("Invalid Server URL", err.message);
      return;
    }

    /* Public liveness/readiness probes must never transmit Authorization or tenant headers */
    const probe = async function (path, badgeEl, prefix) {
      try {
        const resp = await fetch(base + path, {
          method: "GET",
          headers: { "Accept": "application/json" },
          cache: "no-store",
          credentials: "omit"
        });
        if (resp.ok) {
          setBadge(badgeEl, prefix + ": OK (" + String(resp.status) + ")", "badge-ok");
        } else if (resp.status === 503) {
          setBadge(badgeEl, prefix + ": Not Ready (503)", "badge-warn");
        } else {
          setBadge(badgeEl, prefix + ": HTTP " + String(resp.status), "badge-err");
        }
      } catch (_err) {
        setBadge(badgeEl, prefix + ": Unreachable", "badge-err");
      }
    };

    await Promise.all([
      probe("/health", elHealthBadge, "Health"),
      probe("/ready", elReadyBadge, "Ready")
    ]);
  }

  async function refreshModels() {
    hideErrorBanner();
    let base;
    try {
      base = getValidatedBaseUrl();
    } catch (err) {
      showErrorBanner("Invalid Server URL", err.message);
      return;
    }

    try {
      const resp = await fetch(base + "/v1/models", {
        method: "GET",
        headers: buildAuthHeaders(false),
        cache: "no-store",
        credentials: "omit"
      });

      if (!resp.ok) {
        const errBody = await resp.text();
        const formatted = formatStructuredHttpError(
          resp.status,
          errBody,
          resp.headers.get("Retry-After")
        );
        showErrorBanner(formatted.title, formatted.detail);
        return;
      }

      const payload = await resp.json();
      const list = Array.isArray(payload && payload.data) ? payload.data : [];
      const prevSelected = elModelSelect.value;
      clearNode(elModelSelect);

      if (list.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "-- No models reported --";
        elModelSelect.appendChild(opt);
      } else {
        for (let i = 0; i < list.length; i += 1) {
          const item = list[i];
          if (!item || typeof item.id !== "string" || !item.id) continue;
          const opt = document.createElement("option");
          opt.value = item.id;
          opt.textContent = item.id;
          elModelSelect.appendChild(opt);
        }
        if (prevSelected) {
          elModelSelect.value = prevSelected;
        }
        if (!elModelSelect.value && elModelSelect.options.length > 0) {
          elModelSelect.selectedIndex = 0;
        }
      }
      updateControlsState();
    } catch (err) {
      showErrorBanner("Model List Failed", "Could not fetch /v1/models: " + String(err && err.message ? err.message : err));
    }
  }

  async function handleFileUpload(file) {
    if (!file) return;
    hideErrorBanner();

    if (file.size <= 0) {
      showErrorBanner("Empty File", "Selected file is empty.");
      elFileInput.value = "";
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      showErrorBanner(
        "413 File Too Large (Client Pre-Check)",
        "Selected file is " + String(file.size) + " bytes; maximum client upload cap is 16 MiB."
      );
      elFileInput.value = "";
      return;
    }

    let base;
    try {
      base = getValidatedBaseUrl();
    } catch (err) {
      showErrorBanner("Invalid Server URL", err.message);
      return;
    }

    if (activeUploadController) {
      activeUploadController.abort();
    }
    const controller = new AbortController();
    activeUploadController = controller;
    elUploadStatus.textContent = "Uploading " + file.name + "...";

    try {
      const formData = new FormData();
      formData.append("purpose", "user_data");
      formData.append("file", file, file.name);

      const resp = await fetch(base + "/v1/files", {
        method: "POST",
        headers: buildAuthHeaders(false),
        body: formData,
        signal: controller.signal,
        cache: "no-store",
        credentials: "omit"
      });

      if (!resp.ok) {
        const errBody = await resp.text();
        const formatted = formatStructuredHttpError(
          resp.status,
          errBody,
          resp.headers.get("Retry-After")
        );
        showErrorBanner(formatted.title, formatted.detail);
        elUploadStatus.textContent = "Upload failed.";
        return;
      }

      const data = await resp.json();
      const fileId = typeof data.id === "string" && data.id ? data.id : "file-uploaded";
      const fileName = typeof data.filename === "string" && data.filename ? data.filename : file.name;
      const fileBytes = typeof data.bytes === "number" ? data.bytes : file.size;

      const inferredType = file.type ||
        (fileName.toLowerCase().endsWith(".pdf") ? "application/pdf" : "application/octet-stream");
      pendingAttachments.push({
        id: fileId,
        filename: fileName,
        bytes: fileBytes,
        contentType: inferredType
      });
      renderAttachmentsBar();
      elUploadStatus.textContent = "Uploaded: " + fileId;
    } catch (err) {
      if (err && err.name === "AbortError") {
        elUploadStatus.textContent = "Upload cancelled.";
      } else {
        showErrorBanner("Upload Error", "Failed to upload to /v1/files: " + String(err && err.message ? err.message : err));
        elUploadStatus.textContent = "Upload error.";
      }
    } finally {
      if (activeUploadController === controller) {
        activeUploadController = null;
      }
      elFileInput.value = "";
    }
  }

  function isPdfAttachment(att) {
    if (!att) return false;
    const ct = typeof att.contentType === "string" ? att.contentType.toLowerCase().trim() : "";
    if (ct === "application/pdf") return true;
    const fn = typeof att.filename === "string" ? att.filename.toLowerCase().trim() : "";
    return fn.endsWith(".pdf");
  }

  function buildApiMessagesPayload(historyMessages) {
    const out = [];
    const sysText = (elSystemPrompt.value || "").trim();
    if (sysText) {
      out.push({ role: "system", content: sysText });
    }
    for (let i = 0; i < historyMessages.length; i += 1) {
      const m = historyMessages[i];
      if (m.role !== "user" && m.role !== "assistant") continue;
      if (m.role === "user" && m.attachments && m.attachments.length > 0) {
        const pdfAttachments = [];
        const otherAttachments = [];
        for (let ai = 0; ai < m.attachments.length; ai += 1) {
          if (isPdfAttachment(m.attachments[ai])) {
            pdfAttachments.push(m.attachments[ai]);
          } else {
            otherAttachments.push(m.attachments[ai]);
          }
        }
        let textContent = m.content || "";
        if (otherAttachments.length > 0) {
          const refs = otherAttachments.map(function (a) {
            return "[Attached artifact id=" + a.id + " filename=" + a.filename + "]";
          }).join("\n");
          textContent = textContent ? (refs + "\n\n" + textContent) : refs;
        }
        if (pdfAttachments.length > 0) {
          const parts = [];
          for (let pi = 0; pi < pdfAttachments.length; pi += 1) {
            const pa = pdfAttachments[pi];
            parts.push({
              type: "file",
              file: {
                file_id: pa.id,
                filename: pa.filename
              }
            });
          }
          if (textContent) {
            parts.push({ type: "text", text: textContent });
          }
          out.push({ role: m.role, content: parts });
        } else {
          out.push({ role: m.role, content: textContent });
        }
      } else {
        out.push({ role: m.role, content: m.content });
      }
    }
    return out;
  }

  async function runStreamingCompletion(userText, attachmentsCopy, isRetry) {
    hideErrorBanner();
    let base;
    try {
      base = getValidatedBaseUrl();
    } catch (err) {
      showErrorBanner("Invalid Server URL", err.message);
      return;
    }

    const model = elModelSelect.value;
    if (!model) {
      showErrorBanner("Model Required", "Select a model from /v1/models before sending.");
      return;
    }

    const tempVal = Number(elTempInput.value);
    const maxTokVal = Number(elMaxTokensInput.value);
    const temperature = Number.isFinite(tempVal) ? Math.min(2, Math.max(0, tempVal)) : 0.7;
    const maxTokens = Number.isFinite(maxTokVal) ? Math.min(32768, Math.max(1, Math.floor(maxTokVal))) : 512;

    if (isRetry && messages.length > 0 && messages[messages.length - 1].role === "assistant") {
      messages.pop();
    }
    if (!isRetry) {
      const userMsg = {
        role: "user",
        content: userText,
        attachments: attachmentsCopy,
        meta: new Date().toLocaleTimeString(),
        aborted: false
      };
      messages.push(userMsg);
      lastSubmittedTurn = {
        text: userText,
        attachments: attachmentsCopy
      };
    }

    const requestMessages = buildApiMessagesPayload(messages);

    const assistantMsg = {
      role: "assistant",
      content: "",
      attachments: [],
      meta: model + " · streaming...",
      aborted: false
    };
    messages.push(assistantMsg);
    renderFullTranscript();

    /* Grab live DOM elements for the final assistant card so streaming updates are O(1) */
    const lastCard = elChatLog.lastElementChild;
    const bodyEl = lastCard ? lastCard.querySelector(".msg-body") : null;
    const metaEl = lastCard ? lastCard.querySelector(".msg-header span:last-child") : null;

    const controller = new AbortController();
    activeStreamController = controller;
    isStreaming = true;
    updateControlsState();

    const bodyObj = {
      model: model,
      messages: requestMessages,
      stream: true,
      temperature: temperature,
      max_tokens: maxTokens,
      stream_options: { include_usage: true }
    };

    const startedMs = performance.now();
    let finishReason = "";
    let usageSummary = "";

    try {
      const resp = await fetch(base + "/v1/chat/completions", {
        method: "POST",
        headers: buildAuthHeaders(true),
        body: JSON.stringify(bodyObj),
        signal: controller.signal,
        cache: "no-store",
        credentials: "omit"
      });

      if (!resp.ok) {
        const errBody = await resp.text();
        const formatted = formatStructuredHttpError(
          resp.status,
          errBody,
          resp.headers.get("Retry-After")
        );
        showErrorBanner(formatted.title, formatted.detail);
        assistantMsg.aborted = true;
        assistantMsg.meta = "HTTP " + String(resp.status) + " error";
        if (metaEl) metaEl.textContent = assistantMsg.meta;
        if (lastCard) lastCard.classList.add("msg-aborted");
        return;
      }

      if (!resp.body || typeof resp.body.getReader !== "function") {
        const plainData = await resp.json();
        const choice = plainData && Array.isArray(plainData.choices) ? plainData.choices[0] : null;
        const text = choice && choice.message && typeof choice.message.content === "string"
          ? choice.message.content : "";
        assistantMsg.content = text;
        if (bodyEl) bodyEl.textContent = text;
      } else {
        const reader = resp.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let sseLineChunks = [];
        let sseLineBytes = 0;
        let doneFlag = false;

        const decodeSseLine = function (chunks, totalBytes) {
          if (totalBytes === 0) return "";
          let buf;
          if (chunks.length === 1) {
            buf = chunks[0];
          } else {
            buf = new Uint8Array(totalBytes);
            let offset = 0;
            for (let ci = 0; ci < chunks.length; ci += 1) {
              buf.set(chunks[ci], offset);
              offset += chunks[ci].byteLength;
            }
          }
          const lineEnd = (buf.byteLength > 0 && buf[buf.byteLength - 1] === 0x0d)
            ? buf.byteLength - 1
            : buf.byteLength;
          return lineEnd > 0 ? decoder.decode(buf.subarray(0, lineEnd)) : "";
        };

        const processSseLine = function (rawLine) {
          if (!rawLine || rawLine.startsWith(":")) return false;
          if (!rawLine.startsWith("data:")) return false;

          const dataStr = rawLine.slice(5).trim();
          if (dataStr === "[DONE]") {
            return true;
          }

          let parsed;
          try {
            parsed = JSON.parse(dataStr);
          } catch (_parseErr) {
            return false;
          }

          if (parsed && parsed.error && typeof parsed.error === "object") {
            showErrorBanner(
              "Stream Error",
              typeof parsed.error.message === "string" ? parsed.error.message : "Inference error"
            );
            assistantMsg.aborted = true;
            return true;
          }

          if (parsed && parsed.usage && typeof parsed.usage === "object") {
            const pt = parsed.usage.prompt_tokens;
            const ct = parsed.usage.completion_tokens;
            if (typeof pt === "number" && typeof ct === "number") {
              usageSummary = " · " + String(pt) + " prompt / " + String(ct) + " completion tok";
            }
          }

          const choice = parsed && Array.isArray(parsed.choices) ? parsed.choices[0] : null;
          if (choice && choice.delta) {
            if (typeof choice.delta.content === "string" && choice.delta.content.length > 0) {
              assistantMsg.content += choice.delta.content;
              if (bodyEl) {
                bodyEl.appendChild(document.createTextNode(choice.delta.content));
              }
              elChatLog.scrollTop = elChatLog.scrollHeight;
            }
          }
          if (choice && typeof choice.finish_reason === "string" && choice.finish_reason) {
            finishReason = choice.finish_reason;
          }
          return false;
        };

        const abortSseOverflow = async function () {
          sseLineChunks = [];
          sseLineBytes = 0;
          try {
            await reader.cancel();
          } catch (_cancelErr) {
            /* ignore reader cancel errors */
          }
          showErrorBanner(
            "Stream Buffer Limit",
            "SSE stream exceeded maximum " + String(MAX_SSE_BUFFER_BYTES) + " byte line buffer cap."
          );
          assistantMsg.aborted = true;
          if (lastCard) lastCard.classList.add("msg-aborted");
          doneFlag = true;
        };

        try {
          while (!doneFlag) {
            const chunk = await reader.read();
            if (chunk.done) {
              /* Flush any final buffered raw UTF-8 SSE line on EOF against wire-byte cap */
              if (sseLineBytes > MAX_SSE_BUFFER_BYTES) {
                await abortSseOverflow();
                break;
              }
              if (sseLineBytes > 0) {
                const rawTail = decodeSseLine(sseLineChunks, sseLineBytes);
                sseLineChunks = [];
                sseLineBytes = 0;
                if (processSseLine(rawTail)) {
                  doneFlag = true;
                }
              }
              break;
            }

            const bytes = chunk.value instanceof Uint8Array
              ? chunk.value
              : (chunk.value ? new Uint8Array(chunk.value) : null);
            if (!bytes || bytes.byteLength === 0) {
              continue;
            }

            let start = 0;
            while (start < bytes.byteLength && !doneFlag) {
              const nlIdx = bytes.indexOf(0x0a, start);
              if (nlIdx === -1) {
                const segLen = bytes.byteLength - start;
                if (sseLineBytes + segLen > MAX_SSE_BUFFER_BYTES) {
                  await abortSseOverflow();
                  break;
                }
                if (segLen > 0) {
                  const seg = (start > 0 || bytes.buffer.byteLength > bytes.byteLength)
                    ? bytes.slice(start)
                    : bytes;
                  sseLineChunks.push(seg);
                  sseLineBytes += segLen;
                }
                start = bytes.byteLength;
              } else {
                const segLen = nlIdx - start;
                if (sseLineBytes + segLen > MAX_SSE_BUFFER_BYTES) {
                  await abortSseOverflow();
                  break;
                }
                let rawLine;
                if (sseLineChunks.length === 0) {
                  let lineEnd = nlIdx;
                  if (lineEnd > start && bytes[lineEnd - 1] === 0x0d) {
                    lineEnd -= 1;
                  }
                  rawLine = lineEnd > start ? decoder.decode(bytes.subarray(start, lineEnd)) : "";
                } else {
                  if (segLen > 0) {
                    sseLineChunks.push(bytes.subarray(start, nlIdx));
                    sseLineBytes += segLen;
                  }
                  rawLine = decodeSseLine(sseLineChunks, sseLineBytes);
                  sseLineChunks = [];
                  sseLineBytes = 0;
                }
                start = nlIdx + 1;
                if (processSseLine(rawLine)) {
                  doneFlag = true;
                  break;
                }
              }
            }
          }
        } finally {
          sseLineChunks = [];
          sseLineBytes = 0;
        }
      }

      const elapsedSec = ((performance.now() - startedMs) / 1000).toFixed(2);
      const reasonPart = finishReason ? " · " + finishReason : "";
      assistantMsg.meta = model + " · " + elapsedSec + "s" + reasonPart + usageSummary;
      if (metaEl) metaEl.textContent = assistantMsg.meta;
    } catch (err) {
      if (err && err.name === "AbortError") {
        assistantMsg.aborted = true;
        assistantMsg.meta = model + " · stopped by user";
        if (metaEl) metaEl.textContent = assistantMsg.meta;
        if (lastCard) lastCard.classList.add("msg-aborted");
      } else {
        assistantMsg.aborted = true;
        assistantMsg.meta = "network error";
        if (metaEl) metaEl.textContent = assistantMsg.meta;
        if (lastCard) lastCard.classList.add("msg-aborted");
        showErrorBanner(
          "Connection Error",
          "Streaming request to /v1/chat/completions failed: " + String(err && err.message ? err.message : err)
        );
      }
    } finally {
      if (activeStreamController === controller) {
        activeStreamController = null;
      }
      isStreaming = false;
      updateControlsState();
    }
  }

  /* Event bindings (strictly addEventListener; zero inline handlers) */
  elCheckStatusBtn.addEventListener("click", function () {
    void checkHealthAndReady();
  });

  elRefreshModelsBtn.addEventListener("click", function () {
    void refreshModels();
  });

  elModelSelect.addEventListener("change", function () {
    updateControlsState();
  });

  elApiKeyInput.addEventListener("input", function () {
    apiKeyTouched = true;
  });

  elApplyAuthBtn.addEventListener("click", function () {
    hideErrorBanner();
    const enteredToken = (elApiKeyInput.value || "").trim();
    const newTenant = (elTenantInput.value || "").trim();
    if (newTenant && (!TENANT_PATTERN.test(newTenant) || newTenant.indexOf("..") !== -1)) {
      showErrorBanner("Invalid Tenant ID", "Tenant ID must match [A-Za-z0-9][A-Za-z0-9_.-]{0,62} with no '..'.");
      return;
    }
    /* Preserve existing in-memory authToken when re-applying without touching the wiped input;
     * clear authToken if user explicitly edited/cleared the input or supplied a new token. */
    const nextToken = enteredToken ? enteredToken : (apiKeyTouched ? "" : authToken);
    const identityChanged = (nextToken !== authToken) || (newTenant !== tenantId);
    authToken = nextToken;
    tenantId = newTenant;
    elApiKeyInput.value = ""; /* Keep token only in private memory, not DOM input */
    apiKeyTouched = false;
    elApiKeyInput.placeholder = authToken
      ? "Bearer token set in memory (leave blank to keep)"
      : "Enter Bearer token";

    const labelParts = [authToken ? "Bearer set (in-memory)" : "anonymous"];
    if (tenantId) labelParts.push("tenant=" + tenantId);
    elAuthStateText.textContent = "Auth: " + labelParts.join(" · ");

    if (identityChanged) {
      resetIsolatedSession("Session cleared after credential/tenant change.");
    }
    void refreshModels();
  });

  elLogoutBtn.addEventListener("click", function () {
    clearVolatileSecrets();
    resetIsolatedSession("Logged out: secrets and session state cleared.");
  });

  elNewSessionBtn.addEventListener("click", function () {
    resetIsolatedSession("Started a fresh isolated session.");
  });

  elStopBtn.addEventListener("click", function () {
    if (activeStreamController) {
      activeStreamController.abort();
    }
  });

  elRetryBtn.addEventListener("click", function () {
    if (isStreaming || !lastSubmittedTurn) return;
    void runStreamingCompletion(lastSubmittedTurn.text, lastSubmittedTurn.attachments, true);
  });

  elDismissErrorBtn.addEventListener("click", function () {
    hideErrorBanner();
  });

  elFileInput.addEventListener("change", function () {
    const files = elFileInput.files;
    if (files && files.length > 0) {
      void handleFileUpload(files[0]);
    }
  });

  elPromptInput.addEventListener("keydown", function (ev) {
    if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
      ev.preventDefault();
      elChatForm.requestSubmit();
    }
  });

  elChatForm.addEventListener("submit", function (ev) {
    ev.preventDefault();
    if (isStreaming) return;
    const text = (elPromptInput.value || "").trim();
    if (!text) return;
    const atts = pendingAttachments.slice();
    pendingAttachments = [];
    renderAttachmentsBar();
    elPromptInput.value = "";
    elUploadStatus.textContent = "";
    void runStreamingCompletion(text, atts, false);
  });

  /* Wipe volatile credentials and abort active requests on unload/pagehide */
  window.addEventListener("beforeunload", function () {
    abortActiveOperations();
    clearVolatileSecrets();
  });
  window.addEventListener("pagehide", function () {
    abortActiveOperations();
    clearVolatileSecrets();
  });

  /* Initialize clean session state */
  elBaseUrl.value = defaultBaseUrl();
  if (isHttpServedOrigin()) {
    elBaseUrl.readOnly = true;
    elBaseUrl.placeholder = "Same-origin enforced by CSP (connect-src 'self')";
    elBaseUrl.title = "Locked to " + window.location.origin + " (server CSP enforces connect-src 'self').";
    if (elBaseUrlHint) {
      elBaseUrlHint.textContent = "Locked to " + window.location.origin + " (enforced by server CSP connect-src 'self').";
    }
  } else {
    elBaseUrl.readOnly = false;
    elBaseUrl.title = "Custom server origin (editable when opened locally via file://).";
    if (elBaseUrlHint) {
      elBaseUrlHint.textContent = "Local file:// mode: custom http:// or https:// server origin enabled.";
    }
  }
  resetIsolatedSession("");
})();
