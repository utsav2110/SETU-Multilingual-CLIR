// This file implements SETU chat interactions, language selection, and API calls.
"use strict";

const $ = (id) => document.getElementById(id);
const messages = $("messages");
const form = $("chat-form");
const prompt = $("prompt");
const submit = $("submit");
const toast = $("toast");
let history = [];
let busy = false;
let toastTimer;

const SpeechRecognitionAPI =
  window.SpeechRecognition || window.webkitSpeechRecognition;
const mic = $("mic");
const voiceLang = $("speech-lang");
const voiceHelp = $("voice-help");
const voicePicker = $("voice-picker");
const voiceSelector = $("voice-lang-button");
const voiceMenu = $("voice-lang-menu");
const voiceLabel = $("voice-lang-label");
let recognition = null;
let listening = false;
let voiceBase = "";
let voiceFinal = "";
let voiceError = "";
let voiceSession = 0;
const voiceNames = {
  "en-IN": "English",
  "hi-IN": "Hindi",
  "gu-IN": "Gujarati",
  "bn-IN": "Bengali",
  "kn-IN": "Kannada",
};
const voiceShort = {
  "en-IN": "English",
  "hi-IN": "हिन्दी",
  "gu-IN": "ગુજરાતી",
  "bn-IN": "বাংলা",
  "kn-IN": "ಕನ್ನಡ",
};
const voicePrompt =
  "Choose a spoken language, tap the microphone, then review and send your question.";
const voiceErrors = {
  "not-allowed":
    "Microphone permission denied. Allow microphone access for this website and try again.",
  "service-not-allowed": "Speech recognition was blocked by your browser.",
  "audio-capture":
    "No working microphone was found. Check your microphone connection.",
  "no-speech": "No speech detected. Try again and speak clearly.",
  network:
    "The browser speech service could not connect. Check your internet connection.",
  "language-not-supported":
    "This browser cannot recognize the selected language. Try a supported Chrome/Edge version or type your question.",
  "language-unavailable":
    "The selected recognition language is unavailable in this browser.",
  aborted: "Voice recording cancelled.",
};
function setVoiceStatus(text, state = "idle") {
  voiceHelp.textContent = text;
  voiceHelp.dataset.state = state;
}
function fitPrompt() {
  prompt.style.height = "auto";
  prompt.style.height = Math.min(prompt.scrollHeight, 136) + "px";
}
function updateMicUI(active) {
  listening = active;
  mic.classList.toggle("recording", active);
  mic.setAttribute("aria-pressed", String(active));
  mic.setAttribute(
    "aria-label",
    active ? "Stop voice question" : "Start voice question",
  );
  mic.title = active ? "Stop listening" : "Speak a question";
  voiceLang.disabled = active;
  voiceSelector.disabled = busy || active;
  if (active) closeVoiceMenu();
  prompt.readOnly = active;
  submit.disabled = busy || active;
}
function cancelVoice() {
  voiceSession += 1;
  const old = recognition;
  recognition = null;
  if (old) {
    try {
      old.abort();
    } catch (_) {}
  }
  updateMicUI(false);
  setVoiceStatus(voicePrompt);
}
function beginVoice() {
  if (listening) {
    if (recognition) {
      setVoiceStatus("Finishing transcription…", "listening");
      try {
        recognition.stop();
      } catch (_) {}
    }
    return;
  }
  if (busy) {
    notify("Finish the current answer before recording a new question.");
    return;
  }
  if (!SpeechRecognitionAPI || !window.isSecureContext) {
    notify("Voice input needs a compatible browser (Chrome/Edge) over HTTPS.");
    setVoiceStatus(
      "Speech recognition is not supported in this browser or context.",
      "error",
    );
    return;
  }
  const thisSession = ++voiceSession;
  const r = new SpeechRecognitionAPI();
  recognition = r;
  voiceBase = prompt.value.trim();
  voiceFinal = "";
  voiceError = "";
  r.lang = voiceLang.value;
  r.interimResults = true;
  r.continuous = false;
  r.maxAlternatives = 1;
  const langName = voiceNames[r.lang] || "selected language";
  r.onstart = () => {
    if (recognition !== r || voiceSession !== thisSession) return;
    updateMicUI(true);
    setVoiceStatus(
      `Listening in ${langName}… Speak your question, then tap the mic to stop.`,
      "listening",
    );
  };
  r.onresult = (event) => {
    if (recognition !== r || voiceSession !== thisSession) return;
    let finalText = "",
      interimText = "";
    for (let i = 0; i < event.results.length; i++) {
      const item = event.results[i];
      const piece = item[0]?.transcript || "";
      if (item.isFinal) finalText += piece + " ";
      else interimText += piece + " ";
    }
    voiceFinal = finalText.trim();
    prompt.value = [voiceBase, finalText.trim(), interimText.trim()]
      .filter(Boolean)
      .join(" ");
    fitPrompt();
    setVoiceStatus(
      interimText.trim() ? "Transcribing…" : "Speech captured. Finishing…",
      "listening",
    );
  };
  r.onerror = (event) => {
    if (recognition !== r || voiceSession !== thisSession) return;
    voiceError =
      voiceErrors[event.error] ||
      "Speech recognition error: " + String(event.error || "unknown");
    setVoiceStatus(voiceError, "error");
    notify(voiceError);
  };
  r.onend = () => {
    if (recognition !== r || voiceSession !== thisSession) return;
    recognition = null;
    updateMicUI(false);
    if (voiceFinal.trim()) {
      prompt.value = [voiceBase, voiceFinal].filter(Boolean).join(" ");
      fitPrompt();
      setVoiceStatus(
        `${langName} question transcribed. Review it, then press Send.`,
        "success",
      );
      prompt.focus();
    } else {
      prompt.value = voiceBase;
      fitPrompt();
      setVoiceStatus(
        voiceError || "No final speech detected. Tap the mic to try again.",
        "error",
      );
    }
  };
  try {
    updateMicUI(true);
    setVoiceStatus(
      `Requesting microphone permission for ${langName}…`,
      "listening",
    );
    r.start();
  } catch (error) {
    if (recognition === r) recognition = null;
    updateMicUI(false);
    setVoiceStatus(
      "Could not start microphone. Check permission and try again.",
      "error",
    );
    notify(
      "Could not start speech recognition: " + String(error.message || error),
    );
  }
}
try {
  const saved = localStorage.getItem("setu.stt.language");
  if (Object.hasOwn(voiceNames, saved)) voiceLang.value = saved;
} catch (_) {}
function closeVoiceMenu() {
  voiceMenu.hidden = true;
  voiceSelector.setAttribute("aria-expanded", "false");
  voicePicker.classList.remove("open");
}
function toggleVoiceMenu() {
  if (voiceSelector.disabled) return;
  if (!voiceMenu.hidden) {
    closeVoiceMenu();
    return;
  }
  voiceMenu.hidden = false;
  voiceSelector.setAttribute("aria-expanded", "true");
  voicePicker.classList.add("open");
  const selected = voiceMenu.querySelector('[aria-selected="true"]');
  if (selected) selected.focus();
}
function syncVoiceLanguage() {
  voiceLabel.textContent = voiceShort[voiceLang.value] || voiceLang.value;
  voiceMenu.querySelectorAll("[data-lang]").forEach((option) => {
    option.setAttribute(
      "aria-selected",
      String(option.dataset.lang === voiceLang.value),
    );
  });
}
voiceSelector.addEventListener("click", toggleVoiceMenu);
voiceMenu.querySelectorAll("[data-lang]").forEach((option) => {
  option.addEventListener("click", () => {
    voiceLang.value = option.dataset.lang;
    voiceLang.dispatchEvent(new Event("change", { bubbles: true }));
    closeVoiceMenu();
    voiceSelector.focus();
  });
});
voiceMenu.addEventListener("keydown", (event) => {
  const items = [...voiceMenu.querySelectorAll("[data-lang]")];
  const index = items.indexOf(document.activeElement);
  if (event.key === "Escape") {
    event.preventDefault();
    closeVoiceMenu();
    voiceSelector.focus();
  }
  if (["ArrowUp", "ArrowDown"].includes(event.key)) {
    event.preventDefault();
    items[
      (index + (event.key === "ArrowDown" ? 1 : -1) + items.length) %
        items.length
    ].focus();
  }
  if (event.key === "Home") {
    event.preventDefault();
    items[0].focus();
  }
  if (event.key === "End") {
    event.preventDefault();
    items[items.length - 1].focus();
  }
});
voiceSelector.addEventListener("keydown", (event) => {
  if (["ArrowDown", " ", "Enter"].includes(event.key) && voiceMenu.hidden) {
    event.preventDefault();
    toggleVoiceMenu();
  }
});
document.addEventListener("click", (event) => {
  if (!voicePicker.contains(event.target)) closeVoiceMenu();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !voiceMenu.hidden) {
    closeVoiceMenu();
    voiceSelector.focus();
  }
});
voiceLang.addEventListener("change", () => {
  syncVoiceLanguage();
  try {
    localStorage.setItem("setu.stt.language", voiceLang.value);
  } catch (_) {}
  setVoiceStatus(
    `Voice language: ${voiceNames[voiceLang.value]}. Tap the microphone to start.`,
  );
});
syncVoiceLanguage();
mic.addEventListener("click", beginVoice);
if (!SpeechRecognitionAPI) {
  mic.disabled = true;
  mic.title = "Speech recognition is not supported. Try Chrome or Edge.";
  setVoiceStatus(
    "Voice input is unavailable in this browser. You can still type your question.",
    "error",
  );
}

function el(tag, className = "", text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function notify(text) {
  toast.textContent = text;
  toast.classList.add("visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("visible"), 3500);
}
function scrollBottom() {
  requestAnimationFrame(() => {
    messages.scrollTop = messages.scrollHeight;
  });
}
function setTheme(next) {
  const theme = next === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem("setu.theme", theme);
  } catch (_) {}
  $("theme-label").textContent = theme === "dark" ? "Light mode" : "Dark mode";
  $("theme-toggle").setAttribute(
    "aria-label",
    "Switch to " + (theme === "dark" ? "light" : "dark") + " mode",
  );
  document
    .querySelector('meta[name="theme-color"]')
    .setAttribute("content", theme === "dark" ? "#181a17" : "#f9f7f1");
}
setTheme(document.documentElement.dataset.theme);
if (window.matchMedia("(max-width:660px)").matches)
  prompt.placeholder = "Ask in your language…";
$("theme-toggle").addEventListener("click", () =>
  setTheme(
    document.documentElement.dataset.theme === "dark" ? "light" : "dark",
  ),
);

function citeText(container, text, docs) {
  const re = /\[([^\[\]\n]{1,80})\](?:\(https?:\/\/[^)]+\))?/g;
  let last = 0,
    match;
  while ((match = re.exec(text)) !== null) {
    if (match.index > last)
      container.appendChild(
        document.createTextNode(text.slice(last, match.index)),
      );
    const id = match[1].replace(/^\\+|\\+$/g, "").trim();
    if (docs.has(id)) {
      const link = el("a", "citation-link", `[${id}]`);
      link.href = "#source-" + encodeURIComponent(id);
      link.addEventListener("click", (ev) => {
        ev.preventDefault();
        const target = document.getElementById("source-" + id);
        if (target) {
          const details = target.closest("details");
          if (details) details.open = true;
          target.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      });
      container.appendChild(link);
    } else {
      container.appendChild(document.createTextNode(match[0]));
    }
    last = re.lastIndex;
  }
  if (last < text.length)
    container.appendChild(document.createTextNode(text.slice(last)));
}

function addMessage(role, answer, result) {
  const article = el("article", "message " + role);
  const avatar = el("span", "avatar", role === "user" ? "Y" : "S");
  const body = el("div", "message-body");
  const bubble = el("div", "bubble");
  article.append(avatar, body);
  body.append(bubble);
  const sources = Array.isArray(result?.sources) ? result.sources : [];
  if (result)
    citeText(bubble, answer, new Set(sources.map((s) => String(s.doc_id))));
  else bubble.textContent = answer;
  if (result) {
    const title =
      result.mode === "llm"
        ? "Grounded answer"
        : result.mode === "evidence_only"
          ? "Retrieved evidence"
          : result.mode === "no_evidence"
            ? "No evidence found"
            : "Generator unavailable";
    const latency = Number(result.latency_ms?.total);
    const meta = el(
      "div",
      "answer-meta",
      `${title} · ${result.language_name || "Multilingual"}${Number.isFinite(latency) ? " · " + (latency / 1000).toFixed(1) + "s" : ""}`,
    );
    body.append(meta);
    const toolbar = el("div", "answer-toolbar");
    const copy = el("button", "message-action", "Copy answer");
    copy.type = "button";
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(answer);
        notify("Answer copied");
      } catch (_) {
        notify("Copy is not available in this browser");
      }
    });
    toolbar.append(copy);
    body.append(toolbar);
    if (result.warning) body.append(el("p", "warn", result.warning));
    if (sources.length) {
      const details = el("details", "sources");
      const summary = el("summary");
      summary.append(
        el("span", "", `Original Hindi evidence · ${sources.length} passages`),
      );
      summary.append(el("span", "source-toggle", "View source IDs & scores"));
      details.append(summary);
      for (const [i, src] of sources.entries()) {
        const section = el("section", "source");
        section.id = "source-" + String(src.doc_id);
        const heading = el("div", "source-heading");
        heading.append(el("strong", "", "PASSAGE " + (i + 1)));
        heading.append(el("code", "", String(src.doc_id)));
        let scoreLabel =
          "Score " +
          (Number.isFinite(Number(src.score))
            ? Number(src.score).toFixed(4)
            : "N/A");
        if (src.rerank_score !== undefined && src.rerank_score !== null) {
          const dense = Number(src.dense_score),
            rr = Number(src.rerank_score);
          scoreLabel =
            "Dense " +
            (Number.isFinite(dense) ? dense.toFixed(4) : "N/A") +
            " · Rerank " +
            (Number.isFinite(rr) ? rr.toFixed(4) : "N/A");
        }
        heading.append(el("span", "score", scoreLabel));
        section.append(heading, el("p", "", String(src.hindi_text || "")));
        details.append(section);
      }
      body.append(details);
    }
  }
  messages.append(article);
  scrollBottom();
  return article;
}

async function send(text) {
  const question = String(text || "").trim();
  if (!question || busy) return;
  if (listening) {
    notify("Stop recording and review the transcription before sending.");
    return;
  }
  const welcome = $("welcome");
  if (welcome) welcome.remove();
  addMessage("user", question);
  prompt.value = "";
  prompt.style.height = "auto";
  setVoiceStatus(voicePrompt);
  busy = true;
  mic.disabled = true;
  voiceLang.disabled = true;
  voiceSelector.disabled = true;
  closeVoiceMenu();
  submit.disabled = true;
  const loading = addMessage("assistant", "");
  const bubble = loading.querySelector(".bubble");
  bubble.textContent = "Searching Hindi evidence";
  const dots = el("span", "loading");
  dots.append(el("i"), el("i"), el("i"));
  bubble.append(dots);
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question, history: history.slice(-8) }),
    });
    const data = await response.json();
    if (!response.ok)
      throw new Error(
        typeof data.detail === "string"
          ? data.detail
          : `Server error ${response.status}`,
      );
    loading.remove();
    addMessage("assistant", String(data.answer || ""), data);
    history.push(
      { role: "user", content: question },
      { role: "assistant", content: String(data.answer || "") },
    );
    history = history.slice(-10);
  } catch (err) {
    loading.remove();
    addMessage(
      "assistant",
      "Unable to retrieve an answer right now. " + String(err.message || err),
    );
  } finally {
    busy = false;
    submit.disabled = false;
    mic.disabled = !SpeechRecognitionAPI;
    voiceLang.disabled = false;
    voiceSelector.disabled = false;
    prompt.focus();
    scrollBottom();
  }
}
function bindSuggestions(root = document) {
  root
    .querySelectorAll("[data-query]")
    .forEach((button) =>
      button.addEventListener("click", () => send(button.dataset.query)),
    );
}
function resetChat() {
  cancelVoice();
  prompt.value = "";
  fitPrompt();
  history = [];
  messages.replaceChildren();
  const welcome = document.createElement("div");
  welcome.id = "welcome";
  welcome.className = "welcome";
  welcome.innerHTML = window.__setuWelcomeMarkup;
  messages.append(welcome);
  bindSuggestions(welcome);
  prompt.focus();
  messages.scrollTop = 0;
}
window.__setuWelcomeMarkup = $("welcome").innerHTML;
form.addEventListener("submit", (event) => {
  event.preventDefault();
  send(prompt.value);
});
prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (!listening) send(prompt.value);
  }
});
prompt.addEventListener("input", fitPrompt);
$("reset").addEventListener("click", resetChat);
bindSuggestions();

fetch("/api/health")
  .then((response) => {
    if (!response.ok) throw new Error("Index unavailable");
    return response.json();
  })
  .then((data) => {
    if (data.status !== "ready") notify("Hindi index setup needed.");
  })
  .catch(() => notify("Server unavailable. Please try again."));
