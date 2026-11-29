// Voice input: push-to-talk speech-to-text with the browser's Web Speech API (AGENTS.md §7, W4).
//
// Hold the mic button (or hold Space while not typing) and speak; let go to send the words to
// the chat as POST /command {"source": "voice"}. The live transcript shows in the chat box.
// A stop word at the start ("stop", "wait", "freeze", ...) is sent the moment it is heard,
// without waiting for release, so a spoken stop stays well under 0.5 s (§5.7).
//
// Chrome and Edge only (Safari partly; Firefox has none). In Chrome the audio is recognised by
// Google's speech service, so it needs the network; it works on localhost without HTTPS.

// ---- Voice chat status chip (chat header) ----------------------------------------------
// One place that shows whether voice chat is on: off / click to enable sound / on /
// listening (mic held) / speaking (reply being read). Both halves below report into it.
const voiceStatus = (() => {
  const st = { tts: false, ttsAvailable: true, unlocked: false, speaking: false, listening: false, stt: true, voice: "" };
  function render() {
    const chip = document.getElementById("voiceChip");
    if (!chip) return;
    let cls, text, title;
    if (st.listening) { cls = "listening"; text = "Listening…"; title = "Release the mic (or Space) to send"; }
    else if (st.speaking) { cls = "speaking"; text = "Speaking"; title = `BenchMate is talking${st.voice ? " (" + st.voice + ")" : ""}. Press the mic to interrupt.`; }
    else if (!st.tts) { cls = "off"; text = "Voice chat off"; title = "Click to have replies spoken aloud"; }
    else if (!st.unlocked) { cls = "waiting"; text = "Voice · click to unmute"; title = "Browsers play sound only after you click or press a key on the page"; }
    else { cls = "on"; text = "Voice chat on"; title = `Hold 🎤 or Space to talk; replies are spoken${st.voice ? " with " + st.voice : ""}`; }
    if (!st.stt) { text += " · mic n/a"; title += ". Speech input needs Chrome or Edge."; }
    if (!st.ttsAvailable) { cls = "off"; text = st.stt ? "Voice input only" : "Voice n/a"; title = "No speech engine: install Kokoro (app/api/tts.py) or use Chrome"; }
    chip.className = "vchip " + cls;
    chip.querySelector(".txt").textContent = text;
    chip.title = title;
  }
  return { set(patch) { Object.assign(st, patch); render(); }, render };
})();
document.addEventListener("DOMContentLoaded", () => voiceStatus.render());

// ---- Spoken replies (text to speech) ---------------------------------------------------
// window.benchmateVoice.speak(text, {urgent}) reads BenchMate's replies aloud. index.html calls
// it for live robot chat, questions and safety alerts.
//
// Engine: Kokoro-82M on the server (POST /tts -> WAV, app/api/tts.py) when GET /tts/status says
// it is available; otherwise the browser's speechSynthesis. A line that fails on the server is
// spoken by the browser instead, so a reply is never lost.
//
// Urgent lines (safety) cut in front; ordinary lines queue, and stale ones are dropped so the
// voice never falls far behind. Each line starts synthesising as soon as it arrives, so the
// next one is usually ready before the current one ends. Pressing the mic silences it, so the
// microphone never hears BenchMate's own "Stopped..." and sends a stop.
(() => {
  const synth = window.speechSynthesis;
  const hasBrowserTts = !!(synth && window.SpeechSynthesisUtterance);
  const btn = document.getElementById("tts");
  const KEY = "benchmate.tts";
  const MAX_QUEUE = 2;  // ordinary lines waiting; older ones are dropped
  let enabled = false, unlocked = false, speaking = false, seq = 0;
  let engine = hasBrowserTts ? "browser" : null;   // "kokoro" once the server says so
  let serverVoice = "", browserVoice = null;
  let queue = [];        // [{text, audio: Promise<string|null> | null, ctrl}]
  let audioEl = null, utterance = null, startedAt = 0;

  // ---- browser voice (fallback) ----------------------------------------------------------
  function pickVoice() {
    if (!hasBrowserTts) return;
    const voices = synth.getVoices();
    if (!voices.length) return;
    const lang = (navigator.language || "en-US").toLowerCase();
    const base = lang.split("-")[0];
    const score = (v) => {
      const n = v.name.toLowerCase(), l = (v.lang || "").toLowerCase();
      let s = 0;
      if (l === lang) s += 40; else if (l.startsWith(base)) s += 25;
      if (/natural|neural|premium|enhanced/.test(n)) s += 30;
      if (/google/.test(n)) s += 15;
      if (/samantha|ava|allison|serena|daniel|karen/.test(n)) s += 12;
      if (v.localService) s += 3;
      if (/compact|novelty|bells|whisper|zarvox|bad news|albert/.test(n)) s -= 50;
      return s;
    };
    browserVoice = voices.slice().sort((a, b) => score(b) - score(a))[0];
    render();
  }
  if (hasBrowserTts) { pickVoice(); synth.addEventListener?.("voiceschanged", pickVoice); }

  function voiceName() {
    return engine === "kokoro" ? `Kokoro · ${serverVoice}` : browserVoice ? `${browserVoice.name} (browser)` : "";
  }

  function render() {
    voiceStatus.set({ tts: enabled, unlocked, voice: voiceName(), ttsAvailable: !!engine });
    if (!btn) return;
    btn.disabled = !engine;
    btn.textContent = !engine ? "🔇 Voice n/a" : !enabled ? "🔈 Voice replies: off"
      : unlocked ? "🔊 Voice replies: on" : "🔊 Voice: click page to hear";
    btn.classList.toggle("on", enabled && !!engine);
    btn.setAttribute("aria-pressed", enabled ? "true" : "false");
    btn.title = !engine ? "No speech engine: install Kokoro (app/api/tts.py) or use Chrome"
      : `Speaking with ${voiceName() || "the default voice"}`;
  }

  function clean(text) {
    // Read ids and codes naturally: "motor_02" -> "motor 2", "sorted:motors" -> "sorted motors".
    return String(text)
      .replace(/\b([a-z]+)_0*(\d+)\b/gi, "$1 $2")
      .replace(/([a-z]):([a-z])/gi, "$1 $2")
      .replace(/_/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 300);
  }

  // ---- server voice (Kokoro) -------------------------------------------------------------
  function fetchAudio(text) {
    const ctrl = new AbortController();
    const audio = fetch("/tts", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }), signal: ctrl.signal,
    }).then(async (res) => {
      if (res.status === 503) { engine = hasBrowserTts ? "browser" : null; render(); return null; }  // model gone
      if (!res.ok) return null;
      return URL.createObjectURL(await res.blob());
    }).catch(() => null);
    return { audio, ctrl };
  }

  function item(text) {
    return engine === "kokoro" ? { text, ...fetchAudio(text) } : { text, audio: null, ctrl: null };
  }
  function drop(it) {
    it.ctrl?.abort();
    it.audio?.then((url) => url && URL.revokeObjectURL(url));
  }

  // ---- playback --------------------------------------------------------------------------
  function setSpeaking(on) {
    speaking = on;
    btn?.classList.toggle("speaking", on);
    voiceStatus.set({ speaking: on });
  }

  function finish(id) {
    if (id !== seq) return;  // a cancelled line finishing late must not restart the queue
    audioEl = null; utterance = null;
    setSpeaking(false);
    next();
  }

  function speakWithBrowser(text, id) {
    if (!hasBrowserTts) return finish(id);
    const u = new SpeechSynthesisUtterance(text);
    if (browserVoice) { u.voice = browserVoice; u.lang = browserVoice.lang; }
    u.rate = 1.05;
    utterance = u;  // keep a reference: Chrome can drop an unreferenced utterance and never fire onend
    u.onend = () => finish(id);
    u.onerror = () => finish(id);
    synth.speak(u);
  }

  async function next() {
    if (speaking || !queue.length || !unlocked) return;
    const it = queue.shift();
    const id = ++seq;
    setSpeaking(true); startedAt = Date.now();
    const url = it.audio ? await it.audio : null;
    if (id !== seq) { if (url) URL.revokeObjectURL(url); return; }  // cancelled while synthesising
    if (!url) return speakWithBrowser(it.text, id);                  // no server audio: browser voice
    const a = new Audio(url);
    audioEl = a;
    const done = () => { URL.revokeObjectURL(url); finish(id); };
    a.onended = done;
    a.onerror = () => { URL.revokeObjectURL(url); if (id === seq) speakWithBrowser(it.text, id); };
    a.play().catch(() => { URL.revokeObjectURL(url); if (id === seq) speakWithBrowser(it.text, id); });
  }

  // Watchdog: if the browser voice never reports the end of a line, free the queue.
  setInterval(() => {
    if (speaking && utterance && !synth.speaking && !synth.pending && Date.now() - startedAt > 1500) {
      seq++; utterance = null; setSpeaking(false); next();
    }
  }, 1000);

  function speak(text, { urgent = false } = {}) {
    if (!enabled || !engine || !text) return;
    const line = clean(text);
    if (!line) return;
    if (!unlocked) { queue.forEach(drop); queue = [item(line)]; return; }  // newest only until sound is allowed
    if (urgent) {           // safety first: drop everything and say it now
      stopPlayback();
      queue = [item(line)];
    } else {
      queue.push(item(line));
      while (queue.length > MAX_QUEUE) drop(queue.shift());
    }
    next();
  }

  function stopPlayback() {
    seq++;
    queue.forEach(drop); queue = [];
    if (audioEl) { audioEl.pause(); audioEl = null; }
    if (hasBrowserTts) synth.cancel();
    utterance = null;
    setSpeaking(false);
  }
  const cancel = stopPlayback;

  function setEnabled(on, { remember = true } = {}) {
    enabled = on;
    if (remember) { try { localStorage.setItem(KEY, on ? "1" : "0"); } catch {} }
    if (!on) cancel();
    render();
  }

  // Browsers play sound only after a click or key press on the page. Until then the newest
  // line waits and is spoken on that first interaction.
  function unlock() {
    if (unlocked) return;
    unlocked = true;
    render();
    next();
  }
  for (const t of ["pointerdown", "keydown"]) window.addEventListener(t, unlock, { capture: true });

  document.getElementById("voiceChip")?.addEventListener("click", () => btn?.click());
  btn?.addEventListener("click", () => {
    setEnabled(!enabled);
    if (enabled) speak("Voice replies on.");  // the click itself unlocks sound
  });

  // On by default; off only if the person turned it off on this browser.
  try { enabled = localStorage.getItem(KEY) !== "0"; } catch { enabled = true; }
  render();

  // Ask the server for Kokoro; this also warms the model up so the first reply is quick.
  fetch("/tts/status").then((r) => (r.ok ? r.json() : null)).then((st) => {
    if (st && st.available) { engine = "kokoro"; serverVoice = st.voice || ""; }
    else if (st && st.reason) console.info("Kokoro TTS unavailable, using the browser voice:", st.reason);
    render();
  }).catch(() => {});

  window.benchmateVoice = {
    speak, cancel,
    enable() { if (!enabled) setEnabled(true, { remember: false }); },  // the mic turns replies on
    get enabled() { return enabled; },
    get engine() { return engine; },
  };
})();

// ---- Push-to-talk (speech to text) ------------------------------------------------------
(() => {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const mic = document.getElementById("mic");
  const input = document.getElementById("text");
  const bm = () => window.benchmate || {};
  if (!mic || !input) return;

  // Chromium has the Web Speech API but no Google speech keys, so it fails ("network");
  // Firefox has none. There, record the clip and let the server transcribe it (POST /stt).
  const brands = (navigator.userAgentData && navigator.userAgentData.brands) || [];
  const realChrome = brands.some((b) => /Google Chrome|Microsoft Edge/.test(b.brand));
  let forceServer = false;
  try { forceServer = localStorage.getItem("bm-stt") === "server"; } catch {}
  if ((!SR || !realChrome || forceServer) && window.MediaRecorder && navigator.mediaDevices) {
    serverPushToTalk();
    return;
  }

  function serverPushToTalk() {
    voiceStatus.set({ stt: true });
    mic.title = "Hold to talk (or hold Space): transcribed on the server";
    let recorder = null, chunks = [], held = false, streamP = null, savedDraft = "";
    const getStream = () => (streamP = streamP || navigator.mediaDevices.getUserMedia({ audio: true }));
    const setLive = (on) => {
      voiceStatus.set({ listening: on });
      mic.classList.toggle("live", on);
      mic.setAttribute("aria-pressed", on ? "true" : "false");
      input.classList.toggle("listening", on);
    };
    async function start() {
      if (held) return;
      held = true;
      window.benchmateVoice?.cancel();
      window.benchmateVoice?.enable();
      savedDraft = input.value;
      input.placeholder = "Listening…";
      try {
        const stream = await getStream();
        if (!held) return;  // released before the mic opened
        chunks = [];
        recorder = new MediaRecorder(stream);
        recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
        recorder.onstop = () => send(new Blob(chunks, { type: recorder.mimeType || "audio/webm" }));
        recorder.start();
        setLive(true);
      } catch (err) {
        held = false; streamP = null;
        input.placeholder = "Type a command… (e.g. pass me a wheel)";
        bm().toast?.("Microphone blocked or missing: allow it in the address bar, then try again.");
      }
    }
    function end() {
      if (!held) return;
      held = false;
      setLive(false);
      if (recorder && recorder.state === "recording") recorder.stop();
    }
    async function send(blob) {
      recorder = null;
      if (blob.size < 2000) { input.placeholder = "Type a command… (e.g. pass me a wheel)"; return; }  // a tap
      input.placeholder = "Transcribing…";
      try {
        const r = await fetch("/stt", { method: "POST", headers: { "Content-Type": blob.type }, body: blob });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || data.message || r.statusText);
        const text = (data.text || "").trim();
        input.placeholder = "Type a command… (e.g. pass me a wheel)";
        if (!text) { bm().toast?.("Didn't catch that."); return; }
        input.value = "";
        bm().sendCommand?.(text, "voice").catch(() => { input.value = text; });
      } catch (err) {
        input.placeholder = "Type a command… (e.g. pass me a wheel)";
        input.value = savedDraft;
        bm().toast?.(`Speech not understood: ${err.message}`);
      }
    }
    mic.addEventListener("pointerdown", (ev) => { ev.preventDefault(); mic.setPointerCapture?.(ev.pointerId); start(); });
    mic.addEventListener("pointerup", () => end());
    mic.addEventListener("pointercancel", () => end());
    mic.addEventListener("contextmenu", (ev) => ev.preventDefault());
    const typing = () => {
      const a = document.activeElement;
      return a && (a.tagName === "INPUT" || a.tagName === "TEXTAREA" || a.tagName === "BUTTON" || a.isContentEditable);
    };
    document.addEventListener("keydown", (ev) => {
      if (ev.code !== "Space" || ev.repeat || typing()) return;
      ev.preventDefault(); start();
    });
    document.addEventListener("keyup", (ev) => { if (ev.code === "Space" && held) { ev.preventDefault(); end(); } });
    window.addEventListener("blur", () => end());
  }

  if (!SR) {
    voiceStatus.set({ stt: false });
    mic.disabled = true;
    mic.title = "Voice needs Chrome or Edge (no Web Speech API in this browser)";
    return;
  }

  // Same words as app/contracts.py STOP_WORDS; the server still classifies what we send.
  const STOP_WORDS = ["stop", "wait", "hold on", "freeze", "pause", "halt"];
  const norm = (t) => t.toLowerCase().replace(/[^a-z' ]+/g, " ").replace(/\s+/g, " ").trim();
  const startsWithStop = (t) => {
    const w = norm(t);
    return STOP_WORDS.some((p) => w === p || w.startsWith(p + " "));
  };

  let rec = null, held = false, finalText = "", interimText = "", stopSent = false, savedDraft = "";

  function show() {
    const text = (finalText + " " + interimText).trim();
    input.value = text;
    input.placeholder = held ? "Listening…" : "Type a command… (e.g. pass me a wheel)";
  }
  function setLive(on) {
    voiceStatus.set({ listening: on });
    mic.classList.toggle("live", on);
    mic.setAttribute("aria-pressed", on ? "true" : "false");
    input.classList.toggle("listening", on);
  }

  function start() {
    if (held) return;
    window.benchmateVoice?.cancel();  // never let the mic hear BenchMate talking
    window.benchmateVoice?.enable();  // you spoke, so it answers out loud
    held = true; finalText = ""; interimText = ""; stopSent = false;
    savedDraft = input.value;
    rec = new SR();
    rec.lang = navigator.language || "en-US";
    rec.continuous = true;      // keep listening while the button is held
    rec.interimResults = true;  // needed for the instant stop
    rec.maxAlternatives = 1;

    rec.onresult = (ev) => {
      let interim = "";
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        const r = ev.results[i];
        if (r.isFinal) finalText += " " + r[0].transcript;
        else interim += r[0].transcript;
      }
      interimText = interim;
      show();
      if (!stopSent && startsWithStop(finalText + " " + interimText)) {
        stopSent = true;  // safety first: send now, don't wait for release
        bm().sendCommand?.("stop", "voice").catch(() => {});
        end(false);
      }
    };
    rec.onerror = (ev) => {
      const msg = {
        "not-allowed": "Microphone blocked: allow it in the address bar, then try again.",
        "service-not-allowed": "Speech service not allowed in this browser profile.",
        "audio-capture": "No microphone found.",
        "network": "Speech recognition needs the network.",
      }[ev.error];
      if (msg) bm().toast?.(msg);
      if (ev.error !== "no-speech" && ev.error !== "aborted") console.warn("speech error", ev.error);
    };
    rec.onend = () => {
      // Chrome ends a session on long silence; restart while the button is still held.
      if (held && rec) { try { rec.start(); } catch {} return; }
      finish();
    };
    try { rec.start(); } catch (err) { console.warn(err); }
    setLive(true); show();
  }

  function end(send = true) {
    if (!held) return;
    held = false;
    setLive(false);
    if (!send) stopSent = true;
    try { rec && rec.stop(); } catch {}
    // onend -> finish() sends the final words once recognition flushes them
  }

  function finish() {
    const text = (finalText + " " + interimText).trim();
    rec = null;
    input.placeholder = "Type a command… (e.g. pass me a wheel)";
    if (stopSent) { input.value = savedDraft; return; }
    if (!text) { input.value = savedDraft; return; }
    input.value = "";
    bm().sendCommand?.(text, "voice").catch(() => { input.value = text; });  // put it back to retry
  }

  // Hold the button (mouse, touch or pen). Pointer capture keeps "release" working off-button.
  mic.addEventListener("pointerdown", (ev) => { ev.preventDefault(); mic.setPointerCapture?.(ev.pointerId); start(); });
  mic.addEventListener("pointerup", () => end());
  mic.addEventListener("pointercancel", () => end());
  mic.addEventListener("contextmenu", (ev) => ev.preventDefault());

  // Hold Space to talk, unless the user is typing or on a control.
  const typing = () => {
    const a = document.activeElement;
    return a && (a.tagName === "INPUT" || a.tagName === "TEXTAREA" || a.tagName === "BUTTON" || a.isContentEditable);
  };
  document.addEventListener("keydown", (ev) => {
    if (ev.code !== "Space" || ev.repeat || typing()) return;
    ev.preventDefault(); start();
  });
  document.addEventListener("keyup", (ev) => { if (ev.code === "Space" && held) { ev.preventDefault(); end(); } });
  window.addEventListener("blur", () => end());
})();
