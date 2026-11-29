// Voice input: push-to-talk speech-to-text with the browser's Web Speech API (AGENTS.md §7, W4).
//
// Hold the mic button (or hold Space while not typing) and speak; let go to send the words to
// the chat as POST /command {"source": "voice"}. The live transcript shows in the chat box.
// A stop word at the start ("stop", "wait", "freeze", ...) is sent the moment it is heard,
// without waiting for release, so a spoken stop stays well under 0.5 s (§5.7).
//
// Chrome and Edge only (Safari partly; Firefox has none). In Chrome the audio is recognised by
// Google's speech service, so it needs the network; it works on localhost without HTTPS.

// ---- Spoken replies (text to speech) ---------------------------------------------------
// window.benchmateVoice.speak(text, {urgent}) reads BenchMate's replies aloud with the
// browser's speechSynthesis. index.html calls it for live robot chat, questions and safety
// alerts. Urgent lines (safety) cut in front; ordinary lines queue, and stale ones are dropped
// so the voice never falls far behind. Pressing the mic silences it, so the microphone never
// hears BenchMate's own "Stopped..." and sends a stop.
(() => {
  const synth = window.speechSynthesis;
  const btn = document.getElementById("tts");
  const KEY = "benchmate.tts";
  const MAX_QUEUE = 2;  // ordinary lines waiting; older ones are dropped
  let enabled = false, voice = null, queue = [], speaking = false;

  if (!synth || !window.SpeechSynthesisUtterance) {
    if (btn) { btn.disabled = true; btn.title = "This browser can't speak (no speechSynthesis)"; }
    window.benchmateVoice = { speak() {}, cancel() {} };
    return;
  }

  // Prefer natural-sounding voices in the page's language; fall back to the default.
  function pickVoice() {
    const voices = synth.getVoices();
    if (!voices.length) return;
    const lang = (navigator.language || "en-US").toLowerCase();
    const base = lang.split("-")[0];
    const score = (v) => {
      const n = v.name.toLowerCase(), l = (v.lang || "").toLowerCase();
      let s = 0;
      if (l === lang) s += 40; else if (l.startsWith(base)) s += 25;
      if (/natural|neural|premium|enhanced/.test(n)) s += 30;
      if (/google/.test(n)) s += 15;                          // Chrome's online voices
      if (/samantha|ava|allison|serena|daniel|karen/.test(n)) s += 12;  // good macOS voices
      if (v.localService) s += 3;                              // lower latency
      if (/compact|novelty|bells|whisper|zarvox|bad news|albert/.test(n)) s -= 50;
      return s;
    };
    voice = voices.slice().sort((a, b) => score(b) - score(a))[0];
  }
  pickVoice();
  synth.addEventListener?.("voiceschanged", pickVoice);

  function render() {
    if (!btn) return;
    btn.textContent = enabled ? "🔊 Voice replies: on" : "🔈 Voice replies: off";
    btn.classList.toggle("on", enabled);
    btn.setAttribute("aria-pressed", enabled ? "true" : "false");
    btn.title = enabled && voice ? `Speaking with ${voice.name}` : "Speak BenchMate's replies aloud";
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

  function next() {
    if (speaking || !queue.length) return;
    const text = queue.shift();
    const u = new SpeechSynthesisUtterance(text);
    if (voice) { u.voice = voice; u.lang = voice.lang; }
    u.rate = 1.05; u.pitch = 1.0; u.volume = 1.0;
    speaking = true; btn?.classList.add("speaking");
    const done = () => { speaking = false; btn?.classList.remove("speaking"); next(); };
    u.onend = done; u.onerror = done;
    synth.speak(u);
  }

  function speak(text, { urgent = false } = {}) {
    if (!enabled || !text) return;
    const line = clean(text);
    if (!line) return;
    if (urgent) {           // safety first: drop everything and say it now
      queue = [line];
      synth.cancel(); speaking = false;
    } else {
      queue.push(line);
      while (queue.length > MAX_QUEUE) queue.shift();
    }
    next();
  }

  function cancel() {
    queue = []; speaking = false;
    synth.cancel();
    btn?.classList.remove("speaking");
  }

  function setEnabled(on) {
    enabled = on;
    try { localStorage.setItem(KEY, on ? "1" : "0"); } catch {}
    if (!on) cancel();
    render();
  }

  btn?.addEventListener("click", () => {
    setEnabled(!enabled);
    // The click is a user gesture, which browsers need before audio plays; confirm it works.
    if (enabled) speak("Voice replies on.");
  });

  // Remember the choice. Browsers still block audio until the first click or key on the page,
  // so a remembered "on" starts speaking after the user has interacted once.
  try { enabled = localStorage.getItem(KEY) === "1"; } catch {}
  render();

  // Chrome stops long utterances after ~15 s unless nudged; keep it alive while speaking.
  setInterval(() => { if (synth.speaking && !synth.paused) { synth.pause(); synth.resume(); } }, 10000);

  window.benchmateVoice = { speak, cancel, get enabled() { return enabled; } };
})();

// ---- Push-to-talk (speech to text) ------------------------------------------------------
(() => {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const mic = document.getElementById("mic");
  const input = document.getElementById("text");
  const bm = () => window.benchmate || {};
  if (!mic || !input) return;

  if (!SR) {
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
    mic.classList.toggle("live", on);
    mic.setAttribute("aria-pressed", on ? "true" : "false");
    input.classList.toggle("listening", on);
  }

  function start() {
    if (held) return;
    window.benchmateVoice?.cancel();  // never let the mic hear BenchMate talking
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
