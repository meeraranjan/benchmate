// Voice input: push-to-talk speech-to-text with the browser's Web Speech API (AGENTS.md §7, W4).
//
// Hold the mic button (or hold Space while not typing) and speak; let go to send the words to
// the chat as POST /command {"source": "voice"}. The live transcript shows in the chat box.
// A stop word at the start ("stop", "wait", "freeze", ...) is sent the moment it is heard,
// without waiting for release, so a spoken stop stays well under 0.5 s (§5.7).
//
// Chrome and Edge only (Safari partly; Firefox has none). In Chrome the audio is recognised by
// Google's speech service, so it needs the network; it works on localhost without HTTPS.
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
