// The shell's recorder, for sb.record: a page's frame has no origin of its own, so the browser never gives it the
// microphone ("Invalid security origin", measured 2026-12-21 in Chrome, whatever the frame's allow attribute says).
// The shell records instead, in a sheet of its own that says which page is listening, until Stop, Cancel (or
// Escape), or the most seconds the page asked for. The browser asks the person once for the site's microphone.
// record(title, most) -> a File (webm, m4a or ogg: what this browser records), or null when cancelled.

import { h } from "./dom.js";

const TYPES = [["audio/webm;codecs=opus", "webm"], ["audio/mp4", "m4a"], ["audio/ogg;codecs=opus", "ogg"], ["audio/webm", "webm"]];

const clock = (s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;

export function record(title, most) {
  return new Promise((resolve) => {
    let stream = null, recorder = null, timer = 0, keep = false;
    const time = h("p", { class: "time" }, "Waiting for the microphone");
    const problem = h("p", { class: "sb-problem", role: "alert" });
    const stop = h("button", { type: "button", disabled: true, onclick: () => end(true) }, "Stop");
    const sheet = h("div", { class: "picker recorder", role: "dialog", "aria-label": `Recording for ${title}` },
      h("h2", {}, `Recording for ${title}`), time, problem,
      h("div", { class: "actions" },
        h("button", { type: "button", class: "sb-secondary", onclick: () => end(false) }, "Cancel"), stop));
    const esc = (e) => { if (e.key === "Escape") { e.preventDefault(); end(false); } };
    const finish = (value) => {
      clearInterval(timer);
      document.removeEventListener("keydown", esc, true);
      if (stream) stream.getTracks().forEach((t) => t.stop());
      sheet.remove();
      resolve(value);
    };
    const end = (kept) => {
      keep = kept;
      if (recorder && recorder.state !== "inactive") recorder.stop();      // its onstop finishes
      else finish(null);
    };
    document.addEventListener("keydown", esc, true);
    document.body.append(sheet);
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      problem.textContent = window.isSecureContext ? "This browser cannot record."
        : "The microphone needs a secure address: https, or this computer's own (localhost).";
      return;
    }
    navigator.mediaDevices.getUserMedia({ audio: true }).then((got) => {
      stream = got;
      if (!sheet.isConnected) { finish(null); return; }                     // cancelled while the browser asked
      const [type, ext] = TYPES.find(([t]) => MediaRecorder.isTypeSupported(t)) || ["", "webm"];
      recorder = new MediaRecorder(stream, type ? { mimeType: type } : {});
      const parts = [];
      recorder.ondataavailable = (e) => { if (e.data.size) parts.push(e.data); };
      recorder.onstop = () => {
        if (!keep || !parts.length) { finish(null); return; }
        const kind = (recorder.mimeType || type || "audio/webm").split(";")[0];
        const at = new Date().toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-");
        finish(new File(parts, `recording-${at}.${ext}`, { type: kind }));
      };
      recorder.start(1000);
      const began = Date.now();
      stop.disabled = false;
      stop.focus();
      time.textContent = clock(0);
      timer = setInterval(() => {
        const s = Math.floor((Date.now() - began) / 1000);
        time.textContent = `${clock(s)} of ${clock(most)}`;
        if (s >= most) end(true);
      }, 250);
    }, (error) => {
      problem.textContent = error.name === "NotAllowedError"
        ? "The browser was not let use the microphone. Allow it in this site's settings, then try again."
        : `No microphone to record from: ${error.message}`;
      time.textContent = "";
    });
  });
}
