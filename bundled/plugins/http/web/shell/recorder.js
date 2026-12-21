// The shell's recorder, for sb.record: a page's frame has no origin of its own, so the browser never gives it the
// microphone ("Invalid security origin", measured 2026-12-21 in Chrome, whatever the frame's allow attribute says).
// The shell records instead, in a sheet of its own that says which page is listening, until Stop, Cancel (or
// Escape), or the most seconds the page asked for. The browser asks the person once for the site's microphone.
// The sheet draws what the microphone hears as a row of bars, newest on the right, so the person sees it is working.
// record(title, most) -> a File (webm, m4a or ogg: what this browser records), or null when cancelled.

import { h } from "./dom.js";

const TYPES = [["audio/webm;codecs=opus", "webm"], ["audio/mp4", "m4a"], ["audio/ogg;codecs=opus", "ogg"], ["audio/webm", "webm"]];
const BAR = 3, GAP = 2, EVERY = 50;                 // a bar's width and the gap after it (css px); a new bar each 50 ms

const clock = (s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;

export function record(title, most) {
  return new Promise((resolve) => {
    let stream = null, recorder = null, timer = 0, frame = 0, audio = null, keep = false;
    const levels = [];
    const time = h("span", { class: "time" }, "Waiting for the microphone");
    const head = h("div", { class: "head" }, h("h2", {}, `Recording for ${title}`),
      h("p", { class: "clock" }, h("span", { class: "rec", "aria-hidden": "true" }), time));
    const wave = h("canvas", { "aria-hidden": "true" });
    const problem = h("p", { class: "sb-problem", role: "alert" });
    const stop = h("button", { type: "button", disabled: true, onclick: () => end(true) }, "Stop");
    const sheet = h("div", { class: "picker recorder", role: "dialog", "aria-label": `Recording for ${title}` },
      head, h("div", { class: "wave" }, wave), problem,
      h("div", { class: "actions" },
        h("button", { type: "button", class: "sb-secondary", onclick: () => end(false) }, "Cancel"), stop));
    const esc = (e) => { if (e.key === "Escape") { e.preventDefault(); end(false); } };
    const finish = (value) => {
      clearInterval(timer);
      cancelAnimationFrame(frame);
      document.removeEventListener("keydown", esc, true);
      if (stream) stream.getTracks().forEach((t) => t.stop());
      if (audio) audio.close().catch(() => {});
      sheet.remove();
      resolve(value);
    };
    const end = (kept) => {
      keep = kept;
      if (recorder && recorder.state !== "inactive") recorder.stop();      // its onstop finishes
      else finish(null);
    };

    // The bars: one per EVERY ms, its height the loudest sample since the last, on a square-root scale so speech
    // fills the row and silence keeps a line. Slots not yet heard are drawn faint, so the row is never empty.
    let analyser = null, samples = null, last = 0;
    const draw = (now) => {
      frame = requestAnimationFrame(draw);
      const ratio = window.devicePixelRatio || 1, w = wave.clientWidth, ht = wave.clientHeight;
      if (wave.width !== Math.round(w * ratio) || wave.height !== Math.round(ht * ratio)) {
        wave.width = Math.round(w * ratio);
        wave.height = Math.round(ht * ratio);
      }
      const slots = Math.max(1, Math.floor((w + GAP) / (BAR + GAP)));
      if (analyser && now - last >= EVERY) {
        last = now;
        analyser.getFloatTimeDomainData(samples);
        let peak = 0;
        for (const v of samples) peak = Math.max(peak, Math.abs(v));
        levels.push(Math.min(1, Math.sqrt(peak) * 1.15));
        if (levels.length > slots) levels.splice(0, levels.length - slots);
      }
      const g = wave.getContext("2d");
      g.setTransform(ratio, 0, 0, ratio, 0, 0);
      g.clearRect(0, 0, w, ht);
      g.fillStyle = getComputedStyle(wave).color;
      const left = w - slots * (BAR + GAP) + GAP;                            // the row ends flush on the right
      for (let i = 0; i < slots; i++) {
        const at = levels.length - slots + i, heard = at >= 0;
        const tall = heard ? Math.max(2, Math.round(levels[at] * ht)) : 2;
        g.globalAlpha = heard ? 1 : 0.25;
        g.fillRect(left + i * (BAR + GAP), Math.round((ht - tall) / 2), BAR, tall);
      }
    };

    document.addEventListener("keydown", esc, true);
    document.body.append(sheet);
    frame = requestAnimationFrame(draw);
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      problem.textContent = window.isSecureContext ? "This browser cannot record."
        : "The microphone needs a secure address: https, or this computer's own (localhost).";
      time.textContent = "";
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
      try {                                                                   // the bars only: recording goes on without them
        audio = new AudioContext();
        analyser = audio.createAnalyser();
        analyser.fftSize = 1024;
        samples = new Float32Array(analyser.fftSize);
        audio.createMediaStreamSource(stream).connect(analyser);
        audio.resume().catch(() => {});
      } catch { analyser = null; }
      const began = Date.now();
      sheet.classList.add("on");
      stop.disabled = false;
      stop.focus();
      const tick = () => {
        const s = Math.floor((Date.now() - began) / 1000);
        time.textContent = `${clock(Math.min(s, most))} of ${clock(most)}`;
        if (s >= most) end(true);
      };
      tick();
      timer = setInterval(tick, 250);
    }, (error) => {
      problem.textContent = error.name === "NotAllowedError"
        ? "The browser was not let use the microphone. Allow it in this site's settings, then try again."
        : `No microphone to record from: ${error.message}`;
      time.textContent = "";
    });
  });
}
