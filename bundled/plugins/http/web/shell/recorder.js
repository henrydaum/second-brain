// The shell's recorder, for sb.record: a page's frame has no origin of its own, so the browser never gives it the
// microphone ("Invalid security origin", measured 2026-12-21 in Chrome, whatever the frame's allow attribute says).
// The shell records instead, in a small rounded bar of its own (Round: a live waveform is more than Python made),
// until the person stops it, cancels it (or presses Escape), or the most seconds the page asked for pass. The bar
// says which page is listening when pointed at, and the browser shows its own microphone mark; the browser asks the
// person once for the site's microphone.
// The page may name a box of its own for the bar to cover (the composer's row of buttons, so it reads as the composer
// listening); otherwise the bar sits low in the middle of the window. What the microphone hears is drawn as a row of
// bars, newest on the right, so the person sees it is working.
// A recording may start held: the page saw a press on its button and steers it from there (steer), since only the
// page sees the finger or the mouse. Held, the bar has no buttons, and once up it stands for the button it covers:
// let go on it and what was said is kept (sent), let go anywhere off it and it is dropped. "at" says where the
// pointer is now; the bar says "Release to send" or "Release to cancel" by it, once "hold" says the press is long
// enough. Before that it shows neither ("pending"); "tap" says it was a click after all, and the bar's own Cancel
// and Stop end it, as a recording never held. "release" ends a hold (kept on the bar, dropped off it), "cancel"
// drops it. A bar not over the page's box (none was given, or the window was resized) has no place to judge by, so
// there the pointer is off once it is AWAY px from where it was pressed. Held, the bar lets the pointer through to
// the page's button under it, which goes on seeing the press; one let go over the shell instead (off the page) is
// dropped. Recording starts at the press either way, so the first words are not lost while it is decided.
// record(title, most, over, held, owner) -> a File (webm, m4a or ogg: what this browser records), or null when
// cancelled. over: {left, top, width, height} in the shell's window, or null. owner: who may steer it.
// permission() and allow(): the browser's permission itself, for Home's Microphone row, so it can be given
// ahead of the first recording, and given again after a no.
// steer(owner, state, at) -> whether there was a held recording of that owner's to steer. at: {x, y} in the window.

import { h } from "./dom.js";
import { icons } from "/kit/v1/icons.js";

const TYPES = [["audio/webm;codecs=opus", "webm"], ["audio/mp4", "m4a"], ["audio/ogg;codecs=opus", "ogg"], ["audio/webm", "webm"]];
const BAR = 3, GAP = 2, EVERY = 50;                 // a bar's width and the gap after it (css px); a new bar each 50 ms
const WARN = 30;                                    // in the last 30 seconds, the time says how long is left
const AWAY = 56;                                    // px from the press, for a bar not over the page's box
const NARROWEST = 224;                              // a box to cover narrower than this (px) is not used
// Asked for, not required: a browser leaves out what it cannot do. Echo cancellation and noise suppression are on
// by default anyway; voice isolation is a platform's own voice filter, where the browser has one.
const VOICE = { echoCancellation: true, noiseSuppression: true, autoGainControl: true, voiceIsolation: true };

// The browser's permission for the microphone: {state, watch}. state is "granted", "denied", "prompt" (it will ask; also
// for a browser that does not say), "insecure" (no https), or "none" (it cannot record). watch(fn) hears it change, and
// gives a function that stops.
export async function permission() {
  const still = () => () => {};
  if (!navigator.mediaDevices || !window.MediaRecorder) return { state: window.isSecureContext ? "none" : "insecure", watch: still };
  try {
    const status = await navigator.permissions.query({ name: "microphone" });
    return { state: status.state, watch: (fn) => {
      status.addEventListener("change", fn);
      return () => status.removeEventListener("change", fn);
    } };
  } catch {
    return { state: "prompt", watch: still };
  }
}

// Sound on an iPhone or iPad. Left to itself, Safari plays what a page makes with Web Audio as background sound, which
// Silent Mode mutes without a word; "playback" is heard whatever the switch says. Only the shell can say so: Safari
// ignores it from a frame that may not use the microphone, which is every page's. Safari also refuses the microphone
// while it is said, so it is taken back for as long as anything here listens. Other browsers have no audioSession.
let listening = 0;                                  // microphones asked for or open
function sound() {
  if (navigator.audioSession) navigator.audioSession.type = listening ? "auto" : "playback";
}
sound();

// The microphone: every stream listen() gives is let go of exactly once, with letGo().
async function listen() {
  listening++;
  sound();
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: VOICE });
  } catch (error) {
    listening--;
    sound();
    throw error;
  }
}

function letGo(stream) {
  stream.getTracks().forEach((t) => t.stop());
  listening--;
  sound();
}

// Ask the person for the microphone, and let go of it at once. Rejects with the browser's error. Once it was denied,
// Safari (iOS too) asks again when this comes straight from a tap (asksAgain); the others refuse without asking, until
// the person changes the site's setting. (Chrome's own button for this, <usermedia>, wants the camera as well, whatever
// its constraints: tried in Chrome 159.)
export const asksAgain = "GestureEvent" in window;          // Safari's engine only
export async function allow() {
  letGo(await listen());
}

const clock = (s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  for (const [k, v] of Object.entries({ viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": 2,
    "stroke-linecap": "round", "stroke-linejoin": "round", class: "sb-icon", "aria-hidden": "true" })) svg.setAttribute(k, v);
  for (const part of icons[name]) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", Array.isArray(part) ? "circle" : "path");
    if (Array.isArray(part)) { el.setAttribute("cx", part[1]); el.setAttribute("cy", part[2]); el.setAttribute("r", part[3]); }
    else el.setAttribute("d", part);
    svg.append(el);
  }
  return svg;
}

// Where the bar goes: over the page's box, a little larger, kept inside the window; else (and once the window is
// resized, when the box may have moved) low in the middle.
function place(bar, over) {
  if (!over || over.width < NARROWEST) return;
  const pad = 4, w = Math.min(over.width + 2 * pad, innerWidth - 16);
  const left = Math.min(Math.max(8, over.left - pad), innerWidth - 8 - w);
  const bottom = Math.min(Math.max(8, innerHeight - (over.top + over.height) - pad), innerHeight - 64);
  Object.assign(bar.style, { left: `${left}px`, bottom: `${bottom}px`, width: `${w}px`, translate: "none" });
  bar.classList.add("placed");
}

let live = null;                                    // the recording now: {owner, steer}

export function steer(owner, state, at) {
  if (!live || live.owner !== owner) return false;
  live.steer(state, at);
  return true;
}

const LABELS = { pending: "", hold: "Release to send", away: "Release to cancel" };

export function record(title, most, over, held = false, owner = null) {
  return new Promise((resolve) => {
    let stream = null, recorder = null, timer = 0, frame = 0, audio = null, keep = false, mode = held ? "pending" : "tap";
    const levels = [];
    const wave = h("canvas", { "aria-hidden": "true" });
    const note = h("span", { class: "rec-note", role: "status" }, "Waiting for the microphone");
    const time = h("span", { class: "rec-time" });
    const done = h("button", { type: "button", class: "rec-btn rec-done", disabled: true, "aria-label": "Stop and use it",
      title: "Stop and use it", onclick: () => end(true) }, icon("check"));
    const label = h("span", { class: "rec-label", "aria-live": "polite" });
    const bar = h("div", { class: "recorder", "data-look": "round", role: "dialog", "aria-label": `Recording for ${title}`,
      title: `Recording for ${title}` },
      h("button", { type: "button", class: "rec-btn", "aria-label": "Cancel", title: "Cancel (Escape)", onclick: () => end(false) }, icon("x")),
      h("span", { class: "rec-dot", "aria-hidden": "true" }),
      h("div", { class: "rec-wave" }, wave, note), time, label, done);
    const show = (to) => {
      mode = to;
      bar.dataset.mode = to;
      label.textContent = LABELS[to] || "";
      if (to === "tap" && recorder) { done.disabled = false; done.focus(); }
    };
    show(mode);
    let start = null, off = false;                                  // where it was pressed; whether the pointer is off the bar
    const judge = (at) => {
      if (!start) start = at;
      if (!bar.classList.contains("placed")) return Math.hypot(at.x - start.x, at.y - start.y) > AWAY;
      const r = bar.getBoundingClientRect();
      return at.x < r.left || at.x > r.right || at.y < r.top || at.y > r.bottom;
    };
    const me = { owner, steer: (state, at) => {
      if (state === "at" && at) {
        off = judge(at);
        if (mode === "hold" || mode === "away") show(off ? "away" : "hold");
      } else if (state === "hold") show(off ? "away" : "hold");
      else if (state === "tap") { if (off) end(false); else show("tap"); }
      else if (state === "release") end(!off);
      else if (state === "cancel") end(false);
    } };
    live = me;
    const say = (text) => { note.textContent = text; bar.classList.toggle("noted", Boolean(text)); };
    const esc = (e) => { if (e.key === "Escape") { e.preventDefault(); end(false); } };
    const lost = () => { if (mode !== "tap") end(false); };        // held, and let go over the shell, off the page: dropped
    const moved = () => { bar.removeAttribute("style"); bar.classList.remove("placed"); };   // the box may be elsewhere now
    const finish = (value) => {
      clearInterval(timer);
      cancelAnimationFrame(frame);
      document.removeEventListener("keydown", esc, true);
      document.removeEventListener("pointerup", lost, true);
      removeEventListener("resize", moved);
      if (live === me) live = null;
      if (stream) letGo(stream);
      stream = null;                                                        // finish may come twice (Escape, then onstop)
      if (audio) audio.close().catch(() => {});
      bar.remove();
      resolve(value);
    };
    const end = (kept) => {
      keep = kept;
      if (recorder && recorder.state !== "inactive") recorder.stop();      // its onstop finishes
      else finish(null);
    };

    // The bars: one per EVERY ms, its height the loudest sample since the last, on a square-root scale so speech
    // fills the row and silence keeps a dot. Slots not yet heard are faint dots, so the row is never empty.
    let analyser = null, samples = null, last = 0;
    const draw = (now) => {
      frame = requestAnimationFrame(draw);
      const ratio = window.devicePixelRatio || 1, w = wave.clientWidth, ht = wave.clientHeight;
      if (!w || !ht) return;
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
        const tall = heard ? Math.max(BAR, Math.round(levels[at] * ht)) : BAR;
        g.globalAlpha = heard ? 1 : 0.22;
        g.beginPath();
        if (g.roundRect) g.roundRect(left + i * (BAR + GAP), Math.round((ht - tall) / 2), BAR, tall, BAR / 2);
        else g.rect(left + i * (BAR + GAP), Math.round((ht - tall) / 2), BAR, tall);
        g.fill();
      }
    };

    document.addEventListener("keydown", esc, true);
    if (held) document.addEventListener("pointerup", lost, true);
    addEventListener("resize", moved);
    place(bar, over);
    document.body.append(bar);
    bar.classList.add("noted");
    frame = requestAnimationFrame(draw);
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      say(window.isSecureContext ? "This browser cannot record."
        : "The microphone needs a secure address: https, or this computer's own (localhost).");
      return;
    }
    listen().then((got) => {
      stream = got;
      if (!bar.isConnected) { finish(null); return; }                       // cancelled while the browser asked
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
      say("");
      bar.classList.add("on");
      if (mode === "tap") { done.disabled = false; done.focus(); }
      const tick = () => {
        const s = Math.min(Math.floor((Date.now() - began) / 1000), most);
        time.textContent = most - s <= WARN ? `${clock(most - s)} left` : clock(s);
        time.classList.toggle("warn", most - s <= WARN);
        if (s >= most) end(true);
      };
      tick();
      timer = setInterval(tick, 250);
    }, (error) => {
      say(error.name === "NotAllowedError"
        ? "The microphone is not allowed on this device. Allow it in the Microphone row on Home, then try again."
        : `No microphone to record from: ${error.message}`);
    });
  });
}
