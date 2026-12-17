// The offscreen document of Second Brain's stream extension: it films the tabs the browser plugin asks for as H.264
// video, with the browser's own encoder (WebCodecs). A tab is captured once, at the pixels it is drawn at; each view
// of it (the browser page on one device, the chat's card) has an encoder of its own, at that view's size and pace, so a
// slow phone never slows a computer. The plugin reaches this document over DevTools: it calls sb's methods with
// Runtime.evaluate, and hears what happens through sbOut, a binding it adds as the document appears.
//
//   sb.capture(window, width, height)   film the tab of that window at that many pixels, once its action said
//                                       {t: "stream"}. A tab is filmed again at a new size: its views carry over
//   sb.uncapture(window)                stop filming it
//   sb.view(id, window, width, height, fps)   encode the tab for a view, fitting width by height pixels (never
//                                       larger than the tab is filmed), at most fps a second. Again for a new size
//   sb.unview(id)                       stop
//   sb.key(id)                          the view's next piece is a key frame: it fell behind, or its decoder failed
//
//   {t: "stream", window}               the action on that window's tab got its stream: sb.capture may take it
//   {t: "refused", window, why}         it did not
//   {t: "ended", window}                the tab's filming ended by itself (it closed)
//   {t: "config", id, kind, codec, width, height, description}   what a view's decoder needs, before its first piece
//                                       and whenever its size changes (description: base64, the avcC record)
//   {t: "chunk", id, kind, key, ts, data}   a piece of a view's video: ts in microseconds, data base64
//   {t: "error", id, why}               a view's encoder failed: it is made again for the next frame
//
// kind is "video". The tab's sound would be a kind of its own ("audio"), from the same capture (SOUND).

const SOUND = false;                     // capture the tab's sound too: nothing encodes or plays it yet
const BITS = 0.08;                       // bits a pixel a frame: 5.5 Mb/s for 1280 by 900 at 60 a second
const MOST_BITS = 12_000_000, LEAST_BITS = 200_000;
// H.264 levels: [its number in a codec string, the most macroblocks a frame, the most a second].
const LEVELS = [[0x1f, 3600, 108000], [0x28, 8192, 245760], [0x2a, 8704, 522240], [0x32, 22080, 589824],
                [0x33, 36864, 983040], [0x34, 36864, 2073600]];
const PROFILES = ["6400", "4d00", "42e0"];   // High, Main, Constrained Baseline: the first the encoder takes

const offered = new Map();               // window -> the stream id its action got, not yet captured
const captures = new Map();              // window -> {track, last}: last, the newest frame, for a view that joins
const views = new Map();                 // id -> a view's encoder and its state (view below)
const codecs = new Map();                // "width height fps" -> the codec the encoder takes for it ("" for none)

// DevTools adds sbOut as this document appears; what comes before it waits.
const bound = new Promise((done) => { const look = () => (self.sbOut ? done() : setTimeout(look, 10)); look(); });
const out = (said) => self.sbOut(JSON.stringify(said));

chrome.runtime.onMessage.addListener((m) => {
  if (m.to !== "offscreen") return;
  bound.then(() => {
    if (m.error) return out({ t: "refused", window: m.window, why: m.error });
    offered.set(m.window, m.stream);
    out({ t: "stream", window: m.window });
  });
});

self.sb = {
  async capture(window, width, height) {
    const stream = offered.get(window);
    offered.delete(window);
    if (!stream) throw new Error("that tab has no stream: run the extension's action on it first");
    sb.uncapture(window);
    const media = await navigator.mediaDevices.getUserMedia({
      audio: SOUND ? { mandatory: { chromeMediaSource: "tab", chromeMediaSourceId: stream } } : false,
      // Exactly the tab's size: given room of another shape, the browser letterboxes the tab into it.
      video: { mandatory: { chromeMediaSource: "tab", chromeMediaSourceId: stream, minWidth: width, maxWidth: width,
                            minHeight: height, maxHeight: height, maxFrameRate: 60 } },
    });
    const [track] = media.getVideoTracks();
    track.contentHint = "detail";        // text and edges over motion
    const filming = { track, last: null };
    captures.set(window, filming);
    for (const view of views.values()) if (view.window === window) view.key = true;
    film(window, filming, new MediaStreamTrackProcessor({ track }).readable.getReader());
    const got = track.getSettings();
    return { width: got.width, height: got.height };
  },

  uncapture(window) {
    const filming = captures.get(window);
    if (!filming) return;
    captures.delete(window);
    filming.track.stop();
    if (filming.last) filming.last.close();
    filming.last = null;
  },

  view(id, window, width, height, fps) {
    const view = views.get(id) || { window, encoder: null, size: null, at: -Infinity, due: -Infinity,
                                         key: true, making: false, fails: 0 };
    Object.assign(view, { window, box: [width, height], every: 1e6 / Math.max(1, Math.min(60, fps)) });
    views.set(id, view);
    again(id, view);
  },

  unview(id) {
    const view = views.get(id);
    views.delete(id);
    if (view && view.encoder && view.encoder.state !== "closed") view.encoder.close();
  },

  key(id) {
    const view = views.get(id);
    if (view) again(id, view);
  },
};

// Each frame of a tab, as it comes: kept as the newest, and encoded for its views.
async function film(window, filming, reader) {
  for (;;) {
    let got;
    try {
      got = await reader.read();
    } catch {
      break;
    }
    if (got.done) break;
    if (captures.get(window) !== filming) {   // filmed again at another size, or stopped
      got.value.close();
      break;
    }
    if (filming.last) filming.last.close();
    filming.last = got.value;
    for (const [id, view] of views) if (view.window === window) encode(id, view, filming.last);
  }
  if (captures.get(window) === filming) {
    captures.delete(window);
    if (filming.last) filming.last.close();
    out({ t: "ended", window });
  }
}

// A key frame for a view now, from the tab's newest frame: a still page sends no more until it changes.
function again(id, view) {
  view.key = true;
  const filming = captures.get(view.window);
  if (!filming || !filming.last) return;     // its first frame will be one
  const frame = new VideoFrame(filming.last, { timestamp: Math.max(filming.last.timestamp, view.at + 1) });
  encode(id, view, frame);
  frame.close();
}

function encode(id, view, frame) {
  if (view.making || view.fails > 3) return;
  // Its pace, on a fixed beat: a frame a little early is on time, so the tab's own jitter never costs one (a 4 ms
  // allowance measured right after the last frame dropped one in three at 60 a second).
  if (!view.key && frame.timestamp < view.due - Math.min(view.every / 2, 8000)) return;
  const size = fit(frame.displayWidth, frame.displayHeight, view.box);
  if (!view.encoder || view.size[0] !== size[0] || view.size[1] !== size[1]) {
    view.making = true;
    make(id, view, size).finally(() => { view.making = false; if (views.get(id) === view) again(id, view); });
    return;
  }
  if (view.encoder.encodeQueueSize > 2) return;   // the encoder is behind: this frame is skipped
  view.at = frame.timestamp;
  view.due = frame.timestamp - view.due > view.every ? frame.timestamp + view.every : view.due + view.every;   // or a new beat
  view.encoder.encode(frame, { keyFrame: view.key });
  view.key = false;
}

// An encoder for a view at its size; the first piece it gives is a key frame, after the config.
async function make(id, view, size) {
  const fps = Math.round(1e6 / view.every);
  const codec = await codecFor(size[0], size[1], fps);
  if (views.get(id) !== view) return;
  if (!codec) {
    view.fails = Infinity;
    return out({ t: "error", id, why: `the browser cannot encode ${size[0]} by ${size[1]} as H.264` });
  }
  if (view.encoder && view.encoder.state !== "closed") view.encoder.close();
  const encoder = new VideoEncoder({
    output: (chunk, meta) => sent(id, view, encoder, size, chunk, meta),
    error: (e) => {
      if (view.encoder !== encoder) return;
      view.encoder = null;
      view.fails += 1;
      out({ t: "error", id, why: String((e && e.message) || e) });
    },
  });
  encoder.configure({ ...settings(size[0], size[1], fps), codec });
  view.encoder = encoder;
  view.size = size;
  view.key = true;
}

function sent(id, view, encoder, size, chunk, meta) {
  if (views.get(id) !== view || view.encoder !== encoder) return;
  const config = meta && meta.decoderConfig;
  if (config) {
    out({ t: "config", id, kind: "video", codec: config.codec, width: size[0], height: size[1],
          description: config.description ? base64(config.description) : "" });
  }
  const data = new Uint8Array(chunk.byteLength);
  chunk.copyTo(data);
  view.fails = 0;
  out({ t: "chunk", id, kind: "video", key: chunk.type === "key", ts: chunk.timestamp, data: base64(data) });
}

function settings(width, height, fps) {
  return { width, height, framerate: fps, latencyMode: "realtime", avc: { format: "avc" },
           bitrate: Math.round(Math.max(LEAST_BITS, Math.min(MOST_BITS, width * height * fps * BITS))) };
}

// The codec string for a size and pace: the lowest level that holds it, in the first profile the encoder takes.
// "avc" format, so the decoder is given the avcC record (Safari needs it).
async function codecFor(width, height, fps) {
  const asked = `${width} ${height} ${fps}`;
  if (codecs.has(asked)) return codecs.get(asked);
  const blocks = Math.ceil(width / 16) * Math.ceil(height / 16);
  const level = (LEVELS.find(([, frame, second]) => blocks <= frame && blocks * fps <= second) || LEVELS[LEVELS.length - 1])[0];
  let found = "";
  for (const profile of PROFILES) {
    const codec = `avc1.${profile}${level.toString(16).padStart(2, "0")}`;
    try {
      if ((await VideoEncoder.isConfigSupported({ ...settings(width, height, fps), codec })).supported) {
        found = codec;
        break;
      }
    } catch {
      // not this one
    }
  }
  codecs.set(asked, found);
  return found;
}

// A tab's frame made to fit a view: never larger, and even sides, as H.264 wants.
function fit(width, height, box) {
  const k = Math.min(1, box[0] / width, box[1] / height);
  return [width, height].map((n) => Math.max(2, Math.round((n * k) / 2) * 2));
}

function base64(source) {
  const bytes = source instanceof Uint8Array ? source
    : ArrayBuffer.isView(source) ? new Uint8Array(source.buffer, source.byteOffset, source.byteLength)
    : new Uint8Array(source);
  let text = "";
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
}
