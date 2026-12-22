// The service worker's action grants capture of one specific tab. Keep the media inside
// Chrome. Only the offer and answer cross DevTools and the authenticated page socket.
const streams = new Map();
const peers = new Map();
chrome.runtime.onMessage.addListener((m) => {
  if (m.to === "offscreen") streams.set(m.window, m);
});

const SETTLE = 1000;                     // ms the last frame is repeated after a change, so its detail fills in
const REPEAT = 100;                      // ms between those. At the full rate they queued: a click showed 130 ms later
const IDLE = 1000;                       // ms between repeats after that: the viewer takes 3.5 s of silence for a stall
const SLOW = 35;                         // ms an encoder may take for a frame before frames are spaced out (ease)
const START = 5000;                      // kbit/s tried first: from WebRTC's own 300 a still page never finds its pace
const SOFTWARE = 1440 * 900;             // pixels a codec run on the processor keeps up with

function stopPeer(socket, layout) {
  const key = JSON.stringify([socket, layout]);
  const peer = peers.get(key);
  if (!peer) return;
  peers.delete(key);
  clearTimeout(peer.timer);
  peer.pc.close();
  peer.source.stop();
  peer.steady.stop();
}

// Chrome films a tab only as it changes, and an encoder may hold or skip a frame to keep its pace. With none after it,
// a click's result then stayed unseen for up to 2.4 s. So the last frame is sent again until the picture has settled:
// as a bitmap, since WebRTC takes a copy of the frame itself, with the same capture time, for one it already has.
function steady(source, fps) {
  const out = new MediaStreamTrackGenerator({ kind: "video" });
  const writer = out.writable.getWriter();
  const reader = new MediaStreamTrackProcessor({ track: source, maxBufferSize: 1 }).readable.getReader();
  const pace = { gap: 1000 / fps };      // ms between frames at the least (ease)
  let last = null, changed = 0, sent = 0, later = 0, ended = false;
  const put = () => {
    sent = performance.now();
    clearTimeout(later);
    later = 0;
    const frame = new VideoFrame(last, { timestamp: Math.round(sent * 1000) });
    writer.write(frame).catch(() => frame.close());
  };
  const again = setInterval(() => {
    const now = performance.now();
    if (last && !later && now - sent >= (now - changed < SETTLE ? REPEAT : IDLE)) put();
  }, REPEAT / 4);
  const stop = () => {
    ended = true;
    clearInterval(again);
    clearTimeout(later);
    last?.close();
    last = null;
    reader.cancel().catch(() => {});
    out.stop();
  };
  (async () => {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      const picture = await createImageBitmap(value);
      value.close();
      if (ended) { picture.close(); break; }
      last?.close();
      last = picture;
      changed = performance.now();
      const wait = sent + pace.gap - changed;
      if (wait <= 2) put();
      else later ||= setTimeout(put, wait);
    }
  })().catch(stop);
  return { track: out, pace, stop, wake: () => { changed = performance.now(); } };
}

// H.264 first where this computer has a chip for it. On the processor VP8 fell to 4 frames a second as a page of text
// scrolled, where the chip kept 60 with more pixels (2026-12-22).
async function chipCodecs(width, height, fps, bitrate) {
  const all = RTCRtpSender.getCapabilities("video").codecs, chip = [];
  for (const codec of all.filter((c) => c.mimeType === "video/H264")) {
    const contentType = codec.mimeType + ";" + codec.sdpFmtpLine;
    const can = await navigator.mediaCapabilities.encodingInfo({ type: "webrtc",
      video: { contentType, width, height, framerate: fps, bitrate } }).catch(() => ({}));
    if (can.supported && can.powerEfficient) chip.push(codec);
  }
  return chip.length ? [...chip, ...all.filter((c) => !chip.includes(c))] : null;
}

// How a peer sends: smooth and at full size from a chip, else as many pixels as the processor manages.
async function pace(peer, chip) {
  const { width, height, bitrate } = peer;
  peer.steady.track.contentHint = chip ? "motion" : "detail";
  const params = peer.sender.getParameters();
  params.degradationPreference = "maintain-resolution";
  params.encodings[0].maxBitrate = bitrate;
  params.encodings[0].scaleResolutionDownBy = chip ? 1 : Math.max(1, Math.sqrt(width * height / SOFTWARE));
  await peer.sender.setParameters(params);
}

// An encoder given more than it manages queues it, and a click then shows late. So its time a frame is looked at twice
// a second, and the frames are spaced out until it keeps up, then slowly brought closer again.
async function ease(peer, fps) {
  let was = null;
  while (peer.pc.connectionState !== "closed") {
    await new Promise((r) => setTimeout(r, 500));
    const now = [...(await peer.pc.getStats()).values()].find((s) => s.type === "outbound-rtp");
    const frames = now && was ? now.framesEncoded - was.framesEncoded : 0;
    if (frames > 0) {
      const ms = (now.totalEncodeTime - was.totalEncodeTime) * 1000 / frames, { pace } = peer.steady;
      if (ms > SLOW) pace.gap = Math.min(50, pace.gap * 1.25);
      else if (ms < SLOW * 0.75) pace.gap = Math.max(1000 / fps, pace.gap * 0.97);
    }
    was = now;
  }
}

async function offer(socket, layout, windowId, width, height, fps, bitrate) {
  for (let i = 0; i < 80 && !streams.has(windowId); i++) await new Promise((r) => setTimeout(r, 25));
  const token = streams.get(windowId);
  streams.delete(windowId);
  if (!token?.stream) throw new Error(token?.error || "Tab capture grant timed out");
  const media = await navigator.mediaDevices.getUserMedia({
    audio: false, video: { mandatory: {
      chromeMediaSource: "tab", chromeMediaSourceId: token.stream,
      minWidth: width, maxWidth: width, minHeight: height, maxHeight: height, maxFrameRate: fps,
    } },
  });
  const [source] = media.getVideoTracks();
  const pc = new RTCPeerConnection({ iceServers: [] });
  const stop = () => stopPeer(socket, layout);
  const peer = { pc, source, steady: steady(source, fps), width, height, bitrate, timer: setTimeout(stop, 12000) };
  peers.set(JSON.stringify([socket, layout]), peer);
  source.onended = stop;
  pc.onconnectionstatechange = () => {
    if (pc.connectionState === "connected") {
      clearTimeout(peer.timer);
      peer.steady.wake();                // an encoder needs a few frames before its first comes out
    }
    if (pc.connectionState === "failed") stop();
  };
  peer.sender = pc.addTrack(peer.steady.track);
  const codecs = await chipCodecs(width, height, fps, bitrate);
  if (codecs) pc.getTransceivers()[0].setCodecPreferences(codecs);
  await pace(peer, Boolean(codecs));
  await pc.setLocalDescription(await pc.createOffer());
  if (pc.iceGatheringState !== "complete") await new Promise((resolve) => {
    pc.onicecandidate = (e) => { if (!e.candidate) resolve(); };
    setTimeout(resolve, 1200);
  });
  peer.chip = Boolean(codecs);
  ease(peer, fps).catch(() => {});
  return pc.localDescription.sdp;
}

async function answer(socket, layout, sdp) {
  const peer = peers.get(JSON.stringify([socket, layout]));
  if (!peer) return;
  try {
    await peer.pc.setRemoteDescription({ type: "answer", sdp: sdp.replace(/^a=fmtp:\d+ .*level-asymmetry.*$/gm,
      (line) => `${line};x-google-start-bitrate=${START}`) });
    // A viewer without H.264 answers with another codec, which the processor then runs.
    if (peer.chip && peer.sender.getParameters().codecs[0]?.mimeType !== "video/H264") await pace(peer, false);
  } catch {
    stopPeer(socket, layout);
  }
}
