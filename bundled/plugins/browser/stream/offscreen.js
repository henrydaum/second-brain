// The service worker's action grants capture of one specific tab. Keep the media inside
// Chrome. Only the offer and answer cross DevTools and the authenticated page socket.
const streams = new Map();
const peers = new Map();
chrome.runtime.onMessage.addListener((m) => {
  if (m.to === "offscreen") streams.set(m.window, m);
});

function stopPeer(socket, layout) {
  const peer = peers.get(JSON.stringify([socket, layout]));
  if (!peer || peer.layout !== layout) return;
  peers.delete(JSON.stringify([socket, layout]));
  clearTimeout(peer.timer);
  peer.pc.close();
  peer.track.stop();
}

async function offer(socket, layout, windowId, width, height, fps, maxWidth, maxHeight, bitrate) {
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
  const [track] = media.getVideoTracks();
  track.contentHint = "detail";
  const pc = new RTCPeerConnection({ iceServers: [] });
  const stop = () => stopPeer(socket, layout);
  const peer = { pc, track, layout, timer: setTimeout(stop, 12000) };
  peers.set(JSON.stringify([socket, layout]), peer);
  track.onended = stop;
  pc.onconnectionstatechange = () => {
    if (pc.connectionState === "connected") clearTimeout(peer.timer);
    if (pc.connectionState === "failed") stop();
  };
  const sender = pc.addTrack(track);
  const params = sender.getParameters();
  params.degradationPreference = "maintain-resolution";
  params.encodings[0].maxBitrate = bitrate;
  params.encodings[0].scaleResolutionDownBy = Math.max(1, width / maxWidth, height / maxHeight);
  await sender.setParameters(params);
  await pc.setLocalDescription(await pc.createOffer());
  if (pc.iceGatheringState !== "complete") await new Promise((resolve) => {
    pc.onicecandidate = (e) => { if (!e.candidate) resolve(); };
    setTimeout(resolve, 1200);
  });
  return pc.localDescription.sdp;
}

function answer(socket, layout, sdp) {
  const peer = peers.get(JSON.stringify([socket, layout]));
  if (peer?.layout === layout) {
    peer.pc.setRemoteDescription({ type: "answer", sdp }).catch(() => stopPeer(socket, layout));
  }
}
