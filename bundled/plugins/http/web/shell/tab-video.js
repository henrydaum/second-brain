// The browser page stays in its network-free frame. Only the shell receives the remote
// video, from an offer on browser.watch. No audio, device access or input channel.
export function receive(offer, send, draw) {
  const pc = new RTCPeerConnection({ iceServers: [] });
  const video = document.createElement("video");
  video.muted = video.playsInline = true;
  let ended = false, playing = false;
  let timer = setTimeout(fail, 5500);

  function close() {
    ended = true;
    clearTimeout(timer);
    pc.close();
    video.srcObject = null;
  }
  function fail() {
    if (ended) return;
    close();
    send({ stop: true });
    draw(null);
  }
  async function frame() {
    if (ended) return;
    try {
      const bitmap = await createImageBitmap(video);
      if (ended) return bitmap.close();
      if (!playing) {
        playing = true;
        clearTimeout(timer);
      }
      draw(bitmap);
      video.requestVideoFrameCallback(frame);
    } catch { fail(); }
  }
  pc.ontrack = (e) => {
    e.receiver.jitterBufferTarget = 0;   // the least the connection needs: a click's result shows sooner
    video.srcObject = new MediaStream([e.track]);
    e.track.onended = fail;
    video.requestVideoFrameCallback(frame);
    video.play().catch(fail);
  };
  pc.onconnectionstatechange = () => {
    if (pc.connectionState === "failed") fail();
  };
  async function start() {
    await pc.setRemoteDescription({ type: "offer", sdp: offer });
    await pc.setLocalDescription(await pc.createAnswer());
    if (pc.iceGatheringState !== "complete") await new Promise((resolve) => {
      pc.onicecandidate = (e) => { if (!e.candidate) resolve(); };
      setTimeout(resolve, 1200);
    });
    if (!ended) send({ answer: pc.localDescription.sdp });
  }
  start().catch(fail);
  return close;
}
