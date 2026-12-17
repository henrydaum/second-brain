// Pages' sockets (sb.socket): a live connection both ways between a page and a method of its plugin. A frame has no
// network of its own (its CSP), so the shell opens the WebSocket on its own origin, with the token, and passes the
// messages on both ways (frames.js): text as it came, binary as an ArrayBuffer. The server first checks the methods
// and gives a ticket (POST /api/sockets), and the WebSocket is opened with it, which starts the method. What the page
// sends before the socket is open waits here, in order.

import { receive } from "./tab-video.js";
import { openSocket, token } from "./api.js";

// Open one: resolves to {send(data), close()} once the ticket is given, or rejects as a call does. The sink hears
// open(), message(data) and, once, closed({code, reason}).
export async function open(plugin, method, args, receiver, sink) {
  const { ticket } = await openSocket(plugin, method, args, receiver);
  const url = new URL(`/api/sockets/${encodeURIComponent(ticket)}`, location.href);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  if (token()) url.searchParams.set("token", token());
  const ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";
  let waiting = [];
  let over = false;
  ws.onopen = () => {
    for (const data of waiting) ws.send(data);
    waiting = null;
    sink.open();
  };
  let stopVideo;
  ws.onmessage = ({ data }) => {
    if (plugin === "browser" && method === "watch" && receiver === "watch_said" && typeof data === "string") {
      const m = JSON.parse(data);
      if (m.t === "media") {
        stopVideo?.();
        stopVideo = null;
        const layout = m.layout;
        const send = (more) => {
          if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ t: "media", layout, ...more }));
        };
        const draw = (bitmap) => sink.message({ t: "video", layout, bitmap });
        if (m.offer && window.RTCPeerConnection && HTMLVideoElement.prototype.requestVideoFrameCallback) {
          try {
            stopVideo = receive(m.offer, send, draw);
            return;
          } catch { /* The viewer may disable WebRTC. */ }
        }
        if (m.offer) send({ stop: true });
        draw(null);
        return;
      }
    }
    sink.message(data);
  };
  ws.onclose = (event) => {
    stopVideo?.();
    if (over) return;
    over = true;
    sink.closed({ code: event.code, reason: event.reason });
  };
  return {
    send(data) {
      if (over) return;
      if (waiting) waiting.push(data);
      else ws.send(data);
    },
    close() {                          // the page's own close: it is not told back
      over = true;
      stopVideo?.();
      ws.close();
    },
  };
}
