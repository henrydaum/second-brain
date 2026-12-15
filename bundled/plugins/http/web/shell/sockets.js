// Pages' sockets (sb.socket): a live connection both ways between a page and a method of its plugin. A frame has no
// network of its own (its CSP), so the shell opens the WebSocket on its own origin, with the token, and passes the
// messages on both ways (frames.js): text as it came, binary as an ArrayBuffer. The server first checks the methods
// and gives a ticket (POST /api/sockets), and the WebSocket is opened with it; the shell's first message, "open",
// starts the method. What the page sends before the socket is open waits here, in order.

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
    ws.send("open");
    for (const data of waiting) ws.send(data);
    waiting = null;
    sink.open();
  };
  ws.onmessage = (event) => sink.message(event.data);
  ws.onclose = (event) => {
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
      ws.close();
    },
  };
}
