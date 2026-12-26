// sb: a page's one way out of its frame (docs/HTTP.md, §4). The shell puts this script first in every
// page, so window.sb is there before the page's own scripts run. Messages to the shell are JSON-RPC 2.0, with
// MCP Apps' method names where they mean the same thing.
//
//   await sb.ready()             what the shell says about this page: {url: {path, search}, theme, platform, ...}
//   await sb.call(name, args)    a method of this page's own plugin marked kind="page"; the value it returns.
//                                A failure rejects with an Error carrying .code and .status. A call may wait while
//                                the person answers a question.
//   for await (const item of sb.stream(name, args))   a method of this page's plugin that yields (kind="page"),
//                                item by item as it makes them. Leaving the loop early (break, return) stops it. It
//                                ends with an Error as a call fails; code "interrupted" if this device lost touch
//                                and items were lost: open it again (and read again what the page shows)
//   const s = sb.socket(name, args, receiver)   a live connection both ways with this page's plugin: what the method
//                                name (kind="page", one that yields; it is also given socket=, an id of this
//                                connection) yields comes to s.on("message", fn) as it is made, bytes as an ArrayBuffer
//                                and anything else as JSON. s.send(value) sends JSON (or an ArrayBuffer, as bytes) to
//                                the method receiver (kind="page", one that does not yield), called with args,
//                                socket= and message=, one message at a time and in order. What is sent before
//                                s.on("open") waits for it. s.on("close", fn) once it ends, fn({error, code}) if it
//                                failed; s.close() ends it (not told back). Each message is sent at once: for
//                                pictures, have the page say what it has drawn, and send no more ahead of it
//   sb.go(search, {replace})     this page's own address: the query string after its path ("?c=5"; "" for none), so a
//                                reload, back and forward, and a copied link come back to what it shows. A new entry
//                                in the history, or replace: true for none. The page is not reloaded; sb.ready().url
//                                .search gives the address it was opened at
//   sb.on("address", fn)         fn({search}) when back or forward (or a link to this page) changes its address. A
//                                page that listens is told and keeps running; one that does not is loaded again at the
//                                new address
//   sb.crumbs([label | {label, search}])   this page's own levels in the bar's breadcrumbs, after its title (Home >
//                                page > ...); the last is where the person is. One with a search ("?c=5")
//                                is a link to this page at that address, as sb.go. sb.crumbs([]) for none
//   await sb.url(name, args)     an address for the bytes a method of this page's plugin (kind="page") returns, for
//                                <img>, <video>, <audio>, <iframe> or a download link: the method is called when the
//                                browser reads it. It returns bytes, or {data: bytes, type: "image/png", size, save_as}; one
//                                that also takes offset and length is asked for a window at a time (video seeking, a
//                                big file). The same name and args give the same address while it lasts (an hour
//                                since it was last read); a file changed since is read again when the page asks again
//   sb.open(url)                 "/plugin/page" goes there in the shell; an outside address opens in a new tab
//   await sb.panel("/plugin/page")   that page as a popup over this one (any plugin's: it calls its own plugin);
//                                resolves when the person closes it, with {ready}: the ms until its page was ready,
//                                or null when its frame was kept from an earlier opening (then it opens at once)
//                                A page whose index.html says <meta name="sb-popup" content="large"> fills most
//                                of the screen as a popup (a browser, a map)
//   sb.close()                   in a popup: close it
//   await sb.pick(kind, start)   the person chooses a "file" or "folder" on this computer in the shell's picker;
//                                its path, or null. /kit/v1/form.js uses it for a path field.
//   await sb.record({most, over}) the shell records the microphone for this page (a frame may not), in a bar that
//                                says so, until the person stops it or most seconds pass (300 unless said, 600 at
//                                most): a File (webm, m4a or ogg, as the browser records), or null if they cancelled.
//                                over: an element of the page for the bar to cover (a row of buttons), or it sits
//                                low in the middle of the window. held: the page saw a press on its button and
//                                steers the recording with sb.recording until the press ends (below)
//   sb.recording(state, at)      steer a held sb.record, as the press goes: "at" with {x, y} (the pointer is here
//                                now: let go on the bar sends, off it cancels), "hold" (held long enough: the bar
//                                says which), "tap" (it was a click: the bar's own Stop ends it), then "release"
//                                (kept on the bar, dropped off it) or "cancel"
//   sb.keep(key, value)          keep a value for this page on this device (a draft, a choice); sb.keep(key) reads
//                                it back, once sb.ready() has resolved. sb.keep(key, undefined) forgets it.
//   sb.on("changed", fn)         fn({reason}) when what this page shows may have changed: read it again.
//                                reason "used": someone used this page's plugin (another tab or device, the agent,
//                                a reload of the plugin); "resync": the shell lost touch for a while and caught up;
//                                "shown": this popup, kept while it was closed, was opened again.
//                                A page's own calls are not told back, except what they wrote. Returns a function
//                                that stops it.
//   sb.on("seen", fn)           fn({seen}) when this page goes out of sight (another page, a closed popup: it stays
//                                loaded) or comes back. A page that streams or animates pauses while unseen. Its
//                                sound needs nothing: it stops and comes back by itself (below, "Sound").
//   sb.on("scheme", fn)          fn({scheme, theme}) when the person picks light, dark or the system's on Home (scheme:
//                                "system", "light" or "dark"; theme: the one in use, "light" or "dark"). The kit's
//                                colours follow by themselves; a page that draws its own (a canvas) listens.
//
// An error the page's script throws (and does not catch) is reported to the shell, which says so and writes it to
// Second Brain's log, where the agent that wrote the page can read it.
//
// Links: <a href="/plugin/page"> goes there in the shell, like sb.open; "#part" scrolls to it in the page, "?c=5" is
// this page at that address (sb.go), and a relative one ("../other") is another page of this plugin. None of them
// takes the frame off the page (its <base> is its folder of files, not its address).
(function () {
  "use strict";
  // WebRTC reaches servers no Content-Security-Policy names: taken away, so a careless page has no way out but sb.
  // (A determined one can still leak what its own plugin gives it: docs/HTTP.md, "How a page is boxed".)
  ["RTCPeerConnection", "webkitRTCPeerConnection", "RTCDataChannel"].forEach(function (name) {
    try {
      delete window[name];
    } catch (e) { /* not there */ }
  });
  var pending = new Map();
  var next = 0;
  var kept = {};
  var listeners = {};
  var reported = 0;
  var flows = {};                     // a stream's name -> {items, waiter, done, error}
  var streamed = 0;
  var sockets = {};                   // a socket's name -> {s, fire, end}
  var socketed = 0;

  // Light or dark, as the person chose on Home: <html data-scheme>, which the kit's tokens follow ("system" sets
  // none). Given with this script, then told whenever it changes (below).
  function setScheme(choice) {
    if (choice === "light" || choice === "dark") document.documentElement.dataset.scheme = choice;
    else delete document.documentElement.dataset.scheme;
  }
  if (document.currentScript) setScheme(document.currentScript.dataset.scheme);

  function failure(e) {
    var error = new Error((e && e.message) || "the call failed");
    error.code = (e && (e.code || (e.data && e.data.code))) || "error";
    error.status = (e && e.data && e.data.status) || 0;
    return error;
  }

  // Hand the reader what it waits for, if there is something to hand.
  function wake(flow) {
    if (!flow.waiter) return;
    var waiter = flow.waiter;
    if (flow.items.length) {
      flow.waiter = null;
      waiter.resolve({ value: flow.items.shift(), done: false });
    } else if (flow.done) {
      flow.waiter = null;
      if (flow.error) waiter.reject(flow.error);
      else waiter.resolve({ value: undefined, done: true });
      flow.error = null;
    }
  }

  function stream(name, args) {
    var id = "s" + (++streamed);
    var flow = { items: [], waiter: null, done: false, error: null };
    flows[id] = flow;
    request("sb/stream", { name: String(name), arguments: args || {}, stream: id }).catch(function (error) {
      if (!flows[id]) return;
      delete flows[id];
      flow.done = true;
      flow.error = error;
      wake(flow);
    });
    var iterator = {
      next: function () {
        if (flow.items.length) return Promise.resolve({ value: flow.items.shift(), done: false });
        if (flow.done) {
          var error = flow.error;
          flow.error = null;
          return error ? Promise.reject(error) : Promise.resolve({ value: undefined, done: true });
        }
        return new Promise(function (resolve, reject) { flow.waiter = { resolve: resolve, reject: reject }; });
      },
      return: function () {
        if (flows[id]) {
          delete flows[id];
          tell("sb/stream-close", { stream: id });
        }
        flow.done = true;
        flow.items = [];
        wake(flow);
        return Promise.resolve({ value: undefined, done: true });
      },
    };
    iterator[Symbol.asyncIterator] = function () { return iterator; };
    return iterator;
  }

  function socket(name, args, receiver) {
    var id = "w" + (++socketed);
    var fns = { open: [], message: [], close: [] };
    var s = {
      open: false,
      closed: false,
      on: function (kind, fn) {
        if (fns[kind]) fns[kind].push(fn);
        return s;
      },
      send: function (value) {
        if (s.closed) return false;
        tell("sb/socket-send", { socket: id, data: value instanceof ArrayBuffer ? value : JSON.stringify(value === undefined ? null : value) });
        return true;
      },
      close: function () {
        if (s.closed) return;
        s.closed = true;
        s.open = false;
        delete sockets[id];
        tell("sb/socket-close", { socket: id });
      },
    };
    function fire(kind, value) {
      fns[kind].slice().forEach(function (fn) {
        try {
          fn(value);
        } catch (error) {
          setTimeout(function () { throw error; });     // the page's own error: reported as one
        }
      });
    }
    sockets[id] = { s: s, fire: fire, end: null };
    request("sb/socket", { name: String(name), arguments: args || {}, receiver: String(receiver || ""), socket: id })
      .catch(function (error) { finish(id, { error: error.message, code: error.code }); });
    return s;
  }

  function finish(id, why) {
    var w = sockets[id];
    if (!w) return;
    delete sockets[id];
    w.s.closed = true;
    w.s.open = false;
    w.fire("close", why);
  }

  function heardSocket(method, params) {
    var w = sockets[params.socket];
    if (!w) return;
    if (method === "sb/socket-open") {
      w.s.open = true;
      return w.fire("open", {});
    }
    if (method === "sb/socket-closed") {
      var end = w.end || {};
      return finish(params.socket, end.error ? { error: end.error, code: end.code || "error" } : {});
    }
    var data = params.data;
    if (typeof data === "string") {
      try {
        data = JSON.parse(data);
      } catch (e) {
        return;
      }
      if (data && typeof data === "object" && !Array.isArray(data) && Object.prototype.hasOwnProperty.call(data, "sb/end")) {
        w.end = data["sb/end"] || {};               // why it ended, before it closes
        return;
      }
    }
    w.fire("message", data);
  }

  // Sound: a page is heard only while it is on screen (it stays loaded after the person leaves it). Out of sight, what
  // an <audio> or <video> plays is paused, and goes on when the page is back; one started meanwhile is refused, as a
  // browser refuses sound nobody asked for. What the page makes with Web Audio goes through a gate of ours before the
  // speakers, shut meanwhile: not suspended, since the page's timers run on, and all they had started against a stopped
  // clock would sound at once when it is back. Speech is ended.
  var seen = true;
  var players = new Set();            // the elements playing, as far as we know (new Audio() is in no document)
  var paused = new Map();             // those paused by us -> what to call once they play again
  var gates = new Map();              // an AudioContext -> its gate
  var play = HTMLMediaElement.prototype.play, pause = HTMLMediaElement.prototype.pause;
  HTMLMediaElement.prototype.play = function () {
    var el = this;
    if (!seen) return Promise.reject(new DOMException("this page is out of sight, so it plays nothing", "NotAllowedError"));
    players.forEach(function (p) { if (p.paused) players.delete(p); });
    players.add(el);
    return play.call(el).catch(function (error) {
      if (!paused.has(el)) throw error;
      return new Promise(function (resolve) { paused.set(el, resolve); });     // paused by us before it began
    });
  };
  HTMLMediaElement.prototype.pause = function () {
    paused.delete(this);              // the page wants it paused: it stays so
    return pause.call(this);
  };
  addEventListener("play", function (event) {      // by its own controls, or autoplay
    if (seen) players.add(event.target);
    else pause.call(event.target);
  }, true);
  if (window.AudioContext) {
    var connect = AudioNode.prototype.connect, disconnect = AudioNode.prototype.disconnect;
    AudioNode.prototype.connect = function (to) {
      var ctx = this.context;
      if (!(to instanceof AudioDestinationNode) || to !== ctx.destination || !(ctx instanceof AudioContext)) return connect.apply(this, arguments);
      if (!gates.has(ctx)) {
        gates.forEach(function (g, c) { if (c.state === "closed") gates.delete(c); });
        var gate = ctx.createGain();
        gate.gain.value = seen ? 1 : 0;
        connect.call(gate, to);
        gates.set(ctx, gate);
      }
      connect.call(this, gates.get(ctx), arguments[1] || 0);
      return to;
    };
    AudioNode.prototype.disconnect = function (from) {
      var args = Array.prototype.slice.call(arguments);
      if (from instanceof AudioDestinationNode && gates.has(this.context)) args[0] = gates.get(this.context);
      return disconnect.apply(this, args);
    };
  }
  function hear(now) {
    if (now === seen) return;
    seen = now;
    gates.forEach(function (gate, ctx) {                  // in a few ms, not at once: a cut clicks
      if (ctx.state !== "closed") gate.gain.setTargetAtTime(now ? 1 : 0, ctx.currentTime, 0.01);
    });
    if (now) {
      var back = Array.from(paused);
      paused.clear();
      back.forEach(function (one) { one[0].play().then(one[1], function () {}); });
    } else {
      players.forEach(function (el) {
        if (el.paused) return;
        paused.set(el, function () {});
        pause.call(el);
      });
      players.clear();
      if (window.speechSynthesis && speechSynthesis.speaking) speechSynthesis.cancel();
    }
  }

  function tell(method, params) {
    parent.postMessage({ jsonrpc: "2.0", method: method, params: params }, "*");
  }

  function request(method, params) {
    return new Promise(function (resolve, reject) {
      var id = ++next;
      pending.set(id, { resolve: resolve, reject: reject });
      parent.postMessage({ jsonrpc: "2.0", id: id, method: method, params: params || {} }, "*");
    });
  }

  addEventListener("message", function (event) {
    var msg = event.data;
    if (event.source !== parent || !msg || msg.jsonrpc !== "2.0") return;
    if (msg.method === "sb/ping") return parent.postMessage({ type: "sb/alive" }, "*");   // the shell asks: still running?
    if ((msg.method === "sb/stream-items" || msg.method === "sb/stream-end") && msg.params && flows[msg.params.stream]) {
      var flow = flows[msg.params.stream];
      if (msg.method === "sb/stream-items") {
        flow.items.push.apply(flow.items, msg.params.items || []);
      } else {
        delete flows[msg.params.stream];
        flow.done = true;
        if (msg.params.error) flow.error = failure(msg.params.error);
      }
      wake(flow);
      return;
    }
    if (typeof msg.method === "string" && msg.method.indexOf("sb/socket-") === 0 && msg.params) return heardSocket(msg.method, msg.params);
    if (msg.method === "sb/event" && msg.params && msg.params.type === "scheme") setScheme(msg.params.scheme);
    if (msg.method === "sb/event" && msg.params && msg.params.type === "seen") hear(Boolean(msg.params.seen));
    if (msg.method === "sb/event" && msg.params && listeners[msg.params.type]) {
      listeners[msg.params.type].slice().forEach(function (fn) {
        try {
          fn(msg.params);
        } catch (error) {
          setTimeout(function () { throw error; });     // the page's own error: reported as one
        }
      });
      return;
    }
    if (!pending.has(msg.id)) return;
    var waiting = pending.get(msg.id);
    pending.delete(msg.id);
    if (!msg.error) return waiting.resolve(msg.result);
    var error = new Error(msg.error.message || "the call failed");
    error.code = (msg.error.data && msg.error.data.code) || "error";
    error.status = (msg.error.data && msg.error.data.status) || 0;
    waiting.reject(error);
  });

  // The person came back to this page from another window (where they may have edited it): the shell looks again.
  addEventListener("focus", function () {
    tell("sb/focus", {});
  });
  // Escape closes a popup, and Ctrl+K (Cmd+K on a Mac) opens the command bar, as they would if the shell had the
  // keyboard. A page that takes either key for itself (preventDefault) keeps it.
  var mac = /Mac|iPhone|iPad/.test(navigator.platform);
  addEventListener("keydown", function (event) {
    if (event.defaultPrevented) return;
    if (event.key === "Escape") tell("sb/key", { key: "Escape" });
    if (event.key && event.key.toLowerCase() === "k" && (mac ? event.metaKey : event.ctrlKey) && !event.altKey && !event.shiftKey) {
      event.preventDefault();
      tell("sb/key", { key: "command-bar" });
    }
  });
  // The page's own errors, the first few.
  function report(message) {
    if (++reported <= 5) tell("sb/error", { message: String(message).slice(0, 500) });
  }
  addEventListener("error", function (event) {
    if (event.message) report(event.message + (event.lineno ? " (" + (event.filename || "").split("/").pop() + ":" + event.lineno + ")" : ""));
  });
  addEventListener("unhandledrejection", function (event) {
    var reason = event.reason;
    report("a promise failed: " + (reason && reason.message ? reason.message : String(reason)));
  });

  var ready = request("ui/initialize", {}).then(function (context) {
    kept = context.kept || {};
    return context;
  });

  // The page's first frame is drawn, in its own fonts: the shell keeps what was on screen before until then, so a page
  // comes in drawn, not blank and then in a stand-in font. Reading the layout starts the fonts it needs loading.
  var parsed = new Promise(function (resolve) {
    if (document.readyState !== "loading") resolve();
    else document.addEventListener("DOMContentLoaded", function () { resolve(); }, { once: true });
  });
  function nextFrame() {
    return new Promise(function (resolve) { requestAnimationFrame(function () { resolve(); }); });
  }
  Promise.all([ready.catch(function () {}), parsed]).then(nextFrame).then(function () {
    void (document.body && document.body.offsetHeight);
    return document.fonts ? document.fonts.ready : null;
  }).then(nextFrame).then(nextFrame).then(function () { tell("sb/drawn", {}); });

  document.addEventListener("click", function (event) {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    var link = event.target.closest && event.target.closest("a[href]");
    if (!link) return;
    var href = link.getAttribute("href") || "";
    if ((link.target && link.target !== "_self") || link.hasAttribute("download")) return;
    if (/^\/(?!\/)/.test(href) || /^https?:\/\//i.test(href)) {
      event.preventDefault();
      request("ui/open-link", { url: href });
    } else if (href.charAt(0) === "#") {
      event.preventDefault();
      var id = decodeURIComponent(href.slice(1));
      var to = id && (document.getElementById(id) || document.getElementsByName(id)[0]);
      if (to) to.scrollIntoView();
      else if (!id || id.toLowerCase() === "top") scrollTo(0, 0);
    } else if (href.charAt(0) === "?") {
      // This page at another address. In the shell's view it goes as a crumb does, so a page that listens is told
      // (sb.on("address")) and one that doesn't is loaded there; a popup has no address, so its page is only told.
      event.preventDefault();
      var search = href.split("#")[0];
      ready.then(function (context) {
        if (context.displayMode !== "popup") return request("ui/open-link", { url: context.url.path + search });
        return request("sb/go", { search: search, replace: false }).then(function () {
          (listeners.address || []).slice().forEach(function (fn) { fn({ type: "address", search: search }); });
        });
      });
    } else if (!/^[a-z][a-z0-9+.-]*:/i.test(href)) {
      event.preventDefault();
      ready.then(function (context) {
        var url = new URL(href, "https://page.invalid" + context.url.path + "/");
        request("ui/open-link", { url: url.pathname + url.search + url.hash });
      });
    }
  });

  window.sb = Object.freeze({
    ready: function () { return ready; },
    call: function (name, args) { return request("tools/call", { name: String(name), arguments: args || {} }); },
    stream: stream,
    socket: socket,
    go: function (search, options) {
      return request("sb/go", { search: search == null ? "" : String(search), replace: Boolean(options && options.replace) });
    },
    crumbs: function (list) { return request("sb/crumbs", { crumbs: list || [] }); },
    url: function (name, args) {
      return request("sb/url", { name: String(name), arguments: args || {} }).then(function (r) { return r.url; });
    },
    open: function (url) { return request("ui/open-link", { url: String(url) }); },
    panel: function (path) { return request("sb/panel", { path: String(path) }); },
    close: function () { return request("sb/close", {}); },
    on: function (type, fn) {
      type = String(type);
      (listeners[type] = listeners[type] || []).push(fn);
      if (type === "address") tell("sb/listen", { type: type });
      return function () {
        listeners[type] = (listeners[type] || []).filter(function (f) { return f !== fn; });
        if (type === "address" && !listeners[type].length) tell("sb/listen", { type: type, off: true });
      };
    },
    pick: function (kind, start) { return request("sb/pick", { kind: String(kind), start: start ? String(start) : "" }); },
    record: function (options) {
      const o = options || {}, r = o.over && o.over.getBoundingClientRect ? o.over.getBoundingClientRect() : null;
      return request("sb/record", { most: o.most, held: o.held === true,
        over: r && { x: r.left, y: r.top, width: r.width, height: r.height } });
    },
    recording: function (state, at) { return request("sb/recording", { state: state, at: at ? { x: at.x, y: at.y } : null }); },
    keep: function (key, value) {
      key = String(key);
      if (arguments.length < 2) return kept[key];
      if (value === undefined) delete kept[key];
      else kept[key] = value;
      tell("sb/keep", { key: key, value: value === undefined ? null : value, drop: value === undefined });
      return value;
    },
  });
})();
