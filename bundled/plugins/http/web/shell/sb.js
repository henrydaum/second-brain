// sb: a page's one way out of its frame (docs/WEB_PLAN.md, "The bridge"). The shell puts this script first in every
// page, so window.sb is there before the page's own scripts run. Messages to the shell are JSON-RPC 2.0, with
// MCP Apps' method names where they mean the same thing.
//
//   await sb.ready()             what the shell says about this page: {url: {path, search}, theme, platform, ...}
//   await sb.call(name, args)    a method of this page's own plugin marked kind="page"; the value it returns.
//                                A failure rejects with an Error carrying .code and .status. A call may wait while
//                                the person answers a question.
//   sb.open(url)                 "/plugin/page" goes there in the shell; an outside address opens in a new tab
//   await sb.panel("/plugin/page")   that page as a popup over this one (any plugin's: it calls its own plugin);
//                                resolves when the person closes it, with {ready}: the ms until its page was ready,
//                                or null when its frame was kept from an earlier opening (then it opens at once)
//   sb.close()                   in a popup: close it
//   await sb.pick(kind, start)   the person chooses a "file" or "folder" on this computer in the shell's picker;
//                                its path, or null. /kit/v1/form.js uses it for a path field.
//   sb.keep(key, value)          keep a value for this page on this device (a draft, a choice); sb.keep(key) reads
//                                it back, once sb.ready() has resolved. sb.keep(key, undefined) forgets it.
//
// Links: <a href="/plugin/page"> goes there in the shell, like sb.open.
(function () {
  "use strict";
  var pending = new Map();
  var next = 0;
  var kept = {};

  function request(method, params) {
    return new Promise(function (resolve, reject) {
      var id = ++next;
      pending.set(id, { resolve: resolve, reject: reject });
      parent.postMessage({ jsonrpc: "2.0", id: id, method: method, params: params || {} }, "*");
    });
  }

  addEventListener("message", function (event) {
    var msg = event.data;
    if (event.source !== parent || !msg || msg.jsonrpc !== "2.0" || !pending.has(msg.id)) return;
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
    parent.postMessage({ jsonrpc: "2.0", method: "sb/focus", params: {} }, "*");
  });
  // Escape closes a popup, as it would if the shell had the keyboard.
  addEventListener("keydown", function (event) {
    if (event.key === "Escape" && !event.defaultPrevented) parent.postMessage({ jsonrpc: "2.0", method: "sb/key", params: { key: "Escape" } }, "*");
  });

  var ready = request("ui/initialize", {}).then(function (context) {
    kept = context.kept || {};
    return context;
  });

  document.addEventListener("click", function (event) {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    var link = event.target.closest && event.target.closest("a[href]");
    if (!link) return;
    var href = link.getAttribute("href") || "";
    if (/^\/(?!\/)/.test(href) || /^https?:\/\//i.test(href)) {
      event.preventDefault();
      request("ui/open-link", { url: href });
    }
  });

  window.sb = Object.freeze({
    ready: function () { return ready; },
    call: function (name, args) { return request("tools/call", { name: String(name), arguments: args || {} }); },
    open: function (url) { return request("ui/open-link", { url: String(url) }); },
    panel: function (path) { return request("sb/panel", { path: String(path) }); },
    close: function () { return request("sb/close", {}); },
    pick: function (kind, start) { return request("sb/pick", { kind: String(kind), start: start ? String(start) : "" }); },
    keep: function (key, value) {
      key = String(key);
      if (arguments.length < 2) return kept[key];
      if (value === undefined) delete kept[key];
      else kept[key] = value;
      parent.postMessage({ jsonrpc: "2.0", method: "sb/keep", params: { key: key, value: value === undefined ? null : value, drop: value === undefined } }, "*");
      return value;
    },
  });
})();
