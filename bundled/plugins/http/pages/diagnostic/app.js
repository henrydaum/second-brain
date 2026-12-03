// The diagnostic page: each link from this device to Second Brain, checked in order, for trying a deploy on a phone;
// and a question of every kind, to try the shell's dialogs with.

import { h } from "/kit/v1/dom.js";

const row = (name) => document.querySelector(`[data-check="${name}"]`);

// Mark a check passed, failed or waiting, with a line of detail and, maybe, a button.
function mark(name, state, detail, button) {
  const li = row(name);
  const badge = li.querySelector(".state");
  badge.textContent = state;
  badge.className = `state ${state}`;
  li.querySelector(".detail")?.remove();
  li.append(h("span", { class: "detail" }, detail || "", detail && button ? h("br") : null, button || null));
}

const TRIES = [
  { label: "A text question", question: { title: "What should this test be called?", body: "Type a little, then reload the page: it is still there.", schema: { type: "string" } } },
  { label: "A number", question: { title: "How many?", schema: { type: "integer", minimum: 1, maximum: 10, description: "From 1 to 10." } } },
  { label: "Yes or no", question: { title: "Is this working?", schema: { type: "boolean" } } },
  {
    label: "A form", question: {
      title: "Describe a test", body: "Every kind of field a question can have.", schema: {
        type: "object", required: ["name"], properties: {
          name: { type: "string", title: "Name" },
          size: { type: "string", title: "Size", enum: ["small", "medium", "large"] },
          urgent: { type: "boolean", title: "Urgent" },
          count: { type: "number", title: "Count" },
          tags: { type: "array", title: "Tags", items: { type: "string" } },
        },
      },
    },
  },
  { label: "A folder", question: { title: "Which folder?", schema: { type: "string", format: "folder" } } },
  { label: "A file", question: { title: "Which file?", schema: { type: "string", format: "file" } } },
  { label: "A secret", question: { title: "A pretend API key", body: "Hidden as it is typed, and never kept as a draft.", schema: { type: "string", writeOnly: true } } },
  { label: "An approval", question: { title: "Let the test go ahead", approve: true } },
];

function within(ms, promise) {
  return Promise.race([promise, new Promise((_, no) => setTimeout(() => no(new Error(`no answer in ${ms / 1000} s`)), ms))]);
}

mark("script", "passed", "");

let context = null;
try {
  context = await within(5000, sb.ready());
  mark("ready", "passed", `as ${context.displayMode}, ${context.platform}, ${context.theme} theme`);
} catch (error) {
  mark("ready", "failed", `${error.message}: the shell did not answer this frame`);
}

if (context) {
  const started = performance.now();
  try {
    const answer = await within(10000, sb.call("ping", { text: "hello" }));
    mark("call", answer.echo === "hello" ? "passed" : "failed",
      `${Math.round(performance.now() - started)} ms there and back; Python's clock says ${answer.time}`);
  } catch (error) {
    mark("call", "failed", `${error.message}${error.code ? ` (${error.code})` : ""}`);
  }

  (async () => {
    const begun = performance.now(), times = [];
    try {
      for await (const item of sb.stream("count", { to: 5 })) {
        times.push(Math.round(performance.now() - begun));
        mark("stream", "waiting", `${item.n} of 5 so far`);
      }
      mark("stream", times.length === 5 ? "passed" : "failed",
        `5 pieces, at ${times.join(", ")} ms (the server sends one every 300 ms)`);
    } catch (error) {
      mark("stream", "failed", `${error.message}${error.code ? ` (${error.code})` : ""}`);
    }
  })();

  (async () => {
    try {
      const url = await sb.url("picture");
      const img = h("img", { src: url, alt: "The logo, by sb.url", width: 32, height: 32, style: "display: block; margin-top: 0.4rem" });
      img.onload = () => mark("bytes", "passed", `a ${img.naturalWidth}x${img.naturalHeight} image, read a window at a time`, img);
      img.onerror = () => mark("bytes", "failed", `the image at ${url} did not load`);
      mark("bytes", "waiting", "loading the image", img);
    } catch (error) {
      mark("bytes", "failed", `${error.message}${error.code ? ` (${error.code})` : ""}`);
    }
  })();

  mark("tap", "waiting", "", h("button", {
    type: "button", onclick: (event) => mark("tap", "passed", `a ${event.pointerType || "click"} arrived`),
  }, "Tap here"));

  const before = sb.keep("diagnostic.visit");
  sb.keep("diagnostic.visit", new Date().toLocaleString());
  if (before) mark("keep", "passed", `kept from your last visit: ${before}`);
  else mark("keep", "waiting", "First visit here: reload the page (or close and reopen the app) to check.");

  const popup = h("button", {
    type: "button", onclick: async () => {
      mark("popup", "waiting", "Open: close it (the X, Escape or outside it) to finish.");
      try {
        const { ready } = await sb.panel("/settings");
        mark("popup", "passed", ready === null ? "It was kept from the last time: it opened at once." :
          `Its page was ready ${ready} ms after asking. Open it again: a kept popup opens at once.`, popup);
      } catch (error) {
        mark("popup", "failed", error.message, popup);
      }
    },
  }, "Open Settings as a popup");
  mark("popup", "waiting", "", popup);

  mark("changed", "waiting", "Change a setting in another tab or on another device (Settings), or reconnect: this "
    + "row passes when the news reaches this page.");
  let heard = 0;
  sb.on("changed", ({ reason }) => {
    heard++;
    mark("changed", "passed", `${heard === 1 ? "once" : `${heard} times`}, the last at ${new Date().toLocaleTimeString()} `
      + (reason === "resync" ? "(the shell caught up after losing touch)" : "(the http plugin was used elsewhere)"));
  });

  try {
    await fetch("/api/health");
    mark("sealed", "failed", "a fetch went through: the frame's rules are not applied");
  } catch {
    mark("sealed", "passed", "a fetch of /api/health was refused, as it should be");
  }

  // Every kind of question a dialog can ask, each put to the person through the http plugin (try_question).
  const tried = document.getElementById("tried");
  document.getElementById("tries").replaceChildren(...TRIES.map((t) => h("button", {
    type: "button", class: "sb-btn sb-secondary sb-sm", onclick: async () => {
      tried.textContent = `${t.label}: asked, waiting for the answer`;
      try {
        const { answer } = await sb.call("try_question", t.question);
        tried.textContent = `${t.label}: ${answer === null ? "dismissed" : JSON.stringify(answer)}`;
      } catch (error) {
        tried.textContent = `${t.label}: ${error.message}`;
      }
    },
  }, t.label)));

  const s = context.shell || {};
  const yes = (v) => (v ? "yes" : "no");
  document.getElementById("device").replaceChildren(...[
    ["Secure connection", `${yes(s.secure)}${s.secure ? "" : " (a phone needs https, through tailscale serve)"}`],
    ["Installed app", `${yes(s.installed)}${s.installed ? "" : " (a browser tab)"}`],
    ["Service worker", s.serviceWorker ? "running" : "not running (the shell is not kept on this device)"],
    ["Event stream", s.connection || "unknown"],
    ["Language, time zone", `${context.locale}, ${context.timeZone}`],
    ["Browser", s.userAgent || ""],
  ].flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));
}
