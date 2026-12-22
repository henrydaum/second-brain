// The page's side of push notifications: the browser's permission and its subscription. With push-sw.js (the service
// worker's side) and the push plugin's message(), the only code that knows how a browser takes a push: look here first
// when an iOS or Chrome update breaks notifications. The push plugin is optional: without it, none of this shows.
//
// iOS, as of iOS 26 (re-check after each update; docs/HTTP.md, "Push"):
//   - only an app opened from the Home Screen gets push (iOS 16.4 and later), never a Safari tab;
//   - permission is asked by subscribing, straight from a tap: no await before subscribe() (the key and the worker are
//     fetched ahead, in prepare());
//   - a subscription can vanish without a word (an update, a reinstall, long disuse): check() runs at every start,
//     and subscribes again when the person had said yes.

import * as api from "./api.js";

let ready = null;                     // {reg, key}: fetched ahead, so a tap can subscribe at once

export function supported() {
  return "serviceWorker" in navigator && "PushManager" in window && "Notification" in window && isSecureContext;
}

export function ios() {
  return /iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
}

// An iPhone or iPad in Safari, not the Home Screen app: push needs the app.
export function needsHomeScreen() {
  return ios() && !(matchMedia("(display-mode: standalone)").matches || navigator.standalone === true);
}

// This device, as the person would name it in a list.
export function deviceName() {
  const ua = navigator.userAgent;
  const device = /iPhone/.test(ua) ? "iPhone" : /iPad/.test(ua) ? "iPad" : /Android/.test(ua) ? "Android"
    : /Windows/.test(ua) ? "Windows" : /Mac/.test(ua) ? "Mac" : /Linux/.test(ua) ? "Linux" : "";
  const browser = /Edg\//.test(ua) ? "Edge" : /Firefox\//.test(ua) ? "Firefox" : /Chrome\//.test(ua) ? "Chrome"
    : /Safari\//.test(ua) ? "Safari" : "a browser";
  if (device === "iPhone" || device === "iPad") return needsHomeScreen() ? `Safari on ${device}` : device;
  return device ? `${browser} on ${device}` : browser;
}

// What this device's notifications are: {available, why?, permission, subscribed, endpoint}. available is false
// without the push plugin (why "off"), in a browser that has no push (why "browser") or in Safari on an iPhone (why
// "home": it needs the Home Screen app).
export async function state() {
  if (!supported()) return { available: false, why: needsHomeScreen() ? "home" : "browser" };
  try {
    await prepare();
  } catch {
    return { available: false, why: "off" };
  }
  const sub = await ready.reg.pushManager.getSubscription();
  const subscribed = Boolean(sub) && sameKey(sub, ready.key) && Notification.permission === "granted";
  return { available: true, permission: Notification.permission, subscribed, endpoint: subscribed ? sub.endpoint : "" };
}

export async function prepare() {
  if (ready) return ready;
  const { key } = await api.pageCall("push", "key", {});
  const reg = await navigator.serviceWorker.ready;
  ready = { reg, key };
  return ready;
}

// From a tap: subscribe (which asks the person), and hand the subscription to the push plugin, which sends a first
// notification. {ok, status, text}: how that went.
export async function turnOn() {
  if (!ready) throw new Error("not ready: open Notifications again");
  let sub;
  try {
    sub = await ready.reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: bytes(ready.key) });
  } catch (error) {
    const old = await ready.reg.pushManager.getSubscription();   // one made with another key is in the way
    if (!old || sameKey(old, ready.key)) throw error;
    await old.unsubscribe();
    sub = await ready.reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: bytes(ready.key) });
  }
  return tell(sub);
}

export async function turnOff() {
  const reg = ready ? ready.reg : await navigator.serviceWorker.ready;
  const sub = await reg.pushManager.getSubscription();
  if (!sub) return;
  await api.pageCall("push", "unsubscribe", { endpoint: sub.endpoint }).catch(() => {});
  await sub.unsubscribe();
}

// A test notification to this device: [{device, ok, status, text}].
export function test(endpoint) {
  return api.pageCall("push", "test", { endpoint });
}

// What a send came to, in words: "Sent." or why not (results: one {ok, text}, or a list of them).
export function said(results) {
  const all = Array.isArray(results) ? results : [results];
  const bad = all.filter((r) => r && !r.ok);
  return !all.length ? "No device to send to." : bad.length ? `Not sent: ${bad.map((r) => r.text).join("; ")}` : "Sent.";
}

// A state (state()) in words, for Home; "" when there is nothing to say (no push plugin,
// or a browser without push).
export function describe(s) {
  if (!s.available) return s.why === "home" ? "For notifications on this device, open Second Brain from the Home Screen (Share, then Add to Home Screen)." : "";
  if (s.permission === "denied") return "Notifications are blocked for Second Brain on this device: allow them in its settings.";
  return s.subscribed ? "This device gets notifications." : "Notifications on this device are off.";
}

// At every start: a device the person said yes on keeps a subscription, and the push plugin knows it. Quiet: a
// subscription the plugin knows already is not told of again.
export async function check() {
  if (!supported() || Notification.permission !== "granted") return;
  try {
    await prepare();
    let sub = await ready.reg.pushManager.getSubscription();
    if (sub && !sameKey(sub, ready.key)) {
      await sub.unsubscribe();
      sub = null;
    }
    sub = sub || await ready.reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: bytes(ready.key) });
    await tell(sub);
  } catch (error) {
    console.warn("push: could not check this device's subscription:", error);
  }
}

function tell(sub) {
  return api.pageCall("push", "subscribe", { subscription: sub.toJSON(), device: deviceName(), origin: location.origin });
}

function sameKey(sub, key) {
  const had = sub.options && sub.options.applicationServerKey;
  if (!had) return true;                                          // the browser does not say: take it as ours
  const a = new Uint8Array(had), b = bytes(key);
  return a.length === b.length && a.every((x, i) => x === b[i]);
}

function bytes(b64url) {
  const text = atob(b64url.replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - (b64url.length % 4)) % 4));
  return Uint8Array.from(text, (c) => c.charCodeAt(0));
}
