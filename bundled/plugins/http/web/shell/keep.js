// What the shell keeps on this device: drafts and small choices, so a reload (iOS reloads home-screen apps
// whenever it likes) loses nothing. Writes are collapsed to one every 500 ms, and flushed when the page hides.
// Step 2 builds sb.keep on this, and sends it to the server too.

const PREFIX = "sb.keep.";
const pending = new Map();            // key -> value, or undefined to delete
let timer = 0;

export function get(key, fallback = undefined) {
  if (pending.has(key)) {
    const value = pending.get(key);
    return value === undefined ? fallback : value;
  }
  const raw = localStorage.getItem(PREFIX + key);
  if (raw === null) return fallback;
  try {
    return JSON.parse(raw);
  } catch {
    return fallback;
  }
}

export function set(key, value) {
  pending.set(key, value);
  if (!timer) timer = setTimeout(flush, 500);
}

export function drop(key) {
  set(key, undefined);
}

// Every key kept that starts with 'prefix'.
export function keys(prefix = "") {
  const found = new Set();
  for (let i = 0; i < localStorage.length; i++) {
    const key = localStorage.key(i);
    if (key && key.startsWith(PREFIX + prefix)) found.add(key.slice(PREFIX.length));
  }
  for (const [key, value] of pending) {
    if (!key.startsWith(prefix)) continue;
    if (value === undefined) found.delete(key);
    else found.add(key);
  }
  return [...found];
}

export function flush() {
  clearTimeout(timer);
  timer = 0;
  for (const [key, value] of pending) {
    try {
      if (value === undefined) localStorage.removeItem(PREFIX + key);
      else localStorage.setItem(PREFIX + key, JSON.stringify(value));
    } catch (error) {
      console.warn("could not keep", key, error);
    }
  }
  pending.clear();
}

addEventListener("pagehide", flush);
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") flush();
});
