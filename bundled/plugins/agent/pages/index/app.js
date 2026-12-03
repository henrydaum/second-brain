// The chat page, at /agent: a centre column with a side panel on each side, empty for now. The buttons at the top
// of the centre show and hide the side panels. On a wide screen a panel is a column, and which are shown is kept
// (sb.keep) across reloads. Narrower than 70rem the right panel lies over the centre as a sheet; on a phone (under
// 48rem) both do. A sheet starts closed, one is open at a time, and a tap beside it or Escape closes it.
// The side panels are in the kit's default (Blocky) look; the centre is in its Round look (data-look="round").

import { html, mount, useState, useEffect, IconButton, useKept, icons } from "/kit/v1/ui.js";

icons["panel-left"] = ["M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z", "M9 3v18"];
icons["panel-right"] = ["M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z", "M15 3v18"];

const PHONE = matchMedia("(max-width: 47.99rem)");        // both panels are sheets
const NARROW = matchMedia("(max-width: 69.99rem)");       // the right panel is a sheet

function useMedia(query) {
  const [on, set] = useState(query.matches);
  useEffect(() => {
    const changed = () => set(query.matches);
    query.addEventListener("change", changed);
    return () => query.removeEventListener("change", changed);
  }, [query]);
  return on;
}

function App() {
  const phone = useMedia(PHONE);
  const narrow = useMedia(NARROW);
  const [left, setLeft] = useKept("left", true);           // the columns, on a wide screen
  const [right, setRight] = useKept("right", true);
  const [sheet, setSheet] = useState("");                  // "left" or "right": the sheet open over the centre

  const leftSheet = phone;
  const rightSheet = narrow;
  useEffect(() => { setSheet(""); }, [phone, narrow]);     // a change of size closes a sheet
  useEffect(() => {
    if (!sheet) return undefined;
    const key = (e) => { if (e.key === "Escape" && !e.defaultPrevented) { e.preventDefault(); setSheet(""); } };
    document.addEventListener("keydown", key);
    return () => document.removeEventListener("keydown", key);
  }, [sheet]);

  const leftShown = leftSheet ? sheet === "left" : left;
  const rightShown = rightSheet ? sheet === "right" : right;
  const toggleLeft = () => (leftSheet ? setSheet(sheet === "left" ? "" : "left") : setLeft(!left));
  const toggleRight = () => (rightSheet ? setSheet(sheet === "right" ? "" : "right") : setRight(!right));
  const panel = (side, isSheet, shown) => html`<aside class=${`side ${side}${isSheet ? " sheet" : ""}${shown ? " open" : ""}`}
      aria-label=${side === "left" ? "Left panel" : "Right panel"} hidden=${!isSheet && !shown} inert=${isSheet && !shown}>
    ${isSheet ? html`<div class="sheet-head"><${IconButton} icon="x" label="Close" onClick=${() => setSheet("")} /></div>` : null}
  </aside>`;

  return html`<div class=${`chat-app${leftSheet || !left ? " left-shut" : ""}${rightSheet || !right ? " right-shut" : ""}`}>
    ${panel("left", leftSheet, leftShown)}
    <section class="centre" data-look="round" aria-label="Centre">
      <header class="centre-head">
        <${IconButton} icon="panel-left" label=${leftShown ? "Hide the left panel" : "Show the left panel"}
          aria-pressed=${leftShown} onClick=${toggleLeft} />
        <span class="gap"></span>
        <${IconButton} icon="panel-right" label=${rightShown ? "Hide the right panel" : "Show the right panel"}
          aria-pressed=${rightShown} onClick=${toggleRight} />
      </header>
    </section>
    ${panel("right", rightSheet, rightShown)}
    ${sheet ? html`<div class="scrim" onClick=${() => setSheet("")}></div>` : null}
  </div>`;
}

mount(App);
