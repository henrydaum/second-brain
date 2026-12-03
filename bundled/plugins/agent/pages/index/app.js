// The chat page, at /agent: three zones, empty for now. The left panel and the right panel are in the kit's
// default (Blocky) look; the centre is in its Round look (data-look="round").

import { html, mount } from "/kit/v1/ui.js";

function App() {
  return html`<div class="chat-app">
    <aside class="side left" aria-label="Left panel"></aside>
    <section class="centre" data-look="round" aria-label="Centre"></section>
    <aside class="side right" aria-label="Right panel"></aside>
  </div>`;
}

mount(App);
