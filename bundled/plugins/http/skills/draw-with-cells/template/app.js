// An example of a drawing that says something: a plant's cell is as large as the days since it was watered, and the ones
// watered today are the person's green. The list under it says the same in words, and is what is pressed.

import { html, mount, useState, useEffect, useRef, Page, Section, List, Row, Button } from "/kit/v1/ui.js";
import { cells } from "./cells.js";

const FIRST = [["Fern", 9], ["Basil", 2], ["Rubber fig", 5], ["Cactus", 14], ["Ivy", 0]].map(([name, days]) => ({ name, days }));   // yours: useCall("plants")

const cell = ({ name, days }) => ({ id: name, label: name, size: 0.9 + Math.min(days, 14) * 0.25, look: days ? "" : "mine" });
const words = (plants) => plants.map(({ name, days }) => `${name}: ${days ? `${days} days dry` : "watered today"}`).join(". ");

function Drawing({ plants }) {
  const box = useRef(null), drawing = useRef(null);
  useEffect(() => {
    drawing.current = cells(box.current);
    return () => drawing.current.end();
  }, []);
  useEffect(() => drawing.current.show(plants.map(cell), words(plants)), [plants]);
  return html`<div class="cells" ref=${box}></div>`;
}

function App() {
  const [plants, setPlants] = useState(FIRST);
  const water = (name) => setPlants((list) => list.map((p) => (p.name === name ? { ...p, days: 0 } : p)));
  return html`<${Page} title="Plants" subtitle="The larger the cell, the longer it has been dry.">
    <${Drawing} plants=${plants} />
    <${Section} title="All">
      <${List}>${plants.map((p) => html`<${Row} key=${p.name} title=${p.name} detail=${p.days ? `${p.days} days since it was watered` : "Watered today"}
        actions=${p.days ? html`<${Button} size="sm" variant="secondary" onClick=${() => water(p.name)}>Water<//>` : null} />`)}<//>
    <//>
  <//>`;
}
mount(App);
