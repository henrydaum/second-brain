// The push page: every device that gets notifications, and how the last one sent to it went (the push service's own
// answer, which says what is wrong when an update breaks something), with Test and Remove. A device is turned on from
// itself: in the Notifications row on Home. docs/HTTP.md, "Push", says what to check after an iOS update.
import { html, mount, Page, Section, List, Row, Button, Callout, Empty, Spinner, useCall, useAction } from "/kit/v1/ui.js";
import { mark, unfinished } from "./mark.js";

const when = (seconds) => new Date(seconds * 1000).toLocaleString();

function App() {
  const devices = useCall("devices");
  const [test, testing] = useAction("test");
  const [forget, forgetting] = useAction("unsubscribe");
  const title = "Push notifications";
  const subtitle = "The devices that get notifications with Second Brain closed. Turn one on from that device, on Home.";
  if (devices.error) return html`<${Page} title=${title}><${Callout} tone="bad">${devices.error.message}<//><//>`;
  if (!devices.data) return html`<${Page} title=${title}><${Spinner} /><//>`;
  if (!devices.data.length) {
    return html`<${Page} title=${title} subtitle=${subtitle}>
      <${Empty} mark=${unfinished} title="No device gets notifications">On your phone, open Second Brain from the Home Screen, then
        Turn on in Home's Notifications row. On a computer, the same in the browser.<//><//>`;
  }
  const last = (d) => !d.last ? "Nothing sent yet"
    : `${d.last.ok ? "Sent" : "Not sent"} ${when(d.last.at)}${d.last.ok ? "" : `: ${d.last.text}`}`;
  const busy = testing.busy || forgetting.busy;
  return html`<${Page} title=${title} subtitle=${subtitle} mark=${mark}>
    <${Section} title="Devices">
      <${List}>${devices.data.map((d) => html`<${Row} key=${d.endpoint} title=${d.device}
        detail=${`${d.service} - since ${when(d.added)} - ${last(d)}`}
        actions=${html`<${Button} variant="secondary" size="sm" disabled=${busy}
            onClick=${() => test({ endpoint: d.endpoint }).catch(() => {}).then(devices.reload)}>Test<//>
          <${Button} variant="secondary" size="sm" disabled=${busy}
            onClick=${() => forget({ endpoint: d.endpoint }).catch(() => {}).then(devices.reload)}>Remove<//>`} />`)}<//>
    <//>
    <${Section} title="Test them all">
      <${Button} disabled=${busy} onClick=${() => test({ endpoint: "" }).catch(() => {}).then(devices.reload)}>Send a test to every device<//>
    <//>
  <//>`;
}

mount(App);
