// One view of an MCP tool call (an MCP App), on a page of its own: /mcp/app?view=<id>, opened as a popup from the
// chat's line for a view that is not the newest. The kit's app.js draws it, through this plugin's app, app_call and
// app_read members. Hidden from Home (noindex): it is only opened for a view.
import { html, mount, Page, Callout, useAddress } from "/kit/v1/ui.js";
import { AppView } from "/kit/v1/app.js";

function App() {
  const [params] = useAddress();
  const view = params.get("view") || "";
  return html`<${Page} title="MCP view">
    ${view ? html`<${AppView} view=${view} most=${4000} />`
      : html`<${Callout}>A view opens here from the chat: /mcp/app?view=...<//>`}
  <//>`;
}

mount(App);
