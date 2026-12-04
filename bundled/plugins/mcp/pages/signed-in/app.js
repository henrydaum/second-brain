// Where a sign-in to an MCP server comes back to (/mcp/signed-in?code=...&state=...): the plugin trades the code
// for tokens (signed_in), and this page says how it went. Once finished, the code leaves the address, so opening
// the page again does not try it twice.
import { html, mount, useState, useEffect, useRef, Page, Callout, Spinner, Button, useAddress } from "/kit/v1/ui.js";

function App() {
  const [params, go] = useAddress();
  const [said, setSaid] = useState(null);                 // {ok, text}
  const tried = useRef(false);
  const answer = params.has("code") || params.has("error");
  useEffect(() => {
    if (!answer || tried.current) return;
    tried.current = true;
    sb.call("signed_in", { address: "?" + params.toString() })
      .then((text) => setSaid({ ok: true, text }), (error) => setSaid({ ok: false, text: error.message }))
      .finally(() => go(""));
  }, [answer]);
  return html`<${Page} title="Signing in to an MCP server">
    ${said ? html`<${Callout} tone=${said.ok ? "notice" : "bad"}>${said.text}<//>`
      : answer ? html`<p><${Spinner} label="Finishing" /> Finishing the sign-in...</p>`
      : html`<p>Nothing to finish here.</p>`}
    ${answer && !said ? null : html`<${Button} variant="secondary" size="sm" onClick=${() => sb.open("/mcp")}>MCP servers<//>`}
  <//>`;
}

mount(App);
