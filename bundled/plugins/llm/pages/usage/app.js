// The Token usage page, at /llm/usage: what the models read and wrote, as their providers counted it, over the last
// 7 or 30 days or all of them: in all, by model, and by day. A conversation's own count (since its latest compaction)
// is llm.usage, for whoever shows it beside a chat.

import { html, mount, Page, Section, Callout, Empty, Spinner, Tabs, useCall, useKept } from "/kit/v1/ui.js";
import { mark, unfinished } from "./mark.js";

const PERIODS = [{ id: 7, label: "7 days" }, { id: 30, label: "30 days" }, { id: 0, label: "All time" }];

// 950, 12.3K, 4.5M, 1.2B: the exact number is the title.
function short(n) {
  for (const [size, unit] of [[1e9, "B"], [1e6, "M"], [1e3, "K"]]) {
    if (n >= size) return `${(n / size).toFixed(n >= size * 100 ? 0 : 1).replace(/\.0$/, "")}${unit}`;
  }
  return String(n);
}
const Num = ({ n }) => html`<span title=${n.toLocaleString()}>${short(n)}</span>`;
const share = (part, whole) => (whole ? `${Math.round((100 * part) / whole)}%` : "");
const when = (seconds) => (seconds ? new Date(seconds * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric" }) : "");

function Figure({ label, n, sub }) {
  return html`<div class="sb-card"><p class="tok-label">${label}</p><p class="tok-figure"><${Num} n=${n} /></p>
    ${sub ? html`<p class="tok-sub">${sub}</p>` : null}</div>`;
}

function App() {
  const [days, setDays] = useKept("days", 30);
  const got = useCall("tokens", { days });
  const period = html`<${Tabs} tabs=${PERIODS} value=${days} onChange=${setDays} aria-label="Period" />`;
  const page = (body, sign) => html`<${Page} title="Token usage" subtitle="What the models read and wrote, as their providers counted it." mark=${sign}>
      <div class="tok-period">${period}</div>${body}<//>`;
  if (!got.data) return page(got.error ? html`<${Callout} tone="bad">${got.error.message}<//>` : html`<${Spinner} />`);
  const { total, models, by_day: byDay } = got.data;
  if (!total.calls) {
    return page(html`<${Empty} mark=${unfinished} title="Nothing yet">${days ? `No model calls in the last ${days} days.` : "No model calls yet."}<//>`);
  }
  const most = Math.max(...byDay.map((d) => d.input + d.output), 1);
  return page(html`
    <div class="tok-stats">
      <${Figure} label="Input" n=${total.input} sub=${total.cached ? `${share(total.cached, total.input)} from the cache` : "none from the cache"} />
      <${Figure} label="Output" n=${total.output} sub="reasoning included" />
      <${Figure} label="Cache writes" n=${total.cache_write} sub="where the provider counts them" />
      <${Figure} label="Calls" n=${total.calls} sub=${`${models.length} model${models.length === 1 ? "" : "s"}`} />
    </div>
    ${total.estimated ? html`<p class="tok-note">Some counts are guesses, at about four characters a token: a provider
      said nothing for those calls.</p>` : null}
    <${Section} title="By model">
      <div class="tok-wrap"><table class="tok-table">
        <thead><tr><th>Model</th><th>Calls</th><th>Input</th><th>Cached</th><th>Output</th><th>Cache writes</th><th>Last used</th></tr></thead>
        <tbody>${models.map((m) => html`<tr key=${`${m.backend}/${m.provider}/${m.model}`}>
          <td><span class="tok-model">${m.model}${m.estimated ? " ~" : ""}</span><span class="tok-provider">${m.provider}</span></td>
          <td><${Num} n=${m.calls} /></td><td><${Num} n=${m.input} /></td>
          <td title=${m.cached.toLocaleString()}>${share(m.cached, m.input) || "-"}</td>
          <td><${Num} n=${m.output} /></td><td>${m.cache_write ? html`<${Num} n=${m.cache_write} />` : "-"}</td>
          <td>${when(m.last)}</td></tr>`)}</tbody>
      </table></div>
    <//>
    <${Section} title="By day">
      <div class="tok-wrap"><table class="tok-table">
        <thead><tr><th>Day</th><th>Calls</th><th>Input</th><th>Output</th><th class="tok-bar-cell" aria-label="Input and output"></th></tr></thead>
        <tbody>${byDay.map((d) => html`<tr key=${d.day}>
          <td>${d.day}</td><td><${Num} n=${d.calls} /></td><td><${Num} n=${d.input} /></td><td><${Num} n=${d.output} /></td>
          <td class="tok-bar-cell" title=${`${(d.input + d.output).toLocaleString()} tokens`}>
            <div class="tok-bar" style=${`width: ${(100 * (d.input + d.output)) / most}%`}></div></td></tr>`)}</tbody>
      </table></div>
    <//>`, mark);
}

mount(App);
