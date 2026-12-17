# The browser's live view: problems, history and options

*Written 2026-12-17, after typing into a site's popup stopped reaching the tab. Update the same day. The owner chose a trial of direct WebRTC during human control. See [the measurements](BROWSER_VIEW_RESEARCH.md#mac-mini-trial) for the current implementation. The history below describes earlier versions.*

The **live view** is how the person sees and uses the agent's browser: the browser page (`/browser`), the small live card in the chat, and the same page opened from that card as a popup. This document records what goes wrong with it, what has been tried, what other projects do, and the options from here.

The owner's order of priorities for the view, set on 2026-12-17:

1. **Reliability.** What the person types and clicks always reaches the tab, and the picture is never stale while the bar says Live.
2. **Speed and responsiveness.** The picture follows the tab quickly, and input feels immediate.
3. **Resolution.** Sharp text matters least.

He has also said he no longer wants to design the remote view himself, and would rather build on a maintained project if one fits.

Contents:

1. How the view works now
2. The problems
3. What was tried
4. What other projects do
5. The options
6. Recommendation
7. Open questions
8. Sources

## 1. How the view works now

The browser plugin (`bundled/plugins/browser/`) runs a headless Chrome and drives it over the DevTools protocol (CDP). The agent's side (`goto`, `click`, `fill`, `snapshot` and the rest) is plain CDP and is not in question here. The person's side is a picture of the tab and synthetic input sent back, through these layers:

| Step | Where | What it does |
|---|---|---|
| 1 | The shell (`http/web/shell/frames.js`) | Draws the chat page, and the browser page in a popup frame over it. |
| 2 | The browser page (`browser/pages/index/app.js`, 916 lines) | A canvas with the picture, and a hidden textarea that must hold the focus to take keys. Pointer, touch, wheel, keys, paste and composition are turned into events and batched. |
| 3 | A page socket (`sb.socket`, through the http plugin) | One per view. Carries pictures and news to the page, and input and sizes to the plugin. |
| 4 | `browser.watch` and `browser.watch_said` (`plugin.py`) | Each view has its own CDP session and screencast. `watch` paces pictures (at most `AHEAD = 3` not yet drawn, at most `picture_rate` a second). `watch_said` takes the view's hello, drawn, fit, look and input messages. |
| 5 | `live.py` | Turns the page's events into `Input.dispatchMouseEvent`, `Input.dispatchKeyEvent` and `Input.insertText`. |
| 6 | Chrome | Screencast frames (`Page.screencastFrame`, JPEG) out, input in. |

The chat's card (`TabCard` in `chat/pages/index/chat.js`) is a second, smaller view of the same tab through `chat.tab_watch`. The view in use sets the tab's size (`fit`), and the others show it scaled.

## 2. The problems

### 2.1 Typing into a site's popup reached nothing (2026-12-17)

On the Mac Mini, while the agent filled in a job application on jobs.ashbyhq.com, the owner opened the tab from the chat's card (the popup) and typed into a popup on the site. The picture did not change. Reconnect did not help.

What was checked:

- **The Mac Mini's log** for 14:48 to 15:06: no error, warning or failed call from the browser or http plugins while it happened. The only view message logged all day was at 12:04, "a page's message to browser.watch_said failed: that tab is closed", from another moment. The person's own input is never logged, so the log cannot say more.
- **The Mac runs the same code** as the repository's main branch (2ff88615).
- **Chrome's side was tested on Windows** with a script that sets Chrome up as the plugin does (headless, each tab in its own window, auto attach, a separate screencast session, input on the page's session as `live.py` sends it), in a tab that is not Chrome's newest window:

| Case | Text reached the field | Pictures while typing |
|---|---|---|
| A field on the page, desktop keys | yes | 6 to 7 |
| A field in a cross-site iframe (its own process), desktop keys | yes | 7 to 8 |
| The same field, `Input.insertText` (a phone's keyboard) | yes | |
| A cross-site iframe added after filming started (a site's popup), keys and text | yes | 7 to 8 |

Turning on `Emulation.setFocusEmulationEnabled` changed nothing. An early run seemed to show the iframe failing, but its click had missed the field.

**Conclusion, inferred and not reproduced:** Chrome takes the synthetic input correctly, iframes and late popups included. The input was lost in our own layers, steps 1 to 4 of the table above, without anything saying so.

### 2.2 Where our layers drop input or stop without a word

Read from the code on 2026-12-17. None is proven to be the cause of 2.1, and each could produce it.

1. **Input is discarded while no picture is drawn.** `flush()` in `app.js` (line 523) returns without sending when there is no picture on screen or the socket is not open. Keys typed during a reconnect, or before the first picture, are thrown away. `closeView()` also empties the queue.
2. **A press on a picture of another size is dropped.** `_input` in `plugin.py` (line 870) drops mouse down and up when the picture's size differs from the tab's by more than 2 pixels, and the page says "The page changed size. Try again" for 3 seconds. The click that should have focused a field is the one lost, so the keys after it go nowhere. Two views of one tab (the popup and the chat's card), a phone's keyboard changing the window's height, and the zoom all change sizes.
3. **A picture that fails to decode stops the pictures.** In `draw()` (`app.js`, lines 233 to 246) a failed `createImageBitmap` skips the "drawn" reply. After 3 such failures the plugin sends no more pictures, while its "still" message every 3 seconds keeps the page's watchdog content, so the bar says Live over a frozen picture. Reconnect clears it.
4. **The focus can be elsewhere.** Keys reach the tab only while the hidden textarea in the popup's frame has the focus, inside the shell's own frame. The bar's buttons hand the focus back, but a click on the bar's empty space or its status, or on the popup's own heading in the shell, leaves it on nothing that sends keys, and nothing says so.

### 2.3 Earlier problems with the view

- **KI-203 (High, open):** a page stuck in its scripts froze every page of the app until the person ended a process in Chrome. Seen 2026-12-15 while the owner typed into a tab. The likeliest cause then was the shared screencast, since rebuilt.
- **KI-208, KI-209, KI-210 (fixed 2026-12-16):** the last picture of a change came up to 3 s late, the rate was capped below the setting, and a distant device got pictures in pairs.
- **Python's cost per picture** (KNOWN_ISSUES, minor notes, measured 2026-12-16): about 6 ms of CPU for a light picture and 22 ms for a 335 KB one, mostly kernel work. A Retina-sized view was held to 13.7 pictures a second at a full core before two kernel cuts (+33 lines) raised it to 28.7.
- **Sharpness against smoothness** (measured 2026-12-17, Chrome on Windows, a scrolling page): at `picture_sharpness` 2, 66 pictures a second with a fifth of the gaps over 25 ms. At 1, 100 a second with none. The default is 1.

## 3. What was tried

| Date | What | Outcome |
|---|---|---|
| 2026-12-10 | A request guard and a `/browser/view` page with a live screencast and take over and give back (026fbc6a). | Cut the same day: too large and too many holes for the guard. The view went with it. |
| 2026-12-14 | A new browser page with no handover: many tabs, the person's input unjudged, a live card in the chat (c9c7a214), then over a dozen fixes that day, many for phones. | The base of today's view. |
| 2026-12-15 | The page froze while the owner typed (KI-203). The view was rebuilt so each view has its own socket and screencast, and says "Reconnecting since" when it hears nothing (fb2258ae and after). | No freeze since. |
| 2026-12-16 | Pacing fixes (KI-208 to KI-210), the kernel's socket speed (+33 lines), tab icons, swipe momentum, responsiveness work. | Measured smoother on Windows. |
| 2026-12-17 | A speed test, and the sharpness setting measured. | Default sharpness 1. |
| 2026-12-17 | H.264 video in place of JPEG pictures: an extension inside the headless Chrome with `tabCapture` and one WebCodecs encoder per view (09f6686c, 785 lines added). | Reverted the same day (2ff88615). On the owner's device it was no smoother than the pictures, though measured at 60 a second headless. WebCodecs also leaves out Firefox on Android and any plain-http address. |
| 2026-12-17 | Chrome's input tested on its own (section 2.1). | Chrome is fine. The fault is in our layers. |

About 30 commits touched the view from 2026-12-14 to 2026-12-17. The lesson from that history: speed problems were found and fixed by measuring, but input reliability was never measured, and the layers grew without a way to see where something is lost.

## 4. What other projects do

No Python library gives a person a usable view of a browser in a web page. Python's CDP libraries (pychrome, trio-cdp, aiocdp, cdpwave) and Playwright cover only the part that already works: talking to Chrome. The projects that solve the person's view do it one of two ways.

**Pictures out, synthetic input back**, as we do:

| Project | Where the browser runs | Notes |
|---|---|---|
| BetterWright (npm, self-hosted) | Wherever it runs | `Page.startScreencast` JPEGs over a WebSocket, input as `Input.dispatch*`, watch only until "Take control". Its docs warn that the agent's and the person's input "can race". Served with `X-Frame-Options: DENY`, so it cannot be framed in the chat's popup. Native Chrome dialogs (file pickers, permission prompts) are not in the stream. |
| Cloudflare Browser Run, human in the loop | Cloudflare's cloud | A live view URL from `Cloudflare.getLiveView`, handed to a person with `Cloudflare.handoff`. A handoff lasts at most 30 minutes, a live view link at most an hour. Its traffic is "always identified as bot traffic". How the view works is not documented. Paid. |

**A real browser on a virtual screen, streamed as video or VNC:**

| Project | How | Notes |
|---|---|---|
| Neko (m1k1o/neko, Apache-2.0) | A headful Chromium on an X11 display in Docker. GStreamer captures the display (`ximagesrc`) and encodes it (VP8, VP9, AV1, H.264, H.265), Pion sends it as WebRTC. The person's input goes into the X display through Neko's C code (`server/pkg/xevent`, `server/pkg/xinput`). | Real input, so focus, popups, iframes, input methods and drag and drop behave as in any browser. Can be framed (its FAQ shows it). Playwright or Puppeteer can drive the same browser. Linux only: the docs name Linux and Docker, and call anything but X11 "currently only future". Media can go over one port (`NEKO_WEBRTC_TCPMUX` or `NEKO_WEBRTC_UDPMUX`) but not through an HTTP proxy, by its own docs. TURN is supported. ARM images exist. |
| noVNC-based agent browsers (Auto Browser, OpenBrowse, Agent Browser) | A real browser on a virtual display, shown through noVNC. | The same idea as Neko, with VNC in place of WebRTC. |

Neko's reliable parts (the X display, its input and its capture) are the Linux-bound parts, so there is no code in it to borrow into a Python plugin on macOS.

## 5. The options

### A. Make the current view never lose input, and say when it cannot

Fix the four places in section 2.2, in the browser plugin and its page only:

1. Queue input while there is no picture or no socket, and send it once there is, rather than discarding it.
2. Place a press on a picture of another size onto the tab's current size, rather than dropping it.
3. When a picture fails to decode, still reply "drawn", and reconnect after repeated failures.
4. Give the hidden textarea the focus back after a click anywhere in the page but the address line, and whenever the popup is shown.

Then add one visible sign whenever something is still lost ("2 keys not sent: no connection"), so a failure names its layer.

- **Cost:** about 30 to 50 lines, estimated and not measured. No kernel change, no new dependency, no new port.
- **For:** fits reliability first. Small. The next failure says where it is.
- **Against:** keeps every layer we built. Synthetic input stays synthetic: native Chrome dialogs, HTML drag and drop (KI-202) and some input methods stay out of reach.

### B. Cut the view down

As A, and also remove what adds states without serving reliability: the paced drawing (`showReady`, `HOLD`, `quickest`), the kept last picture per tab, and the letterboxing of a second view in favor of one size per tab.

- **Cost:** a net cut in lines, and some smoothness given back.
- **For:** fewer states, fewer places to fail.
- **Against:** the pacing work of 2026-12-16 and 2026-12-17 was measured to help, and would be undone.

### C. Neko in Docker on the Mac Mini

Run Neko's Chromium image on the Mac Mini. The browser plugin starts and stops the container, drives its Chromium over CDP as now, and the browser page frames Neko's client in place of its own canvas.

- **Cost:** Docker installed on the Mac Mini (OrbStack or Colima, a Linux VM). The Mac Mini is an M1 with 8 GB, and the VM and Chromium would take about 1.5 to 2.5 GB, estimated. One extra port for the video. A relay (TURN) for a phone away from home. The plugin's view code (app.js's view, `watch`, `watch_said`, `live.py`) would be replaced. How Neko exposes Chromium's DevTools to the plugin and how the popup signs in without a password in the address are not yet known.
- **For:** real input, from a project maintained for years. Least of our own design.
- **Against:** a new runtime dependency (Docker) and a port, against the project's no-dependencies habit. Video was no smoother on the owner's device on 2026-12-17, and Neko is video. Linux only, so Windows users of Second Brain would need Docker too.

### D. Neko on a separate Linux machine

As C, on a small Linux computer or a server, with the browser plugin connecting to it over the network.

- **For:** keeps Docker and memory off the Mac Mini.
- **Against:** another machine to keep running, and the agent's browsing leaves from there.

### E. A hosted live view (Cloudflare Browser Run)

- **Against:** the browser runs in Cloudflare's cloud, not on the person's computer, against local first. Flagged as a bot on every site, which job sites and sign-ins punish. Time limits on every handoff. Paid. Not recommended.

### F. BetterWright

- **Against:** the same design as ours, so the same class of problems, in another runtime (Node), and it refuses to be framed in the chat. Not recommended.

### G. A real window on macOS

A headful Chrome window on the Mac's own screen, filmed with ScreenCaptureKit and driven with macOS input events.

- **Against:** those events move the Mac's real cursor and need the window in front, so it fights with anyone using the Mac. It needs Screen Recording and Accessibility permissions, and it is a fresh design. Not recommended.

## 6. Recommendation

Do A now. It is small, it fits reliability first, and it turns the next failure into a message that names its layer. If typing still fails after A, or the failures named are in Chrome's synthetic input itself, try C as a trial before any rebuild: the owner installs Docker on the Mac Mini, runs Neko's Chromium image, and tries the same Ashby form and its popup from a computer and a phone.

## 7. Open questions

1. Which popup on the Ashby form was it, and did the bar say Live, "Reconnecting since" or "The page changed size" while it failed?
2. Was it on a computer or a phone?
3. For C: how Neko's Chromium exposes DevTools to a client outside the container, and whether its client signs in without a password in the address.
4. For C on a phone away from home: whether a TURN relay is needed and what it takes to run one.

## 8. Sources

- Chrome's side: a test script run on Windows on 2026-12-17, in a session scratch folder (not kept in the repository).
- The Mac Mini's log, `logs/second-brain.log` in its data folder, 2026-12-17.
- BetterWright live view: https://cdn.jsdelivr.net/npm/betterwright@2.9.0/docs/live-view.md
- Cloudflare Browser Run, human in the loop: https://developers.cloudflare.com/browser-rendering/features/human-in-the-loop/
- Neko: https://github.com/m1k1o/neko, its docs at https://neko.m1k1o.net/docs/v3/introduction, WebRTC settings at https://neko.m1k1o.net/docs/v3/configuration/webrtc, capture at https://neko.m1k1o.net/docs/v3/configuration/capture, reverse proxy at https://neko.m1k1o.net/docs/v3/reverse-proxy-setup
- noVNC-based agent browsers: https://raw.githubusercontent.com/LvcidPsyche/auto-browser/main/README.md, https://pypi.org/project/openbrowse/, https://mcpmarket.com/server/agent-browser-5
- Python CDP libraries: https://pypi.python.org/pypi/pychrome, https://trio-cdp.readthedocs.io/, https://github.com/amirdevstudio/aiocdp, https://pypi.org/project/cdpwave/
