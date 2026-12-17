# Browser handoff research, 2026-12-17

Companion to [the incident history](BROWSER_VIEW.md). The checkout tested was `3c49d33f`. The owner still saw a choppy animation after the adaptive JPEG change. A job application also stopped responding to clicks across the whole tab while the bar showed Hand back and Live. These may have different causes.

## Decision

Keep the agent's Chromium and CDP interface. Try direct tab video first. The [Mac Mini trial](#mac-mini-trial) met the synthetic targets. Compare the same interactions on a real Chromium window in an isolated Linux display if clicks still fail with good video or if native window interactions are important. Keep the chat card cheap and read-only.

### What the other agents tell us

- [Anthropic's Duet guide](https://support.claude.com/en/articles/17631495-get-started-with-claude-duet) describes a cloud browser and a private takeover. The [public computer-use demo](https://github.com/anthropics/claude-quickstarts/tree/main/computer-use-demo) uses [Xvfb, x11vnc and noVNC](https://raw.githubusercontent.com/anthropics/claude-quickstarts/main/computer-use-demo/Dockerfile). The demo is a separate project. I found no public confirmation of Duet's production transport.
- [Meta's guide](https://www.meta.com/help/superintelligence/2124746764949121/) documents a local Chrome extension option. For cloud access, [UseAPI's third-party Muse viewer](https://useapi.net/docs/api-muse-v1/post-muse-chats-chatId-browser-taskId-viewer) describes noVNC, binary RFB 3.8 messages and JSON control messages. This demonstrates a Muse integration. It does not establish how Meta's own client receives video.
- An exclusive handoff prevents two drivers fighting over focus. It cannot make a congested connection faster. It also does not automatically provide privacy. Second Brain still permits snapshots during takeover.

## What was tested

The supplied 30 fps recording had 251 decoded frames. Comparing the central animation in successive frames at three difference thresholds gave about 8 to 9 substantial changes per second with holds up to about 233 ms. The recording alone cannot identify the original animation rate or isolate the network.

On Windows, two Chrome 159 processes displayed a synthetic 1280 by 720 form with a moving textured region. Each click changed a corner marker. Each short run had 12 clicks and all 12 changes arrived. The JPEG viewer timed pointer-down through canvas draw. The WebRTC test timed local CDP mouse injection through the receiver's video frame callback. These measure different input paths and stop before physical display. The latter omits the user's trip to the Mac and the plugin's input handling.

| Path | Received pixels | Frames/s | Median click to visible marker | Longest |
| --- | --- | ---: | ---: | ---: |
| Second Brain JPEG, local | 1280 by 720 | 60.1 | 62 ms | 81 ms |
| Direct WebRTC VP8, local | 1280 by 720 | 59.9 | 61 ms | 68 ms |
| Second Brain JPEG, WebSocket queue limited to 1.1 MB/s | 768 by 432 | 36.6 | 113 ms | 135 ms |
| Direct WebRTC, Chrome network emulation at 1.1 MB/s, 30 ms measured RTT | 1280 by 720 | 48.9 | 94 ms | 100 ms |
| Direct WebRTC, same limit, 1% configured loss, 71 ms measured RTT | 1280 by 720 | 59.5 | 147 ms | 171 ms |

The two bandwidth limiters are different. Short tests include bitrate adaptation and run-to-run variation. The higher frame rate in the loss run does not imply loss helps. A harder moving-noise scene showed why settings matter. Preferring motion ended at 640 by 360 and 58.8 fps. Holding resolution with a 30 fps cap gave 28.4 fps and a worst click of 219 ms. No run used the actual Mac, Tailscale media path or job site.

## Options in order of investigation

1. **Direct WebRTC from the current tab.** The reverted H.264 implementation in `09f6686c` sent base64 chunks through a DevTools binding, Python and the page socket. The scratch test reused its extension action and [Chrome tab capture](https://developer.chrome.com/docs/extensions/reference/api/tabCapture), handed the media track to a peer connection and played it in a video element. No video crossed Python. Keep authorization, signaling, revocation and input with Second Brain. Keep media in a trusted shell component. The plugin page is intentionally network-isolated in `bundled/plugins/http/plugin.py` and `web/shell/frames.js`. Do not give all plugin pages network access. Check [ICE routing](https://developer.mozilla.org/en-US/docs/Web/API/WebRTC_API/Connectivity) on the real tailnet. A direct Tailscale ping does not prove a direct media path. Local tests used no STUN or TURN service. This option retains CDP input.
2. **A real Linux desktop with a replaceable viewer.** Run headful Chromium on an isolated display and keep CDP for the agent. Start with [Neko](https://neko.m1k1o.net/docs/v3/configuration/webrtc) for WebRTC and desktop input. The Chromium image manifest includes linux/arm64. Its [image documentation](https://neko.m1k1o.net/docs/v3/installation/docker-images) calls out shared memory and sandbox defaults. Test the control boundary, private contexts, multi-window switching and memory on the 8 GB M1. Do not expose a debug endpoint or the Mac desktop to viewers. The actual browser process and profile would change. Start a fresh trial session rather than migrating a live form.
3. **Compare other display transports on the same workload.** [Voxl](https://github.com/tembo/voxl) uses H.264 over WebSocket with rate control. Its own comparative benchmarks are useful test designs, but used a large Linux VM and native decoders. Verify ARM builds and HTTPS/WebCodecs support first. [Selkies](https://github.com/selkies-project/selkies/blob/main/docs/design.md) offers WebSocket and WebRTC modes. [KasmVNC](https://github.com/kasmtech/KasmVNC) or [noVNC](https://github.com/novnc/noVNC) provide a useful form-input baseline. Neko, Voxl and Selkies were not benchmarked here.
4. **Local dedicated Chrome for desktop tasks.** Drive a separate user-visible profile on the person's machine from the start. This eliminates streaming for the person at that machine and gives them native input. It changes where the task runs, needs a trusted local bridge and does not transfer a partially completed Mac form. [Chrome's debugger extension API](https://developer.chrome.com/docs/extensions/reference/api/debugger) exposes only a subset of CDP.
5. **Lower priority.** [Mac window capture](https://developer.apple.com/documentation/screencapturekit/sccontentfilter) still needs an input and focus strategy on a shared desktop. Hosted browser services move the session elsewhere. Another CDP wrapper retains the current input limitations. Splitting the existing JPEG sockets can improve receipt timing while still leaving old pictures queued.

## The deciding experiment

Use a disposable form with a late cross-origin iframe, a visible click counter, typing, scrolling, a known-rate animation and a background-tab switch. Run it on the Mac over the same path and at the same display size. Compare the JPEG baseline, direct media and a Linux desktop. Collect local pointer time, Chrome receipt, test-page event, rendered marker time and receiver frame gaps. Record no typed content. For WebRTC record the selected route, resolution, jitter buffer delay and packet loss. Check Mac CPU and memory during motion and idle.

Proposed targets are zero missed or duplicated actions in 100 clicks and a typing run, 95% of visible responses within 200 ms, at least 30 distinct updates per second on a 60 fps source, and a fresh usable picture within 500 ms after returning on a healthy connection. A fast receipt with no page event points toward input or page state. A prompt page event with late pixels points toward capture or delivery. A live site can reject or ignore an event even after Chrome accepts it.

## Mac Mini trial

The Mac ran a disposable copy of Second Brain and Chrome 159 with a separate profile. Windows Chrome opened the real browser page over Tailscale Serve. The machines shared a LAN. Ordinary ICE negotiation sometimes picked the LAN, so the benchmark viewer filtered the offer to the Mac's Tailscale IPv4 address. Receiver statistics confirmed a 6 to 7 ms round trip on that route. The released code leaves route selection to ICE. There is no external signaling, STUN or TURN service. A relay, a remote network or a different viewer can give different results.

The Windows viewport was 2560 by 1520. A synthetic application page drew a moving region over a textured background. Each click toggled a colored square and incremented the remote count. Timings run from pointer down to drawing the changed square on the viewer canvas after warmup. At click 100 the page inserted a cross-site iframe. The remote page reported the exact test string typed into it.

| Run | Received pixels | Viewer draws/s | Clicks | Slowest click |
| --- | --- | ---: | ---: | ---: |
| Adaptive JPEG | 1535 by 852 | 45.3 | 100/100 | 155 ms |
| Direct video | 1440 by 799 | 59.2 | 100/100 | 94 ms |
| Direct video with a visible frame counter | 1440 by 799 | 59.6 | 100/100 | 80 ms |

The counter changed about 59.7 times per second across the final sample. During the clicks the 95th percentile frame gap was 23.8 ms and the 95th percentile click response was 75 ms. Video can take several seconds to reach full speed. In a separate tab switch test with normal route selection, Chrome hid the viewer for 8.3 seconds. Control remained held, the first draw came 31 ms after return and a new click had changed the square by 209 ms. Resizing restarted video. Disabling WebRTC and interrupting an established peer both left a working JPEG view. Silent video stalls can take about four seconds to fall back. Background browser tabs can keep using video bandwidth.

The Mac had 8 GB of RAM. Swap allocation stayed near 413 MB, with no new swap-outs during sampling. There was no sustained swapping in this trial. Neither transport reproduced the reported seconds-long lag or dead tab on the job site. The synthetic trial cannot rule out memory pressure under other workloads or a problem with the site's input handling.

### Trying it

Start a fresh Second Brain browser process with the updated plugins and reload the web shell. Save any unfinished work before restarting. Take control in the browser page or popup. **Video** means the page is drawing the tab's WebRTC track. **Live** means it is using the JPEG path. Watching, the chat card and low-memory mode use JPEG. Hand back releases the capture. The browser plugin starts Chrome with `--enable-unsafe-extension-debugging` to load the bundled capture extension through DevTools. Keep the debugging endpoint private. Only video travels through the peer connection. The authenticated socket carries the offer and answer, input and control changes.
