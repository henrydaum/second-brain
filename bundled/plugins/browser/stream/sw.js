// The service worker of Second Brain's stream extension. The browser plugin runs its action on a tab over DevTools
// (Extensions.triggerAction), which is what lets an extension capture a tab: the action gets the tab's stream and
// hands it to the offscreen document, which films it (offscreen.js). A window identifies
// the requested tab only while it contains exactly one tab.
//
// The extension runs "split": a private tab's profile (a sign-in) has its own worker and offscreen document.

let making = null;                       // the offscreen document being made: one at a time, as only one may be

function offscreen() {
  making = (making || Promise.resolve()).catch(() => {}).then(async () => {
    if (!(await chrome.offscreen.hasDocument())) {
      await chrome.offscreen.createDocument({ url: "offscreen.html", reasons: ["USER_MEDIA"],
                                              justification: "Films tabs for Second Brain's browser page." });
    }
  });
  return making;
}

offscreen();                             // at each start of this worker, so the plugin finds the document early

chrome.action.onClicked.addListener(async (tab) => {
  const say = (message) => chrome.runtime.sendMessage({ to: "offscreen", window: tab.windowId, ...message }).catch(() => {});
  try {
    await offscreen();
    // Chrome can open a second tab between the plugin's check and this action.
    const tabs = await chrome.tabs.query({ windowId: tab.windowId });
    if (tabs.length !== 1 || tabs[0].id !== tab.id) return say({ error: "Window changed" });
    say({ stream: await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id }) });
  } catch (e) {
    say({ error: String((e && e.message) || e) });
  }
});
