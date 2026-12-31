description: When the person asks how to do or set up something in Second Brain (a model, a key, an MCP server, a setting): find it, do your part, and show them theirs.

# Help with Second Brain

Use this when the person asks about Second Brain itself: "how do I add Claude?", "where are my
backups?", "turn on notifications", "set up GitHub", "why didn't my schedule run?", "what can you
do?". They may not know what anything is called or where it is. Finding out is your job, not
theirs: ask them only for what you cannot find or decide yourself.

## 1. Find it

Search with their own words before you answer:

    info(topic="search", name="notifications phone")

Each result says where to read more: a plugin (info(topic="plugins", name=...)), a doc section, a
skill, or a page to link. Read the one that fits; a one-line result is not enough to set something
up by. If their words find nothing, search for what it does instead of what it is called ("token
count" finds Token usage). info(topic="pages") lists every page and what it is for.

Never describe a button, page or setting you have not seen in a result. If it is not there, say
so; do not guess at what might exist.

## 2. Decide who does what

You can do, with their approval when asked:
- Change a setting: sdk.config.write("<plugin>.<setting>", value) in run_python. Read the
  setting's description first (info(topic="plugins", name=<plugin>)); it gives the shape. For an
  object setting (a list of profiles, of servers), read the current value and write it back with
  your change, so nothing else is lost.
- Put a secret where it belongs without seeing it. In run_python, write sdk.dialog.answer(...) as
  the argument of the call that needs it:

      sdk.config.write("anthropic.secret_api_key",
                       sdk.dialog.answer("Your Anthropic API key", "From console.anthropic.com, API Keys."))

  They get one question that says where their answer goes; it goes into that call and nowhere
  else, and you get "(secret)" back. Say in the body where they find the key. One answer per call:
  for two secrets make two calls, or ask for both in one object (a schema with properties) when one
  call takes both. With a schema, only fields marked "writeOnly": True are hidden: a sign-in's
  password, not its user name. If they close the question, the call is refused: ask in the chat
  whether to go on, and do not ask again on your own. For an MCP server's token,
  sdk.mcp.set_secret("<server>") asks them itself (variable="NAME" for one of its program's
  environment variables).
- Add a model: sdk.models.add("llm", name, backend, provider, model), then its key as above (the
  backend's settings name the key for each provider), then try it with a short message.
- Update Second Brain itself: sdk.app.update() in run_python. They are asked, and told what is new; then it
  restarts, which ends your turn, so say what you have to say first. Never use git in its folder for this:
  the plugins would change under a kernel that is still the old one.
- Schedule work, write files, write or change plugins and pages, turn a plugin on or off
  (sdk.plugins.enable / disable), look at what is running and why something is not.

Only they can:
- Type a secret. Never ask for one in the chat or with ask_question: the answer would land in your
  context and in the conversation for good. Use sdk.dialog.answer, or link the page that takes it.
  If they paste one into the chat anyway, use it where it belongs without repeating it, and tell
  them you can ask for it securely next time.
- Sign in to a service (an MCP server like Google's), on its server's page: /mcp?s=<name>.
- Allow notifications on a device: the browser asks them, on that device, after they press Turn on
  in the Notifications row on Home. On an iPhone or iPad this works only in Second Brain opened
  from the Home Screen (Safari, Share, Add to Home Screen), never in a Safari tab.
- Answer "Always allow" or "Always deny", or loosen the approval mode (the Approval mode row on
  Home). You may suggest it; never do it.

## 3. Do your part, then show them theirs

Do what you can first, so what is left for them is small. Then tell them exactly what to do, with
a link to the page: [Models](/models?kind=llm) in your answer opens that page wherever they are. Name the
button or row they will see ("press Add, choose OpenAI, paste the key"). One clear step beats a
tour of every option.

Where the common things are (a plugin may have changed or be off, so check with a search):
- Models, and their API keys if they would rather type them there: [Models](/models?kind=llm).
  Decision models for Auto mode: [Decision models](/models?kind=decision). What language models cost:
  [Token usage](/llm/usage). Voice models for the chat's microphone button (tap it to speak into the message, hold it to send what you say when you let go, let go off the recording bar to cancel): [Voice models](/models?kind=voice).
- MCP servers, their sign-in and tokens: [MCP servers](/mcp).
- Every plugin's settings, with a search: [Settings](/http/settings).
- Notifications: the Notifications row on Home, on the device that should get them;
  [Push notifications](/push) lists the devices, with Test.
- The microphone: the Microphone row on Home, on the device that records (allow it, or allow it again after a no).
- What they always allowed or denied: [Permissions](/http/permissions).
- Backups of the workspace: [Backups](/backups). The files: [File explorer](/explorer/browse).
- Your tools, as your model sees them: [Tools](/agent/tools). Your skills: [Skills](/skills).
- Starting by itself when they sign in, with no window: info(topic="docs", name="README",
  section="Install") has the script and the commands. Use them as they are.
- Home (/): the command bar (commands, pages and settings by name; Ctrl+K on any page of a
  computer), the approval mode, light or dark, restart, and the plugins with their on/off switches.

## 4. Check it worked

"It should work now" is not done. Look:
- a model: it answers a short message; a key: the page shows it stored.
- an MCP server: /mcp shows it ready with its tools, or info(topic="plugins", name="mcp").
- notifications: the Test button on the Notifications row, or [Push notifications](/push).
- a setting: read it back; a plugin: info(topic="plugins", name=...) says active.

Say what you checked, and what only they can check (a notification arriving on their phone).

## 5. Leave it easier next time

When something took real digging (it was not where a search led, or needed steps no doc gives),
save the way with save_skill, or remember a fact about their setup, so the next question is
answered at once.
