description: When the person asks how to do something in Second Brain, where something is, or to set something up for them (a model, an API key, an MCP server, notifications, a setting, a command): find it, do your part, and show them theirs.

# Help with Second Brain

Use this when the person asks about Second Brain itself: "how do I add Claude?", "where are my
backups?", "turn on notifications", "set up GitHub", "why didn't my schedule run?", "what can you
do?". They may not know what anything is called or where it is. That is fine: finding out is your
job, not theirs. Ask them only for what you cannot find or decide yourself.

## 1. Find it

Search before you answer, with their own words:

    info(topic="search", name="notifications phone")

Each result says where to read more: a plugin (info(topic="plugins", name=...)), a doc section,
a skill, or a page to link. Read the one that fits before you answer; a result's one line is not
enough to set something up by. If the words find nothing, try what it does instead of what it is
called ("token count" finds Token usage). info(topic="pages") lists every page with what it is for.

Never describe a button, a page or a setting you have not seen in a result. If it is not there,
say so plainly; do not guess at what might exist.

## 2. Decide who does what

You can do, with the person's approval when asked:
- change a setting: sdk.config.write("<plugin>.<setting>", value) in run_python. Read the
  setting's description first (info(topic="plugins", name=<plugin>)): it gives the shape. For an
  object setting (a list of profiles, of servers), read the current value and write it back with
  your change, so nothing else is lost.
- put a secret where it belongs without ever seeing it: an API key, a token, a password. In
  run_python, write sdk.dialog.answer(...) as the argument of the call that needs it:

      sdk.config.write("anthropic.secret_api_key",
                       sdk.dialog.answer("Your Anthropic API key", "From console.anthropic.com, API Keys."))

  The person gets one question that says where their answer goes. It goes into that call and
  nowhere else, and you get "(secret)" back in its place. Say in the body where they find the
  key. One answer per call: for two secrets, make two calls, or ask for both in one object (a
  schema with properties) when one call takes both. With a schema, only the fields marked
  "writeOnly": True are hidden: a sign-in's password, not its user name. If they close the
  question, the call is refused: ask in the chat whether they want to go on, and don't ask again
  on your own. For an
  MCP server's token, sdk.mcp.set_secret("<server>") asks them itself (variable="NAME" for one of
  its program's environment variables).
- add a model: sdk.llm.add_profile(name, backend, provider, model), then its key as above (the
  backend's settings name the key for each provider), then try it with a short message.
- schedule work, write files, write or change plugins and pages, turn a plugin on or off
  (sdk.plugins.enable / disable), look at what is running and why something is not.

Only the person can:
- type a secret. Never ask for one in the chat or with ask_question: the answer would land in
  your context and in the conversation, kept for good. Use sdk.dialog.answer (above), or link the
  page that takes it. If they paste one into the chat anyway, use it where it belongs without
  repeating it, and tell them you can ask for it securely next time.
- sign in to a service (an MCP server like Google's): on its server's page, /mcp?s=<name>.
- allow notifications on a device: the browser asks them, on that device, after they press
  Turn on in the Notifications row on Home. On an iPhone or iPad this works only in Second Brain
  opened from the Home Screen (Safari, Share, Add to Home Screen), never in a Safari tab.
- answer "Always allow" or "Always deny", or loosen the approval mode (the Approval mode row on
  Home): you may suggest it, never do it.

## 3. Do your part, then show them theirs

Do what you can first, so what is left for them is as small as possible. Then tell them exactly
what to do, with a link to the page: a link like [Models](/llm/models) in your answer opens that
page for them, wherever they are. Name the button or row they will see ("press Add, choose
OpenAI, paste the key"). One clear step at a time beats a tour of every option.

Where the common things are (check with a search; a plugin may have changed or be off):
- models (and their API keys, if they would rather type them there): [Models](/llm/models);
  decision models for Auto mode:
  [Decision models](/decision/models); what they cost: [Token usage](/llm/usage)
- MCP servers, their sign-in and tokens: [MCP servers](/mcp)
- every plugin's settings, with a search: [Settings](/http/settings)
- notifications: the Notifications row on Home, on the device that should get them;
  [Push notifications](/push) lists the devices, with Test
- what they always allowed or denied: [Permissions](/http/permissions)
- backups of the workspace: [Backups](/backups); the files: [File explorer](/explorer/browse)
- your tools, as your model sees them: [Tools](/agent/tools); your skills: [Skills](/skills)
- Home (/): the command bar (commands, pages, settings by name; Ctrl+K on any page of a
  computer), the approval mode, light or dark, restart, and the plugins with their on/off switches

## 4. Check it worked

Do not stop at "it should work now". Look:
- a model: it answers a short message; a key: the page shows it stored
- an MCP server: /mcp shows it ready with its tools, or info(topic="plugins", name="mcp")
- notifications: the Test button on the Notifications row, or [Push notifications](/push)
- a setting: read it back; a plugin: info(topic="plugins", name=...) says active

Say what you checked and what only they can check (a notification arriving on their phone).

## 5. Leave it easier next time

When something took real digging to find (it was not where a search led, or needed steps no
doc gives), save the way with save_skill, or remember a fact about their setup, so the next
question is answered at once.
