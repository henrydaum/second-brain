description: Give yourself a new tool by writing a plugin - the contract, the loop (write, validate, check it is active, call it) and what the usual refusals mean.

# Write a plugin

Use this when you need a tool that does not exist and the need will come back (for a one-off,
run_python is enough). A plugin saved in the workspace's plugins folder is checked and loaded by
itself within a second or two, and its tools are offered to you from your next step on.

## 1. Make sure it is not there already

- info(topic="tools") lists every tool you have; info(topic="plugins") every plugin and its state.
  A plugin that exists but is not running says why.

## 2. Read the contract, then an example

- info(topic="sdk") lists the sections of the SDK guide. Read at least "A plugin", "Marking a
  member" (under Kinds) and "What gets refused, and what to write instead":
  info(topic="sdk", name="A plugin").
- Read one small working plugin before writing your own. info(topic="plugins", name="code")
  shows the file of the code plugin; read it with read_file. The app's docs/templates/plugin.py is a
  commented starting point.

## 3. Write it

Save it as plugins/<name>.py in the workspace, or plugins/<name>/plugin.py when it needs helper
files beside it (imported as `from .helper import thing`; a single file imports no siblings).

    from kernel import Plugin, capability


    class Weather(Plugin):
        name = "weather"                          # lowercase letters, digits, _
        description = "Looks up the weather."     # one line

        @capability("weather", kind="tool", label="look up the weather")
        def forecast(self, sdk, city: str, days: int = 3) -> str:
            """The forecast for a city, day by day. Use when the person names a place.

            Args:
                city: The city's name, e.g. "Paris".
                days: How many days ahead, 1 to 7.
            """
            reply = sdk.net.http("https://api.example.com/forecast",
                                 params={"q": city, "days": days}, parse="json")
            if reply["status"] != 200:
                raise sdk.Failed(f"the weather service answered {reply['status']}", "unavailable")
            return "\n".join(f"{d['date']}: {d['summary']}" for d in reply["body"]["days"])

What matters:
- kind="tool" makes the method a tool. Its docstring is what you (and every later model) will
  read: first line what it does and when to use it; an Args: line for every parameter.
  Annotate the parameters (str, int, bool, list[str], ...): the tool's schema is built from them.
- Every method takes `sdk` after self; hooks are on_load(self, sdk). Write every call out in
  full, sdk.fs.read(...), sdk.net.http(...); never keep sdk or a part of it in a variable.
- Files, network, commands, settings: only through sdk (sdk.fs, sdk.net, sdk.proc, sdk.config).
  Pure standard library (json, re, datetime, collections, posixpath's pure functions) is fine.
- Return text a model can read, or JSON values; raise sdk.Failed(message, code) when it cannot
  do the job, with a message that says what to do instead.
- A method that deletes, sends, pays or posts gets a @policy that asks the person, and auto facts
  that says what it would do, which the auto approval mode judges by. The connect-a-service skill
  shows both; info(topic="sdk", name="In the auto approval mode") has the rules.
- State that changes at run time is set up in on_load, not __init__; guard it with
  `from threading import Lock` - calls can arrive at the same time.
- To do several things at once, or keep working after a call returns, run your own methods on
  threads: id = sdk.threading.start("_fetch", {"url": url}), then sdk.threading.join(ids) for
  the results. Never threading.Thread (it makes the plugin untrusted). To poll on a clock:
  sdk.timers.every(60, "_poll").

## 4. Validate, and check that it is active

1. validate(path="<name>.py") (or "<name>/"). It says whether it passes, whether it is trusted,
   and the plugin's state. Fix and save again until it passes. A "note: nobody defines the kind
   'tol'" means a misspelt kind: the method loaded, but it is not a tool.
2. Give it a second or two, then info(topic="plugins", name="<name>"): the state must be
   "active". "failed" comes with the reason; "pending" says what it waits for.
3. Only then rely on it.

## 5. Call it

The tool appears from your next step under its method's name - forecast above (or
weather__forecast if another tool already has that name).
Call it once on a real case and read the answer. From run_python it is also callable as
sdk.weather.forecast(city="Paris").

## On another computer

A plugin can live on another of the person's computers, where its data or its programs are. The steps
are the same, with each tool run there: run_on_node("Windows", "write_file", {"path":
"plugins/weather.py", "text": ...}), then "validate" and "info". Afterwards, in run_python,
sdk.network.use("weather", "Windows") makes it a plugin here too, and its tools yours. More:
info(topic="docs", name="NETWORK", section="Using a plugin from another node").

## What the usual refusals mean

When validating or loading:
- "imports 'os', which reaches the outside world without the SDK" (also pathlib, shutil,
  subprocess, socket, requests, open()): use sdk.fs, sdk.paths, sdk.proc, sdk.net instead; the
  message names the SDK call to use.
- "self.sdk", "x = sdk", "db = sdk.db": pass sdk as an argument and write calls out in full.
- A call with a computed name (sdk.call(...)), or sdk.kinds.call with a kind that is not in
  quotes: the kernel must see in the code what the plugin calls.
- "__init__", "def on_load(self)", a @capability method without sdk: see section 3.
- "is already defined by": another plugin defines that kind; use a different kind name.
- "nobody defines the kind 'tol'": a misspelt kind. The plugin loads, but its method is not a tool.
- "Loads, but not trusted", then pending with "needs your approval": it imports a library the
  kernel cannot see into (numpy, sqlite3, zipfile, asyncio, threading other than its locks). Prefer rewriting it with the SDK. If the library is truly
  needed, tell the person which library and why; loading it needs their yes.

When it runs (these are answers, not bugs to work around):
- sdk.Denied "refused": the person said no. "lockdown": the approval mode refuses without
  asking. "unattended": nobody was there to ask (a helper, a scheduled job, startup: work marked sdk.scope(unattended=True) never reaches the person), or the person closed the question. "never":
  it is never allowed (another plugin's secrets). "protected": reading one of Second Brain's own files (changing one is "never").
  "undeclared": the code makes a call the kernel could not see in it. "closed": only the kind's
  definer may call that member. Never retry a Denied; say what was refused.
- sdk.Failed "unavailable": nothing active provides that capability right now. Every code, and
  whether trying again can help, is in docs/SDK.md, "Error codes".
- An HTTP error status (404, 429) is an answer in reply["status"], not an exception.

## Before you say it works

Call the tool on a real input and read the result. Tell the person what the plugin does, where
the file is, and anything it will ask them for (new websites, commands, settings).
