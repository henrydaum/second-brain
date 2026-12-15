# Writing plugins for Second Brain — start here

*For an AI agent (or a person) with no other context.*

## 1. What you are working with

Second Brain is a small kernel, called **the kernel**, that runs **plugins**.
Everything else is a plugin too: the agent loop, the conversations, the
model backends, the tools and the terminal front end (`bundled/plugins/`).
The basics:

- A plugin is a Python file you drop into a folder. The kernel notices it
  within a second or two, checks it, and runs it in its own process.
- Plugin code cannot touch the world directly. It **asks**, through an object
  called `sdk`: `sdk.fs.read(path)`, `sdk.net.http(url)`,
  `sdk.proc.run([...])`. The kernel decides whether to allow each call.
- A plugin can **provide** methods of its own (a *capability*), which other
  plugins call the same way: `sdk.todo.add("buy milk")`.
- A plugin can **require** capabilities; it loads only once something
  provides them, and unloads when they go away.

The repo is the folder this file is in (`docs/..`). You need Python 3.12+
and nothing else: `python3 -m venv .venv && .venv/bin/pip install -e .[dev]`
(Windows: `py -3 -m venv .venv && .venv\Scripts\pip install -e .[dev]`, and `.venv\Scripts\python`
wherever this guide says `.venv/bin/python`).

## 2. Where things go

Everything you write goes in the **data folder**, never in the repo:

| what | where |
|---|---|
| the data folder | `$SECOND_BRAIN_DATA`, else `~/.local/share/second-brain` (Linux), `~/Library/Application Support/Second Brain` (macOS), `%LOCALAPPDATA%\Second Brain` (Windows) |
| your plugins | `<data>/workspace/plugins/<name>.py` |
| your scripts | `<data>/workspace/scripts/<name>.py`, or `<name>/main.py` with helpers beside it |
| files your plugins may write freely | anywhere under `<data>/workspace/` |
| the log | `<data>/logs/second-brain.log` |

While experimenting, point `SECOND_BRAIN_DATA` at a scratch folder so you
start clean: `export SECOND_BRAIN_DATA=/tmp/sb-play`.

## 3. A worked example: two plugins and a script

`kv` keeps values in a JSON file. `todo` requires `kv` and builds a to-do
list on it. Save them as `<data>/workspace/plugins/kv.py` and `todo.py`.

```python
import json

from kernel import Plugin, capability


class Kv(Plugin):
    name = "kv"
    description = "A small key-value store kept in one JSON file in the workspace."
    settings = {"file": {"type": "string", "default": "data/kv.json", "description": "Where the values are kept."}}

    def _load(self, sdk) -> dict:
        try:
            return json.loads(sdk.fs.read(self.settings["file"]))
        except sdk.Failed as exc:
            if exc.code == "not_found":
                return {}
            raise

    @capability("kv")
    def get(self, sdk, key: str, default=None):
        """The value stored under key, or default."""
        return self._load(sdk).get(key, default)

    @capability("kv")
    def set(self, sdk, key: str, value) -> None:
        """Store a JSON value under key."""
        data = self._load(sdk)
        data[key] = value
        sdk.fs.write(self.settings["file"], json.dumps(data, indent=2))
```

```python
import datetime

from kernel import Plugin, capability


class Todo(Plugin):
    name = "todo"
    description = "A to-do list."
    requires = ["kv"]                     # loads only once some plugin provides kv

    def on_load(self, sdk):
        sdk.log.info(f"todo ready with {len(sdk.kv.get('todo', []))} item(s)")

    @capability("todo")
    def add(self, sdk, text: str) -> dict:
        """Add an item; answers the item."""
        items = sdk.kv.get("todo", [])
        item = {"id": len(items) + 1, "text": text, "done": False,
                "added": datetime.date.today().isoformat()}
        sdk.kv.set("todo", items + [item])
        return item

    @capability("todo")
    def done(self, sdk, id: int) -> bool:
        """Mark an item done; answers whether it existed."""
        items = sdk.kv.get("todo", [])
        found = [i for i in items if i["id"] == id]
        for i in found:
            i["done"] = True
        sdk.kv.set("todo", items)
        return bool(found)

    @capability("todo")
    def list(self, sdk, open_only: bool = False) -> list:
        return [i for i in sdk.kv.get("todo", []) if not (open_only and i["done"])]

    @capability("todo")
    def export(self, sdk, path: str) -> str:
        """Write the list as Markdown to path; answers the path written."""
        lines = [f"- [{'x' if i['done'] else ' '}] {i['text']}" for i in sdk.kv.get("todo", [])]
        return sdk.fs.write(path, "\n".join(lines) + "\n")["path"]
```

And a script, `<data>/workspace/scripts/summary.py`:

```python
def main(sdk, title="To do"):
    """How many items are open and done."""
    items = sdk.todo.list()
    done = sum(1 for i in items if i["done"])
    return f"{title}: {len(items) - done} open, {done} done"
```

What to notice:

- **`sdk` is an argument**: hooks are `(self, sdk)`, provided methods
  `(self, sdk, ...)`, your own helper methods take it too (`self._load(sdk)`).
  Never store it (`self.sdk = sdk` is refused).
- **`@capability("todo")`** puts a method into the capability `todo`. The
  capability's name need not be the plugin's name, and one plugin may provide
  several.
- **The class attributes are plain literals** (`name`, `description`,
  `requires`, `settings`, `pip`): the kernel reads them without running
  your code. No `__init__`; set up in `on_load`.
- **Relative paths are in the workspace**, so `data/kv.json` is
  `<data>/workspace/data/kv.json`. Writing there is free.
- **No `open()`, `os`, `pathlib`, `subprocess`, `requests`**: the
  kernel refuses the plugin and tells you the `sdk` call to use instead. The
  pure standard library (`json`, `re`, `datetime`, `collections`,
  `dataclasses`, `math`, `urllib.parse`…) is fine.
- Arguments and return values must be JSON-shaped: text, numbers, booleans,
  None, lists, dicts with text keys, bytes.

## 4. Running the kernel and calling your plugins

To test plugins without the terminal front end, drive the kernel from a few lines of Python.
Save this as `try.py` and run it with the repo on the path and the same data
folder as in §2:
`SECOND_BRAIN_DATA=/tmp/sb-play PYTHONPATH=/path/to/second-brain /path/to/second-brain/.venv/bin/python try.py`
(on Windows, cmd.exe sets variables first: `set SECOND_BRAIN_DATA=%TEMP%\sb-play`, `set PYTHONPATH=C:\path\to\second-brain`, then `C:\path\to\second-brain\.venv\Scripts\python try.py`)

```python
from kernel import log, paths
from kernel.security import Chain
from kernel.run import Kernel


def ask(dialog):                         # stands in for the user: every question reaches this
    if dialog.kind == "approval":        # an approval: dialog.detail has the whole request as data
        print(dialog.title, dialog.body, sep="\n")
        return "once"                    # or "always" (adds to the user's allow-list), "never", or "no"
    print(dialog.title)                  # a plugin's own question (sdk.dialog.ask): answer in its type
    return dialog.default


paths.ensure_layout()
log.setup(console=False)                 # the log goes to <data folder>/logs/second-brain.log
kernel = Kernel(answerer=ask)
kernel.start()                            # loads every plugin; watches the folders


def call(method, *args, **kwargs):
    return kernel.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


try:
    for p in kernel.lifecycle.list():
        print(p["name"], p["state"], p["error"])
    print(call("todo.add", "buy milk"))
    print(call("todo.add", "write the guide"))
    print(call("todo.done", 1))
    print(call("todo.list", open_only=True))
    print(call("scripts.run", "summary.py", title="Today")["value"])   # {"value": ..., "printed": what it printed}
    print(call("todo.export", "/tmp/todo.md"))     # outside the workspace: the plugin's write asks
finally:
    kernel.stop()                         # unloads everything
```

It prints each plugin's state, then the answers:

```
agent active
...                  (every bundled plugin, then yours)
kv active
todo active
...
{'id': 1, 'text': 'buy milk', 'done': False, 'added': '2026-11-24'}
...
Today: 1 open, 1 done
Change files outside the workspace
'todo' wants to write a file: /tmp/todo.md is not in a folder you allowed
(started by you, through todo)
/tmp/todo.md
```

Things to know about this harness:

- `call(...)` is you acting **as the kernel**: those calls are not judged.
  Calls your *plugins* make are judged, every time.
- `ask` plays the user. It gets a dialog; for an approval, `dialog.question`
  has the fields `who` (the plugin asking, e.g. `workspace:todo`), `call`
  (`fs.write`), `title`, `detail`, `args` (the call's arguments by name),
  `chain`, `options`, and `ask` returns `"once"`, `"always"`, `"never"` or
  `"no"`. Without an answerer
  (`Kernel()`), every call that would ask is refused with `sdk.Denied`,
  code `unattended`.
- Outside a plugin the two error classes are
  `from kernel import Failed, Denied`; `call` raises them like any
  SDK call does.
- The body ends with who started the work and which plugins it passed
  through ("started by you, through todo").
- The bundled `http` plugin is the web front end, at http://localhost:8765
  (the command `/web` says where it is, and which browsers are connected):
  a shell page at `/` that shows the kernel's questions and approvals on every
  connected device, one event stream (`/api/events`), and a bridge,
  `POST /api/<capability>/<method>` with the arguments as a JSON object,
  for a listed set of the kernel's own calls (settings, approval modes,
  plugins) — its routes are in `sdk.plugins.describe("http")`, or the
  docstring of `bundled/plugins/http/plugin.py`; `docs/HTTP.md` is the
  full reference for writing pages. A plugin may have web
  pages: a folder plugin's `pages/<page>/index.html` (with any scripts,
  styles and images beside it) opens at `/<plugin>/<page>` (a page named
  `index` at `/<plugin>` too), in a sandboxed
  frame with no network. Its script calls the plugin through
  `await sb.call("name", {args})`, which reaches only the plugin's methods
  marked `@capability(..., kind="page")`; `sb.keep(key, value)` keeps a
  draft on the device, and a link to `/<plugin>/<page>` goes there. A new
  page is announced in the person's Notifications with a link to it; the
  skill `write-a-page` walks through making one.
  `await sb.url("name", {args})` is an address for the bytes such a
  method returns (an image, a video, a PDF), to put in `src`: the method
  returns bytes or `{"data": bytes, "type": "image/png", "size": n}`, and
  if it also takes `offset` and `length` it is asked for a window at a
  time (`sdk.fs.read_bytes(path, offset, length)`), so a video can seek.
  `await sb.panel("/<plugin>/<page>")` opens another page as a popup
  over it; it resolves when the person closes it. A page method that
  yields is read with `for await (const item of sb.stream("name",
  {args}))`; leaving the loop stops it. Mark one `shared=True` when it
  is news from now on (a follow), so every page following it shares one
  reading. One that ends with code "interrupted" lost items while the
  device was away: open it again. A page that shows one of several
  things (a conversation, a folder) puts which in its address with
  `sb.go("?c=5")`, so a reload or back comes back to it: it reads the
  address from `(await sb.ready()).url.search`, and follows back and
  forward in `sb.on("address", ({search}) => ...)`. The shell's bar
  shows Home > the page's title; `sb.crumbs(["Trip planning"])` adds
  the page's own levels after it (`{label, search: "?c=5"}` for one
  that links back to an address).
  Put results in with `textContent`, never `innerHTML`. Every page
  is given the kit's look (plain HTML already looks right). For more,
  `/kit/v1/ui.js` has Preact + HTM components and hooks: `mount(App)`,
  `Page`, `Section`, `List`, `Row`, `Button`, `Field`, `useCall(name,
  args)` (reads, and reads again when the plugin is used),
  `useAction`, `useKept`, `useAddress`. `/http/kit` shows them all, and
  docs/HTTP.md section 3 lists them. A page restyles anything by
  setting the kit's tokens (`:root { --sb-accent: ...; --sb-round: 0 }`)
  or writing its own CSS, which always wins over the kit's; its
  colours follow the person's light or dark choice by themselves.
  The kit's look is Blocky: all mono, square, hard lines.
  `<html data-look="round">` gives a page the other, softer one (round
  corners, a sans face), for variety (a chat's bubbles). The kit
  also has `h()` (`/kit/v1/dom.js`), fields drawn from a settings
  schema (`/kit/v1/form.js`), and two modules for pages that show
  writing: `Code` in `/kit/v1/code.js` (`<${Code} text=${source}
  lang=${languageOf("a.py")} />` in an html template: coloured, with line
  numbers) and `Markdown` in `/kit/v1/markdown.js` (`<${Markdown}
  text=${reply} />`: drawn as elements, so what a model wrote can
  never run). The http plugin's own Settings page
  (`bundled/plugins/http/pages/settings/`) is one to read. Home lists a
  new page at once, and a person viewing a page you edit is offered a
  reload. A page that shows data reads it again in
  `sb.on("changed", fn)`: it is called when the plugin was used
  elsewhere (another device or tab, the agent, a reload). So a page
  method that only reads must write nothing: a write tells every open
  page to read again. An error a page's script throws goes to the log.
  A request over it counts as
  the person's own work. The setting `http.port` names the port (0 turns it
  off); the first time it listens on one, the kernel asks the person. A port
  it stops using refuses requests until a reload or restart frees it. To reach it from another device, the person puts a proxy in
  front (`tailscale serve`) and sets `http.public_url` and
  `http.secret_token`: a request through the proxy must carry the token.
- The bundled `viewer` plugin shows one file in the web front end, as
  what it is: text and code coloured, Markdown drawn (its links to other
  files open in the viewer), CSV and TSV as a table, PDFs drawn page by
  page, images, audio and video, and a download for anything else. Its page is `/viewer/view?path=<path>` (relative paths
  are in the workspace), so to show a file from a page of yours, link to
  it or open it over yours:
  `sb.panel("/viewer/view?path=" + encodeURIComponent(path))`. It reads
  the file again when it changes. Viewing never asks: reading is free. As
  a popup it offers "Show in viewer" (the file as a page) in place of its
  own file picker.
- The bundled `explorer` plugin browses folders: `/explorer/browse?path=<folder>`
  (the workspace with no path). It lists a folder, filters and sorts it,
  finds names in every folder below, and opens a file in the viewer over
  the list. The person can make folders, rename, move, copy, delete and
  upload there (a file dropped on the page uploads). These are the person's
  own calls: free in the workspace, asked about elsewhere, one question per
  upload; a batch stops at the first "no", and nothing is replaced unasked.
  A quiet Drives menu opens Second Brain's own code (Kernel) and the drives.
  The viewer's folder line links back to it. To show a folder from a page of
  yours, link to it or `sb.panel("/explorer/browse?path=" + encodeURIComponent(folder))`.
- The bundled `file_tracker` plugin keeps which files each of your turns changed:
  every `fs` write, move and delete, and the files a command named and
  changed (`run_command` says them on its `changed:` line), and the files you
  viewed (`read_file`, and any tool's attachments), and the files a message names (in `code`, as
  `@path`, or a word with a slash or an extension, when such a file exists:
  "mentioned"). The person sees the ones changed and viewed beside the chat on the web page;
  `file_tracker.list(conversation)` answers the same. It is a record, not a promise: a command that changes
  files it doesn't name (`npm install`) isn't seen, and a file something
  else changed while a command naming it ran counts as the command's.
- **Backups.** The bundled `backups` plugin copies the workspace's files after
  every turn, in any chat, that changed them (not databases, files over 10 MB,
  or what `list_files` skips, such as `node_modules`), unless the person turned
  that off (its setting `automatic`): then only when they press Back up now. If something you did
  went badly wrong, tell the person: on the Backups page (`/backups`) they can
  put back one file or the whole workspace. Restoring is theirs to do; you
  have no tool for it. After a restore the main chat gets a note saying
  which; read the files again before relying on what you saw of them.
- **The main chat, side chats and tasks.** There is one main chat, for good
  (`agent.main()` finds it); the person may open side chats beside it. Each
  conversation keeps its own model (its meta `profile`).
  `agent.say(conversation, text)` appends the person's words and has them
  answered on a thread of the agent's; words said while a turn runs are
  answered by that turn, at its next step. `agent.stop(conversation)` cuts
  a turn short (and keeps one that was about to start from starting); the
  next message sets the conversation going again, and you read where you
  were stopped. A long conversation is summarized for you as it nears what
  your model can read (the profile's "context" parameter, the model's own
  figure, or what an "out of context" error said): the oldest part becomes
  a Compacted node you read as a summary. Nothing is deleted:
  `conversations.read(c, folded=False)` still has every node, and
  `agent.compact(c)` does it on request. The person chats at `/chat` (the
  main chat) and `/chat?c=<id>` (a side chat; the `chat` plugin's page), and
  `/chat?t=<id>` opens a task in its right panel: link to one that way. It
  shows them your words, and the files a turn changed under your answer.
  Your tool calls show as lines in your answer, each opening to what it was
  given and what came back, when the person turns on the chat setting
  `show_tool_calls`; otherwise only while your turn runs, in the one line
  under your answer that says whether you are thinking, writing, or working
  and with which tools. What they type and have not sent is kept for every
  device. Its right
  panel lists the chat's tasks, the scheduled jobs and the chat's files,
  and there they can open a task, message it, stop its turn, mark it done or
  not, or make it a side chat. A file you name in `code` or as a link (a workspace path or a full
  one) opens in the viewer. To show one, put `![what it is](path)` on a
  line of its own: it is drawn there as a preview (text, code, Markdown,
  a picture, sound, video). A link to a page (`/llm/models`) opens it in a
  popup over the chat. To show a browser tab live, put
  `![what you are doing](/browser?tab=NAME)` on a line of its own: a small
  live picture of the tab, which opens the browser page in a popup, where
  they can use the tab too (the skill use-the-browser). Files they attach
  land in the workspace's `uploads` folder and come with their message as
  paths; images (png, jpg, gif, webp), PDFs and audio (wav, mp3) are also
  shown to you, when the model in use takes them. To look at such a file
  yourself, read it with `read_file`: it is attached to the answer
  (`fetch_url` attaches an address ending in one of those types, and an
  MCP tool's pictures come attached too). A
  `[not shown to you: ...]` note says when one was not (too large, gone,
  or a model that takes no files); work on it with a script then. The person sets up models and their API keys at `/llm/models` (the
  Models page); each chat picks one, and new chats start on the default
  (none is set up at first; the first one added is the default until another
  is chosen); the tokens the models used are on the Token usage page (`/llm/usage`),
  and `sdk.llm.usage()` gives a conversation's. They see every tool you are offered at `/agent/tools`, and every
  skill at `/skills`.
- **Skills.** A skill is a folder `<name>/` with a `SKILL.md` (a
  `description:` first line, then the procedure); the context note lists
  them, `use_skill` reads one and `save_skill` writes one. Yours are in the
  workspace's `skills/`; a plugin may ship its own in a `skills/` folder of
  its own (the http plugin's `write-a-page`), which counts while the plugin
  runs and is read where it is. Saving a skill under a plugin's skill's name
  writes your copy, which is used instead.
- **Tasks.** `start_task(title, prompt, fork=True, steps=None)` hands a piece
  of work to a helper that works in the background; it returns at once.
  `steps`, a list of short sentences, starts it with that plan as its `todo` list.
  Start several in one step for independent pieces (six may run at once).
  The main chat and side chats start tasks; a task cannot. A forked task
  starts knowing the conversation as it stood before this turn (and reads
  its cached prefix cheaply), but with less room and your assumptions;
  `fork=False` starts it from its brief alone, with the whole context
  window and clean eyes. Forked is the default, but choose for each task.
  A task is running, paused or stopped. It reports by ending its turn (no
  tool needed): what it said last comes back to you as a report, and you are
  woken to read it, even if your own turn ended meanwhile. A report is
  information, not the person's words. Answer a task's question, or give it
  more, with `message_task` (a running task reads it at its next step; a
  paused or stopped one starts again); close it with `end_task` once its
  work is done. `list_tasks` shows each one's state, its `todo` plan while
  it runs, and what it is doing or said last. Tasks have your permissions; the setting `subagents.unattended` runs
  them unattended instead (the approval mode answers alone; anything it would ask the person is refused). The person
  can open a task and talk with it in their own time: those turns are theirs,
  and their answers stay in the task (so a later report may mention things
  you were never told); words they add while a turn you asked for runs join
  that turn, whose answer still comes to you. They can also stop it (it is
  closed, and nothing comes back to you), mark it done or not done (done is
  stopped; a message opens it again), or make it a side chat of its own.
  After five reports from one task since the person last spoke,
  `message_task` refuses it: tell the person where it stands.
- **Scheduled tasks.** `schedule(prompt, when, title)` (the `timekeeper`
  plugin) starts a fresh task under the main chat at those times ("every day
  at 08:00"; turn the person's words, "tomorrow at noon", into one of its
  forms); `schedules()` lists the jobs, `reschedule(title_or_number, when,
  prompt, title)` changes one and `unschedule(title_or_number)` removes it.
  Tasks have these tools too. A scheduled task runs unattended, is told
  which job it is and whether the person started it by hand, and its report
  is shown to the person in the main chat without waking you, with a
  notification on their devices (the `push` plugin): you see it at your next
  turn there. `schedule(..., notify=False)` (or `reschedule`) makes a job
  silent, for routine work the person does not want to hear about each time:
  its runs report nowhere. The person can switch it on the job's page (the chat's Scheduled tab).
  `schedule(when=..., script="label_email.py")` runs a script from the
  workspace's scripts folder instead of a task: its `main(sdk)`, with no
  model, unattended the same way; what it returns, or its error, comes as a
  notification (none for a silent job). Use it when a script does the whole
  job the same way every time, and try the script by hand first. A script
  whose calls need approval says so at its top, `pre_approve = {"mcp.mcp_call":
  ["gmail/get_thread"]}` (methods it calls, entries as an "Always allow" names
  them); scheduling it then asks the person for all of it at once, and only they
  can allow it. Until they do, its runs are refused before they start. The
  validate tool names what is not allowed yet (`validate("scripts/x.py")`) and
  changes nothing; the person can also allow it on the Permissions page.
  A plugin reaches the person's devices with `sdk.push.send(title, body,
  url)`, or by marking a notice `"push": true` (`sdk.conversations.notify`);
  keep that for what they would want to hear with the app closed. Making and changing jobs is yours: the chat page
  only pauses, runs and deletes them (`timekeeper.pause`, `run_now`,
  `remove`, by the job's id from `jobs_list`). A one-time job run by hand
  has had its run.
- **Your plan.** The plan is your last `todo` call in the conversation
  (`tools.plan(conversation)` reads it); a task's is shown to the person
  when they open the task. An undo takes it back with the turns, and a fork
  of the chat keeps it. A task starts with its `steps` as its plan.
- `python main.py` runs Second Brain with its terminal front end, where
  questions are answered by typing; `python main.py --no-repl` runs it
  headless, logging to the terminal, with nobody to answer questions, so
  anything that asks is refused. Run it from the repo with the same data
  folder:
  `cd /path/to/second-brain && SECOND_BRAIN_DATA=/tmp/sb-play .venv/bin/python main.py`
  (Windows: `set SECOND_BRAIN_DATA=%TEMP%\sb-play` first, then `.venv\Scripts\python main.py`).

## 5. The loop: write, check, fix

1. Save the file. While the kernel is running, it is picked up within a few
   seconds; an edit reloads the plugin and whatever requires it. An edit
   that does not read (a syntax error, a validator refusal) leaves a running
   plugin as it was: the last good copy keeps running, and its `error` says
   "still running the last good copy" and why the new file failed.
2. Look at its **state**: `kernel.lifecycle.list()` from the harness, or
   `sdk.plugins.list()` from a plugin. Each entry has `name`, `state` and
   `error`:

   | state | meaning | what to do |
   |---|---|---|
   | `active` | loaded; its methods can be called | if `error` says "still running the last good copy", fix the file |
   | `pending` | waiting; `error` says for what | provide the missing capability, or see §7 for "needs your approval" |
   | `failed` | the file was refused, or `on_load` raised; `error` has the message, with file and line | fix the file; it is tried again on save |

3. To check a file without loading it:
   `call("plugins.validate", "todo.py")` (a file or plugin folder in the
   workspace's plugins folder, or a full path) answers `ok`, `trusted`, a
   `verdict` in words, `errors` and `warnings` — and `provides` and
   `grants`, the capabilities it offers and the SDK calls the kernel saw in
   its code. Members of a kind are checked against the kind's definition
   here too, and a kind another plugin already defines is an error ("would
   fail to load: the kind 'x' is already defined by 'y'").
4. `sdk.log.info(...)` lands in the log file as `plugin.<name>: ...`;
   anything a plugin `print`s, and tracebacks, as `box.<name>: ...`. What a
   script prints comes back to whoever ran it, as `"printed"` in the answer
   of `scripts.run`; only a failed run's print goes to the log
   (`box.script.<name>`; its `sdk.log` lines are `script.<name>`).

A call either returns its value or raises **`sdk.Failed`** (`exc.error` is
the message, `exc.code` a short reason such as `not_found`,
`invalid_argument`, `timeout`, or `unavailable` when no active plugin provides the
method — the message says so if the plugin exists but is pending or failed;
`exc.retryable` says whether trying again later could help). **`sdk.Denied`** is the kind of `Failed` raised
when a call may not happen; never retry it. Its codes: `refused` (the user said no),
`unattended` (nobody was there to ask, or the work runs unattended), `never`, `lockdown` (refused
without asking: the person's lockdown mode),
`undeclared` (a call your code doesn't show), `protected` (one of Second
Brain's own files), `closed` (a member of a closed kind that only its
definer may call) and `read_only` (a policy doing more than reading).
Every code is in docs/SDK.md, "Error codes".
Catch a failure only when you can do something about it, as `kv._load` does.

## 6. What the SDK offers

The full reference, with every parameter, is **docs/SDK.md**. In short:

| capability | methods | notes |
|---|---|---|
| `sdk.fs` | read, read_bytes, write, write_bytes, list, search, stat, exists, move, delete, mkdir, temp | reading is free anywhere except Second Brain's own records; writing is free in the workspace, the temp folder and the plugin's own storage folder |
| `sdk.net` | http, websocket, send, listen, push, close | one call for everything: `sdk.net.http(url, method="GET", headers=, params=, json=, parse="json", to_file=, timeout=)` → `{status, body, headers}`; a 404 is an answer, not an error; `stream=True` gives a stream instead: `{status, headers}`, then each line as it arrives. A live connection both ways (a chat feed, a browser's DevTools): `sdk.net.websocket(url)` is a stream, first `{id, status, headers}`, then each message, and `sdk.net.send(id, message)` sends on it (docs/SDK.md, "Live connections"). To serve HTTP on this computer: `sdk.net.listen(port, "_handle")` calls `self._handle(sdk, request)` per request and sends the `{status, headers, body}` it returns (docs/SDK.md, "Listening") |
| `sdk.proc` | run, start, status, stop, write, read (a program started with `stdio=True`) | `sdk.proc.run(["git", "status"])` → `{code, stdout, stderr}` |
| `sdk.scripts` | run, run_code, list | `sdk.scripts.run("summary.py", title="Today")` waits and returns `{"value": the script's value, "printed": what it printed}`; `run_code(source, ...)` does the same for source text; a folder script (`scripts/tidy/main.py` + helpers) runs as `run("tidy")`. A script imports another with `from scripts.find import main` |
| `sdk.caller`, `sdk.context`, `sdk.scope` | (attributes) | `sdk.caller` is the plugin that called you; `with sdk.scope(conversation="c12"):` tags every call made inside the block, and `sdk.context` reads the tags (docs/SDK.md, "Who called, and for what") |
| `sdk.timers` | every, cancel, list | `every(60, "mail.poll", {"folder": "inbox"})` has the kernel call one of your own methods every 60 s (1 to 86400) — any method of your class by name, `"_poll"` too; cancelled when you unload |
| `sdk.threading` | start, join, cancel, cancelled | `id = start("_fetch", {"url": u})` runs one of your own methods (private ones too) on a thread, on the chain of the call that started it; `join(ids, timeout=None)` → their results in order, or None if the time ran out; `cancel(id)` ends the command, question or join it waits in (Failed "cancelled"), `cancelled()` tells a loop of your own to stop; at most 32 running at once (docs/SDK.md, "Threads") |
| `sdk.config` | read, write, hide | your settings; a setting declared `"writeOnly": True` is a credential (§8); `hide(value)` reads every secret in a value as "(secret)", for what you send on to a model or a service |
| `sdk.plugins` | list, describe, validate, load, unload, reload, enable, disable, install, uninstall | `describe(name)` lists a plugin's methods and parameters; `disable(name)` turns one off at every start (it asks the person), `enable(name)` back on, with what it needs that was off |
| `sdk.log` | debug, info, warning, error | |
| `sdk.paths` | get | `workspace`, `plugins`, `scripts`, `temp`, `python`… |
| `sdk.info` | list, describe | every method you can call now, built in or from a plugin; `describe("fs.read")` gives its parameters and docs |
| `sdk.approvals` | modes, mode, set_mode | the approval mode; a plugin can offer a mode as a member of the kind `approval_mode` (docs/SDK.md, "Kinds") |
| `sdk.kinds` | list, call, defined | kinds: `list("tool")` names every running member of a kind, `call("tool", name, args)` calls one chosen at run time, `defined()` names the kinds (§9) |
| `sdk.dialog` | ask, approve, check | ask the person something: `ask(title, body, schema={"type": "string"})`, the schema as a setting's (§8) → the answer, or None if they closed it; it waits until answered, with no time limit; `approve(reason)` → True/False, answered as the approval mode says; `check(dialog, answer)` (for a front end) → "" if it fits, else what is wrong |
| `sdk.app` | shutdown, restart | always asks |
| any plugin's capability | `sdk.<capability>.<method>(...)` | `sdk.available()` lists what can be called right now |
| a language model (the `llm` plugin) | ask, chat | `sdk.llm.ask(prompt, system="")` → the reply's text, from the person's default model profile; `chat(messages, tools)` is the stream the agent itself reads |
| a decision model (the `decision` plugin) | noul, choice, score, answer | fast typed judgments, a third of a second each: `noul(state, "Is it a complaint?")` → the chance of yes; `choice(state, question, {option: meaning})`, `score(state, question, [levels])`; `answer(state, {id: question})` asks many at once. Fails when the person has set none up (`/decision/models`). The skill `use-decision-models` says how to use them well |
| a web browser (the `browse` plugin, and your tool `browser`) | page, new_page, pages, navigate, snapshot, find, click, click_at, type, press, select, hover, scroll, resize, back, forward, reload, wait_for, read, url, title, screenshot, upload, enter_secret, evaluate, close | a headless Chrome, Edge, Chromium or Brave. `tab = sdk.browse.page("work")`, `sdk.browse.navigate(tab, url)`, then `sdk.browse.click(tab, "the Sign in button")`: a target is a ref from `snapshot(tab)` ("e12"), what it is in words, found by the decision model, or a CSS selector ("css:#login"). `wait_for(tab, until="() => ...", steady=0.5)` waits for a page that changes by itself, and `press(tab, "r")` presses one character. Each action is judged before it happens, and the person is asked when it would enter a secret or change who can get in, spend money, act in their name, delete or end something, or move data across or bring in software. `enter_secret(tab, target)` has the person type a password, and you never see it. A note after the tool's result says whether each approval was given or refused. A named tab carries on from one run to the next. The person sees the same tabs live on the browser page (`/browser?tab=NAME`) and can use them there while you work: show one in the chat with `![what you are doing](/browser?tab=NAME)` on a line of its own, and when a step is theirs (a passkey, a CAPTCHA), say what to do and end your turn. The skill use-the-browser says more. The `browser` plugin below it (Playwright's names) asks the person for every action, since nothing judges it |
| an MCP server's tools | `mcp_search`, `mcp_call` | the bundled `mcp` plugin offers the tools of the servers in `mcp.servers` (over HTTP, or a program it starts) through two tools, so a server's many tools cost nothing until you need one. Your context note lists every reachable server's tools as `<server>/<tool>`; search by those names (or by words) to read a tool's description and arguments, then call it with `mcp_call` (`{"tool": "drive/search_files", "args": {...}}`). Wrong arguments are refused with the tool's schema. Each server/tool pair asks the person once. A server may also ask the person to confirm a sensitive action while the call runs (Google's do, before sending mail, for example); if they say no, the server is told so and its result says what it did. A server that needs the person to sign in offers no tools, or refuses their calls, until they do; the person sets servers up and signs in on the MCP page (`/mcp`), in a popup of Second Brain's own browser from whatever device they are on, and is sent a notice when one needs it. They are for the model to call, not for plugin code; a plugin calls one through `sdk.kinds.call("tool", "mcp.mcp_call", {"tool": "<server>/<tool>", "args": {...}})` |

Write every call out in full, `sdk.fs.read(...)`. Don't keep `sdk.fs` in a
variable or build method names at run time: the kernel reads your code to see
what it calls, and refuses what it can't see.

A capability you can live without is just try/except — don't put it in
`requires`:

```python
try:
    chart = sdk.charts.draw(rows=rows)
except sdk.Failed:
    chart = ""
```

## 7. What is free, what asks, what is refused

The kernel judges every call your plugin makes, from its real arguments:

- **Free:** reading; logging; your own settings; writing inside the workspace
  and the temp folder; calling plugins whose code the kernel trusts.
- **Needs approval:** writing anywhere else; any web host not on the user's
  allowed list; any command not on it; *changing* another plugin's settings
  (reading them is free); shutting down. The approval mode decides how:
  **ask** (the default) puts it to the user, **lockdown** refuses without
  asking, **yolo** allows without asking, and a plugin's own mode decides for
  itself (**auto**: each plugin judges its own requests with its auto
  policy, allowing, refusing or asking the user, and auto's own judges weigh
  the rest against what the user said. Its reason for asking or refusing is
  in the question, or in the error you get). Work a plugin marks unattended
  (`sdk.scope(unattended=True)`: a schedule's run) is answered by the same mode,
  but what it would put to the user is refused instead, unless the user always
  allowed it. The user's answers are Allow once, Deny once,
  Always allow and Always deny — the "always" ones about a capability
  method (`calculator.add`) or a grant within it (`proc.run: git push`, a
  folder for `fs.write`, a site for `net.http`), for every plugin from then on.
  A question only the user may answer has just Allow and Deny. Work that will
  run unattended can be allowed ahead of time: a plugin's or script's
  `pre_approve`, put to the user by `sdk.approvals.pre_approve`.
- **Never:** Second Brain's own files; the permission lists. (Another
  plugin's secret is not refused: it reads only as `"(set)"`.)

**A yes covers that one call, and nothing is remembered.** A loop over ten
URLs asks ten times. "Always" adds what the button names to the user's list —
the folder; the host (not host:port; loopback addresses are hosts like any
other); the library; or, for a command, the program and its first word if
that is not an option or a path (`git status`, `uname`) — and from then on
such calls are free, in this run and the next, for every plugin. These
standing answers live in `<data>/settings.json` under `kernel.standing`, one
table keyed by capability method (`fs.write`, `net.http`, `proc.run`,
`notes.delete`, and `code` for libraries), each with an allow and a deny
list; only the user's answers add to it (a plugin cannot). The user sees
them, and takes one back, on the Permissions page (`/http/permissions`) or
with `/permissions`; to start clean, they edit or delete that file while the
kernel is stopped. The same file holds `kernel.approval_mode` (the user's choice).

**Libraries outside the pure standard library** (`numpy`, `PIL`, and also
`sqlite3`, `zipfile`, `threading`, `asyncio`) are allowed, but the
kernel cannot see what they do, so the plugin is *untrusted*, and **running
its code needs a yes unless its libraries are on the allowed list**:

- At startup, and whenever the kernel reloads it by itself (its file changed,
  or a plugin it requires did), nobody is asked: it stays `pending` with
  "needs your approval".
- `kernel.lifecycle.load("name", chain=Chain("user"))` from the harness asks
  the answerer. It returns the plugin's entry (read its `state` and
  `error`; a "no" does not raise).
- A "once" is for that one load. The next reload needs a yes again, and so
  does every call *another plugin* makes into it. So in practice answer
  **"always"** for a library you mean to use: then the plugin loads by itself,
  reloads by itself, and is called freely.

Two more things:

- `pip = ["rapidfuzz"]` is installed with pip the first time the plugin
  loads, after one question to the person (docs/SDK.md, "Installing and
  uninstalling").
- Prefer the SDK to a library whenever it can do the job (`sdk.net.http`
  rather than `requests`): what goes through the SDK can be approved call by
  call.

## 8. Settings and secrets

```python
settings = {
    "city": {"type": "string", "default": "Paris", "description": "Where to look up the weather."},
    "units": {"type": "string", "enum": ["metric", "imperial"], "default": "metric"},
    "api_key": {"type": "string", "writeOnly": True, "default": "", "description": "The weather service's key."},
}
```

`self.settings["city"]` holds the value and is kept current: a write
changes it at once, without a reload. `sdk.config.read("city")` reads the
same from the kernel; `sdk.config.write("city", "Oslo")` changes it. From the
harness, `call("config.write", "weather.city", "Oslo")` sets another
plugin's.

Each setting is a JSON Schema (a small part of it): `"type"` is `string`,
`boolean`, `integer`, `number`, `array` (with `items`) or `object` (with
`properties`); `"enum"` lists a choice's values; `"format": "file"` or
`"folder"` makes a string a path; `"writeOnly": True` makes it a credential. The person's screen shows each setting
by its type, and a value that does not fit is refused (docs/SDK.md, "Settings
and secrets").

A setting declared `"writeOnly": True` is a credential. `sdk.config.read("api_key")`
gives your own plugin the value (`""` while it is unset, so
`if not sdk.config.read("api_key")` tells you to ask for it); put it in a
header, the query or the body of `sdk.net.http`. Any other plugin reads only
`"(set)"`. Keep it out of what you return: the kernel hides it in the log, in
error messages and from observers, but not in your results. The value sits in
plain text in `<data>/settings.json`, which plugins cannot read. Always give
an API key, token or password `"writeOnly": True`: without it the value is
still kept in settings.json, but every plugin can read it and nothing hides it.

To get a credential from the person, never ask for it in the chat or with
`sdk.dialog.ask`: the answer would reach you. Write `sdk.dialog.answer(...)`
as the argument of the call that needs it, in run_python:

```python
sdk.config.write("weather.api_key", sdk.dialog.answer("Your weather service key", "From weather.example.com, Account, API keys."))
```

The person sees one question that says where the answer goes; answering it
also approves the call. The value goes there and nowhere else, and you get
back only `(secret)` in its place. A call takes one answer, as an argument
of its own: for two secrets, make two calls. A setting takes one only if it
is declared `writeOnly` (docs/SDK.md, "Asking the person").

## 9. Bigger plugins

- **Helpers:** make the plugin a folder, `plugins/todo/plugin.py`, with
  helper files beside it, imported relatively (`from .render import table`).
  A script does the same as `scripts/todo/main.py` + helpers. A script also
  imports any script beside it as plain Python (`from scripts.browser import
  find`), so a step written once is reused by every script that needs it.
- **Polling:** `sdk.timers.every(300, "todo.sweep")` has the kernel call one
  of your own methods every five minutes; no thread needed. The first run is
  after the first period; a tick still running when the next is due is skipped; the timer goes when the plugin
  unloads (docs/SDK.md, "Timers").
- **Live objects** (an open document, a client) stay in your process: return
  `handle(obj)` and callers get a reference they pass back to your methods.
  **A method that `yield`s is a stream** the caller iterates. Both are shown
  in docs/SDK.md. The generator runs only while its reader asks, one item
  per read and nothing ahead; a read has no time limit, and a generator
  that waits uses `when_closed` to stop when its reader leaves. From the
  harness a stream arrives as a handle: read it with
  `call("stream.next", h)` → `{"items": [the next item], "done": bool}`
  and end it early with `call("stream.close", h)`.
- **Time limits:** a call into a plugin may run five minutes (set
  `timeout = 60` on the class to change it, up to an hour), `on_load` the
  same `timeout` or one minute, whichever is longer; a plugin that runs over
  is stopped. A crash stays in its process, and the plugin is started
  again, up to three times (saving its file, or loading it by hand, starts the count again).
- **Every fixed limit** (sizes, timeouts) is listed in docs/KERNEL.md, §10 "Limits".
- **Other class attributes:** `subprocess = True` (always its own process), `memory_mb = 1024`,
  `storage = True` (a folder of its own, `sdk.paths.get("storage")`,
  written freely, made at install and deleted at uninstall: for a plugin's
  own files, such as a cache or an index, rather than the workspace).
- **Hearing about things after they happen:** `@observe("fs.write")` on
  `def heard(self, sdk, event)` hears every call to a method (`"fs.*"` or
  `"*"` for more), with its arguments, result, caller and the conversation it
  belongs to (`event["context"]`); `@observe("settings")` hears one of its own
  settings changed from outside, and `@observe("plugins")` plugins loading,
  unloading or failing. It can't change anything, and it never hears what its
  own observing caused. docs/SDK.md, "Observing".
- **Kinds:** `@capability("weather", kind="tool")` says what a method is
  for. Whoever cares about tools lists them with `sdk.kinds.list("tool")`
  and calls one with `sdk.kinds.call("tool", name, args)`. A member is an
  ordinary method; a kind is defined by a plugin in its `kinds` attribute
  (or by the kernel: `approval_mode`, `dialog`, `repl`). A member of the
  console's kind `command` (`def name(self, sdk, args)`, returning the text
  to show) runs as `/name args` on the terminal and in the web's command
  bar (on Home, or Ctrl+K). A worked example:

  ```python
  import datetime

  from kernel import Plugin, capability


  class Clock(Plugin):
      name = "clock"
      description = "Tools that tell the time."

      @capability("clock", kind="tool", label="tell the time")
      def now(self, sdk, zone: str = "UTC") -> str:
          """The current time, as an ISO 8601 string.

          Args:
              zone: "UTC" or "local"
          """
          moment = datetime.datetime.now(datetime.timezone.utc)
          if zone == "local":
              moment = moment.astimezone()
          return moment.isoformat(timespec="seconds")
  ```

  Once loaded, `sdk.kinds.list("tool")` includes `clock.now` with its label,
  docstring, parameters and a JSON Schema built from the annotations and the
  `Args:` lines, and `sdk.kinds.call("tool", "clock.now", {"zone": "local"})`
  calls it. A kind nobody defines still loads, with a note in
  `sdk.plugins.list()`. Write the kind's name in quotes; the kernel needs to
  see it. The whole story — defining a kind, closed kinds, approval modes
  and dialogs — is in docs/SDK.md, "Kinds".
- **Answering dialogs, offering an approval mode:** members of the kernel's
  kinds `dialog` and `approval_mode` (docs/SDK.md, "The kernel's kinds").
- **A plain name for a method:** `@capability("notes", label="delete a note")`
  — what the user sees in approval questions instead of `notes.delete`.
- **Your own rule for a method:** `@policy("notes.delete")` on a method
  `(self, sdk, request)` that answers `None`, `sdk.ask(...)` or
  `sdk.never(...)`; the kernel runs it, read-only, before the method
  (docs/SDK.md, "Judging your own methods").
- **Judging your own requests in the auto mode:** a member of the kind
  `auto_policy`, `@capability("notes", kind="auto_policy",
  covers=["notes.delete"])` on `(self, sdk, question, caution, situation)`,
  answering `{"answer": "allow", "ask" or "deny", "why": ...}`, usually
  through `sdk.auto_approve.weigh` (docs/SDK.md, "In the auto approval
  mode").
- **Setting an API key for the person:** pass `sdk.dialog.answer(...)` as the
  key, so the person types it and you never hold it. A key you pass yourself
  is put to the person, or in the auto approval mode goes through only when
  they gave it to you in the conversation.

## 10. When this guide and the code disagree

The code and its tests (`tests/`) are right.
