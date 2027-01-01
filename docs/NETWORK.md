# The network

A person can run Second Brain on several computers. Each running Second Brain is a **node**, with its own files, plugins, chats and settings. Connected nodes can use each other. This is the guide to doing that, for agents and for whoever writes a plugin. It assumes you know the SDK ([SDK.md](SDK.md)).

```python
win = sdk.node("Windows")
win.fs.read("notes.md")                                      # a file on Windows
win.proc.run(["git", "status"], cwd="C:/Code/site")          # a command on Windows
sdk.network.copy("Windows:~/Pictures/cat.jpg", "cat.jpg")    # a file, from Windows to here
```

Three rules explain the rest:

1. **Every plugin has a place, this node or another, and you call it the same way.** A plugin that runs on Windows can be used here as if it were installed here (§3).
2. **`sdk.node("Windows")` is that node's whole SDK.** Its files, commands, plugins, chats and settings, with the names and arguments you know.
3. **The node that does the work decides whether it may.** If it has to ask the person, the question goes to where the work started (§5).

Contents:

1. Calling another node
2. Copying files
3. Using a plugin from another node
4. Giving another node a job
5. Who decides, and who is asked
6. Connecting two computers
7. When something goes wrong
8. Limits
9. How it works
10. Not done yet

## 1. Calling another node

```python
sdk.network.nodes()                        # every node: its name, its id, whether it is connected, its platform, the machine it is on
sdk.network.ping("Windows")                # does it answer now? The milliseconds it took, or why it does not (§7)
win = sdk.node("Windows")                  # may be kept in a variable, unlike sdk itself
win.plugins.list()                         # the plugins there
win.plugins.describe("photos")             # what one of them offers: each method, its arguments and what it does
win.photos.crop("cat.jpg", width=400)      # a call
win.tools.search_files("TODO", path="C:/Code/site")      # the agent's tools work there too
```

An agent needs no Python for a single step. Its tool `run_on_node` uses any of its tools on another node, or one that only that node has:

```
run_on_node("Windows", "edit_file", {"path": "notes.md", "old": "at 9", "new": "at 10"})
```

- **Names** are as `nodes()` gives them, in any case. `sdk.node("here")` is this node. The person can change a name. A plugin that keeps something about a node keeps its `id`, which never changes.
- **What you name is on the node you call**: a path, a command, a setting, the id of a chat. `win.fs.read("notes.md")` reads from the workspace on Windows, and a command runs in Windows' shell.
- **What can cross** is JSON and bytes. A method that yields gives you a stream, as it does here, and leaving the loop ends it there too. A live object, such as a page of the browser, stays on its node: what you get stands for it in further calls to that node.
- **Tags** set with `sdk.scope(...)` go along. `win.scope(...)` is the same thing.
- **What only works for code on its own node**: `threading`, `timers`, `terminal` and `net.listen`. A script can run there and use them (§4). For a setting, give its whole key: `win.config.read("agent.max_steps")`.

## 2. Copying files

```python
sdk.network.copy("Windows:~/Pictures/cat.jpg", "cat.jpg")      # from there to here
sdk.network.copy("report.pdf", "Windows:~/Desktop/")           # from here to there, into a folder
sdk.network.copy("Windows:C:/Code/site", "site")               # a folder and what is in it
```

Paths are written as for `scp`: the node's name, a colon, the path there. A path with no name in front is on this node. A file or folder of any size arrives whole or not at all, and the person is asked at most once. If the file changes while it is copied, the copy fails with `conflict`, and you try again.

- A folder that exists already is copied into, as `scp -r` does: `copy("Windows:C:/Code/site", "site")` makes `site/site` if `site` is there.
- These stay behind: `.git`, `node_modules`, `__pycache__` and the other folders `fs.list` skips, and links. On a Mac or Linux a program may need its execute permission again.

To read or change a text file you need no copy: `read_file` and `edit_file` work on it there (§1). To see a picture that is there, `read_file` it there too. Two copies are not kept the same. For a project that is worked on from both computers, use git, or work on the one copy from here.

## 3. Using a plugin from another node

```python
sdk.network.use("photos", "Windows")       # once. The person can type /network use photos from Windows
sdk.photos.crop("cat.jpg", width=400)      # photos is a plugin here now, and does its work on Windows
```

From then on `photos` counts as a plugin of this node. Other plugins can say `requires = ["photos"]`, its tools are offered to the agent, and its commands work.

- **It is a real plugin**: a small file in `workspace/plugins/`, written by the network, with the same methods, each passing the call on. Don't edit that file. Change the plugin on Windows, and the file here follows within a few seconds.
- **It works there**, with the files and settings of that node. A path you give it is a path on Windows, so copy a file over first, or pass its content.
- **It comes and goes with its node.** When Windows is away, `photos` stops here, and so does every plugin that requires it. They start again when it is back.
- **It can take the place of a plugin this node has.** The one here keeps its settings and data, and `sdk.network.use("photos", "here")` goes back to it. This is how one node uses another's models: `sdk.network.use("llm", "Mac Mini")`.
- A plugin that serves the person at a screen, such as `http` or `console`, can't be used from another node. Each node has its own.

For a call now and then, `sdk.node("Windows").photos.crop(...)` is enough.

**Writing a plugin on another node.** A plugin is a file in `workspace/plugins/`, there as here. Write it there, with `run_on_node` and the tools you would use here, and it loads there within a few seconds. Or write it here, try it, and move it:

```python
sdk.network.copy("plugins/render.py", "Windows:plugins/")     # one that is a folder: "plugins/render"
sdk.fs.delete("plugins/render.py")                            # or there would be two of that name here
sdk.network.use("render", "Windows")                          # a plugin here again, which now works on Windows
```

- **What it had here stays behind**: its settings and its data. Set what it needs there: `win.config.write("render.folder", "D:/clips")`.
- **To change it later**, edit the file there. What uses it here follows.
- **One that stays `pending` there** needs a yes, because it uses something that the kernel can't see into, such as `numpy`. A plugin that loads by itself asks nobody. `win.plugins.load("render")` puts the question to the person here.

## 4. Giving another node a job

Send the work to where the data is. Each call makes a trip over the connection, so one that does much beats many that do little.

| the job | how to give it |
|---|---|
| one step | a call: `win.proc.run(["pytest", "-q"], cwd="C:/Code/site")` |
| several steps you can write down now | a script that runs there |
| something to be worked out on the way | tell the agent there: `message_node` |
| something that takes more than ten minutes | start it there and look in on it: `win.proc.start` |
| something that will come up again | a plugin there (§3) |

**A script.** `run_code` runs the `main` of the text you give it on that node. In it, `sdk` is that node's.

```python
code = """
def main(sdk, folder):
    files = sdk.fs.list(folder, recursive=True, files_only=True, details=True, limit=0)["entries"]
    return sorted(files, key=lambda f: f["size"], reverse=True)[:5]
"""
biggest = win.scripts.run_code(code, folder="~/Pictures")["value"]       # and what it printed is in "printed"
```

**A long job.** `proc.run` ends a command after ten minutes at the latest. `proc.start` starts one and returns at once, and it goes on there by itself.

```python
job = win.proc.start(["ffmpeg", "-y", "-i", "film.mov", "film.mp4"], cwd="jobs", label="Convert film.mov")
win.proc.status(job["id"])       # whether it still runs, its code, and the end of what it printed
```

- Any later script of yours can ask by the id, also after a restart here. `win.proc.stop(id)` ends it.
- An agent doesn't wait for it. It gives the waiting to a task (`start_task`), whose report wakes the chat. The skill `run-a-long-job` goes through all of it.
- It ends when Second Brain on that node restarts. For work that must go on after that, or that will come up again, write a plugin there (§3). It does the work on a thread (`sdk.threading.start`), keeps what is still to be done in a file, and goes on with it in `on_load`. What it runs then needs the person's Always allow, as nobody may be there to ask.

**In words.** Your tool `message_node(node, text)` talks with the agent there. It works in a chat of its own, with that node's files, tools and model, and its answer comes back into your chat as a message.

```
message_node("Windows", "The build in C:/Code/site fails since this morning. Find out why and fix it. Tell me what the cause was and which files you changed.")
```

- **It returns at once.** End your turn or go on with something else. The answer wakes you, even if your turn is over by then. Don't wait for it or poll.
- **It goes on.** Each message to that node from the same chat of yours continues the same chat there, so the two of you can work something out together. Neither sees the other's chat, only what is said, so tell it all it needs and copy files over first.
- **To answer you, that agent ends its turn.** What it says last is what you get. If it starts tasks of its own, their results reach you as further answers.
- **Nobody can approve anything for it.** Its turns are unattended (§5). It says which step was refused. You can then make that one call yourself, `sdk.node("Windows").proc.run(...)`, and the person is asked here.
- After 10 answers from one node without a word from the person, `message_node` refuses, and it is time to tell the person where it stands.
- An answer that is ready while the two are not connected is kept, and arrives when they are again.

The person sees both sides: the messages in your chat, and on the other node a chat named after yours ("Mac Mini: Fix the site"), where they can also write to that agent. That stays between the two of them.

From a script or a plugin, which have no chat to answer into, start a chat there yourself and follow it: `win.conversations.create(title)`, `win.conversations.follow(chat)`, then `win.agent.say(chat, text)`.

**Several nodes at once.** Start a thread for each. Threads take a function by its name, so this is a script: save it in `scripts/`, or run its text with `sdk.scripts.run_code(code)["value"]`.

```python
def main(sdk):
    nodes = [n["name"] for n in sdk.network.nodes() if n["connected"]]
    threads = [sdk.threading.start("_version", {"node": name}) for name in nodes]
    return dict(zip(nodes, sdk.threading.join(threads)))

def _version(sdk, node):
    return sdk.node(node).proc.run(["git", "--version"])["stdout"].strip()
```

## 5. Who decides, and who is asked

The node that runs a call judges it like any other call there: by its free folders, the person's standing answers, and its approval mode.

- What is free there runs. What is always denied there is refused, and so is all that needs a yes while that node is in lockdown.
- When it has to ask, the question goes to the node where the work started, and to no other. There the approval mode has the first word (yolo and auto may allow it, lockdown refuses it), and then the person. When nobody is there to answer, the call is refused.
- **Through a node in between** it is the same. When the Mac Mini calls Windows and that calls the Tower, a question of the Tower's goes to the Mac Mini ("On Tower, through Windows"). Windows passes it on, and neither its approval mode nor the person there answers it.
- **What a plugin or script there asks the person** (`sdk.dialog.ask`, `sdk.dialog.answer`) goes the same way, and what they type goes back to it. No approval mode answers that.
- **In auto**, the node where the work started judges the call as it would judge the same one there, by what was asked for where it began. The node that works says what the call would do: its files, its plugins, and the auto facts of a plugin there that asks about its own methods. Auto on the node that works passes the question on without judging it, and judges only what nobody could be asked about. What it refuses fails with the reason, and what it is unsure of goes to the person with the reason.
- **Always allow** is kept on the node that does the work. From then on it covers that action there, whichever node wants it.
- **Only your own calls can ask.** An agent on another node that you sent a message works unattended: what would need a yes there is refused, on both computers. That holds for all it does in that chat because of your message, its tasks too. What the person writes in that chat themselves is answered attended, as anywhere.
- Other work marked unattended is never asked about either. Before you schedule such work, do it once while the person is there, so that they can choose Always allow.

**Connected nodes trust each other fully.** Each can do on the other what the person's own agent can do there. Connect only the computers of one person.

## 6. Connecting two computers

The person does this once, on the page `/network` of the web app. Each computer has to run Second Brain.

1. On one of them, choose **Connect a computer**, then **Use Tailscale** or give an address, and copy the invitation. It works once, within ten minutes.
2. On the other, open the same page and paste it under **I have an invitation**.

Either computer can be the one that invites, as long as the other can reach it. From then on the two find each other again by themselves, after a restart or a lost connection, and each can call the other. With three computers, connect each pair.

The address is where the other computer reaches the one that invites:

- **[Tailscale](https://tailscale.com)** on both. The page's button gives the computer its address, by running `tailscale serve --bg --https=8443 8790`. The address is then `https://<its Tailscale name>:8443`.
- **Another way to have an `https://` address** that leads to port 8790 of that computer, such as a reverse proxy.
- **Two nodes on the same computer**: `http://127.0.0.1:8790`.

In the terminal the same is `/network invite <address>` on one, and `/network join <invitation>` on the other.

The address is kept, so it is given once. The page also shows which computers are connected to each other and which plugin one uses from another, and it is where the person tests a connection, removes a computer or chooses what to use from it. A connected computer's own page there also has its controls: its approval mode, updating, restarting or quitting Second Brain on it, and a switch for each of its plugins. They are ordinary calls of that computer's SDK, such as `sdk.node("Windows").app.restart()`, so it judges them as any other, and what has to be asked is asked here. After quitting, it has to be started on that computer itself. The command `/network` does the same in words: `/network use photos from Windows`, `/network ping Windows`, `/network remove Windows`.

What a computer is called is its setting `network.name`, at first the computer's own name. It can be changed at any time, and the connected computers learn the new name, for the plugins they use from it too. A script that has the old name written in it has to be changed by hand. If two computers have the same name, the others call the second one "Windows 2", and so does a computer that is given the name of a connected one.

## 7. When something goes wrong

What fails on another node arrives as the same `sdk.Failed` or `sdk.Denied`, with the code it had there ([SDK.md](SDK.md), "Error codes") and "On Windows: " in front of its message. These codes are about the network itself:

| code | worth trying again | what it means |
|---|---|---|
| `not_found` | no | no node has that name. The message lists the ones there are |
| `unreachable` | yes | the node is not connected, so the call was not made |
| `timeout` | yes | `ping` got no answer for 5 seconds |
| `connection_lost` | no | the connection ended during the call, which may have run. Look before you repeat it |
| `unavailable` | yes | the plugin is not running on that node just now |
| `busy` | yes | that node is running as many calls for other nodes as it can |
| `too_large` | no | more than 10 MB in one call. Use `sdk.network.copy` for files, and pass anything else in parts |
| `conflict` | yes | the file changed while `sdk.network.copy` was copying it |
| `not_crossable` | no | a value that is neither JSON nor bytes, or a live object of a third node |

## 8. Limits

- A call, its result and each item of a stream can hold 10 MB, which is about 7 MB of bytes.
- A node runs about 30 calls from other nodes at once, and connects to about 30 nodes.
- Each plugin used from another node takes about 20 MB of memory here.
- The person at a node is asked one question at a time. A second one waits until the first is answered. One that is asked on another node holds up none here.
- A live object given to another node is kept there for you until its plugin stops. Take what you need from it rather than many of them.
- `@observe` hears the calls made on its own node. An observer that passes on what it hears to another node, where one does the same back, never stops. Leave out what `network` calls (`event["caller"]`).
- A question put to the person can only be answered by them: `sdk.dialog.answer` does nothing from another node.
- To a plugin, any call from another node comes from `network`: that is its `sdk.caller`. `sdk.context["from_node"]` says which node.

## 9. How it works

The kernel knows nothing of other computers. `sdk.node(name)` turns each call into `sdk.network.call(name, method, args, kwargs)`, and the plugin `network` ([bundled/plugins/network/](../bundled/plugins/network/)) does the rest.

- Two nodes share one WebSocket. The one that joined opens it, and opens it again whenever it is lost. Calls go both ways on it, as JSON messages.
- On the other side, the network plugin makes the call with `sdk.plugins.call`. The kernel there judges it like any call, with the tags of the work it belongs to.
- Each pair of nodes has a key of its own, made when they were joined and kept with the secrets of both. A node is known by an id it made for itself, and its name is only what people and code call it. Removing a node deletes the key here, and the other node can't connect any more, though it lists this one as away until it is removed there too.
- Talking is a plugin of its own, `node_talk` ([bundled/plugins/node_talk/](../bundled/plugins/node_talk/)), and uses the network like any other plugin. `message_node` calls `node_talk.hear` on the other node, which puts the words in a chat there and wakes its agent. When that turn ends, the other node calls `node_talk.hear_back` here.
- The port (setting `network.port`) is open on `127.0.0.1` only. What gives it an address for others, such as Tailscale, also encrypts it.

| file | what it does |
|---|---|
| `plugin.py` | the connections, the calls both ways, the questions, and the methods and the command above. Its docstring lists the messages. |
| `messages.py` | how values cross: JSON, bytes, live objects |
| `standin.py` | writes the plugin files of §3 |
| `tailscale.py` | gets the computer an address from Tailscale |
| `pages/index/` | the page `/network`. `map.js` draws the computers |
| `skills/run-a-long-job/` | how an agent runs a job of hours on another node |

The tests are `tests/plugins/test_network_plugin.py` (two real nodes) and `tests/kernel/test_nodes.py` (`sdk.node` and `plugins.call`).

## 10. Not done yet

- **Joining all at once.** A new computer is connected to one other. It should learn of the rest from it.
- **One chat on several computers.** Two agents talk, each in a chat of its own (§4), but a chat can't be opened or taken along to another node.
- **Other people's nodes.** That needs a way to share only some plugins, and to say who answers the questions.
