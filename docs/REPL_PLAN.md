# The REPL as a kernel-defined kind — plan

*2026-11-23. A plan for Henry's review; nothing here is built. It also answers "which conversation is the person's?" and lists the basic commands. Research: ~/research/turn/attended.md (the old app's sessions, "attended", notifications; DeepSeek's equivalent).*

## Will the dialog pattern work for the REPL? Yes.

The terminal belongs to the kernel, as the approval question and the mode switch do. So, as for those: the floor defines a **closed kind**, `repl`, and one plugin declares a member. The floor is the only caller.

    class Console(Plugin):
        name = "console"

        @capability("console", kind="repl")
        def run(self, sdk):
            """The terminal's main loop."""
            while True:
                line = sdk.terminal.read("> ")
                ...
                sdk.terminal.write(reply)

Two shapes are possible. I recommend the second.

**A. The floor reads each line and calls the member with it.** The floor owns the prompt and the loop; the member answers a line with text or a stream. It looks smallest, but the floor must then also decide what happens when an approval arrives while you are typing, when a subagent finishes between lines, and how a form is shown — terminal behaviour creeping into the kernel.

**B. The floor hands the terminal to the member.** When the app starts on a terminal, the floor calls the member's `run(self, sdk)` once — on a chain whose root is the person, with no time limit — and offers two built-in calls that only that plugin may use:

- `sdk.terminal.read(prompt="")` → the next line the person types. It waits as long as it takes, and the caller's clock stops meanwhile, as for a dialog. End of input raises `Failed`, code `closed`.
- `sdk.terminal.write(text)` → prints. May be called at any time, from any of the plugin's calls — so a notice can appear while the prompt is waiting.

Everything about how the terminal behaves — the prompt, streaming the model's words, slash commands, forms, how an approval is shown — is then plugin code, replaceable like any plugin. The kernel's part is two calls and one start-up line.

**Details of B**

- *Who holds the terminal.* The running plugin with a `repl` member; if two have one, the first by name, and the other gets a note in `plugins.list` (the rule for approval-mode names). No member, or no terminal (a service, a test): the app runs headless, as today.
- *Approvals.* The console is also a member of the floor's `dialog` kind. Its dialog method writes the question and reads the answer with the same two calls. Two reads can then be waiting at once (the main loop's and the dialog's): the newest read gets the next line, then the older one resumes, and the floor reprints its prompt. That stack is the only cleverness in the kernel part.
- *The chain.* `run` starts on the root "user". The person at the terminal *is* the user, so this is the one place the kernel itself can say so. Everything the console starts inherits it.
- *Leaving.* When `run` returns, or the person ends input, the app shuts down in the usual order.
- *Cost in the kernel:* about 110 lines — `floor/syscalls/terminal.py` (read, write, the stack; about 70), the kind's definition (5), main.py (25), limits and docs. The kernel would be about 9,560 of 10,000.

## Which conversation is the person's

In the old app this was never an attribute of a conversation. A *session* (one per front-end surface) pointed at its current conversation; "attended" meant "this session is the one a person last drove"; and what kept a subagent out of the chat was a filter in the front-end base class that dropped every event from a session whose key began with `spawn_subagent:`. DeepSeek has no flag at all: the client follows one session id, a child is its own session, and its completion reaches the parent as one notice.

The new design already works the DeepSeek way, and I would keep it rather than add `user = True`:

- **"The person is here" is a fact about a front end — the conversation it follows — not about a conversation.** The console holds "my current conversation" and reads `conversations.follow(it)`. A subagent writes to its own conversation, so it cannot appear in the parent's stream. Nothing needs filtering.
- **The user stamp is a tag.** The console starts every turn with `sdk.scope(by="user", frontend="console", conversation=c)`; a subagent's turn runs under `scope(by="agent", conversation=child)`. Nodes record who acted.
- **Everything else reaches the person as a notification.** A turn that ends in a conversation no front end is following raises *one* notice — its final text, the conversation's id, and how to open it — through the `frontend` kind's `show`. A subagent's end raises none: its parent's tool is waiting for it and appends the report to the parent.

Three things in the conversations plugin must change to make that true (plugin code, no kernel): it must tell a front end's follow from a tool's; it must send one notice per finished turn instead of every node; a notice needs an addressee and an origin. And one rule must be decided for approvals from work nobody is watching: the old app refused them outright, and so does DeepSeek. I propose the same, done with what the kernel already has: the tools that start unattended work (`spawn_subagent`, later the timekeeper) live in a small plugin whose `min_approval_mode` is lockdown, so everything beneath that link in the chain is refused rather than asked.

## The basic commands

A kind `command`, defined by the console: `def run(self, sdk, conversation, args)`. The first set, all in the console plugin:

| command | does |
|---|---|
| `/new [title]` | start a conversation and switch to it |
| `/list` | the conversations, newest first, with the current one marked |
| `/switch <id>` | follow another conversation (a subagent's too — the "peek") |
| `/fork [node]` | fork here, or at a node, and switch to the fork |
| `/undo [node]` | move the head back; with the vcs plugin, revert the files too |
| `/title <text>` | name the conversation |
| `/stop` | stop the turn in progress |
| `/mode [name]` | show or change the approval mode |
| `/plugins` | what is loaded, and why anything isn't |
| `/help`, `/quit` | |

A command runs at once, mid-turn included, and is recorded in the conversation as a CommandRun node. The console remembers its current conversation in a setting and returns to it at the next start, as the old app did.

## Decisions

1. Shape **B** for the REPL (the floor hands over the terminal; two calls) — yes?
2. No `user = True` on conversations; the front end's followed conversation is the person's, everything else notifies — yes?
3. Unattended work is refused approvals, by putting its starting tools in a lockdown plugin — yes?
