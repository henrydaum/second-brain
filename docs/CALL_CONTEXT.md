# Why the context belongs on the chain — a case, not a build

*2026-11-22. Henry: "Why not just pass an object along using the function args? Why does the kernel need to do this? Don't add this yet, but try to convince me." Nothing here was built when this was written.*

*Built the same day, as sketched below: `sdk.caller`, `sdk.context`, `with sdk.scope(...)`. The reference is docs/SDK.md, "Who called, and for what". Not built: cancellation, budgets, and dropping the "user" root.*

## The short answer

Because the chain already exists for the same reason. The floor carries provenance — who called whom — precisely because plugins cannot be trusted to pass it along, and because what it says must be true. A conversation id, a turn number, a budget, a stop signal are provenance's payload: facts about the work a call belongs to. They have the same two needs, and the same home.

## Six reasons

**1. Every plugin in between would have to forward it.** With arguments, the context reaches the database only if the agent passes it to the todo tool, and the todo tool passes it to `db.insert`, and so on down. A plugin that does not care — a helper, a search, a router — has to carry a parameter it never reads, or everything beneath it goes blind. One plugin that forgets breaks the chain for all below. That is the bug the chain was built to end: the floor carries the links because no plugin can be relied on to.

**2. What the caller says is not what the floor knows.** The database plugin needs to know *whose* table a CREATE makes, so that an uninstall can drop it and one plugin cannot write into another's rows. A tool can tell the database "I am the agent"; only the floor knows it is the todo tool. Conversation ids can be taken on trust — that is stupidity, not malice — but identity, budgets and "a person is present" cannot. `sdk.caller` is one word and it cannot be forged.

**3. A tool's signature is the model's schema.** Every parameter of a tool is a field the model sees and may fill. A `context` parameter on fifty tools is fifty places to hide it from the schema by convention, and fifty chances for the model to fill it in anyway. This is the junk you fear, spread across every plugin instead of kept in one place.

**4. Scripts, timers and dialogs have no arguments to thread.** A script the REPL runs calls `sdk.notes.add("...")` — there is no context parameter and should not be. A timer's tick starts with no caller. A dialog answered from Telegram belongs to a conversation the floor can name and the front end can not pass. The chain goes through all of these already; arguments do not.

**5. Cancellation and budgets cannot be arguments at all.** The stop button means "cancel turn 12, wherever it is running now." A running call does not re-read its arguments; it can only ask the floor. A deadline, a token budget, a dollar budget are the same: they are properties of the work, read while it runs. These are kernel jobs in any design. Once the chain carries tags for them, the conversation id costs nothing extra.

**6. The old app proves the need.** It had `session_key`, `conversation_id` and `user_id` on every execution and every ledger row, `for_session` context lending, and `sdk.session.get()` in every tool. Twenty of the store's sixty-nine plugins read it. A convention would have to be followed by all twenty, and by every plugin written later by a model.

## Keeping it from filling with junk

The worry is right: a mutable bag handed down a chain collects garbage. So it should not be a bag, and it should not be mutable.

    sdk.caller                                  # "todo": the plugin that called this method
    sdk.context                                 # {"conversation": "c12", "turn": 12}: a read-only copy
    with sdk.scope(conversation="c12", turn=12):
        sdk.kinds.call("tool", name, args)      # everything beneath sees the tags

- Tags are set for a *scope*: they ride the calls made inside the `with` block and vanish when it ends. A plugin cannot leave a tag behind, so nothing accumulates over a plugin's life.
- A scope can add or shadow a tag for what is beneath it; it cannot remove a parent's tag. The front end's conversation id survives whatever a tool does.
- Values are JSON scalars, a handful of keys, a kilobyte in all. Anything bigger belongs in a database row the tag points at.
- The floor reads only the tags it owns (a cancel flag, later a budget). It does not know what "conversation" means. The kernel stays agent-agnostic.

Cost in the kernel: a `tags` dict on `Chain`, a scope stack in the box that merges into outgoing calls, `sdk.caller` and `sdk.context` as two read-only attributes. About sixty lines, no new syscall.

## And "user" (your point 9)

Agreed, and it follows from the above. Today the root of a chain is "user" only when the test harness says so; a plugin's own thread or timer gets "plugin", and the only difference it makes is the wording of the approval question ("started by you" against "a plugin on its own"). Only the floor's own calls are unattended. So the "user" root is already a label, and a label the front end is the right one to put on: `with sdk.scope(by="user")`, or whatever the word is, and the floor's own "user" root can go. If a plugin claims a person is there when none is, the worst outcome is a misworded question on a screen nobody is watching, which now waits until someone answers it. That is stupidity, not a breach, and the kernel gets simpler for it: two roots instead of three.

## If you are not convinced

Then the convention is: every tool, hook and command takes a `context` dict as its first argument after `sdk`; the agent fills it and strips it from the schema; the database trusts what it is told about ownership. It works for the agent loop. It does not work for scripts, timers, the stop button or budgets, and those will come back to this page.
