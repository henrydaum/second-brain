description: Connect a service or API the person uses (a to-do app, a bank, the weather): its MCP server if there is one, else a plugin around its API, key unseen.

# Connect a service

Use this when the person wants Second Brain to work with a service they use: "hook up my to-do
app", "check my bank balance", "use this weather API". There are two roads. A service that
publishes an MCP server brings its own tools and sign-in, so look for that first. Otherwise write a
plugin that calls its API, with the key in a setting you never see.

## 1. Look for an MCP server

In run_python:

    sdk.mcp.find(query="todoist")["servers"]

It lists matching servers, the known ones first, then the MCP registry's, each with what it needs
(a sign-in, a token). If one does what the person asked, take it: set it up as the
help-with-second-brain skill says, and the person signs in on its page (/mcp?s=<name>). Then find
its tools with mcp_search, and stop here.

If none fits, or theirs cannot do what the person wants, go on.

## 2. Read the API

Find the docs with web_search and read them with fetch_url. Write down:
- The base address, and how a request proves who it is: a key in a header, in the query, or a
  bearer token.
- The two or three endpoints the person's request needs, not the whole API.
- The limits (requests a minute) and what an error looks like.
- What the person must do at the service: make a key, and which permissions to give it. Ask for the
  least that does the job: read-only if they only read.

A service that signs in only through a browser (OAuth, as Google's and most banks' do) is beyond a
plain plugin. Look for its MCP server again, or for a personal access token it offers instead, and
otherwise tell the person.

## 3. Write the plugin

Follow the write-a-plugin skill. What a service adds:

    from kernel import Plugin, capability, policy

    BASE = "https://api.example.com/v1"


    class Todos(Plugin):
        name = "todos"
        description = "The person's tasks in Example Todos: list, add and delete them."
        settings = {
            "secret_key": {"type": "string", "writeOnly": True, "default": "",
                           "description": "An Example Todos API key, from Settings, API, New key."},
        }

        @capability("todos", kind="tool", label="list Example Todos tasks")
        def todos_list(self, sdk, done: bool = False) -> str:
            """The person's tasks in Example Todos, one per line with its id and due date.

            Args:
                done: True for the finished ones instead of the open ones.
            """
            tasks = self._call(sdk, "GET", "/tasks", params={"done": str(done).lower()})
            lines = [f"- {t['title']} (id {t['id']}{', due ' + t['due'] if t.get('due') else ''})" for t in tasks]
            return "\n".join(lines[:50]) or "No tasks."

        @capability("todos", kind="tool", label="delete an Example Todos task")
        def todos_delete(self, sdk, task_id: str) -> str:
            """Delete a task in Example Todos for good.

            Args:
                task_id: The task's id, as todos_list shows it.
            """
            self._call(sdk, "DELETE", f"/tasks/{task_id}")
            return f"Deleted task {task_id}."

        @policy("todos.todos_delete")
        def delete_policy(self, sdk, request):
            """Deleting at the service cannot be undone here, so it asks."""
            return sdk.ask("Delete a task in Example Todos", f"task {request['args']['task_id']}, for good")

        @capability("todos", kind="auto_facts", covers=["todos.todos_delete"])
        def facts(self, sdk, question: dict) -> dict:
            """What deleting a task does, for the auto approval mode: the name, which the id does not tell."""
            task = self._call(sdk, "GET", f"/tasks/{question['args']['task_id']}")
            return {"does": f"delete the task {task['title']}", "copy_kept": "none"}

        def _call(self, sdk, method, path, params=None, json=None):
            key = sdk.config.read("secret_key")
            if not key:
                raise sdk.Failed("no Example Todos key is set: ask the person for one", "unavailable")
            reply = sdk.net.http(BASE + path, method=method, params=params, json=json, parse="json",
                                 headers={"Authorization": f"Bearer {key}"})
            status = reply["status"]
            if status in (401, 403):
                raise sdk.Failed("Example Todos refused the key: it is wrong, expired or lacks a permission",
                                 "refused")
            if status == 429:
                raise sdk.Failed("too many requests to Example Todos: wait a minute", "busy", True)
            if status >= 400:
                raise sdk.Failed(f"Example Todos answered {status}: {str(reply['body'])[:200]}", "bad_response")
            return reply["body"]

- **The key is a setting marked `writeOnly`.** The plugin reads it, and nothing else does: another
  plugin, the log and the model all see "(set)" or "(secret)". Never a file, never a variable you
  print.
- **One tool per thing the person does**, named for the service, so it cannot clash with another
  plugin's ("todos_list", not "list"). Its docstring says what it does and when to use it.
- **Answer text a person could read**: a line per item, cut to a sensible number. Not the raw
  JSON, which costs tokens and hides what matters.
- **A status code is an answer, not an error.** Turn the usual ones into a message that says what
  to do. Only "no reply at all" raises by itself.
- **A tool that acts on the world** (sends, deletes, pays, posts) gets a `@policy` that asks the
  person, as todos_delete does. A plugin may add questions, never remove them.
- **In the auto approval mode** a decision model answers that question, from what the person asked
  for and what the auto facts (facts, above) say would happen. Say what the person would want to
  know and the call does not show: the task's name, who gets the message, how many, whether a copy is
  kept. Only facts: whether it is wanted is not yours to say. The rules: info(topic="sdk", name="In the auto approval mode").

## 4. Put the key in without seeing it

In run_python, with the place to find it in the question:

    sdk.config.write("todos.secret_key",
                     sdk.dialog.answer("Your Example Todos API key", "In Example Todos: Settings, API, New key."))

The person types it into that one question, and it goes into the setting without reaching you.
Never ask for it in the chat. If they paste it there anyway, put it in the setting this way and do
not repeat it.

## 5. Check it with a real call

1. validate, then info(topic="plugins", name="todos") must say active.
2. Call each reading tool once on the person's real data, and read the answer.
3. The first request to a new site asks the person. If the service will be used by scheduled jobs,
   they should answer "Always allow": nobody is there to answer during a scheduled run, so the
   request would be refused.
4. Try a tool that acts only when the person asks for that action.

Then tell the person which tools there are, what they can and cannot do, and that the key is on the
Settings page under the plugin's name. Deleting the plugin removes its settings, the key with them.

## Mistakes to avoid

- Writing a plugin when an MCP server does the job.
- The key in the chat, a file, a log line or an error message.
- Answering raw JSON, or a thousand items.
- A tool that sends, deletes or pays with no question before it.
