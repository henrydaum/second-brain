"""What was asked for, and by whom: the part of the state called `asked_for`.

It comes from where the work began. Each plugin on the chain that knows what was asked says so, with an auto intent (a
method of the kind auto_intent, defined in plugin.py): the agent gives the person's words in the chat, the timekeeper the
job, http says when an agent's browser pressed the button. They add up, from the start of the chain on, and none takes
another's place. What a plugin outside the bundled ones says is put as its own claim, beside what the chain shows.
(Measured on 2027-01-01, on 22 chains with two that know: all of them together 20 right, the first alone 14, the last 15.)

When none of Second Brain's own plugins speaks, the chain itself tells (fallback): the button or the command the person
used, by the tag `by_hand` and what that method says it does, or else the plugin that acts by itself and what it is for.
It is never the method being judged: a request held against itself always fits.
"""


def gathered(said, describe) -> dict:
    """{"asked_for": ...} and, from who gave them, {"part_of": words of an agent's that the request is a step of} and
    {"came_about_by": [the steps on the way that led to the request]}.

    Args:
        said: [(the plugin's entry in plugins.list(), what its auto intent returned)], from the start of the chain on.
        describe: The fallback, called when it is needed.
    """
    ours = [what["asked_for"] for plugin, what in said if plugin["tree"] == "bundled"]
    parts = ours or [describe()]
    parts += [{"according_to": f"the plugin {plugin['name']}: {plugin['description']}", "it_says": what["asked_for"]}
              for plugin, what in said if plugin["tree"] != "bundled"]
    if len(parts) > 1:                                       # one list: a chat's messages are entries of it already
        parts = [[entry for part in parts for entry in (part if isinstance(part, list) else [part])]]
    part_of = [what["part_of"] for _, what in said if what.get("part_of")]
    steps = [what["step"] for _, what in said if what.get("step")]
    return {"asked_for": parts[0], **({"part_of": part_of[-1]} if part_of else {}), **({"came_about_by": steps} if steps else {})}


def own_words(asked) -> list:
    """What the person themselves said, from `asked_for`: not another computer's agent, nor what a plugin claims."""
    return [m["said"] for m in asked if isinstance(m, dict) and "said" in m and "from" not in m] if isinstance(asked, list) else []


def fallback(sdk, question, plugins) -> str:
    """What the chain itself tells of how the work began. plugins: {name: its entry in plugins.list()}."""
    tags, chain = question["context"], question["chain"]
    if chain["root"] not in ("user", "plugin", "kernel"):
        return f"Work on {chain['root']} asks for this. What was asked for there is not known here."
    if tags.get("by_hand") and not tags.get("turn"):         # (what goes on in a turn that a button began is not by hand)
        return _by_hand(sdk, tags["by_hand"])
    links = chain["links"]
    name = next((n for n in links if plugins.get(n, {}).get("tree") != "bundled"), links[0] if links else "")
    if not name:
        return "Second Brain does this by itself, to load a plugin that was added or changed."
    what = f"The script {name[7:]}" if name.startswith("script:") else f"The plugin {name}"
    about = plugins.get(name, {}).get("description")
    return f"{what} does this by itself." + (f" What the person has it for: {about}" if about else "")


def _by_hand(sdk, name) -> str:
    """The button or the command the person used, in words: 'photos.delete_album' is a page's method or a command."""
    plugin, _, method = name.partition(".")
    try:
        about = next((m for m in sdk.plugins.describe(plugin)["methods"] if m["name"] == name), {})
    except sdk.Failed:                                       # it stopped since
        about = {}
    does = " ".join((about.get("doc") or "").split("\n\n")[0].split())[:400]
    does = f', "{does}"' if does else "."
    if about.get("kind") == "command":
        return f"The person did this by hand: they typed the command /{method}{does}"
    return f"The person did this by hand, on the page of the plugin {plugin}. The button they used: {name}{does}"
