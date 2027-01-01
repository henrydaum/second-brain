"""The stand-in for a plugin that runs on another node: a plugin file here with its name and methods, each of which
makes the same call there. To the kernel it is a plugin like any other, so what requires it, its tools and commands,
an edit while it runs and turning it off all work as they always do.
"""
import textwrap

QUOTES = '"""'


def source(node: str, plugin: dict, closed: set) -> str:
    """The file's text. 'plugin' is what sdk.plugins.describe says of the plugin on its node; 'closed' are the kinds
    whose members answer to one caller there, which no call from here is: those members are left out."""
    name = plugin["name"]
    title = "".join(part.capitalize() for part in name.split("_"))
    about = plugin["description"].strip().rstrip(".")
    lines = [
        f"# The network plugin wrote this: {name} runs on the computer {node}, and each call here is passed on to it.",
        f"# It is written again when {name} changes there, so an edit here is lost. To stop using it: /network use {name} here",
        "from __future__ import annotations",
        "",
        "from kernel import Plugin, capability",
        "",
        "",
        f"class {title}(Plugin):",
        f"    name = {name!r}",
        f"    description = {f'{about}. (Runs on {node}.)' if about else f'Runs on {node}.'!r}",
        "    requires = ['network']",
        "    timeout = 3600.0                     # its own limit counts, there",
    ]
    if plugin["kinds"]:
        lines.append(f"    kinds = {plugin['kinds']!r}")
    lines += ["", "    def on_load(self, sdk):", f"        sdk.network.need({node!r}, {name!r})"]
    for method in plugin["methods"]:
        if method["kind"] not in closed:
            lines += _method(node, method)
    return "\n".join(lines) + "\n"


def _method(node: str, m: dict) -> list[str]:
    """One method: the same name, parameters and words, and a body that calls it on its node. What a tool shows comes too."""
    provides, _, name = m["name"].partition(".")
    marks = [repr(provides)]
    if m["label"]:
        marks.append(f"label={m['label']!r}")
    if m["kind"]:
        marks += [f"kind={m['kind']!r}", *(f"{key}={value!r}" for key, value in m["meta"].items())]
    takes, gives, optional = [], [], False
    for p in m["parameters"]:
        text = p["name"] + (f": {p['annotation']}" if p["annotation"] else "")
        if p["name"].startswith("**"):
            gives.append(p["name"])
        else:
            gives.append(f"{p['name']}={p['name']}")
            if not p["required"]:
                text, optional = f"{text} = {p['default']!r}", True
            elif optional and "*" not in takes:          # one that must be given, after one that may be left out
                takes.append("*")
        takes.append(text)
    returns = f" -> {m['returns']}" if m["returns"] else ""
    call = f"sdk.node({node!r}).call({', '.join([repr(m['name']), *gives])})"
    if m["kind"] == "tool" and not m["stream"]:
        call = f"sdk.network.bring({node!r}, {call})"
    return ["",
            f"    @capability({', '.join(marks)})",
            f"    def {name}({', '.join(['self', 'sdk', *takes])}){returns}:",
            *_doc(m["doc"]),
            f"        {'yield from' if m['stream'] else 'return'} {call}"]


def _doc(text: str) -> list[str]:
    if not text:
        return []
    text = text.replace("\\", "\\\\").replace(QUOTES, '\\"\\"\\"')
    if "\n" in text or text.endswith('"'):
        text += "\n"
    return (textwrap.indent(QUOTES + text + QUOTES, " " * 8)).split("\n")
