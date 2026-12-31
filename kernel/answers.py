"""Route a dialog answer to its destination and hide it in the result. Dispatch retains the policy checks."""
from typing import Any

from kernel import observers, values
from kernel.dialogs import Dialog
from kernel.plugin import LABEL_MARK
from kernel.sdk import Denied, Failed
from kernel.security import Chain, Question
from kernel.syscalls import config
from kernel.syscalls.dialog import ANSWER


def schema_of(dispatcher, chain: Chain, method: str, args: list, kwargs: dict) -> dict:
    """What an answer with no schema of its own asks for: a config.write's setting, else one secret line."""
    key = kwargs["key"] if "key" in kwargs else args[0] if args else None
    if method != "config.write" or not isinstance(key, str):
        return {"type": "string", "writeOnly": True}
    owner, short = config.resolve(dispatcher.caller(chain), key)
    if (spec := config.declared(dispatcher, owner).get(short)) is None:      # before anyone types it in
        raise Failed(f"no setting '{owner}.{short}' is declared", "not_found")
    return dict(spec)


def fill(dispatcher, chain: Chain, method: str, answer: dict, args: list, kwargs: dict) -> tuple[list, dict]:
    """The call's arguments with the person's answer in its marker's place: asked now, if no approval asked it."""
    if "value" not in answer:
        ask(dispatcher, chain, method, answer, None)
    args, kwargs = list(args), dict(kwargs)
    (args if isinstance(answer["at"], int) else kwargs)[answer["at"]] = answer["value"]
    return args, kwargs


def ask(dispatcher, chain: Chain, method: str, answer: dict, question: Question | None) -> None:
    """Put a dialog.answer's question to the person, saying where the answer goes, and keep the answer in
    'answer'. 'question': the approval the call needs, which answering gives (one question, not two)."""
    prompt, title, schema = answer["ask"], answer["ask"]["title"], answer["ask"]["schema"]
    if not chain.attended or not dispatcher.dialogs.can_answer(chain):
        raise Denied(f"'{chain.caller}' needs your answer to \"{title}\" for {method}, and nobody was there to "
                     f"give it{' (the work runs unattended)' if chain.unattended else ''}", "unattended")
    approves = question and f"Answering also allows this, once: {question.title}" + \
        (f" ({question.detail})" if question.detail else "")
    asker = "The assistant" if "agent" in chain.links else \
        "A script" if chain.caller.startswith("script:") else f"The plugin '{chain.caller}'"
    told = f" {asker}, which asks, is not given {'it' if schema.get('writeOnly') else 'the hidden fields'}." \
        if answer["to"] != chain.caller and values.has_secret(schema) else ""
    body = "\n\n".join(filter(None, [prompt["body"],
                                     f"Your answer goes only to {answer['where']}.{told}", approves]))
    value = dispatcher.dialogs.ask(Dialog(title, body, schema, detail={"who": chain.caller, "chain": str(chain),
                                                                         "context": dict(chain.tags)}), chain)
    chain.check()
    if value is None:
        raise Denied(f"you did not answer \"{title}\", so {method} was not made", "refused")
    answer["value"] = value = values.expand(schema, value)
    answer["secrets"] = [s for p in values.secret_parts(schema, value) for s in observers.strings(p) if s]
    observers.ANSWERS.update(answer["secrets"])


ORIGINS = {"bundled": "it comes with Second Brain", "installed": "an installed plugin",
           "workspace": "written in the workspace, by the agent or you"}


def _is_answer(value: Any) -> bool:
    return isinstance(value, dict) and len(value) == 1 and isinstance(value.get(ANSWER), dict)


def prepare(dispatcher, chain: Chain, method: str, args: list, kwargs: dict) -> dict | None:
    """The marker of the one answer a call waits for (dialog.answer), and where it sits: {"ask", "at"}, or None."""
    found = [{"ask": v[ANSWER], "at": i} for i, v in enumerate(args) if _is_answer(v)]
    found += [{"ask": v[ANSWER], "at": k} for k, v in kwargs.items() if _is_answer(v)]
    if len(found) > 1:
        raise Failed("a call takes one sdk.dialog.answer(...); make a call for each answer", "invalid_argument")
    if any(_is_answer(x) for v in [*args, *kwargs.values()] for x in (v.values() if isinstance(v, dict) else
                                                                       v if isinstance(v, list) else ())):
        raise Failed("sdk.dialog.answer(...) is an argument of its own, never inside a list or dict: ask for the "
                     "whole value (an object schema), or call a method that takes the one secret", "invalid_argument")
    if found:
        prompt = found[0]["ask"]
        prompt["schema"] = prompt.get("schema") or schema_of(dispatcher, chain, method, args, kwargs)
        return found[0]


def plugin_destination(box, label: str, named: dict) -> tuple[str, str]:
    origin = ORIGINS.get(box.tree, "from " + box.tree)
    return box.name, f"the plugin '{box.name}' ({origin}), to {label}{_others(named)}"


def destination(caller, method: str, fn, named: dict) -> tuple[str, str]:
    """Who a built-in hands an answer to, and how the question says it: a setting is read by its owner alone."""
    if method.startswith("scripts."):
        raise Failed("an answer can't go into a script, which hands back what it likes: put "
                     "sdk.dialog.answer(...) in the call that needs the answer", "invalid_argument")
    if method == "config.write" and isinstance(named.get("key"), str):
        owner, _, short = named["key"].rpartition(".")
        owner = owner or caller.name
        if f"{owner}.{short}" not in values.SECRETS:
            if named.get("value") == "(your secret)":
                raise Denied(f"a secret typed for a call goes only into a setting declared writeOnly, which "
                             f"{owner}.{short} is not: every plugin could read it", "never")
            return owner, f"the setting {owner}.{short}"
        return owner, f"the setting {owner}.{short}, which only " + \
            ("Second Brain reads" if owner == "kernel" else f"the plugin '{owner}' reads")
    return "kernel", f"Second Brain itself, to {getattr(fn, LABEL_MARK, '') or method}{_others(named)}"


def shown(named: dict) -> dict:
    """A call's arguments as policies, questions and observers see them: an answer's marker as "(your answer)"."""
    return {k: ("(your secret)" if isinstance(s := v[ANSWER].get("schema"), dict) and values.has_secret(s) else
                "(your answer)") if _is_answer(v) else v for k, v in named.items()}


def _others(named: dict) -> str:
    """The call's short plain arguments, as a question shows where an answer goes: " (key: notes.api_key)"."""
    shown = [f"{k}: {str(v)[:80]}" for k, v in named.items() if v not in ("(your answer)", "(your secret)")
             and isinstance(v, (str, int, float)) and not isinstance(v, bool)][:3]
    return f" ({', '.join(shown)})" if shown else ""


def hidden(value: Any, answer: dict | None) -> Any:
    """What a call returned, with the person's answer (dialog.answer) hidden in it: the asker never gets it."""
    if not answer or not answer["secrets"]:
        return value
    exact = set(answer["secrets"])    # a short secret: hidden where it stands alone
    long = (s for s in exact if len(s) >= observers.SHORTEST)
    return observers.redact(value, tuple(sorted(long, key=len, reverse=True)), exact)
