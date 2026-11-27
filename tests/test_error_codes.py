"""Errors have one list.

Tenet 12: every code the kernel raises is in docs/SDK.md, "Error codes", and comes as the class
(Failed or Denied) and with the retryable the table gives it. The kernel's source is read, not run:
each Failed(...) or Denied(...) it builds, and each wire-form error dict ({"kind", "code", ...}).
"""
import ast
import inspect
import re
from pathlib import Path

from kernel import Denied, Failed

ROOT = Path(__file__).resolve().parent.parent
PASSED_ON = {("kernel/wire.py", "error_of"), ("kernel/wire.py", "raise_error")}   # carry a code made elsewhere
DEFAULTS = {"failed", "denied"}                     # what Failed() and Denied() say when given no code


def table() -> dict:
    """{code: (class, retry)} from SDK.md's table."""
    text = (ROOT / "docs" / "SDK.md").read_text(encoding="utf-8")
    section = text.split("### Error codes", 1)[1].split("\n#", 1)[0]
    rows = re.findall(r"^\| `([a-z_]+)` \| (Failed|Denied) \| (yes|no|depends) \|", section, re.M)
    assert rows, "SDK.md has no error-code table"
    return {code: (cls, retry) for code, cls, retry in rows}


class _Finder(ast.NodeVisitor):
    def __init__(self, rel: str) -> None:
        self.rel, self.inside, self.found = rel, [""], []

    def visit_FunctionDef(self, node) -> None:
        self.inside.append(node.name)
        self.generic_visit(node)
        self.inside.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def _note(self, cls: str, code, retry, line: int) -> None:
        if (self.rel, self.inside[-1]) not in PASSED_ON:
            self.found.append((cls, code, retry, f"{self.rel}:{line}"))

    def visit_Call(self, node) -> None:
        name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        if name in ("Failed", "Denied"):
            kw = {k.arg: k.value for k in node.keywords}
            self._note(name, node.args[1] if len(node.args) > 1 else kw.get("code"),
                       node.args[2] if len(node.args) > 2 else kw.get("retryable"), node.lineno)
        self.generic_visit(node)

    def visit_Dict(self, node) -> None:
        keys = [k.value if isinstance(k, ast.Constant) else None for k in node.keys]
        if "kind" in keys and "code" in keys:
            d = dict(zip(keys, node.values))
            denied = isinstance(d["kind"], ast.Constant) and d["kind"].value == "denied"
            self._note("Denied" if denied else "Failed", d["code"], d.get("retryable"), node.lineno)
        self.generic_visit(node)


def raised() -> list:
    """(class, code node, retryable node, where) for every error the kernel builds."""
    found = []
    for path in [ROOT / "main.py", *sorted((ROOT / "kernel").rglob("*.py"))]:
        finder = _Finder(path.relative_to(ROOT).as_posix())
        finder.visit(ast.parse(path.read_text(encoding="utf-8")))
        found += finder.found
    return found


def _literal(node):
    return node.value if isinstance(node, ast.Constant) else node


def test_every_code_the_kernel_raises_is_in_the_table_as_it_is_raised():
    codes, wrong = table(), []
    for cls, code, retry, where in raised():
        code, retry = _literal(code), _literal(retry)
        if not isinstance(code, str):
            wrong.append(f"{where}: give a literal code ({cls} without one says {cls.lower()!r})")
        elif code not in codes:
            wrong.append(f"{where}: {code!r} is not in SDK.md's table")
        elif cls != codes[code][0]:
            wrong.append(f"{where}: {code!r} is raised as {cls}; the table says {codes[code][0]}")
        elif codes[code][1] == "yes" and retry is not True:
            wrong.append(f"{where}: {code!r} is retryable by the table; pass True")
        elif codes[code][1] == "no" and retry not in (None, False):
            wrong.append(f"{where}: {code!r} is never retryable by the table")
    assert not wrong, "\n".join(wrong)


def test_every_code_in_the_table_is_one_the_kernel_raises():
    made = {_literal(code) for _, code, _, _ in raised()}
    assert set(table()) - DEFAULTS - made == set(), "rows nothing raises: take them out of SDK.md"
    assert inspect.signature(Failed.__init__).parameters["code"].default == "failed"
    assert inspect.signature(Denied.__init__).parameters["code"].default == "denied"
    assert DEFAULTS <= set(table())
