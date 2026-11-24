"""Turn the model's lines into a script the kernel can run: main(sdk, state), with the last
expression's value kept. (What it prints, the kernel hands back itself.) Pure: no SDK."""

import ast
import textwrap

HEADER = '''import json

timeout = {timeout}


def main(sdk, state):
    _result = None
'''

HEADER_LINES = HEADER.count("\n")      # how far the model's first line is moved down

FOOTER = '''
    try:
        json.dumps(_result)
    except (TypeError, ValueError):
        _result = repr(_result)
    return {"result": _result, "state": state}
'''


def script_for(code, timeout):
    """The script text for the model's code (SyntaxError if it does not parse)."""
    tree = ast.parse(code)
    if tree.body and isinstance(tree.body[-1], ast.Expr):          # the last line's value comes back
        last = tree.body[-1]
        tree.body[-1] = ast.Assign(targets=[ast.Name(id="_result", ctx=ast.Store())], value=last.value,
                                   lineno=last.lineno, col_offset=last.col_offset)
    body = ast.unparse(ast.fix_missing_locations(tree)) if tree.body else "pass"
    return HEADER.format(timeout=max(1, min(int(timeout), 3600))) + textwrap.indent(body, "    ") + "\n" + FOOTER
