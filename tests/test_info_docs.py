"""Every built-in SDK method says what it does (tenet 10's calls, described): sdk.info.describe is how an
agent learns the SDK, so an empty doc is a hole in it."""
from kernel import syscalls


def test_every_builtin_has_a_docstring():
    missing = [name for name, (fn, _) in syscalls.methods(syscalls.standard()).items() if not (fn.__doc__ or "").strip()]
    assert missing == []
