"""A tiny script for the SDK tour's script scene to run: the tour runs it with
keyword arguments, by another entry, and in the background."""
timeout = 20


def main(sdk, word="hello", times=1):
    """Repeat a word."""
    return " ".join([word] * times)


def who(sdk):
    """Who is running me? The chain of callers, as the floor sees it."""
    return sdk.approvals.in_force()[0]["mode"] + " / " + sdk.fs.read("tour/child_note.txt")


def wait(sdk, seconds=10):
    """Take a long time (until stopped)."""
    sdk.proc.run(["sleep", str(seconds)], timeout=seconds + 5)
    return "woke up"


def stumble(sdk):
    """Fail: read a file that is not there."""
    return sdk.fs.read("tour/no_such_file.txt")


def private_helper(text):
    return text.upper()
