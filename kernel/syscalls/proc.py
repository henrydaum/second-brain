"""proc — run commands, and start ones that keep running.

The kernel builds the invocation from 'shell' rather than letting a plugin wrap
its own: None runs the argv as given; "default" is /bin/sh (cmd.exe on
Windows); "powershell" is pwsh; "cmd" is Windows only. Commands get the
kernel's own environment minus variables that look like credentials (…KEY,
…TOKEN, …SECRET, …PASSWORD); the desktop's own (DISPLAY, DBUS_…, XDG_…) stay.
Started processes live in their own process group, so stop reaches what they
spawn. The registry is in memory: a restart forgets them, the log files stay.
One started with stdio=True is talked to over its standard input and output:
proc.write sends to its input and proc.read streams its output by lines (its
errors still go to the log). A plugin's programs end when it stops.
"""
from __future__ import annotations

import contextlib
import os
import queue
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from kernel import commands, paths
from kernel.security import FREE, Ask, Caller, Refused, Verdict
from kernel.syscalls.kept import Kept
from kernel.plugin import capability, policy
from kernel.sdk import Failed, when_closed

WINDOWS = os.name == "nt"
LINES = 1000                    # lines of a stdio process's output held for proc.read; then it waits for the reader
SHELLS = (None, "default", "powershell", "cmd")
OUTPUT_CAP = 1_000_000          # bytes of stdout / stderr run() keeps (the last ones)
MAX_TIMEOUT = 600.0
MAX_TAIL = 1_000_000
KEEP = 64                       # finished processes remembered, so their output stays readable
GRACE = 3.0                     # seconds between SIGTERM and SIGKILL
# Its own process group (POSIX) / console group (Windows), so ending it reaches its children.
GROUP = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {"start_new_session": True}


class Proc:
    name = "proc"                # status and stop are free

    def __init__(self) -> None:
        self._procs = Kept()

    @capability("proc", label="run a command")
    def run(self, caller: Caller, argv: list[str] | str, timeout: float = 120.0,
            cwd: str | None = None, shell: str | None = None) -> dict:
        """Run a command to completion: {code, stdout, stderr, command, truncated, changed}.
        changed: the files the line names that it changed, [{path, change}] (kernel/commands.py)."""
        cmd, command = _invocation(argv, shell)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= MAX_TIMEOUT:
            raise Failed(f"timeout must be a number of seconds, more than 0 and at most {MAX_TIMEOUT:g}; "
                         "for anything longer use proc.start and proc.status", "invalid_argument")
        caller.chain.check()                            # the work was cancelled already: start nothing
        folder = _folder(cwd)
        before = commands.named(argv, shell, str(folder))
        popen = _popen(cmd, folder, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = _Capped(popen.stdout), _Capped(popen.stderr)
        deadline = time.monotonic() + timeout
        try:
            while True:                                 # in steps, so a cancelled caller is seen; ends as the command does
                try:
                    popen.wait(0.05)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if caller.chain.cancelled:
                    _end([popen], grace=0)
                    raise Failed(f"'{command}' was stopped: the work it was part of was cancelled", "cancelled")
                if time.monotonic() > deadline:
                    raise subprocess.TimeoutExpired(command, timeout)
            for reader in (out, err):           # something it left running may still hold the pipes
                reader.join(max(0.0, deadline - time.monotonic()))
                if reader.is_alive():
                    raise subprocess.TimeoutExpired(command, timeout)
        except subprocess.TimeoutExpired:
            finished = popen.poll() is not None
            _end([popen], grace=0)
            if finished:
                raise Failed(f"'{command}' finished, but something it started in the background kept its "
                             f"output open for {timeout:g}s and was killed; run background work with "
                             "proc.start instead", "timeout")
            raise Failed(f"'{command}' did not finish within {timeout:g}s and was killed; pass a longer "
                         "timeout, or use proc.start for something that keeps running", "timeout")
        return {"code": popen.returncode, "stdout": out.text(), "stderr": err.text(), "command": command,
                "truncated": out.truncated or err.truncated, "changed": commands.changed(before)}

    @policy("proc.run", "proc.start")
    def run_policy(self, caller: Caller, request: dict) -> Verdict:
        """Free when every command on the line only reads ('git status', 'ls') or is one you always
        allowed; otherwise ask, offering to always allow the ones that aren't. kernel/commands.py splits
        the line ('a && b | c' is three commands), names each one and knows the read-only ones.

        No "always" is offered when any part has no name: a line with a redirection or $(...), a program
        given by path, a shell or an interpreter. Remembering the rest would leave the question coming back.
        A start that sets variables (env) is free only when always allowed: a variable can make a command
        that only reads run something else (GIT_EXTERNAL_DIFF)."""
        args = request["args"]
        argv, shell, env = args["argv"], args["shell"], args.get("env")
        line = argv if isinstance(argv, str) else shlex.join(map(str, argv)) if isinstance(argv, list) else repr(argv)
        if env and isinstance(env, dict):
            line += f" (setting {', '.join(sorted(map(str, env)))})"
        parts = commands.segments(argv, shell)
        try:
            folders = commands.folders(parts, args["cwd"]) if parts else None
        except Exception:
            folders = None
        if folders is None:                              # no telling what would run, or where
            return Ask("Run a command", line, always=False)
        reads = [not env and any(commands.read_only(part, shell, str(f)) for f in where) for part, where in zip(parts, folders)]
        if any(commands.names_own_file(part, only, f) for part, only, where in zip(parts, reads, folders) for f in where):
            return Ask("Run a command", f"{line} (asked every time: it names one of Second Brain's own files)",
                       always=False)
        allowed, denied = ([" ".join(e.lower().split()) for e in request["standing"][k]] for k in ("allow", "deny"))

        def covering(entries: list[str], prefix: str) -> str | None:     # 'git' covers 'git push'; nothing covers a part without a name
            return next((e for e in entries if prefix and f"{prefix} ".startswith(f"{e} ")), None)
        missing = []                                     # the names of the commands nothing covers; "" for one without a name
        for part, only_reads in zip(parts, reads):
            prefix = commands.command_prefix(part)
            if (refused := covering(denied, prefix)):    # a denied command anywhere on the line refuses the line
                return Refused(f"you chose to always deny the command {refused!r}")
            if not only_reads and not covering(allowed, prefix):
                missing.append(prefix)
        if not missing:
            return FREE
        return Ask("Run a command", line, tuple(dict.fromkeys(missing)) if all(missing) else None, always=False)

    @capability("proc", label="start a program in the background")
    def start(self, caller: Caller, argv: list[str] | str, cwd: str | None = None,
              shell: str | None = None, label: str = "", stdio: bool = False, env: dict | None = None) -> dict:
        """Start a command and leave it running; its output goes to a log file. With stdio=True
        its input and output are yours instead, through proc.write and proc.read (its errors
        still go to the log), and it ends when your plugin stops. env: variables to add, such as
        an API key the program expects (the kernel's own credentials are never passed on)."""
        cmd, command = _invocation(argv, shell)
        folder = _folder(cwd)
        if env is not None and not (isinstance(env, dict) and all(isinstance(v, str) for v in env.values())):
            raise Failed("env must map variable names to text", "invalid_argument")
        if clash := sorted(k for k in env or {} if k.upper() in {e.upper() for e in _env()}):    # PATH would change what runs
            raise Failed(f"env may only add variables, not change {', '.join(clash)}", "invalid_argument")
        key = secrets.token_urlsafe(12)
        log = paths.TEMP / "proc" / f"{key}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8") as f:
            f.write(f"$ {command}\n# cwd: {folder}\n\n")
            f.flush()
            try:
                popen = _popen(cmd, folder, env=env, **({"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": f}
                                                        if stdio else {"stdout": f, "stderr": subprocess.STDOUT}))
            except Failed:
                log.unlink()
                raise
        threading.Thread(target=popen.wait, name=f"proc-{popen.pid}", daemon=True).start()   # reaps it
        lines = queue.Queue(LINES) if stdio else None
        if stdio:
            threading.Thread(target=_drain, args=(popen.stdout, lines), daemon=True).start()
        entry = self._procs.add(caller.key, id=key, popen=popen, command=command, log=str(log), label=str(label or ""),
                                lines=lines, reading=threading.Lock(), writing=threading.Lock())
        self._forget_oldest()
        return _described(entry)

    @capability("proc", label="check on a program")
    def status(self, caller: Caller, id: str | None = None, tail: int = 4000) -> dict | list[dict]:
        """One process with the last 'tail' characters of its output, or (no id) all of yours."""
        if id is None:
            return [_described(e) for e in self._procs.of(caller.key)]
        if isinstance(tail, bool) or not isinstance(tail, int) or not 0 <= tail <= MAX_TAIL:
            raise Failed(f"tail must be a whole number of characters from 0 to {MAX_TAIL}", "invalid_argument")
        entry = self._mine(caller, id)
        return _described(entry) | {"output": _tail(entry["log"], tail)}

    @capability("proc", label="stop a program")
    def stop(self, caller: Caller, id: str) -> dict:
        """End a started process and everything it spawned: SIGTERM, then SIGKILL."""
        entry = self._mine(caller, id)
        _end([entry["popen"]])
        code = entry["popen"].poll()
        if code is not None:                    # one that outlived even SIGKILL stays listed
            self._procs.drop(entry)
        return {"id": id, "code": code, "stopped": code is not None, "log": entry["log"]}

    @capability("proc", label="write to a program")
    def write(self, caller: Caller, id: str, data: str) -> dict:
        """Send text to the input of a program you started with stdio=True (add the newline yourself)."""
        entry = self._piped(caller, id)
        if not isinstance(data, str):
            raise Failed("data must be text", "invalid_argument")
        raw = data.encode("utf-8")
        try:
            with entry["writing"]:                     # two threads' messages never interleave
                entry["popen"].stdin.write(raw)
                entry["popen"].stdin.flush()
        except (OSError, ValueError) as e:             # it has ended, or closed its input
            raise Failed(f"'{entry['command']}' is not taking input any more ({e})", "io_error") from None
        return {"id": id, "bytes": len(raw)}

    @capability("proc", label="read from a program")
    def read(self, caller: Caller, id: str) -> Iterator[str]:
        """The output of a program you started with stdio=True, as a stream of lines (without their
        line endings); it ends when the program does. One reader at a time."""
        return _lines(self._piped(caller, id))

    def _piped(self, caller: Caller, id: Any) -> dict:
        entry = self._mine(caller, id)
        if entry["lines"] is None:
            raise Failed(f"process {id!r} was not started with stdio=True", "invalid_argument")
        return entry

    def _drop(self, box) -> None:
        """A box is going: the programs it started go with it (kernel/dispatch.py, withdraw). A script's
        background programs outlive it (a script ending is not its work going away); its stdio ones do not."""
        script = box.name.startswith("script:")
        _end_running(e for e in self._procs.of(box.key) if e["lines"] is not None or not script)

    def _close(self) -> None:
        """End every process still running — for the kernel, at shutdown."""
        _end_running(self._procs.of())

    def _mine(self, caller: Caller, id: Any) -> dict:
        if (entry := self._procs.get(caller.key, id)) is None:
            raise Failed(f"no process {id!r} of yours; proc.status() lists the ones you started", "not_found")
        return entry

    def _forget_oldest(self) -> None:
        every = self._procs.of()
        for entry in [e for e in every if e["popen"].poll() is not None][:max(0, len(every) - KEEP)]:
            self._procs.drop(entry)
            Path(entry["log"]).unlink(missing_ok=True)


def _invocation(argv: Any, shell: Any) -> tuple[list[str] | str, str]:
    """(what Popen runs, the command line as a person reads it)."""
    if shell not in SHELLS:
        raise Failed(f"unknown shell {shell!r}; use None (no shell), 'default', 'powershell' or 'cmd'",
                     "invalid_argument")
    if isinstance(argv, str):
        if shell is None:
            raise Failed("a command line as one string needs a shell: pass shell='default', or split it "
                         "into a list of arguments", "invalid_argument")
        if not argv.strip():
            raise Failed("the command is empty", "invalid_argument")
        line = argv
    elif isinstance(argv, list) and argv and all(isinstance(a, str) for a in argv):
        if shell is not None and (WINDOWS or shell != "default"):
            # Only POSIX sh quoting is exact; for cmd or PowerShell a list could not be quoted safely.
            raise Failed(f"with shell={shell!r}, pass the command as one string you have quoted yourself",
                         "invalid_argument")
        line = subprocess.list2cmdline(argv) if WINDOWS else shlex.join(argv)
    else:
        raise Failed("argv must be a non-empty list of strings, e.g. ['git', 'status']", "invalid_argument")
    if "\x00" in line:
        raise Failed("the command contains a NUL character", "invalid_argument")
    if shell is None:
        return argv, line
    if shell == "powershell":
        return ["powershell" if WINDOWS else "pwsh", "-NoProfile", "-Command", line], line
    if shell == "cmd" and not WINDOWS:
        raise Failed("shell 'cmd' exists only on Windows; use shell='default' for /bin/sh", "invalid_argument")
    return (line if WINDOWS else ["/bin/sh", "-c", line]), line     # on Windows, Popen(shell=True) -> cmd.exe


# Best effort: names that usually hold credentials. The approval of a command is the real control.
CREDENTIAL_RE = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|_PAT$|DSN|AUTH|DATABASE_URL|COOKIE|SESSION)",
                           re.IGNORECASE)
# Kept before that filter is applied: the ordinary variables of a login, a terminal and a
# desktop session. They hold names, paths and socket addresses, not credentials, yet some
# look like them (XAUTHORITY has AUTH, DBUS_SESSION_BUS_ADDRESS has SESSION), and without
# them desktop tools — notify-send, xdg-open, clipboard tools, git over ssh, gpg — fail.
KEEP_ENV = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TERM", "COLORTERM", "TZ", "TMPDIR",
    "DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "ICEAUTHORITY", "DBUS_SESSION_BUS_ADDRESS",
    "DESKTOP_SESSION", "GDMSESSION", "SESSION_MANAGER", "KDE_FULL_SESSION", "KDE_SESSION_VERSION",
    "KDE_SESSION_UID", "SSH_AUTH_SOCK", "GPG_AGENT_INFO",
    "SESSIONNAME",                                 # Windows: 'Console', or the remote desktop session's name
})
KEEP_PREFIXES = ("LC_", "XDG_")                # the locale; the freedesktop session and base folders


def _env() -> dict[str, str]:
    """The kernel's environment without anything that looks like a credential."""
    env = {k: v for k, v in os.environ.items()
           if k in KEEP_ENV or k.startswith(KEEP_PREFIXES) or not CREDENTIAL_RE.search(k)}
    if WINDOWS:                                    # else cmd.exe runs a git.bat the agent wrote in the workspace as 'git'
        env["NoDefaultCurrentDirectoryInExePath"] = "1"
    return env


def _folder(cwd: Any) -> Path:
    if cwd is None:
        paths.WORKSPACE.path.mkdir(parents=True, exist_ok=True)
        return paths.WORKSPACE.path
    folder = paths.resolve(cwd)
    if not folder.is_dir():
        raise Failed(f"cwd {folder} is not a folder", "not_found")
    return folder


def _drain(pipe, lines: queue.Queue) -> None:
    """A stdio process's output into its queue, line by line; None when it ends."""
    with pipe:
        for raw in iter(pipe.readline, b""):
            lines.put(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
    try:
        lines.put(None, timeout=GRACE)
    except queue.Full:                                 # full, and nobody reading: make room for the end
        with contextlib.suppress(queue.Empty):  # a reader took one after all
            lines.get_nowait()
        lines.put_nowait(None)


def _lines(entry: dict):
    """proc.read's stream: the queued lines, until the end; closing it lets go of the queue.
    It claims the process at its first read, so a stream never read holds nothing."""
    if not entry["reading"].acquire(blocking=False):
        raise Failed("this process is being read already; one reader at a time", "in_use", True)
    gone = threading.Event()
    when_closed(gone.set)
    try:
        while not gone.is_set():
            try:
                line = entry["lines"].get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                entry["lines"].put(None)               # the next reader is told it ended, too
                return
            yield line
    finally:
        entry["reading"].release()


def _popen(cmd: list[str] | str, folder: Path, stdin: Any = subprocess.DEVNULL, env: dict | None = None,
           **streams: Any) -> subprocess.Popen:
    program = cmd if isinstance(cmd, str) else cmd[0]
    if WINDOWS and isinstance(cmd, list):          # Popen finds only .exe by itself; npm is npm.cmd
        cmd = [shutil.which(cmd[0]) or cmd[0], *cmd[1:]]
    try:
        return subprocess.Popen(cmd, cwd=folder, shell=isinstance(cmd, str), stdin=stdin,
                                env=_env() | (env or {}), **streams, **GROUP)
    except FileNotFoundError:
        raise Failed(f"no program '{program}' found on PATH; check the spelling, or give its full path",
                     "not_found") from None
    except PermissionError:
        raise Failed(f"'{program}' is not executable", "invalid_argument") from None
    except OSError as e:
        raise Failed(f"could not run the command: {e}", "io_error") from None
    except ValueError as e:                            # an env name with '=', a NUL in a value
        raise Failed(f"could not run the command: {e}", "invalid_argument") from None


class _Capped(threading.Thread):
    """Drains a pipe, keeping only the last OUTPUT_CAP bytes."""

    def __init__(self, pipe) -> None:
        super().__init__(daemon=True)
        self.pipe, self.data, self.truncated = pipe, bytearray(), False
        self.start()

    def run(self) -> None:
        with self.pipe:
            while chunk := self.pipe.read1(65536):
                self.data += chunk
                if len(self.data) > 2 * OUTPUT_CAP:
                    del self.data[:-OUTPUT_CAP]
                    self.truncated = True

    def text(self) -> str:
        if len(self.data) > OUTPUT_CAP:
            self.truncated = True
        return bytes(self.data[-OUTPUT_CAP:]).decode("utf-8", errors="replace")


def _described(entry: dict) -> dict:
    code = entry["popen"].poll()
    return {"id": entry["id"], "pid": entry["popen"].pid, "command": entry["command"], "label": entry["label"],
            "log": entry["log"], "running": code is None, "code": code}


def _tail(log: str, limit: int) -> str:
    """The last 'limit' characters of a log file."""
    if not limit:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - 4 * limit))
            return f.read().decode("utf-8", errors="replace")[-limit:]
    except OSError as e:
        raise Failed(f"the log {log} can't be read: {e}", "io_error") from None


def _end(popens: list[subprocess.Popen], grace: float = GRACE) -> None:
    """End processes and their groups: SIGTERM, up to 'grace' seconds to go, then SIGKILL
    (on Windows, taskkill /T /F at once). Waits a few seconds more for them to be reaped."""
    if WINDOWS:
        for p in popens:
            if p.poll() is None:
                try:
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=15)
                except (OSError, subprocess.SubprocessError):
                    p.kill()
    else:
        if grace:
            _signal(popens, signal.SIGTERM)
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline and any(_group_alive(p) for p in popens):
                time.sleep(0.05)
        _signal(popens, signal.SIGKILL)
    for p in popens:
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(3.0)


def _end_running(entries) -> None:
    """End those of these started processes that still run, or whose group does (never one long gone)."""
    _end([e["popen"] for e in entries if e["popen"].poll() is None or _group_alive(e["popen"])])


def _signal(popens: list[subprocess.Popen], sig: int) -> None:
    for p in popens:
        try:
            os.killpg(p.pid, sig)               # the group outlives its leader; signal it anyway
        except ProcessLookupError:
            pass
        except OSError:
            if p.poll() is None:
                p.send_signal(sig)


def _group_alive(p: subprocess.Popen) -> bool:
    if WINDOWS:                                    # no process groups to ask: the process itself
        return p.poll() is None
    try:
        os.killpg(p.pid, 0)
        return True
    except OSError:
        return False
