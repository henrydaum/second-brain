"""fs — files and folders.

Paths may be absolute, '~/...', or relative — relative paths are in the agent
workspace. Symlinks are followed: a path is judged, and acted on, where it
really leads (deleting or moving a link acts on the link itself). Text is UTF-8 (undecodable bytes are replaced); use read_bytes /
write_bytes for anything that is not text. Writes create the folders above
them. The kernel's own files (its settings, which hold secrets, and its
records) can't be read or written through here.

Ported from the old Second Brain's fs handlers and tree walker, without the
ripgrep fast path and with one answer shape each for list and search.
"""
from __future__ import annotations

import errno
import os
import re
import shutil
import stat as stat_module
import tempfile
from pathlib import Path

from kernel import paths
from kernel import rules
from kernel import store
from kernel.security import Ask, Verdict
from kernel.syscalls import Caller, resolve_path
from kernel import wire
from kernel.plugin import capability, policy
from kernel.sdk import Denied, Failed

MAX_READ = 10 * 1024 * 1024                          # one text read
MAX_READ_BYTES = (wire.MAX_MESSAGE - 1024 * 1024) * 3 // 4   # one binary answer, base64 must fit a message
MAX_SEARCH_FILE = 2_000_000                          # search skips files bigger than this
MAX_SCAN = 20_000                                    # entries one walk may visit
MAX_HITS = 500
IGNORED_DIRS = frozenset({".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".tox",
                          ".eggs", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".cache", "dist", "build", ".idea"})


class Fs:
    name = "fs"

    # --- reading ----------------------------------------------------------------------
    @capability("fs", label="read a file")
    def read(self, caller: Caller, path: str) -> str:
        """A text file's contents (UTF-8). For big or binary files use read_bytes."""
        p = _regular(path)

        def go():
            with open(p, "rb") as f:
                return f.read(MAX_READ + 1)
        data = _io(go, "read", path)
        if len(data) > MAX_READ:
            raise Failed(f"{path} is over {MAX_READ // (1024 * 1024)} MB; read it with read_bytes(offset=, length=)", "too_large")
        return data.decode("utf-8", errors="replace")

    @capability("fs", label="read a file's bytes")
    def read_bytes(self, caller: Caller, path: str, offset: int = 0, length: int = 0) -> bytes:
        """Raw bytes; offset/length read one window of a big file."""
        p = _regular(path)
        offset, length = _whole(offset, "offset"), _whole(length, "length")
        wanted = length or max(0, p.stat().st_size - offset)
        if wanted > MAX_READ_BYTES:
            raise Failed(f"one read_bytes answer is capped at {MAX_READ_BYTES} bytes; "
                         "read it in windows with offset= and length=", "too_large")

        def go():
            with open(p, "rb") as f:
                f.seek(offset)
                return f.read(length or MAX_READ_BYTES + 1)
        data = _io(go, "read", path)
        if len(data) > MAX_READ_BYTES:
            raise Failed(f"{path} grew past {MAX_READ_BYTES} bytes while being read", "too_large")
        return data

    @capability("fs", label="look at a file's details")
    def stat(self, caller: Caller, path: str) -> dict:
        """{path, name, is_file, is_dir, is_symlink, size, mtime (ns)} of one path."""
        p = _readable(path)
        try:
            info = p.stat()
        except FileNotFoundError:
            raise _missing(path, p) from None
        except OSError as e:
            raise Failed(f"stat {path}: {e}", "io_error", retryable=True) from None
        return {"path": str(p), "name": p.name, "is_file": stat_module.S_ISREG(info.st_mode),
                "is_dir": stat_module.S_ISDIR(info.st_mode), "is_symlink": p.is_symlink(),
                "size": info.st_size, "mtime": info.st_mtime_ns}

    @capability("fs", label="check whether a file exists")
    def exists(self, caller: Caller, path: str) -> bool:
        """Whether a file or folder is there."""
        return resolve_path(path).exists()

    @capability("fs", label="list a folder")
    def list(self, caller: Caller, path: str = ".", glob: str = "*", recursive: bool = False,
             files_only: bool = False, details: bool = False, sort: str = "name", limit: int = 1000) -> dict:
        """Entries of a folder: {root, entries, truncated, scan_truncated}. 'glob' filters
        paths relative to the folder ('*.py' top level, '**/*.py' any depth); recursive
        walks skip .git, node_modules and the like, and never follow links."""
        root = _readable(path)
        if root.is_file():
            entries, scanned_all = [root], True
        elif not root.is_dir():
            raise _missing(path, root)
        elif recursive:
            entries, scanned_all = _walk(root, dirs=not files_only)
        else:
            entries = [e for e in _io(lambda: list(root.iterdir()), "list", path) if not files_only or e.is_file()]
            scanned_all = True
        if glob and glob != "*" and root.is_dir():
            matcher = _glob(glob)
            entries = [e for e in entries if matcher.match(e.relative_to(root).as_posix())]
        entries = _sorted(entries, sort)
        limit = _whole(limit, "limit") or len(entries)
        return {"root": str(root), "entries": [_entry(e) if details else _shown(e) for e in entries[:limit]],
                "truncated": len(entries) > limit, "scan_truncated": not scanned_all}

    @capability("fs", label="search files")
    def search(self, caller: Caller, pattern: str, path: str = ".", glob: str = "", regex: bool = False,
               mode: str = "content", case_insensitive: bool = False, multiline: bool = False,
               context_lines: int = 0, limit: int = 100) -> dict:
        """Search file contents under the folder 'path' (or in one file). mode: 'content' ->
        'rel:line: text' hits (with context_lines around them), 'files' -> matching
        paths, 'count' -> [path, n]. Newest files first; binary and large files skipped."""
        if not isinstance(pattern, str) or not pattern:
            raise Failed("search needs a pattern", "invalid_argument")
        if mode not in ("content", "files", "count"):
            raise Failed(f"mode must be 'content', 'files' or 'count', not {mode!r}", "invalid_argument")
        context_lines = min(_whole(context_lines, "context_lines"), 10)
        limit = max(1, min(_whole(limit, "limit") or 100, MAX_HITS))
        flags = (re.IGNORECASE if case_insensitive else 0) | (re.DOTALL if multiline else 0)
        try:
            rx = re.compile(pattern if regex else re.escape(pattern), flags)
        except re.error as e:
            raise Failed(f"invalid regular expression: {e}", "invalid_argument") from None
        base = _readable(path)
        if base.is_file():
            files, scanned_all, base = [base], True, base.parent
        elif base.is_dir():
            files, scanned_all = _walk(base, dirs=False)
            if glob and glob != "**/*":
                g = _glob(glob)
                files = [f for f in files if g.match(f.relative_to(base).as_posix())]
            files = _sorted(files, "mtime")
        else:
            raise _missing(path, base)
        results, skipped_binary, skipped_large, truncated = [], 0, 0, False
        for f in files:
            if _protected(f):
                continue
            try:
                info = os.stat(f)
                if not stat_module.S_ISREG(info.st_mode):       # a FIFO or device would block or never end
                    continue
                if info.st_size > MAX_SEARCH_FILE:
                    skipped_large += 1
                    continue
                with open(f, "rb") as h:
                    raw = h.read()
            except OSError:
                continue
            if b"\x00" in raw[:1024]:
                skipped_binary += 1
                continue
            text, rel = raw.decode("utf-8", errors="replace"), _shown(f.relative_to(base).as_posix())
            lines = text.splitlines()
            hit_lines = (sorted({text.count("\n", 0, m.start()) for m in rx.finditer(text)}) if multiline
                         else [i for i, line in enumerate(lines) if rx.search(line)])
            if not hit_lines:
                continue
            if mode == "files":
                results.append(rel)
            elif mode == "count":
                results.append([rel, len(list(rx.finditer(text))) if multiline else sum(len(rx.findall(l)) for l in lines)])
            else:
                for i in hit_lines:
                    lo, hi = max(0, i - context_lines), min(len(lines), i + context_lines + 1)
                    results.append("\n".join(f"{rel}:{n + 1}{':' if n == i else '-'} {lines[n]}" for n in range(lo, hi)))
            if len(results) >= limit:
                truncated = len(results) > limit or f is not files[-1]
                results = results[:limit]
                break
        return {"root": str(base), "mode": mode, "results": results, "truncated": truncated,
                "scan_truncated": not scanned_all, "skipped_binary": skipped_binary, "skipped_large": skipped_large}

    # --- writing: each judged by where it lands (kernel/rules.py); reading is free ------
    @capability("fs", label="write a file")
    def write(self, caller: Caller, path: str, data: str, mode: str = "overwrite") -> dict:
        """Create, overwrite (mode='overwrite') or add to (mode='append') a text file."""
        if not isinstance(data, str):
            raise Failed("write takes text; use write_bytes for bytes", "invalid_argument")
        return _put(path, data.encode("utf-8"), mode)

    @policy("fs.write")
    def write_policy(self, caller: Caller, request: dict) -> Verdict:
        """Free in the workspace, the temp folder and your allowed folders; otherwise ask."""
        return rules.writes(caller, request)

    @capability("fs", label="write a file")
    def write_bytes(self, caller: Caller, path: str, data: bytes, mode: str = "overwrite") -> dict:
        """Create, overwrite or add to (mode='append') a file of raw bytes."""
        if not isinstance(data, (bytes, bytearray)):
            raise Failed("write_bytes takes bytes; use write for text", "invalid_argument")
        return _put(path, bytes(data), mode)

    @policy("fs.write_bytes")
    def write_bytes_policy(self, caller: Caller, request: dict) -> Verdict:
        """As fs.write."""
        return rules.writes(caller, request)

    @capability("fs", label="make a folder")
    def mkdir(self, caller: Caller, path: str, exist_ok: bool = True) -> dict:
        """Make a folder (and the ones above it). Only needed for a folder that must
        exist while empty — write makes folders on its own."""
        p = _writable(path)
        if p.is_file():
            raise Failed(f"{path} is a file, not a folder", "invalid_argument")
        try:
            p.mkdir(parents=True, exist_ok=bool(exist_ok))
        except FileExistsError:
            raise Failed(f"{path} already exists", "exists") from None
        except NotADirectoryError:
            raise Failed(f"mkdir {path}: part of the path is a file where a folder should be", "invalid_argument") from None
        except OSError as e:
            raise Failed(f"mkdir {path}: {e.strerror or e}", "io_error", retryable=e.errno in TRANSIENT) from None
        return {"path": str(p)}

    @policy("fs.mkdir")
    def mkdir_policy(self, caller: Caller, request: dict) -> Verdict:
        """As fs.write."""
        return rules.writes(caller, request)

    @capability("fs", label="move or copy a file")
    def move(self, caller: Caller, src: str, dst: str, copy: bool = False) -> dict:
        """Move (or with copy=True, copy) a file or folder to exactly 'dst'. A file
        already at 'dst' is replaced; a folder already at 'dst' is refused."""
        # a copy's source is only read: the app's own code may be copied, its records never
        s, d = (_readable(src) if copy else _writable(src, link=True)), _writable(dst, link=True)
        if not s.exists() and not s.is_symlink():
            raise _missing(src, s)
        if d.is_dir() and not d.is_symlink():
            raise Failed(f"{dst} is an existing folder; name the new path itself (e.g. {dst}/{s.name})", "exists")
        if d == s or (s.is_dir() and not s.is_symlink() and s in d.parents):
            raise Failed(f"can't {'copy' if copy else 'move'} something onto or into itself", "invalid_argument")

        def go():
            d.parent.mkdir(parents=True, exist_ok=True)
            if copy:
                shutil.copytree(s, d, symlinks=True) if s.is_dir() else shutil.copy2(s, d)
            else:
                store.replace(s, d) if _same_device(s, d.parent) else shutil.move(str(s), str(d))
        _io(go, "move", src)
        return {"src": str(s), "dst": str(d)}

    @policy("fs.move")
    def move_policy(self, caller: Caller, request: dict) -> Verdict:
        """The destination is written; the source too, unless copying."""
        return rules.move(caller, request)

    @capability("fs", label="delete a file")
    def delete(self, caller: Caller, path: str) -> dict:
        """Delete a file, or a folder and everything in it. A link is deleted, not what it points at."""
        p = _writable(path, link=True)
        if not p.exists() and not p.is_symlink():
            raise _missing(path, p)
        _io(lambda: shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink(), "delete", path)
        return {"path": str(p)}

    @policy("fs.delete")
    def delete_policy(self, caller: Caller, request: dict) -> Verdict:
        """As fs.write, judging a link itself rather than what it points at; the whole workspace, only you decide."""
        path = request["args"].get("path")
        if isinstance(path, str) and paths.fold(resolve_path(path, link=True)) == paths.fold(paths.WORKSPACE.path):
            return Ask("Delete the whole workspace", f"{paths.WORKSPACE.path} and everything in it: your files and "
                       "the plugins there (they are uninstalled)", person=True)
        return rules.writes(caller, request, link=True)

    @capability("fs", label="make a scratch folder")
    def temp(self, caller: Caller, directory: bool = False, suffix: str = "") -> str:
        """A new empty scratch file (or folder) of the caller's own, in the data
        folder's temp space. Always allowed."""
        scratch = paths.TEMP / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        prefix = re.sub(r"[^a-z0-9_]", "_", caller.name) + "-"
        if not isinstance(suffix, str) or "/" in suffix or "\\" in suffix:
            raise Failed("suffix must be a plain ending like '.png'", "invalid_argument")
        if directory:
            return tempfile.mkdtemp(prefix=prefix, dir=scratch)
        fd, name = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=scratch)
        os.close(fd)
        return name


# --- helpers ---------------------------------------------------------------------------

def _protected(p: Path, follow: bool = True, writing: bool = False) -> str:
    """Why the kernel keeps this path to itself, or "" — by real path, folded
    (a Mac's disk ignores case). Its own records (settings.json, installed.json
    and their temp files) are never read or written through the SDK; the app's
    code, the data folder itself, its logs, the installed plugins and the
    uninstall copies are never written ('writing'), nor is a folder that holds
    the code or the data: deleting it takes them with it. The rest of the data folder
    is a folder like any other. follow=False judges a link itself."""
    def fold(q: Path) -> Path:
        return Path(str(q).casefold())
    real = Path(os.path.realpath(p)) if follow else Path(os.path.realpath(p.parent)) / p.name
    target, data = fold(real), fold(Path(os.path.realpath(paths.DATA_DIR)))
    if target.parent == data and target.suffix in (".json", ".tmp"):
        return "it is one of the kernel's own records"
    own = (paths.ROOT_DIR, paths.LOGS, paths.INSTALLED.path, paths.DATA_DIR / "uninstall")
    if writing and (target == data or any(target.is_relative_to(fold(place)) for place in own)):
        return "it belongs to Second Brain itself"
    if writing and any(target in fold(place).parents for place in (paths.ROOT_DIR, data)):
        return "it holds Second Brain's own files"
    return ""


def _holds_records(folder: Path) -> bool:
    """Whether the kernel's own records are somewhere under this folder: the data folder, or one above it."""
    return Path(os.path.realpath(paths.DATA_DIR).casefold()).is_relative_to(os.path.realpath(folder).casefold())


def _readable(path: str) -> Path:
    p = resolve_path(path)
    if (why := _protected(p)):
        raise Denied(f"{path} can't be read: {why}", "protected")
    return p


def _regular(path: str) -> Path:
    """A readable regular file (not a folder, FIFO or device)."""
    p = _readable(path)
    try:
        mode = os.stat(p).st_mode
    except (FileNotFoundError, NotADirectoryError):
        raise _missing(path, p) from None
    except OSError as e:
        raise Failed(f"{path}: {e.strerror}", "io_error") from None
    if not stat_module.S_ISREG(mode):
        raise Failed(f"{path} is not a regular file", "invalid_argument")
    return p


def _writable(path: str, link: bool = False) -> Path:
    p = resolve_path(path, link=link)
    if (why := _protected(p, follow=not link, writing=True)):
        raise Denied(f"{path} can't be changed: {why}", "protected")
    return p


def _same_device(a: Path, folder: Path) -> bool:
    try:
        return os.stat(a, follow_symlinks=False).st_dev == os.stat(folder).st_dev
    except OSError:
        return False


def _put(path: str, data: bytes, mode: str) -> dict:
    if mode not in ("overwrite", "append"):
        raise Failed(f"mode must be 'overwrite' or 'append', not {mode!r}", "invalid_argument")
    p = _writable(path)
    if p.is_dir():
        raise Failed(f"{path} is a folder", "invalid_argument")

    def go():
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "ab" if mode == "append" else "wb") as f:
            f.write(data)
    _io(go, "write", path)
    return {"path": str(p), "bytes": len(data)}


TRANSIENT = {errno.EAGAIN, errno.EBUSY, errno.EINTR, errno.ETXTBSY}


def _io(fn, verb: str, path: str):
    try:
        return fn()
    except FileNotFoundError:
        raise Failed(f"{verb} {path}: no such file or folder", "not_found") from None
    except (NotADirectoryError, FileExistsError):
        raise Failed(f"{verb} {path}: part of the path is a file where a folder should be", "invalid_argument") from None
    except PermissionError as e:
        raise Failed(f"{verb} {path}: the operating system refused ({e.strerror})", "io_error") from None
    except OSError as e:
        raise Failed(f"{verb} {path}: {e.strerror or e}", "io_error", retryable=e.errno in TRANSIENT) from None
    except shutil.Error as e:
        raise Failed(f"{verb} {path}: {len(e.args[0]) if e.args and isinstance(e.args[0], list) else ''} "
                     "files could not be copied", "io_error") from None


def _missing(given: str, p: Path) -> Failed:
    hint = "" if os.path.isabs(os.path.expanduser(given)) else f" (relative paths are in the workspace: {p})"
    return Failed(f"no such file or folder: {given}{hint}", "not_found")


def _whole(n, name: str) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise Failed(f"{name} must be a whole number, 0 or more", "invalid_argument")
    return n


def _walk(root: Path, dirs: bool) -> tuple[list[Path], bool]:
    """Everything under root, skipping junk folders and never following links.
    Returns (entries, finished) — finished is False if MAX_SCAN cut it short."""
    out: list[Path] = []
    for here, subdirs, files in os.walk(root, followlinks=False):
        subdirs[:] = sorted(d for d in subdirs if d not in IGNORED_DIRS and not os.path.islink(os.path.join(here, d)))
        for name in (subdirs if dirs else []) + sorted(files):
            full = Path(here, name)
            if full.is_symlink():
                continue
            out.append(full)
            if len(out) >= MAX_SCAN:
                return out, False
    return out, True


def _glob(pattern: str) -> re.Pattern:
    """'*' and '?' stay within one folder; a '**' segment spans any number of folders."""
    parts = []
    for seg in (s for s in pattern.replace("\\", "/").split("/") if s):
        if seg == "**":
            parts.append("(?:[^/]+/)*")
        else:
            parts.append("".join("[^/]*" if c == "*" else "[^/]" if c == "?" else re.escape(c) for c in seg) + "/")
    return re.compile("^" + "".join(parts).removesuffix("/") + "$", re.IGNORECASE)


def _sorted(entries: list[Path], how: str) -> list[Path]:
    if how == "name":
        return sorted(entries)
    if how == "mtime":                                   # newest first
        def key(p: Path) -> float:
            try:
                return p.stat().st_mtime
            except OSError:
                return 0.0
        return sorted(entries, key=key, reverse=True)
    raise Failed(f"sort must be 'name' or 'mtime', not {how!r}", "invalid_argument")


def _entry(p: Path) -> dict:
    try:
        info = p.stat()
        size, mtime = info.st_size, info.st_mtime_ns
    except OSError:
        size = mtime = None
    return {"path": _shown(p), "name": _shown(p.name), "is_dir": p.is_dir(), "size": size, "mtime": mtime}


def _shown(name: Path | str) -> str:
    """A path as text that can cross to a box: what is not Unicode in a file's name reads '?', so one such
    file does not fail the whole answer."""
    return str(name).encode("utf-8", "replace").decode("utf-8")
