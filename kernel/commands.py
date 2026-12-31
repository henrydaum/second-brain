"""Commands: what a command line will run, how each part is named, and which parts only read.

Ported from the old Second Brain's sandbox/shell.py. Nothing here decides
whether a command is *safe* — no program can decide that about another — so
everything is asked by default, and this module only finds reasons not to ask:
segments() splits a line into its commands, command_prefix() names one
("git push"), read_only() knows the look-don't-touch ones. The rule for
sdk.proc (kernel/syscalls/proc.py) puts them together; docs/POLICY.md §2.
named() and changed() tell proc.run which named files a line changed (never for a verdict).

Every function can only say "I recognise this" or stay silent. A mistake in
the silent direction costs the person a question; every doubtful case below
is pushed that way.
"""
from __future__ import annotations

import glob
import itertools
import os
import re
import shlex
import stat
from pathlib import Path
from typing import Any

from kernel import paths

WINDOWS = os.name == "nt"
MAX_GLOB = 2000            # files a command's wildcard is followed to, looking for one of Second Brain's own


# --- what will run -------------------------------------------------------------------

def segments(argv: Any, shell: Any) -> list[list[str]] | None:
    """Every command this call would run, each as its list of words, or None if
    that can't be known. Mirrors proc._invocation: a rule that reasons about a
    different command than the one that runs is worse than no rule."""
    listed = isinstance(argv, list) and bool(argv) and all(isinstance(a, str) for a in argv)
    if shell is None:
        return [list(argv)] if listed else None          # run exactly as given, no shell involved
    if shell == "default" and not WINDOWS:
        # /bin/sh. proc hands it a list as shlex.join(list), so a list is read
        # back the way sh will read it: ['X=1', 'rm'] runs rm, whatever it looks like.
        line = shlex.join(argv) if listed else argv
        return _sh_segments(line) if isinstance(line, str) else None
    # cmd.exe and PowerShell quote and expand by rules of their own, which
    # nothing here implements. Only a line with nothing in it for them to
    # interpret is read — plain words, which any shell splits at the spaces,
    # and in cmd the operators between commands.
    if not isinstance(argv, str):
        return None
    parts = re.split(r"&&|\|\||[&|]", argv) if shell == "default" else [argv]
    if all(part.strip() and set(part) <= INERT for part in parts):
        return [part.split() for part in parts]
    return None


# Characters no shell has anything to say about: letters, digits, space, and
# the punctuation of program names, flags, versions and paths. A list of what
# is provably harmless, because a list of what is dangerous is never finished.
INERT = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -_./:@+,=")

# What separates one command from the next. Every other run of these
# characters — > >> < 2>&1 <( ( ) ;; — is a redirection, a subshell or a
# grouping, and is refused without keeping a list of them.
OPERATORS = frozenset({"&&", "||", ";", "|", "&"})
PUNCTUATION = frozenset("();<>|&")
QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")


def _sh_segments(line: str) -> list[list[str]] | None:
    """Split a /bin/sh line at && || ; | & into its commands, or None.

    None when what happens is not in any command's name, so no "always allow"
    could honestly describe it: redirection (fs.write is the door for writing),
    $VAR / $(...) / backticks, subshells, a VAR=1 prefix, an unbalanced quote.
    shlex does the splitting (it knows a quoted && from a real one); where it
    and sh disagree — a backslash, a newline, a # outside quotes, a quoted
    operator on its own — the line is refused up front, not worked around.
    """
    if not line.strip() or set(line) & set("\\\n\r$`"):
        return None
    if "#" in QUOTED.sub("", line) or any(set(q[1:-1]) and set(q[1:-1]) <= PUNCTUATION for q in QUOTED.findall(line)):
        return None
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError:
        return None
    found: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token and set(token) <= PUNCTUATION:
            if token not in OPERATORS or not current:
                return None                      # a redirection or a subshell; or an operator with nothing before it
            found.append(current)
            current = []
        else:
            current.append(token)
    if current:
        found.append(current)
    if any("=" in command[0] for command in found):
        return None                              # VAR=1 program: the first word is not what runs
    return found or None


# --- what a command is called --------------------------------------------------------

# A word holding any of these abstains, in every function below. Run without a
# shell they do nothing — but a list carrying one was written by somebody
# expecting a shell, and asking settles it.
METACHARACTERS = frozenset("|&;<>$`()\n\r")

# Programs whose whole job is to run something named in their arguments: the
# shells, the interpreters, and the launchers that wrap another command. They
# are never named — so "Always allow python" is never offered, and writing
# 'python' into the allowed list by hand allows nothing — because such an
# entry would not be a permission with a shape; it would be every command
# there is, under another name. (Versioned names count: python3.12 is python.)
# Shell keywords are here too: in 'if true; then rm x; fi' the first words are
# not programs at all.
RUNS_ANYTHING = frozenset({
    "sh", "bash", "zsh", "dash", "fish", "ksh", "csh", "tcsh", "cmd", "powershell", "pwsh",
    "python", "pypy", "node", "nodejs", "deno", "bun", "ruby", "perl", "php", "lua", "osascript",
    "env", "xargs", "sudo", "doas", "su", "nohup", "time", "timeout", "nice", "watch", "ssh", "busybox",
    "eval", "exec", "command", "builtin", "source", ".",
    "if", "then", "elif", "else", "fi", "for", "while", "until", "do", "done", "case", "esac", "function", "!", "{", "}",
})


def command_prefix(argv: list[str]) -> str:
    """The name one command is allowed by: 'git push' for git push --force, 'rm'
    for rm -rf x; '' when it has no honest name. It names both what an "always
    allow" stores and what a later command is matched by, so the two can't drift.

    A program given by its full path is named by that path, so the person can
    always allow that one file (a browser in Program Files). No name for: a
    relative path, or one in the data folder or the workspace, where the file
    could be another program tomorrow; one the shell picks by pattern; one that
    runs anything (RUNS_ANYTHING, by its file name wherever it is); or a word
    with a shell character. A second word that
    names a file is not a sub-command: 'pytest test_x.py' is 'pytest', and
    'rm notes' is 'rm' (NO_SUBCOMMAND).
    """
    if not argv or any(METACHARACTERS & set(word) for word in argv):
        return ""
    program = program_name(argv[0])
    if not program or _runs_anything(program):
        return ""
    rest = argv[1:]
    # The one place an argument votes. The rule for sdk.proc never lets a
    # remembered name cover a command that names one of Second Brain's own
    # files, but it can only see names that are written out. cat and ls exist
    # to show what they are pointed at, so 'cat *.json' gets no name at all.
    if program in ("cat", "ls") and any(_expands(word) for word in rest):
        return ""
    if rest and program not in NO_SUBCOMMAND and not rest[0].startswith("-") and not set(rest[0]) & set("/\\."):
        return f"{program} {rest[0].lower()}"
    return program


def program_name(word: str) -> str:
    """A program's bare name, lower-cased, without '.exe'; a full path, as the file it reaches (a short
    8.3 name, a trailing dot or a link resolved), lower-cased as standing answers are; '' for any other
    path, or a pattern."""
    if _expands(word):
        return ""
    if "/" in word or "\\" in word:
        path = os.path.realpath(word).lower()
        mutable = [os.path.realpath(p).lower() for p in (paths.DATA_DIR, paths.WORKSPACE.path)]
        if not os.path.isabs(word) or ".." in re.split(r"[\\/]", word) or \
                any(path == m or path.startswith(m.rstrip(os.sep) + os.sep) for m in mutable):
            return ""
        return path
    return word.lower().removesuffix(".exe")


def _runs_anything(program: str) -> bool:
    program = re.split(r"[\\/]", program)[-1].lower().removesuffix(".exe")      # a path: its file's name
    return program in RUNS_ANYTHING or program.rstrip("0123456789.") in RUNS_ANYTHING


def _expands(word: str) -> bool:
    """Whether a shell would replace this word with file names: a glob, braces, or a leading ~."""
    return bool(set(word) & set("*?[]{}")) or word.startswith("~")


# --- commands that only read ---------------------------------------------------------
#
# What this buys is the questions that carry no information: a person clicking
# through 'git status' forty times a day is being trained not to read the one
# question that matters. Three rules keep it sound:
#
#   1. Abstain, never deny. The answer is "this only reads" or nothing; a
#      mistake costs a question.
#   2. The unit is (program, sub-command) and its flags. git is not read-only;
#      'git status' is. An unknown flag abstains, which is what keeps this a
#      list of what is allowed rather than a list of what is not.
#   3. No parsing. A shell character anywhere abstains without looking further.
#
# It never covers anything that runs other code by design — npm install,
# pytest, make, python script.py. Those are few by count and most of the
# consequence, and they stay asked. It is sound against carelessness, not
# against a hostile repository: even 'git diff' can be configured by a
# checkout to run a program.

# (program, sub-command) -> (flags allowed, whether bare words are allowed too).
# A sub-command of "" means the program takes none.
#
# Bare words mean opposite things to neighbouring verbs: to 'git log' one is a
# branch or a file to read; to 'git branch' it is a branch to create.
#
# Left out on purpose:
#   find                   read-only until -exec, and -exec is a flag
#   git config             sets as readily as it gets
#   pytest --collect-only  collecting imports every test file, which runs code
#   tail -f                never returns
#   sort -o                writes its output to a file
READ_ONLY = {
    ("git", ""): (frozenset({"--version"}), False),
    ("git", "status"): (frozenset({"-s", "--short", "-b", "--branch", "--porcelain", "--long"}), False),
    ("git", "log"): (frozenset({"--oneline", "--graph", "--decorate", "--stat", "--pretty", "--format", "--author",
                                "--since", "--until", "--max-count", "-n", "-0", "--no-merges", "--name-only",
                                "--name-status", "--reverse", "-p", "--all"}), True),
    ("git", "diff"): (frozenset({"--stat", "--cached", "--staged", "--numstat", "--shortstat", "--name-only",
                                 "--name-status"}), True),
    ("git", "show"): (frozenset({"--stat", "--oneline", "--pretty", "--format", "--name-only"}), True),
    ("git", "branch"): (frozenset({"-a", "--all", "-v", "-vv", "--list", "--show-current"}), False),
    ("git", "remote"): (frozenset({"-v", "--verbose"}), False),
    ("git", "rev-parse"): (frozenset({"--abbrev-ref", "--short", "--show-toplevel", "--git-dir",
                                      "--is-inside-work-tree"}), True),
    ("git", "blame"): (frozenset({"-L", "--line-porcelain", "--porcelain", "-s", "-e", "-w", "--show-name"}), True),
    ("git", "ls-files"): (frozenset({"--cached", "--others", "--modified", "--deleted", "--stage", "-s", "-m", "-d",
                                     "-o", "-c", "--exclude-standard"}), True),
    ("git", "cat-file"): (frozenset({"-p", "-t", "-s", "-e", "--batch-check"}), True),
    ("git", "describe"): (frozenset({"--tags", "--always", "--dirty", "--abbrev", "--long"}), True),
    ("git", "rev-list"): (frozenset({"--count", "--max-count", "-n", "--all", "--oneline", "--no-merges",
                                     "--reverse"}), True),
    ("git", "grep"): (frozenset({"-n", "-i", "-l", "-w", "-E", "-F", "-c", "--name-only", "--line-number",
                                 "--untracked"}), True),
    # 'git tag <name>' creates one, so only the listing flags, and no bare words.
    ("git", "tag"): (frozenset({"-l", "--list", "-n"}), False),

    # Reading files, sizes and shapes: each is the shell spelling of something fs.read or fs.list already gives.
    ("wc", ""): (frozenset({"-l", "-w", "-c", "-m", "-L"}), True),
    ("head", ""): (frozenset({"-n", "-c", "-q", "-v", "-0"}), True),       # -0: any number ('head -20')
    ("tail", ""): (frozenset({"-n", "-c", "-q", "-v", "-0"}), True),
    ("grep", ""): (frozenset({"-n", "-i", "-l", "-L", "-w", "-x", "-v", "-c", "-h", "-H", "-o", "-s", "-q", "-E", "-F",
                              "-r", "-I", "-m", "-A", "-B", "-C", "-e", "--include", "--exclude", "--exclude-dir",
                              "--color"}), True),
    ("nl", ""): (frozenset({"-b", "-n", "-w", "-s"}), True),
    ("cut", ""): (frozenset({"-d", "-f", "-c", "-b", "--delimiter", "--fields", "--characters"}), True),
    ("sort", ""): (frozenset({"-n", "-r", "-u", "-k", "-t", "-f", "-h", "-b", "--numeric-sort", "--reverse",
                              "--unique"}), True),
    ("uniq", ""): (frozenset({"-c", "-d", "-u", "-i"}), False),      # after a pipe only: a second file is written to
    ("diff", ""): (frozenset({"-u", "-r", "-q", "-w", "-b", "-i", "-N", "-c", "--unified", "--brief",
                              "--recursive"}), True),
    ("file", ""): (frozenset({"-b", "-i", "--brief", "--mime", "--mime-type"}), True),
    ("stat", ""): (frozenset({"-c", "-t", "-L", "--format"}), True),
    ("du", ""): (frozenset({"-h", "-s", "-a", "-c", "-b", "--max-depth"}), True),
    ("basename", ""): (frozenset({"-s", "-a"}), True),
    ("dirname", ""): (frozenset(), True),
    ("which", ""): (frozenset({"-a"}), True),
    ("md5sum", ""): (frozenset({"-b", "-c"}), True),
    ("sha256sum", ""): (frozenset({"-b", "-c"}), True),

    # Version and identity questions: nothing to configure, nothing to write.
    ("python", ""): (frozenset({"--version", "-V"}), False),
    ("python3", ""): (frozenset({"--version", "-V"}), False),
    ("node", ""): (frozenset({"--version", "-v"}), False),
    ("npm", ""): (frozenset({"--version", "-v"}), False),
    ("pip", ""): (frozenset({"--version", "-V"}), False),
    ("pwd", ""): (frozenset(), False),
    ("whoami", ""): (frozenset(), False),
    ("hostname", ""): (frozenset(), False),
    ("echo", ""): (frozenset({"-n", "-e", "---"}), True),
    ("cd", ""): (frozenset(), True),                      # what runs after it is judged where it leads (folders)
    ("date", ""): (frozenset({"-u", "-R", "-I"}), False),                  # a bare word sets the clock
}

# Programs whose first bare word is a file, a pattern or a text, never a verb:
# an "always" for 'rm notes' would be one for every 'rm notes -rf ...'. Listed
# rather than worked out, because for everything else the mistake is the protection:
# 'python script.py' is looked up as ("python", "script.py"), finds nothing,
# and is asked — which is all that stands between this table and running a file.
NO_SUBCOMMAND = frozenset({"wc", "head", "tail", "nl", "cut", "sort", "uniq", "diff", "file", "stat", "du",
                           "basename", "dirname", "which", "md5sum", "sha256sum",
                           "ls", "cat", "cd", "find", "grep", "sed", "awk", "tr", "tee", "echo", "date", "sleep",
                           "rm", "rmdir", "mkdir", "touch", "cp", "mv", "ln", "chmod", "chown"})

# These write nothing, and given a folder show at most names and sizes, never what is in its files.
NAMES_ONLY = frozenset({"ls", "du", "stat", "echo", "cut", "tr"})
# These read the whole folder they run in when no file is named ('grep -r word').
SEARCHES_HERE = frozenset({"grep", "rg"})

# ls and cat are judged by what they are pointed at, not by a row in the table.
LS_SHORT = frozenset("aACdFghHiklLmnopqQrRsStuUvwxXZ1")
LS_LONG = frozenset({"--all", "--almost-all", "--author", "--classify", "--color", "--directory", "--file-type",
                     "--format", "--full-time", "--group-directories-first", "--hide-control-chars",
                     "--human-readable", "--inode", "--literal", "--no-group", "--numeric-uid-gid", "--quote-name",
                     "--recursive", "--reverse", "--size", "--sort", "--time", "--time-style", "--width", "--zero",
                     "--help", "--version"})
CAT_SHORT = frozenset("AbeEnstTuv")
CAT_LONG = frozenset({"--show-all", "--number-nonblank", "--show-ends", "--number", "--squeeze-blank", "--show-tabs",
                      "--show-nonprinting"})


def read_only(argv: list[str], shell: Any = None, cwd: Any = None) -> bool:
    """Whether one command (a segment) is a known one that only reads. 'shell'
    and 'cwd' are the call's own: what will read the line, and where it runs."""
    if not argv or any(METACHARACTERS & set(word) for word in argv):
        return False
    if shell is not None and any(_expands(word) for word in argv):
        return False                             # the shell would swap in file names nobody here has seen
    program, rest = program_name(argv[0]), argv[1:]
    if program in ("ls", "cat"):
        if shell is not None and (WINDOWS or shell != "default"):
            return False                         # in PowerShell these are aliases for other commands
        return _ls(rest) if program == "ls" else _cat(rest, cwd)
    subcommand = ""
    if rest and not rest[0].startswith("-") and program not in NO_SUBCOMMAND:
        subcommand, rest = rest[0].lower(), rest[1:]
    if (program, subcommand) not in READ_ONLY or (_runs_anything(program) and not rest):
        return False                             # a bare interpreter runs what is piped into it (KI-58)
    flags, bare_words = READ_ONLY[(program, subcommand)]
    for word in rest:
        if word == "--" and bare_words:
            continue                             # ends the flags; changes nothing
        if word.startswith("-"):
            if not _listed(word, flags):
                return False
        elif not bare_words and not (program == "date" and word.startswith("+")):      # 'date +%F' only shows it
            return False
    return True


def _listed(word: str, flags: frozenset) -> bool:
    """Whether a flag is on the list: by its name (the value in --flag=value can't turn a read into a
    write), or as short ones written together, each of them listed: '-sb', '-n5'. '-20' is '-0'."""
    if word.split("=", 1)[0] in flags:
        return True
    letters = word[1:].rstrip("0123456789")
    return all(f"-{letter}" in flags for letter in letters or "0")


def _operands(words: list[str], short: frozenset, long: frozenset) -> list[str] | None:
    """The paths among ls's or cat's arguments, or None if a flag is not a display-only one."""
    found, flags = [], True
    for word in words:
        if flags and word == "--":
            flags = False
        elif flags and word.startswith("--"):
            if word.split("=", 1)[0] not in long:
                return None
        elif flags and word.startswith("-") and word != "-":
            if not set(word[1:]) <= short:
                return None
        else:
            found.append(word)
    return found


def _ls(words: list[str]) -> bool:
    operands = _operands(words, LS_SHORT, LS_LONG)
    return operands is not None and not any(_expands(word) for word in operands)


def _cat(words: list[str], cwd: Any) -> bool:
    """cat of files fs.read would hand over anyway — regular files, none of the
    kernel's own records, within fs.read's size limit — so allowing it removes
    a question, not a boundary."""
    from kernel.syscalls import fs
    operands = _operands(words, CAT_SHORT, CAT_LONG)
    if not operands or any(word == "-" or _expands(word) for word in operands):
        return False
    try:
        base, total = folder(cwd), 0
        for word in operands:
            target = paths.resolve(word, base=base)
            info = os.stat(target)
            if paths.protected(target) or not stat.S_ISREG(info.st_mode):
                return False
            total += info.st_size
        return total <= fs.MAX_READ
    except Exception:                            # a missing file, a path that is not one: can't tell, so don't vouch
        return False


# --- what a command changed: shown to people, never judged ---------------------------

def named(argv: Any, shell: Any, cwd: Any, limit: int = 50) -> dict[Path, tuple | None]:
    """The paths a line names (every word but the programs and flags; a glob expanded where a
    shell would), each as it is now: a guess that changed() checks against the disk after.
    Anything else that changes one of them meanwhile (a server writing the log a line reads) counts too."""
    base, words, found = folder(cwd), [], {}
    for part in segments(argv, shell) or []:
        for word in (w for w in part[1:] if not w.startswith("-")):
            globbed = shell is not None and set(word) & set("*?[")
            words += itertools.islice(glob.iglob(os.path.join(base, word)), limit) if globbed else [word]
    for word in words[:limit]:
        try:
            p = paths.resolve(word, base=base, link=True)
        except Exception:                        # not a path at all: nothing to look at
            continue
        found[p] = _stamp(p)
    return found


def changed(before: dict[Path, tuple | None]) -> list[dict]:
    """[{path, change "changed" or "deleted"}] for the paths named() saw that are not as they
    were; a folder still there is left out (its time moves when anything inside it does)."""
    now = {p: _stamp(p) for p in before}
    return [{"path": str(p), "change": "changed" if now[p] else "deleted"} for p, was in before.items()
            if was != now[p] and not (was and now[p] and was[0] and now[p][0])]


def _stamp(p: Path) -> tuple | None:
    try:
        s = os.lstat(p)
        return stat.S_ISDIR(s.st_mode), s.st_mtime_ns, s.st_size
    except (OSError, ValueError):               # ValueError: a path too long for Windows
        return None


def names_own_file(part: list[str], reads: bool, folder: Path) -> bool:
    """Whether a command run in this folder names, written out, one of Second Brain's own files:
    the app's code, the kernel's own part of the data folder (paths.protected), a
    folder that holds either, or a link to the kernel's records. One that only
    reads may name what fs.read hands over (the code, the logs), not the records
    or a folder they are in: 'diff -r .. x' prints them. Without this, one "always allow cat" would also
    allow 'cat settings.json' — every secret, no question: what fs refuses must
    not have a cheaper door here. It only takes the free pass away; the command
    is asked, never refused. Names written out in full count ('--out=<path>'
    too), and so does every file a word a shell would expand matches now
    ('head ../s*')."""
    program = program_name(part[0])
    looks = program in NAMES_ONLY
    if program in SEARCHES_HERE and paths.holds_records(folder):
        return True
    return any(paths.protected(target, writing=not (reads or looks)) or (not looks and paths.holds_records(target))
               for target in _possible_paths(part, folder))


def _possible_paths(part: list[str], folder: Path):
    """Paths the command could name, including flag values and up to MAX_GLOB matches per pattern.
    Unlike named(), this considers even a word that might be a flag or a literal."""
    for word in part[1:]:
        for name in {word, word.partition("=")[2]} - {""}:
            names = [name]
            if _expands(name):                  # a shell would expand it: judge every file it matches now
                pattern = re.sub(r"\{[^}]*\}", "*", os.path.expanduser(name))      # {a,b} read as *: never fewer
                names = itertools.islice(glob.iglob(pattern, root_dir=folder), MAX_GLOB)
            for written in names:
                try:
                    yield paths.resolve(written, base=folder)
                except Exception:
                    continue                             # not something a path can be, so not one of our files either


CHANGES_FOLDER = frozenset({"cd", "chdir", "pushd"})


def folders(parts: list[list[str]], cwd: Any) -> list[list[Path]] | None:
    """For each command of a line, every folder it may run in: where the line starts, and where each cd
    before it leads. Whether a cd worked, or ran in a subshell ('cd x | y'), can't be known, so no
    folder is dropped. None when a cd can't be followed ('cd -', a pattern)."""
    here, found = [folder(cwd)], []
    for part in parts:
        found.append(here)
        program = program_name(part[0])
        if program.rstrip(".") not in CHANGES_FOLDER:
            continue
        to = [word for word in part[1:] if not (WINDOWS and word.lower() == "/d")] or ["~"]
        target = os.path.expanduser(to[0])
        if program.endswith(".") or len(to) > 1 or target.startswith("-") or _expands(target):      # cmd takes 'cd..'
            return None
        here = list(dict.fromkeys([*here, *(paths.resolve(target, base=f) for f in here)]))
        if len(here) > 16:
            return None
    return found


def folder(cwd: Any) -> Path:
    """Where proc runs a command given this 'cwd' (as proc does: the workspace by default)."""
    return paths.WORKSPACE.path if cwd is None else paths.resolve(cwd)
