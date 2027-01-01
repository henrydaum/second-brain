"""The bundled network plugin (bundled/plugins/network): two Second Brains on this computer, the test's own (the Laptop)
and one in a process of its own (the Tower), each with the network as its only bundled plugin (and the agent, with a scripted model, where two agents talk).

Plugin tests (see tests/README.md): an invitation connects two computers once, and they find each other again after
one was gone, while a stranger is refused; the other computer's SDK works as this one's does, streams and errors
included, and a call in flight when it goes fails; the computer that does the work decides, and its question goes to
where the work started, once for a file copied in many calls, and to no computer between the two, where auto judges it as its own,
by the judge of the plugin that asks when it has one; a plugin used from the other computer is a plugin here,
with what requires it, and follows what happens to it there, also one written here and moved there, and what its tools show comes here; the agent's tools work on the other
computer; the agents talk, each in a chat of its own, and what is said to one from the other computer never makes it ask
the person (docs/NETWORK.md). Waits poll (20 s), never fixed sleeps.
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path

import pytest

from kernel import Failed, paths, store
from kernel.boxes import run_script
from kernel.run import Kernel
from kernel.security import Chain

from tests.plugins.test_auto_approve_plugin import NOTES

TOWER = '''
import sys

from kernel import Failed, paths
from kernel.run import Kernel
from kernel.security import Chain

data, bundled, address = sys.argv[1:]
paths.relocate(data, bundled=bundled)
alone = []

def answer(dialog):
    if alone:
        (paths.DATA_DIR / "shown.txt").write_text(dialog.body)
        raise Failed("nobody is at this screen", "unavailable")
    return "once"

kernel = Kernel(answerer=answer, watch_interval=0.2)
kernel.start()
print(kernel.dispatcher.boxes["network"].call("network.invite", [address], chain=Chain("user")), flush=True)
alone.append(True)                      # from here on, whoever is asked is at the other computer
sys.stdin.read()                        # until the test lets go
kernel.stop()
'''

PHOTOS = '''
from kernel import Plugin, capability, policy

class Photos(Plugin):
    name = "photos"
    settings = {"border": {"type": "integer", "default": 2, "description": "How wide the border is."}}

    @capability("photos", kind="tool", label="crop a photo")
    def crop(self, sdk, path: str, width: int = 400) -> str:
        """Crop a photo to a width."""
        return f"{path}, {width} wide, border {self.settings['border']}"

    @capability("photos", kind="tool", label="show a photo")
    def show(self, sdk):
        """Show a photo."""
        path = sdk.fs.temp(suffix=".jpg")
        sdk.fs.write(path, "a cat")
        return {"text": "here", "attachments": [path]}

    @capability("photos")
    def each(self, sdk, count: int):
        """The photos, one by one."""
        try:
            yield from range(count)
        finally:
            sdk.fs.write("each_ended.txt", "yes")

    @capability("photos")
    def export(self, sdk, path: str):
        """Write a photo, and say so as a stream."""
        sdk.fs.write(path, "hi")
        yield path

    @capability("photos")
    def who(self, sdk) -> dict:
        """The tags of the work that calls."""
        return sdk.context

    @capability("photos")
    def wait(self, sdk):
        """Never answers, until nobody waits for it."""
        sdk.fs.write("waiting.txt", "yes")
        while not sdk.threading.cancelled():
            sdk.threading.join([], 0.05)
'''

ALBUM = '''
from kernel import Plugin, capability

class Album(Plugin):
    name = "album"
    requires = ["photos"]

    @capability("album")
    def make(self, sdk, name: str) -> str:
        """An album, with a photo of the other plugin's."""
        return f"{name}: {sdk.photos.crop('cat.jpg')}"
'''

# A model that, told by the person, says so to the Tower's agent, and told so, tries what needs a yes and tells how
# that went. It says whether its turn is unattended.
MODEL = '''
from kernel import Plugin, capability

class Scripted(Plugin):
    name = "scripted"

    @capability("scripted", kind="llm_backend", display_name="Scripted")
    def chat(self, sdk, request):
        said = [m for m in request["messages"] if m["role"] != "assistant"
                and not str(m.get("content") or "").startswith("<context>")][-1]
        text, calls = "", []
        if said["role"] == "user" and "TELL THE TOWER" in said["content"]:
            calls = [{"id": "c1", "name": "message_node", "args": {"node": "Tower", "text": "RUN IT"}}]
        elif said["role"] == "user" and "RUN IT" in said["content"]:
            try:
                sdk.proc.run(["python", "-c", "1"])
                text = "I ran it"
            except sdk.Failed as e:
                text = "I could not run it: " + e.code
        else:
            text = "noted: " + str(said["content"])
        text += " (unattended)" if sdk.context.get("unattended") else ""
        yield {"type": "done", "text": text, "tool_calls": calls, "usage": {}, "model": "scripted-1",
               "stop": "tool_calls" if calls else "end"}
'''
AGENT = ("agent", "conversations", "database", "llm", "models", "node_talk", "prompt", "subagents", "tools")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def until(check, seconds=20):
    """Poll until check() is true; return what it gave."""
    end = time.monotonic() + seconds
    while not (found := check()):
        assert time.monotonic() < end, "it never happened"
        time.sleep(0.05)
    return found


class Laptop:
    """This test's kernel, and the process the Tower runs in."""

    def __init__(self, tmp, bundled=()):
        self.tmp, self.port, self.asked, self.answer = tmp, free_port(), [], "once"
        for name in ("network", *bundled):
            shutil.copytree(paths.ROOT_DIR / "bundled/plugins" / name, tmp / "bundled/plugins" / name,
                            ignore=shutil.ignore_patterns("__pycache__"))
        for folder, settings, name, text in (
                (tmp / "tower", {"network.name": "Tower", "network.port": self.port}, "photos", PHOTOS),
                (paths.DATA_DIR, {"network.name": "Laptop"}, "album", ALBUM)):
            (folder / "workspace/plugins").mkdir(parents=True)
            (folder / "workspace/plugins" / f"{name}.py").write_text(text)
            if bundled:
                (folder / "workspace/plugins/scripted.py").write_text(MODEL)
                settings["models.profiles"] = {"llm": {"default": {"backend": "scripted", "model": "scripted-1", "params": {}}}}
            (folder / "settings.json").write_text(json.dumps(settings))
        self.kernel = Kernel(answerer=self._answer, watch_interval=0.2)
        self.kernel.start()
        self.invitation = self.start_tower()

    def _answer(self, dialog):
        chain = dialog.detail["chain"]
        if (chain if isinstance(chain, str) else chain["root"]).startswith("the computer "):
            raise Failed("it is asked where the work started", "unavailable")       # as the web app and the terminal do
        self.asked.append(dialog)
        return self.answer

    def start_tower(self):
        """Start the Tower, and return an invitation of its."""
        (self.tmp / "tower.py").write_text(TOWER)
        self.tower = subprocess.Popen(
            [sys.executable, str(self.tmp / "tower.py"), str(self.tmp / "tower"), str(self.tmp / "bundled"), f"http://127.0.0.1:{self.port}"],
            env={**os.environ, "PYTHONPATH": str(paths.ROOT_DIR)}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        return self.tower.stdout.readline().strip()

    def run(self, code):
        """What the code returns, run as an agent on the Laptop runs its own, 'tower' being the other computer's SDK."""
        file = Path(tempfile.mkdtemp(dir=paths.TEMP)) / "try.py"
        file.write_text("def main(sdk):\n    tower = sdk.node('Tower')\n" + textwrap.indent(textwrap.dedent(code), "    "))
        return run_script(file, self.kernel.dispatcher, chain=Chain("user"))["value"]

    def state(self, plugin):
        return next((p["state"] for p in self.kernel.lifecycle.list() if p["name"] == plugin), "not there")

    def close(self):
        self.kernel.stop()
        self.tower.stdin.close()
        try:
            self.tower.wait(20)
        except subprocess.TimeoutExpired:
            self.tower.kill()
        self.tower.stdout.close()


@pytest.fixture
def alone(tmp_path, logfile):
    laptop = Laptop(tmp_path)
    yield laptop
    laptop.close()


@pytest.fixture
def laptop(alone):
    assert alone.run(f"return sdk.network.join({alone.invitation!r})") == "Connected to Tower."
    alone.asked.clear()
    return alone


def knock(port, key):
    """The status a WebSocket with this key is answered with."""
    with socket.create_connection(("127.0.0.1", port), 10) as s:
        s.sendall(f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
                  f"Sec-WebSocket-Key: MDEyMzQ1Njc4OWFiY2RlZg==\r\nAuthorization: Bearer {key}\r\n\r\n".encode())
        return int(s.recv(100).split()[1])


def test_an_invitation_connects_two_computers_for_good(alone):
    nodes = "return {n['name']: n['connected'] for n in sdk.network.nodes()}"
    code = alone.invitation.partition("#")[2]
    alone.answer = "no"
    with pytest.raises(Failed):                                        # the person decides who comes in
        alone.run(f"return sdk.network.join({alone.invitation!r})")
    alone.answer = "once"
    call = json.dumps({"t": "call", "id": "c", "method": "fs.write", "args": ["early.txt", ""], "kwargs": {}, "tags": {}})
    early = f"""
        for item in sdk.net.websocket('ws://127.0.0.1:{alone.port}/', headers={{'Authorization': 'Bearer {code}'}}):
            if 'closed' in item:
                return 'hung up'
            if 'status' in item:
                sdk.net.send(item['id'], {call!r})
    """
    assert alone.run(early) == "hung up" and not (alone.tmp / "tower/workspace/early.txt").exists()      # it may pair, and nothing before
    assert alone.run(f"return sdk.network.join({alone.invitation!r})") == "Connected to Tower."
    assert alone.run(nodes) == {"Laptop": True, "Tower": True}
    assert knock(alone.port, code) == knock(alone.port, "") == 401     # it worked once, and a stranger has nothing

    alone.tower.kill()
    until(lambda: alone.run(nodes) == {"Laptop": True, "Tower": False})
    for call in ("tower.paths.get('platform')", "sdk.network.ping('Tower')"):
        with pytest.raises(Failed) as away:
            alone.run(f"return {call}")
        assert (away.value.code, away.value.retryable) == ("unreachable", True)
    alone.tower.wait(), alone.start_tower()
    until(lambda: alone.run(nodes) == {"Laptop": True, "Tower": True})
    assert alone.run("return tower.paths.get('platform')") == sys.platform and alone.run("return sdk.network.ping('tower')") < 5000

    machines = until(lambda: all(m := alone.run("return [n['computer'] for n in sdk.network.nodes()]")) and m)
    assert machines[0] == machines[1]                                  # the page draws both on one computer

    alone.run("sdk.config.write('network.name', 'Tablet')")            # what a computer is called reaches the others
    until(lambda: alone.run("return [n['name'] for n in tower.network.nodes()]") == ["Tower", "Tablet"])
    alone.run("sdk.config.write('network.name', 'Tower')")             # and never means two computers
    until(lambda: alone.run(nodes) == {"Tower": True, "Tower 2": True})
    assert alone.run("return [n['here'] for n in sdk.network.nodes()]") == [True, False]


def test_another_computers_sdk_works_as_this_ones_does(laptop):
    assert laptop.run("tower.fs.write('a.txt', 'hi')\nreturn [tower.fs.read('a.txt'), sdk.fs.exists('a.txt')]") == ["hi", False]
    assert laptop.run("tower.fs.write('b', bytes([0, 255]))\nreturn list(tower.fs.read_bytes('b'))") == [0, 255]
    assert laptop.run("with sdk.scope(job='j1'):\n    return tower.photos.who()['job']") == "j1"
    assert laptop.run("return list(tower.photos.each(100))") == list(range(100))
    laptop.run("tower.fs.delete('each_ended.txt')")
    assert laptop.run("for i in tower.photos.each(100_000):\n    if i == 50:\n        return i") == 50
    until(lambda: laptop.run("return tower.fs.exists('each_ended.txt')"))      # leaving a stream here ends it there
    with pytest.raises(Failed) as missing:
        laptop.run("tower.fs.read('nope.txt')")
    assert missing.value.code == "not_found" and "On Tower: " in str(missing.value)
    for reading in ("config.read('network.secret_keys')", "plugins.call('config.read', ['network.secret_keys'])",
                    "call('kinds.call', 'tool', 'config.read', {'key': 'network.secret_keys'})"):
        with pytest.raises(Failed):                                    # the keys of the network stay where they are
            laptop.run(f"return tower.{reading}")

    laptop.run("sdk.fs.write('gone.txt', '')")
    waiting = '''
        import json
        from kernel import Failed
        try:
            tower.photos.wait()
        except Failed as e:
            return e.code
    '''
    said = []
    call = threading.Thread(target=lambda: said.append(laptop.run(waiting)))
    call.start()
    until((laptop.tmp / "tower/workspace/waiting.txt").exists)
    laptop.tower.kill()
    call.join(20)
    assert said == ["connection_lost"]


def test_the_computer_that_works_decides_and_asks_where_the_work_started(laptop):
    outside = laptop.tmp / "outside.txt"
    write = f"tower.fs.write({str(outside)!r}, 'hi')"
    laptop.answer = "no"
    with pytest.raises(Failed) as refused:
        laptop.run(write)
    assert refused.value.code == "refused" and not outside.exists()
    assert len(laptop.asked) == 1 and laptop.asked[0].title.startswith("On Tower: ")
    laptop.answer = "once"
    laptop.run(write)
    assert outside.read_text() == "hi" and len(laptop.asked) == 2
    shown = laptop.tmp / "tower/shown.txt"                             # the Tower's own screen says whose work it is, a stream's too
    for work, through in ((write, "network"), (f"list(tower.photos.export({str(outside)!r}))", "network and photos")):
        shown.unlink(missing_ok=True)
        laptop.run(work)
        assert f"(started by the computer Laptop, through {through})" in until(lambda: shown.exists() and shown.read_text())
    laptop.answer = 5                                                  # so does what is typed, for the code there or straight into a call
    for code, gives in (("return sdk.dialog.ask('How wide?', schema={'type': 'integer'})", 5),
                        ("sdk.config.write('photos.border', sdk.dialog.answer('How wide?'))", None)):
        code = "def main(sdk):\n    " + code
        assert laptop.run(f"return tower.scripts.run_code({code!r})['value']") == gives
        assert laptop.asked[-1].title == "On Tower: How wide?"
    assert laptop.run("return tower.config.read('photos.border')") == 5
    laptop.answer = "once"
    del laptop.asked[2:]
    for node in ("sdk", "tower"):                                      # nobody is there for work that runs by itself
        with pytest.raises(Failed):
            laptop.run(f"with {node}.scope(unattended=True):\n    {write}")
    assert len(laptop.asked) == 2
    laptop.run(f"sdk.fs.write('big.bin', bytes(8_000_000))\nsdk.network.copy('big.bin', {f'Tower:{outside}'!r})")
    assert outside.stat().st_size == 8_000_000 and len(laptop.asked) == 3      # one question, though it takes several calls


def test_a_question_goes_to_where_the_work_started_and_to_no_one_between(laptop):
    folder, port, out = laptop.tmp / "attic", free_port(), laptop.tmp / "outside.txt"
    (folder / "workspace").mkdir(parents=True)
    (folder / "settings.json").write_text(json.dumps({"network.name": "Attic", "network.port": port}))
    attic = subprocess.Popen([sys.executable, str(laptop.tmp / "tower.py"), str(folder), str(laptop.tmp / "bundled"), f"http://127.0.0.1:{port}"],
                             env={**os.environ, "PYTHONPATH": str(paths.ROOT_DIR)}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        laptop.run(f"return tower.network.join({attic.stdout.readline().strip()!r})")
        write = f"return tower.network.call('Attic', 'fs.write', [{str(out)!r}, 'hi'])"
        for between in ("ask", "yolo", "lockdown"):                    # what the Tower's own mode is makes no difference
            laptop.run(f"tower.approvals.set_mode({between!r})")
            laptop.asked.clear()
            laptop.run(write)
            assert [d.title for d in laptop.asked] == ["On Attic, through Tower: Change files outside the workspace"], between
        laptop.asked.clear()                                           # there and back: the Laptop asks for itself, once
        laptop.run(f"return tower.network.call('Laptop', 'fs.write', [{str(out)!r}, 'hi'])")
        assert [d.title for d in laptop.asked] == ["On Laptop, through Tower: Change files outside the workspace"]
        laptop.asked.clear()
        for mode, happens in (("yolo", True), ("lockdown", False)):    # the Laptop's answers, as for its own work
            out.unlink(missing_ok=True)
            store.update("settings", lambda s: s.update({"kernel.approval_mode": mode}))
            if happens:
                laptop.run(write)
            else:
                with pytest.raises(Failed, match="the approval mode lockdown did not allow it"):
                    laptop.run(write)
            assert out.exists() == happens and laptop.asked == []
    finally:
        attic.kill(), attic.wait(), attic.stdin.close(), attic.stdout.close()


def test_auto_where_the_work_started_judges_what_the_other_computer_asks(tmp_path, logfile):
    laptop = Laptop(tmp_path, bundled=("auto_approve",))
    try:
        laptop.run(f"return sdk.network.join({laptop.invitation!r})")
        store.update("settings", lambda s: s.update({"kernel.approval_mode": "auto", "kernel.approval_mode_from": "auto_approve"}))
        laptop.asked.clear()
        new = tmp_path / "new"
        laptop.run(f"tower.fs.mkdir({str(new)!r})")                    # three that auto settles by rule, with no model
        assert new.is_dir() and laptop.asked == []
        with pytest.raises(Failed, match="On Tower: the approval mode auto did not allow it: it reaches the cloud metadata") as refused:
            laptop.run("tower.net.http('http://169.254.169.254/latest')")
        assert refused.value.code == "refused" and laptop.asked == []
        laptop.run("tower.config.write('auto_approve.caution', 'relaxed')")
        assert len(laptop.asked) == 1 and "Why the approval mode auto asks: it changes a setting of" in laptop.asked[0].body

        laptop.run(f"tower.fs.write('plugins/notes.py', {textwrap.dedent(NOTES)!r})")          # a plugin there with a judge of its own
        until(lambda: laptop.run("return any(p['name'] == 'notes' and p['running'] for p in tower.plugins.list())"))
        laptop.asked.clear()
        assert laptop.run("return tower.notes.jot('allow')") == "allow" and laptop.asked == []
        with pytest.raises(Failed, match="the approval mode auto did not allow it: the note says so"):
            laptop.run("tower.notes.jot('deny')")
        assert laptop.asked == []
        laptop.run("tower.notes.jot('ask')")
        assert laptop.asked.pop().body.endswith("Why the approval mode auto asks: the note says so")
        laptop.run("tower.notes.jot('broken')")                        # its judge fails: the blanket here, with no model, asks
        assert len(laptop.asked) == 1
    finally:
        laptop.close()


def test_a_plugin_used_from_another_computer_is_a_plugin_here(laptop):
    def made():
        try:
            return laptop.run("return sdk.album.make('Cats')")
        except Failed:                                                 # it is starting, or starting again
            return ""

    learned = "return {m['name']: [m['parameters'], m['doc'], m['label'], m['kind']] for m in %s.plugins.describe('photos')['methods']}"
    assert laptop.state("album") != "active"                           # it requires photos, which only the Tower has
    assert laptop.run("return sdk.network.use('photos', 'Tower')") == "photos is used from Tower now."
    until(lambda: made() == "Cats: cat.jpg, 400 wide, border 2")
    assert laptop.run(learned % "sdk") == laptop.run(learned % "tower")        # whoever reads it here learns the same
    assert laptop.run("return sdk.fs.read(sdk.photos.show()['attachments'][0])") == "a cat"                # what it shows is here

    laptop.run("text = tower.fs.read('plugins/photos.py')\ntower.fs.write('plugins/photos.py', text.replace('400', '500'))")
    until(lambda: made() == "Cats: cat.jpg, 500 wide, border 2")
    def listed():
        """What the page shows of it, for its switch."""
        return next((p["on"], p["running"]) for p in laptop.run("return sdk.network.their_plugins('Tower')") if p["name"] == "photos")

    laptop.run("tower.plugins.disable('photos')")                      # one turned off there is still listed, to be turned on again
    assert listed() == (False, False)
    laptop.run("tower.plugins.enable('photos')")
    until(lambda: listed() == (True, True) and made())
    laptop.run("tower.plugins.unload('photos')")
    until(lambda: "active" not in (laptop.state("photos"), laptop.state("album")))
    laptop.run("tower.plugins.load('photos')")
    until(made)
    assert laptop.run("return sdk.network.nodes()[1]['uses']") == ["photos"]
    laptop.run("sdk.network.use('photos', 'here')")
    until(lambda: laptop.state("photos") == "not there" and laptop.state("album") != "active")
    assert laptop.run("return sdk.network.nodes()[1]['uses']") == []

    films = PHOTOS.replace("photos", "films").replace("Photos", "Films")
    laptop.run(f"sdk.fs.write('plugins/films.py', {films!r})")         # written here, then moved there in one go
    until(lambda: laptop.state("films") == "active")
    laptop.run("sdk.network.copy('plugins/films.py', 'Tower:plugins/')\nsdk.fs.delete('plugins/films.py')\nsdk.network.use('films', 'Tower')")
    assert laptop.run("return sdk.films.who()['from_node']") == "Laptop"


def test_the_agents_work_on_both_computers_and_the_one_spoken_to_asks_nobody(tmp_path, logfile):
    laptop = Laptop(tmp_path, bundled=AGENT)
    try:
        laptop.run(f"return sdk.network.join({laptop.invitation!r})")
        for node in ("sdk", "tower"):
            until(lambda: laptop.run(f"return any(p['name'] == 'scripted' and p['running'] for p in {node}.plugins.list())"))
        laptop.asked.clear()
        laptop.run("tower.fs.write('cat.png', bytes(9))")        # a tool of the agent's, there: what it is to see comes here
        seen = laptop.run("return sdk.network.run_on_node('Tower', 'read_file', {'path': 'cat.png'})")
        assert laptop.run(f"return sdk.fs.stat({seen['attachments'][0]!r})['size']") == 9
        chat = laptop.run("chat = sdk.conversations.create('Plans')\nsdk.agent.say(chat, 'TELL THE TOWER')\nreturn chat")

        def words(node, chat):
            return laptop.run(f"return [n['body']['text'] for n in {node}.conversations.read({chat!r}) if n['kind'] == 'ModelSaid']")

        answer = until(lambda: next((w for w in words("sdk", chat) if "I could not run it" in w), None))
        there = laptop.run("return [c['conversation'] for c in tower.conversations.list(meta={'node': 'Laptop'})]")
        assert len(there) == 1                                         # the Tower's agent works in a chat of its own
        assert words("tower", there[0]) == ["I could not run it: unattended (unattended)"]
        assert not answer.endswith("(unattended) (unattended)")        # but here the person's own work goes on
        assert laptop.asked == []
        other = laptop.run("return sdk.conversations.create('Other')")
        with pytest.raises(Failed, match="nothing was said"):          # and it answers only where it was spoken to
            laptop.run(f"tower.network.call('Laptop', 'node_talk.hear_back', [{other!r}, 'RUN IT'])")
    finally:
        laptop.close()
