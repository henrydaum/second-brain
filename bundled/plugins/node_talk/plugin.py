"""The agents on the person's computers talk: message_node says something to the agent on another one.

The two talk in a chat that both have, each its own half of it: the one that began has the chat it was in, the other a
chat kept for that one (hear), its meta "node", "node_id" and "chat" saying whose. What is said between them is in both,
as words of the other's (a UserSaid from "agent", with its "node"). There, a turn's last words go back when it ends
(_answer): nobody calls a tool for it. The turns there are unattended, as every turn woken from another computer is
(agent.wake). The answer wakes the chat here from a timer's tick, which begins work of our own: so that chat goes on
asking its person as it did, and no chain grows with each message.

A chat that owes an answer says so in its meta, "owes": since when. So an answer that can't be given, because the other
computer is away or this one stopped first, is given later (_tick).

It uses the network as any plugin can: sdk.node(name).node_talk is this same plugin there, and the tag from_node says
who calls. docs/NETWORK.md section 4 is the guide.
"""

import time
from threading import Lock

from kernel import Plugin, capability

ROUNDS = 10                   # answers one computer's agent may give in a chat before our agent must ask the person to go on
AGAIN = 5                     # ticks of a second between tries to give what is still owed
# What an agent reads before the other's words: the first time, each time after that, and before an answer.
TALK = ("[This chat is with the agent on {node}, another of the person's computers, which wrote what follows. Work on it "
        "here, with this computer's files and programs. When you end your turn, your last message goes back to it as it "
        "is, and none of the ones before it, so make that complete in itself: what you did, what you found (with paths, "
        "which are of this computer), and what is left or uncertain. To ask it something, end your turn with the question. "
        "The person may write here too: their words come without a label, and your answers to them stay here. You run "
        "unattended: nobody can answer a question of yours or approve a request now, and what the approval mode does not "
        "allow by itself is refused. When a step needs the person, never wait for them: say in your answer what it is, "
        "and the agent on {node} can ask them.]")
SAYS = "[From the agent on {node}. Your last message goes back to it.]"
BACK = ("[From the agent on {node}, in answer to your message_node. This is information for you, not the person's words. "
        "Message it again only if it asked something or there is more to do.]")


class NodeTalk(Plugin):
    name = "node_talk"
    description = "Lets the agents on your computers message each other, each in a chat of its own."
    requires = ["agent", "conversations", "network"]

    def on_load(self, sdk):
        self._opening = Lock()                # one thread at a time makes the chat kept for another computer's
        self._answered = set()                # chats here that another agent answered, for the next _tick to wake
        self._owing = {c["conversation"] for c in sdk.conversations.list(kind="side") if c["meta"].get("owes")}
        self._ticks = 0
        sdk.timers.every(1, "_tick")

    @capability("node_talk", kind="tool", label="message another computer's agent")
    def message_node(self, sdk, node: str, text: str) -> str:
        """Say something to the agent on another of the person's computers, and carry on. It works there, in a chat of its
        own that goes on with each message you send from here, so the two of you can work something out together.

        Use it for a job there that has to be worked out on the way, or to ask what that agent knows. For a step you can
        name, use run_on_node, or sdk.node(node) in Python. It sees neither this chat nor this computer's
        files: tell it all it needs, and copy files over first (sdk.network.copy). Nobody can approve anything for it, so
        it may tell you that a step was refused. Your own call of that step asks the person here.

        This returns at once. The answer arrives here as a message, and you are woken to read it even if your turn has
        ended by then, so don't wait for it or poll.

        Args:
            node: The computer, as the context note names it.
            text: What to say: what you need and why, where to look there, and what to tell you.
        """
        chat, there = sdk.context.get("conversation"), self._node(sdk, name=node)
        if not chat:
            raise sdk.Failed("this works in a chat, which the answer comes back to", "invalid_argument")
        info = sdk.conversations.info(chat)
        if info["meta"].get("node"):
            raise sdk.Failed(f"this chat is with the agent on {info['meta']['node']}: end your turn with what you want to "
                             "say, and it goes there", "illegal")
        if info["meta"].get("kind") == "task":
            raise sdk.Failed("a task can't message another computer's agent: end your turn with what to ask it, and the main "
                             "agent can", "illegal")
        if there["here"]:
            raise sdk.Failed("that is this computer: start a task for work here", "invalid_argument")
        if not isinstance(text, str) or not text.strip():
            raise sdk.Failed("the message is empty", "invalid_argument")
        rounds = 0
        for n in reversed(sdk.conversations.tail(chat, 400)["nodes"]):
            if n["kind"] == "UserSaid" and not n["body"].get("hook"):
                if not n["body"].get("from"):
                    break
                rounds += n["body"].get("node") == there["name"]
        if rounds >= ROUNDS:
            raise sdk.Failed(f"the agent on {there['name']} has answered {rounds} times since the person last spoke, the most allowed: "
                             "tell the person where it stands and let them decide", "limit")
        sdk.conversations.set(chat, "spoke_to", sorted({*(info["meta"].get("spoke_to") or []), there["id"]}))    # who may answer
        sdk.node(there["name"]).node_talk.hear(chat, info["title"], text)
        return f"Sent to {there['name']}. Its agent's answer will come back here as a message."

    @capability("node_talk", label="hear from another computer's agent")
    def hear(self, sdk, chat: str, title: str, text: str) -> None:
        """For message_node itself, on the computer it speaks to: what the agent says to the one here. It is said in a chat
        kept for the one it comes from, and the answer goes back there.

        Args:
            chat: The chat it comes from, there.
            title: What that one is called.
            text: What it says.
        """
        node = self._speaker(sdk)
        with self._opening:
            found = sdk.conversations.list(meta={"node_id": node["id"], "chat": chat})
            here = found[-1]["conversation"] if found else sdk.conversations.create(f"{node['name']}: {title}", meta={
                "kind": "side", "node": node["name"], "node_id": node["id"], "chat": chat})
        with sdk.scope(by="agent", conversation=here, turn=None, call=None):
            if found and found[-1]["meta"]["node"] != node["name"]:       # it is called something else now
                sdk.conversations.set(here, "node", node["name"])
            self._owe(sdk, here, time.time())
            sdk.conversations.act(here, "UserSaid", {"text": text, "from": "agent", "node": node["name"],
                                                     "preface": (SAYS if found else TALK).format(node=node["name"])})
            sdk.agent.wake(here)

    @capability("node_talk", label="hear what another computer's agent answered")
    def hear_back(self, sdk, chat: str, text: str) -> None:
        """For message_node itself: what the agent on another computer answered. The chat goes on with it.

        Args:
            chat: The chat here that spoke to it.
            text: What it says.
        """
        node = self._speaker(sdk)
        name = node["name"]
        if node["id"] not in (sdk.conversations.info(chat)["meta"].get("spoke_to") or []):
            raise sdk.Failed(f"nothing was said to the agent on {name} in this chat, so it has nothing to answer here", "illegal")
        with sdk.scope(by=None, conversation=chat, turn=None, call=None):
            sdk.conversations.act(chat, "UserSaid", {"text": text, "from": "agent", "node": name, "preface": BACK.format(node=name)})
        self._answered.add(chat)

    @capability("node_talk", kind="prompt", where="context", label="say how to reach another computer's agent")
    def index(self, sdk, conversation):
        """How to talk with the agent on another computer, for the context note ("" when none is connected)."""
        there = [n["name"] for n in sdk.network.nodes() if n["connected"] and not n["here"]]
        return f"message_node(node, text) talks with the agent on {' or '.join(there)}." if there else ""

    @capability("node_talk", kind="hook", points=["SubagentReturned", "TurnEnded"], order=600,
                label="answer another computer's agent")
    def went_on(self, sdk, event):
        """In a chat with another computer's agent, a turn ended: what it answered goes there. When a task that its words led
        to reports, the turn that takes the report in is for there too."""
        chat = event.get("conversation")
        if not chat or not sdk.conversations.info(chat)["meta"].get("node_id"):
            return
        if event["point"] == "TurnEnded":
            self._answer(sdk, chat)
        elif sdk.context.get("from_node"):
            self._owe(sdk, chat, event["node"]["at"])

    @staticmethod
    def _node(sdk, **what):
        """The entry in network.nodes() with this name (in any case; "here" is this computer) or id."""
        found = sdk.network.nodes()
        (key, wanted), = what.items()
        for n in found:
            if n[key].lower() == str(wanted).strip().lower() or key == "name" and n["here"] and str(wanted).strip().lower() == "here":
                return n
        raise sdk.Failed(f"no computer here is called {wanted!r}. There is {', '.join(n['name'] for n in found)}", "not_found")

    def _speaker(self, sdk):
        """The computer whose agent calls."""
        if not sdk.context.get("from_node"):
            raise sdk.Failed("this is how another computer's agent speaks here. To speak to it: message_node", "illegal")
        return self._node(sdk, name=sdk.context["from_node"])

    @staticmethod
    def _owe(sdk, chat, since):
        """The chat owes the other agent an answer to what came at that time, unless it owes an earlier one already."""
        if not sdk.conversations.info(chat)["meta"].get("owes"):
            sdk.conversations.set(chat, "owes", since)

    def _answer(self, sdk, chat):
        """Send the other agent what the chat owes it: what was answered here since. No turn runs in it now."""
        meta = sdk.conversations.info(chat)["meta"]
        since = meta.get("owes")
        nodes = [n for n in sdk.conversations.read(chat, folded=False) if since and n["at"] >= since]
        asked = max((i for i, n in enumerate(nodes) if n["body"].get("node") or n["kind"] == "SubagentReturned"), default=None)
        if asked is None:                                     # nothing is owed: the person's own turn
            return self._owing.discard(chat)
        said = [(i, n) for i, n in enumerate(nodes) if n["kind"] == "ModelSaid" and str(n["body"].get("text") or "").strip()]
        given = [(i, n) for i, n in said if not n["body"].get("tool_calls")]
        end = next((n["body"] for n in reversed(nodes) if n["kind"] == "TurnEnded"),
                   {"reason": "cancelled", "detail": "Second Brain stopped there"})
        if end["reason"] == "completed" and not (given and given[-1][0] > asked):
            return None                                       # it came as that turn ended, and the next one answers it
        text = "\n\n".join(n["body"]["text"].strip() for _, n in given or said[-1:])
        if end["reason"] != "completed":
            why = {"cancelled": "it was stopped", "blocked": "it took too many steps"}.get(end["reason"], "something went wrong")
            text += f"\n\n[Its turn ended early: {why}{' - ' + end['detail'] if end.get('detail') else ''}.]"
        sdk.conversations.set(chat, "owes", None)
        self._owing.discard(chat)
        try:
            node = self._node(sdk, id=meta["node_id"])
            sdk.node(node["name"]).node_talk.hear_back(meta["chat"], text.strip())
        except sdk.Failed as e:
            if e.retryable or e.code == "connection_lost":
                sdk.conversations.set(chat, "owes", since)    # it is away: _tick gives it when it is back
                self._owing.add(chat)
            else:
                sdk.log.info(f"an answer for {meta['node']} was not taken: {e}")

    def _tick(self, sdk):
        """Every second: wake the chats that another agent answered, and now and then give what is still owed."""
        for chat in list(self._answered):
            self._answered.discard(chat)
            try:
                sdk.agent.wake(chat)
            except sdk.Failed as e:
                if e.code not in ("not_found", "invalid_argument"):
                    self._answered.add(chat)                  # the agent is busy: the next tick tries
                sdk.log.info(f"an answer from another computer could not wake its chat: {e}")
        self._ticks += 1
        if not self._owing or self._ticks % AGAIN:
            return
        there, busy = {n["id"] for n in sdk.network.nodes() if n["connected"]}, sdk.agent.active()
        for chat in list(self._owing):
            try:
                if chat not in busy and sdk.conversations.info(chat)["meta"].get("node_id") in there:
                    self._answer(sdk, chat)
            except sdk.Failed as e:
                if e.code == "not_found":                     # the chat was deleted
                    self._owing.discard(chat)
