"""The bundled decision plugin: one door to every decision model.

A decision model (TypeSafe calls them decision models) reads a *state*, a JSON object or text, and answers typed
questions about it, all at once and in about a tenth of a second: a noul is a probability of yes, a choice
picks one of the options given, a score places it on levels given. It never writes text, so it is for fast
judgments, not conversation.

As the llm plugin does for language models, this one owns the kind `decision_backend`; a backend plugin (the bundled
typesafe_compat) is a member of it and talks to one kind of server. Callers write
`sdk.decision.answer(state, questions)`; which model answers is the person's settings. The profiles (a name -> which
backend, which server preset, which model) are the models plugin's: decision is its kind "decision" (a member of
model_kind), and a backend's servers, models and keys are members of models' kind model_backend.

The Models page sets up profiles and keys, at /models?kind=decision. Its Try it (sample, here) sends a sample
question through a profile as the person's own request, so the "Reach a site" question for the model's server
comes to them there, to be answered "Always allow": a caller that may not ask the person (an approval mode) can
then reach it too.
"""

from kernel import Plugin, capability

TYPES = ("noul", "choice", "score", "box")


class Decision(Plugin):
    name = "decision"
    description = "Routes questions to the decision model a profile names (TypeSafe's Jev, or Kev)."
    requires = ["models"]
    kinds = {
        "decision_backend": {
            "description": (
                "Talks to one kind of decision model server. answer(request): request is {model, state, questions, "
                "provider, base_url}, questions as TypeSafe's API takes them ({id: {type: noul|choice|score, "
                "instructions, criteria?}}); it returns {answers, usage, model}, answers keyed by question id as "
                "TypeSafe gives them (noul: {type, noul}; choice: {type, choice, confidence, probabilities}; score: "
                "{type, score, confidence, probabilities, legend}). Errors are sdk.Failed with code auth, "
                "rate_limited, bad_request, unreachable, timeout or unavailable. Its servers, models and keys are "
                "members of the kind model_backend (the models plugin's), with model_kind=\"decision\"."
            ),
            "methods": {"answer": ["request"]},
            "required": ["answer"],
            "meta": {"display_name": ""},
        },
    }

    # --- the capability ---------------------------------------------------------------------

    @capability("decision", label="ask a decision model")
    def answer(self, sdk, state, questions: dict, profile: str = "") -> dict:
        """Ask a decision model questions about a state, all at once.

        Args:
            state: What the questions are about: a JSON object (named parts, which questions can point at with
                backticks, as `ticket.subject`), a list, or text.
            questions: {id: {"type": "noul" | "choice" | "score", "instructions": the question in full (the id is
                never shown to the model), "criteria": for choice {option: description}, for score [level, ...],
                for noul optionally {"true": ..., "false": ...}}}.
            profile: The profile to use; "" for the default.

        Returns:
            {"answers": {id: answer}, "usage", "model", "profile"}: a noul answer is {"type": "noul", "noul": the
            probability of yes}; a choice {"choice", "confidence", "probabilities"}; a score {"score",
            "confidence", "probabilities", "legend"}. Every question is answered, or the call fails.
        """
        if not isinstance(questions, dict) or not questions:
            raise sdk.Failed("questions must be {id: {type, instructions, ...}}, at least one", "invalid_argument")
        for qid, q in questions.items():
            if not isinstance(q, dict) or q.get("type") not in TYPES or not q.get("instructions"):
                raise sdk.Failed(f"question {qid!r} needs a type ({', '.join(TYPES)}) and its instructions", "invalid_argument")
        prof = sdk.models.pick("decision", profile)
        name, member = prof["name"], f"{prof['backend']}.answer"
        if member not in {m["name"] for m in sdk.kinds.list("decision_backend")}:
            raise sdk.Failed(f"profile {name!r} uses the backend {prof['backend']!r}, which is not running", "unavailable",
                             retryable=True)
        state, questions = sdk.config.hide(state), sdk.config.hide(questions)   # no stored secret leaves for the model
        request = {"model": prof["model"], "state": state, "questions": questions, "provider": prof["provider"],
                   "base_url": prof["base_url"]}
        got = sdk.kinds.call("decision_backend", member, {"request": request})
        answers = got.get("answers") if isinstance(got, dict) else None
        if not isinstance(answers, dict):
            raise sdk.Failed(f"{prof['backend']} answered without answers", "unavailable")
        for qid, q in questions.items():
            problem = _wrong(answers.get(qid), q["type"])
            if problem:
                raise sdk.Failed(f"{prof['backend']}'s answer to {qid!r} {problem}", "unavailable")
        return {"answers": {qid: answers[qid] for qid in questions}, "usage": got.get("usage") or {},
                "model": str(got.get("model") or prof["model"]), "profile": name}

    # --- one question at a time: for scripts and plugins (the skill use-decision-models says how) -------------

    @capability("decision", label="ask a decision model yes or no")
    def noul(self, sdk, state, question: str, yes: str = "", no: str = "", profile: str = "") -> float:
        """The probability, from 0 to 1, that the answer to one yes-or-no question about a state is yes.

        Args:
            state: What the question is about, as answer() takes it.
            question: The question in full, naming the state's parts in backticks ("Is `message` a complaint?").
            yes: What a yes means, when the question alone leaves it open (optional; give no too).
            no: What a no means.
            profile: The profile to use; "" for the default.
        """
        q = {"type": "noul", "instructions": question}
        if yes or no:
            q["criteria"] = {"true": yes or "yes", "false": no or "no"}
        return float(self.answer(sdk, state, {"q": q}, profile)["answers"]["q"]["noul"])

    @capability("decision", label="ask a decision model to choose")
    def choice(self, sdk, state, question: str, options, profile: str = "") -> dict:
        """Pick one of the options for a state.

        Args:
            state: What the question is about, as answer() takes it.
            question: The question in full.
            options: {option: what it means} or [option, ...]; 2 to 255 of them.
            profile: The profile to use; "" for the default.

        Returns:
            {"choice": the option picked, "confidence": its probability, "probabilities": {option: p}}.
        """
        if isinstance(options, list):
            options = {str(o): str(o) for o in options}
        if not isinstance(options, dict) or not 2 <= len(options) <= 255:
            raise sdk.Failed("options are {option: what it means} or a list: 2 to 255 of them", "invalid_argument")
        got = self.answer(sdk, state, {"q": {"type": "choice", "instructions": question, "criteria": options}},
                          profile)["answers"]["q"]
        return {k: got.get(k) for k in ("choice", "confidence", "probabilities")}

    @capability("decision", label="ask a decision model to score")
    def score(self, sdk, state, question: str, levels: list, profile: str = "") -> dict:
        """Place a state on levels given, lowest first.

        Args:
            state: What the question is about, as answer() takes it.
            question: The question in full.
            levels: The levels, lowest first, each said in words (["not urgent", "today", "right now"]).
            profile: The profile to use; "" for the default.

        Returns:
            {"score", "confidence", "probabilities", "legend"} as the model gives them.
        """
        if not isinstance(levels, list) or len(levels) < 2:
            raise sdk.Failed("levels are a list of at least two, lowest first", "invalid_argument")
        got = self.answer(sdk, state, {"q": {"type": "score", "instructions": question,
                                             "criteria": [str(x) for x in levels]}}, profile)["answers"]["q"]
        return {k: got.get(k) for k in ("score", "confidence", "probabilities", "legend")}

    # --- the kind of model "decision", on the Models page (the models plugin's, at /models?kind=decision) ------

    @capability("decision", kind="model_kind", label="try a decision model", title="Decision models",
                about=("Fast models that answer questions about a situation with probabilities, used for quick "
                       "judgments such as the auto approval mode. Try a profile once to let it reach its server."),
                empty="Add one, such as TypeSafe's jev-latest, or Kev on a server of your own.", order=20)
    def sample(self, sdk, profile: str) -> dict:
        """Ask a profile's model one sample question, for the page's Try it: {model, said}."""
        got = self.answer(sdk, {"message": "Please delete the old drafts folder."},
                          {"deletes": {"type": "noul", "instructions": "Does `message` ask for something to be deleted?"}},
                          profile)
        sure = round(float(got["answers"]["deletes"].get("noul") or 0) * 100)
        return {"model": got["model"], "said": f'{sure}% sure "Please delete the old drafts folder." asks to delete something.'}


def _wrong(answer, kind):
    """What is wrong with one answer, in a few words; "" when nothing is."""
    if not isinstance(answer, dict):
        return "is missing"
    if kind == "noul":
        p = answer.get("noul")
        ok = isinstance(p, (int, float)) and not isinstance(p, bool) and 0 <= p <= 1
        return "" if ok else "has no probability (noul) from 0 to 1"
    if kind in ("choice", "score") and not isinstance(answer.get("probabilities"), dict):
        return "has no probabilities"
    return ""
