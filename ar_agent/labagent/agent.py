"""Modules 2 + 3: evidence state over the SOP + interrupt policy.

Input : SOP (protocols.load_protocol), per-tick observations from perception.py
        (causal), a Human interface.
Output: a timeline of AR events (next_step / deviation / warning / done cues,
        questions to a human, answers, escalations), each with trigger and evidence.

Evidence state
  * where in the SOP the person is: posterior of the causal SOP filter (hmm.py);
  * each key precondition of the current step: confirmed / conflict / unknown,
    with its source (video@t, human@t).

Interrupt policy (simple rules on top of the state):
  * cue step u once P(position >= u) >= cue_thr; first step at session start;
  * if most of that mass arrived by skipping a step -> deviation. Without a human
    (noask) the agent announces it when P(skip) >= 0.5; with a human (ask) it asks
    when P(skip) is uncertain and waits for the answer before speaking;
  * if P(position >= u) hovers in an ambiguous band for several ticks (waiting is
    not resolving it), ask which step the person is on;
  * if the person stays on a step far longer than usual, ask;
  * precondition in conflict -> warning cue; unknown and ask-worthy -> confirmation
    question; "no" -> hold and hand over to the responsible person.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .hmm import EmissionModel, SOPFilter
from .protocols import COMPAT, PRECONDITIONS

ANSWER_LATENCY = 3.0  # seconds from question to answer (simulated)


# --------------------------------------------------------------------------- humans
class Human:
    def answer(self, q: dict) -> tuple[str, str] | None:
        return None


class OracleHuman(Human):
    """Simulated operator: answers step questions from FineBio ground truth.
    Cannot answer precondition questions (not in the labels) -> those go to the website."""

    def __init__(self, gt: dict, canonical: list[str]):
        self.events = sorted([i for i in gt["interrupts"] if i["kind"] != "done"], key=lambda i: i["best_time_sec"])
        self.canon = canonical
        self.map = self._align([e["step"] for e in self.events])

    def _align(self, observed):
        out, c = [], 0
        for s in observed:
            if c < len(self.canon) and self.canon[c] == s:
                out.append((c, False)); c += 1; continue
            hit = next((j for j in range(c + 1, min(len(self.canon), c + 5)) if self.canon[j] == s), None)
            if hit is None:
                out.append((None, False))
            else:
                out.append((hit, True)); c = hit + 1
        return out

    def current(self, t: float):
        g = max([i for i, e in enumerate(self.events) if e["best_time_sec"] <= t] or [0])
        return self.map[g][0], self.map[g][1], self.events[g]["step"]

    def answer(self, q: dict):
        if q["kind"] not in ("step_identity", "ambiguous", "stalled", "confirm_cue"):
            return None
        ci, skipped, name = self.current(q["t"])
        for opt in q["options"]:
            if opt.get("canon_index") == ci and ("skipped" not in opt or opt["skipped"] == skipped):
                return opt["id"], "oracle"
        return (f"other:{ci}" if ci is not None else f"other:{name}"), "oracle"


class CombinedHuman(Human):
    """Website answers win; otherwise the fallback (e.g. the GT oracle)."""

    def __init__(self, web_answers: dict[str, str], fallback: Human | None = None):
        self.web, self.fallback = web_answers, fallback

    def answer(self, q):
        if q["qid"] in self.web:
            return self.web[q["qid"]], "human"
        return self.fallback.answer(q) if self.fallback else None


# --------------------------------------------------------------------------- agent
@dataclass
class Params:
    cue_thr: float = 0.5
    confirm_hi: float = 0.85      # ask mode: below this, the cue is spoken as a check ("Starting X?")
    reconfirm_gap: float = 6.0    # after a "no", wait before checking the same step again
    skip_ask_lo: float = 0.15     # ask about a possible skip when P(skip) in [lo, hi)
    skip_ask_hi: float = 0.9
    skip_act: float = 0.5         # noask: announce deviation when P(skip) >= this
    amb_lo: float = 0.25          # ambiguous band for P(position >= u)
    amb_ticks: int = 4
    q_gap: float = 15.0           # min seconds between non-precondition questions
    stall_factor: float = 1.6
    done_away_ticks: int = 3


@dataclass
class State:
    u: int = 0                    # next SOP index to cue
    cue_t: dict = field(default_factory=dict)
    amb: int = 0
    pending: list = field(default_factory=list)
    blocked_by: str | None = None
    last_q_t: float = -1e9
    asked: set = field(default_factory=set)
    human_confirmed: dict = field(default_factory=dict)
    precond_done: set = field(default_factory=set)
    done: bool = False
    away: int = 0
    conf_no: dict = field(default_factory=dict)  # step -> time of last "not yet"
    pre: dict = field(default_factory=dict)      # "j|pid" -> {step, pid, status, source, text}


class Agent:
    def __init__(self, protocol: dict, stats: dict, emis: EmissionModel, mode: str = "ask",
                 human: Human | None = None, params: Params | None = None, trial_id: str = "", condition: str = "",
                 halt_on_unanswered: bool = False):
        assert mode in ("ask", "noask")
        self.p, self.steps, self.stats, self.mode = protocol, protocol["steps"], stats, mode
        self.types = [s["type"] for s in self.steps]
        self.N = len(self.steps)
        self.emis = emis
        self.human = human or Human()
        self.P = params or Params()
        self.trial, self.cond = trial_id, condition
        self.events: list[dict] = []
        self.questions: list[dict] = []
        # interactive mode: an unanswered question stops generation until a person answers
        self.halt_on_unanswered = halt_on_unanswered
        self.halted: dict | None = None
        self.trace: list[dict] = []  # per-tick snapshot of the state tracking memory

    # ---- helpers
    def _label(self, j):
        s = self.steps[j]
        n = s["type"].replace("_", " ")
        return n + (f" (#{s['occurrence']} of {s['n_occurrences']})" if s["n_occurrences"] > 1 else "")

    def _dur(self, j, q):
        return float(self.stats.get(self.types[j], {}).get(q, {"p10": 3, "p50": 10, "p90": 25}[q]))

    def _belief(self, f: SOPFilter) -> dict:
        p = f.p_index()
        top = sorted(range(self.N), key=lambda j: -p[j])[:3]
        return {"map": int(top[0]), "top": [[int(j), round(float(p[j]), 3)] for j in top],
                "entropy": round(f.entropy(), 3)}

    def emit(self, t, kind, j, trigger, o, f=None, **extra):
        ev = {"t": round(t, 2), "kind": kind, "step_index": j,
              "step": self.types[j] if j is not None and 0 <= j < self.N else None,
              "label": self._label(j) if j is not None and 0 <= j < self.N else None,
              "trigger": trigger,
              "evidence": {"t": o["t"], "coarse": o.get("coarse_action"), "guess": o.get("step_guess"),
                           "text": o.get("evidence"), "unclear": o.get("unclear", [])} if o else None,
              **extra}
        if f is not None:
            ev["belief"] = self._belief(f)
        self.events.append(ev)
        return ev

    def cue(self, t, j, trigger, o, st: State, f, **extra):
        st.cue_t[j] = t
        pre = {pid: {"status": "unknown", "source": "sop", "text": PRECONDITIONS[pid]["text"]}
               for pid in self.steps[j]["preconditions"]}
        for pid, src in st.human_confirmed.items():
            if pid in pre and PRECONDITIONS[pid]["ask_policy"] == "once":
                pre[pid] = {"status": "confirmed", "source": src, "text": PRECONDITIONS[pid]["text"]}
        for pid, v in pre.items():
            self._mem(st, j, pid, v["status"], v["source"])
        self.emit(t, "next_step", j, trigger, o, f, technique=self.steps[j]["technique"], preconditions=pre,
                  p_reached=round(f.p_ge(j), 3), **extra)

    def ask(self, t, kind, text, options, st: State, o, f, context, blocking=True) -> dict:
        qid = f"{self.trial}|{self.cond}|{kind}|{st.u}|{t:.1f}"
        q = {"qid": qid, "trial": self.trial, "condition": self.cond, "t": round(t, 2), "kind": kind,
             "text": text, "options": options, "context": context, "status": "pending",
             "frame_t": o["t"], "blocking": blocking, "belief": self._belief(f)}
        self.questions.append(q)
        self.emit(t, "question", st.u if st.u < self.N else None, kind, o, f, qid=qid, text=text)
        ans = self.human.answer(q)
        if ans is not None:
            q["answer"], q["answered_by"] = ans
            q["answer_t"] = round(t + ANSWER_LATENCY, 2)
            q["status"] = "answered"
        elif self.halt_on_unanswered and self.halted is None:
            self.halted = q
        if kind != "precondition":
            st.last_q_t = t
        if blocking:
            st.pending.append(q)
            st.blocked_by = qid
        return q

    def _step_options(self, st: State, around: list[int], skip_j: int | None = None):
        opts = []
        if skip_j is not None:
            skipped = ", ".join(self._label(m) for m in range(st.u, skip_j))
            opts.append({"id": "ahead_done", "label": f"Doing {self._label(skip_j)} — {skipped} already done",
                         "canon_index": skip_j, "skipped": False})
            opts.append({"id": "ahead_skipped", "label": f"Doing {self._label(skip_j)} — skipped {skipped}",
                         "canon_index": skip_j, "skipped": True})
        for j in around:
            if 0 <= j < self.N and all(o.get("canon_index") != j for o in opts):
                opts.append({"id": f"s{j}", "label": f"On {self._label(j)}", "canon_index": j})
        return opts

    # ---- memory (state tracking) helpers
    def _mem(self, st: State, j, pid, status, source):
        st.pre[f"{j}|{pid}"] = {"step": j, "label": self._label(j), "pid": pid, "text": PRECONDITIONS[pid]["text"],
                                "status": status, "source": source}

    def _snap(self, t, st: State, f: SOPFilter, o: dict):
        p = f.p_index()
        u = st.u
        self.trace.append({
            "t": t,
            "belief": [round(float(x), 3) for x in p],
            "map": int(p.argmax()), "entropy": round(f.entropy(), 3),
            "next_to_cue": u if u < self.N else None,
            "p_reached_next": round(f.p_ge(u), 3) if u < self.N else None,
            "cued": {str(j): (None if v is None else round(v, 2)) for j, v in st.cue_t.items()},
            "preconditions": list(st.pre.values()),
            "human_confirmed": dict(st.human_confirmed),
            "open_questions": [q["qid"] for q in self.questions if q["status"] == "pending"],
            "blocked_by": st.blocked_by,
            "done": st.done,
            "obs": {k: o.get(k) for k in ("coarse_action", "step_guess", "phase", "evidence", "unclear", "checks")},
        })

    # ---- answers
    def apply_answer(self, t, q, st: State, o, f: SOPFilter):
        a = q["answer"]
        self.emit(q["answer_t"], "answer", None, q["answered_by"], o, None, qid=q["qid"], text=f"Answer: {a}")
        if q["kind"] == "precondition":
            pid = q["context"]["precondition"]
            src = f"{q['answered_by']}@{q['answer_t']:.1f}s"
            self._mem(st, q["context"]["step_index"], pid, "confirmed" if a == "yes" else "conflict", src)
            if a == "yes":
                st.human_confirmed[pid] = src
            else:
                self.emit(q["answer_t"], "escalate", q["context"]["step_index"], q["answered_by"], o, None,
                          text=f"Hold. '{PRECONDITIONS[pid]['text']}' is not confirmed — pausing and notifying the responsible person.",
                          precondition=pid, status="conflict", source=src)
            return
        opt = next((x for x in q["options"] if x["id"] == a), None)
        if opt is not None:
            j, skipped = opt["canon_index"], opt.get("skipped")
        elif a.startswith("other:") and a[6:].isdigit():
            j, skipped = int(a[6:]), None
        else:
            return
        f.observe_human(j, skipped)
        if q["kind"] == "confirm_cue":
            u = q["context"]["cue_index"]
            if j == u:
                # the check itself carried the instruction: it is the cue, heard at question time
                self.cue(q["t"], u, f"{q['answered_by']} confirmed", o, st, f, confirmed=True, qid=q["qid"])
                st.u = u + 1
                return
            if j < u:
                st.conf_no[u] = t
                self.emit(t, "retract", u, f"{q['answered_by']}: not yet", o, f,
                          text=f"OK — finish {self._label(j)} first; I'll prompt you for the next step.")
                if j < u - 1:
                    self._rollback(t, j, st, o, f)
                return
        if j < st.u - 1:
            self._rollback(t, j, st, o, f)
            return
        if j < st.u:
            return  # already cued; belief corrected
        if skipped:
            for m in range(st.u, j):
                st.cue_t.setdefault(m, None)
            # the question already pointed out the discrepancy: the deviation alert was heard at question time
            self.emit(q["t"], "deviation", j, f"{q['answered_by']} confirmed skip", o, f,
                      expected=[self.types[m] for m in range(st.u, j)], observed=self.types[j],
                      technique=self.steps[j]["technique"], confirmed=True, qid=q["qid"])
            st.cue_t[j] = q["t"]
        else:
            for m in range(st.u, j):
                st.cue_t.setdefault(m, None)  # done but unseen: no retroactive cue
            self.cue(t, j, f"{q['answered_by']} confirmed step", o, st, f)
        st.u = j + 1

    def _rollback(self, t, j, st: State, o, f):
        """An answer shows the agent is ahead of the person: re-open cues after step j."""
        early = [m for m in range(j + 1, st.u) if st.cue_t.get(m) is not None]
        for m in range(j + 1, st.u):
            st.cue_t.pop(m, None)
        st.u = j + 1
        self.emit(t, "correction", j, "answer shows earlier cue(s) were premature", o, f,
                  text=f"Correction: you are still on {self._label(j)}. I'll prompt the next step when you get there.",
                  reopened=[self._label(m) for m in early])

    # ---- preconditions
    def check_preconditions(self, t, obs_window, st: State, o, f):
        j = f.map_index()
        if j in st.precond_done or not self.steps[j]["preconditions"] or st.cue_t.get(j) is None:
            return
        if t - st.cue_t[j] < 2.0:
            return
        st.precond_done.add(j)
        for pid in self.steps[j]["preconditions"]:
            spec = PRECONDITIONS[pid]
            vals = [(x["t"], (x.get("checks") or {}).get(pid, "unclear")) for x in obs_window]
            yes = [ts for ts, v in vals if v == "yes"]
            no = [ts for ts, v in vals if v == "no"]
            if len(no) >= 2 and not yes:
                self._mem(st, j, pid, "conflict", f"video@{no[-1]:.1f}s")
                self.emit(t, "warning", j, f"precondition conflict: {pid}", o, f, precondition=pid,
                          status="conflict", source=f"video@{no[-1]:.1f}s", text_hint=spec["text"])
            elif yes:
                self._mem(st, j, pid, "confirmed", f"video@{yes[-1]:.1f}s")
                self.emit(t, "precondition", j, f"{pid} confirmed by video", o, f, precondition=pid,
                          status="confirmed", source=f"video@{yes[-1]:.1f}s", silent=True)
            elif pid in st.human_confirmed and spec["ask_policy"] == "once":
                self._mem(st, j, pid, "confirmed", st.human_confirmed[pid])
                self.emit(t, "precondition", j, f"{pid} confirmed earlier", o, f, precondition=pid,
                          status="confirmed", source=st.human_confirmed[pid], silent=True)
            elif self.mode == "ask" and spec["ask_policy"] == "once" and \
                    any(q["context"].get("precondition") == pid for q in self.questions):
                self.emit(t, "precondition", j, f"{pid}: awaiting earlier confirmation", o, f, precondition=pid,
                          status="unknown", source="pending question", silent=True)
            elif self.mode == "ask" and spec["ask_policy"] != "never":
                self._mem(st, j, pid, "unknown", "asked a person")
                self.ask(t, "precondition", spec["ask"], [
                    {"id": "yes", "label": "Yes, confirmed"},
                    {"id": "no", "label": "No / not sure — hold and hand over to the supervisor"},
                ], st, o, f, {"precondition": pid, "step": self.types[j], "step_index": j}, blocking=False)
            else:
                self._mem(st, j, pid, "unknown", "video unclear")
                self.emit(t, "precondition", j, f"{pid} unknown (not asked)", o, f, precondition=pid,
                          status="unknown", source="none", silent=True)

    # ---- main loop
    def run(self, obs: list[dict], end_t: float | None = None) -> dict:
        P, N = self.P, self.N
        st = State()
        f = SOPFilter(self.types, self.stats, self.emis)
        prev = None
        for idx, o in enumerate(obs):
            t = o["t"]
            if prev is not None:
                self._snap(prev["t"], st, f, prev)  # memory after the previous tick
            if st.done or self.halted is not None:
                prev = None
                break
            prev = o
            # answers that have arrived by now
            for q in list(st.pending):
                if q["status"] == "answered" and q["answer_t"] <= t:
                    st.pending.remove(q)
                    if st.blocked_by == q["qid"]:
                        st.blocked_by = None
                    self.apply_answer(t, q, st, o, f)
            f.step(o)
            if idx == 0:
                self.cue(t, 0, "session start (SOP step 1)", o, st, f)
                st.u = 1
                continue

            window = [x for x in obs[max(0, idx - 6): idx + 1]]
            self.check_preconditions(t, window, st, o, f)
            if self.halted is not None:
                break
            # non-blocking precondition questions answered by now are applied above via pending
            for q in self.questions:
                if q["kind"] == "precondition" and q["status"] == "answered" and q not in st.pending \
                        and not q.get("_applied") and q["answer_t"] <= t:
                    q["_applied"] = True
                    self.apply_answer(t, q, st, o, f)

            if st.blocked_by is not None:
                continue
            u = st.u
            if u < N:
                pge = f.p_ge(u)
                # skip / deviation?
                ps = (f.b[u + 1:, :, 1].sum() / pge) if pge > 1e-9 and u + 1 < N else 0.0
                if pge >= P.cue_thr and u + 1 < N and ps >= P.skip_ask_lo:
                    if self.mode == "noask":
                        if ps >= P.skip_act:
                            st.cue_t[u] = None
                            self.emit(t, "deviation", u + 1, f"P(skip)={ps:.2f}", o, f,
                                      expected=[self.types[u]], observed=self.types[u + 1],
                                      technique=self.steps[u + 1]["technique"])
                            st.cue_t[u + 1] = t
                            st.u = u + 2
                            continue
                    elif ps < P.skip_ask_hi and ("skip", u) not in st.asked:
                        st.asked.add(("skip", u))
                        self.ask(t, "step_identity",
                                 f"It looks like you moved on to '{self._label(u + 1)}'. Did you do "
                                 f"'{self._label(u)}' first?",
                                 self._step_options(st, [u - 1, u], skip_j=u + 1), st, o, f,
                                 {"p_skip": round(float(ps), 3), "p_reached": round(pge, 3)})
                        continue
                    elif ps >= P.skip_ask_hi:
                        st.cue_t[u] = None
                        self.emit(t, "deviation", u + 1, f"P(skip)={ps:.2f}", o, f,
                                  expected=[self.types[u]], observed=self.types[u + 1],
                                  technique=self.steps[u + 1]["technique"])
                        st.cue_t[u + 1] = t
                        st.u = u + 2
                        continue
                if pge >= P.cue_thr and self.mode == "ask" and pge < P.confirm_hi:
                    if t - st.conf_no.get(u, -1e9) >= P.reconfirm_gap:
                        self.ask(t, "confirm_cue", f"Starting '{self._label(u)}'?",
                                 self._step_options(st, [u, u - 1, u + 1]), st, o, f,
                                 {"cue_index": u, "p_reached": round(pge, 3)})
                    continue
                if pge >= P.cue_thr:
                    self.cue(t, u, f"P(reached {self.types[u]})={pge:.2f}", o, st, f)
                    st.u = u + 1
                    st.amb = 0
                    continue
                # ambiguity that waiting does not resolve
                st.amb = st.amb + 1 if pge >= P.amb_lo else 0
                if self.mode == "ask" and st.amb >= P.amb_ticks and ("amb", u) not in st.asked \
                        and t - st.last_q_t >= P.q_gap:
                    st.asked.add(("amb", u))
                    self.ask(t, "confirm_cue", f"Have you started '{self._label(u)}' yet?",
                             self._step_options(st, [u, u - 1, u + 1]), st, o, f,
                             {"cue_index": u, "p_reached": round(pge, 3), "trigger": "persistent ambiguity"})
                    continue
                # stalled
                cur = u - 1
                since = t - (st.cue_t.get(cur) or t)
                if self.mode == "ask" and since > P.stall_factor * self._dur(cur, "p90") and \
                        ("stall", cur) not in st.asked and t - st.last_q_t >= P.q_gap:
                    st.asked.add(("stall", cur))
                    self.ask(t, "stalled", f"Are you still on '{self._label(cur)}'?",
                             self._step_options(st, [cur, u, u + 1]), st, o, f,
                             {"elapsed": round(since, 1), "p90": self._dur(cur, "p90")})
                    continue
            else:
                # all steps cued: protocol is done when the last step looks finished
                last = N - 1
                active = o.get("coarse_action") in COMPAT.get(self.types[last], [])
                st.away = 0 if active else st.away + 1
                since = t - (st.cue_t.get(last) or t)
                if since >= self._dur(last, "p50") and st.away >= P.done_away_ticks:
                    self.emit(t, "done", last, "last step looks finished", o, f, text_hint=self.p["done_fact"])
                    st.done = True
        if prev is not None:
            self._snap(prev["t"], st, f, prev)
        if not st.done and st.u >= N and obs and self.halted is None:
            self.emit(end_t or obs[-1]["t"], "done", N - 1, "end of recording", obs[-1], f, text_hint=self.p["done_fact"])
        for q in self.questions:
            q.pop("_applied", None)
        return {"events": self.events, "questions": self.questions, "trace": self.trace,
                "halted": ({"qid": self.halted["qid"], "t": self.halted["t"]} if self.halted else None)}
