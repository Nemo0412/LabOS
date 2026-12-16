"""Modules 2 + 3: SOP state tracking and the interrupt policy.

Input : the SOP (protocols.load_protocol), per-tick observations from perception.py
        (causal: obs at t only saw video <= t), and a Human interface.
Output: a timeline of AR events: next_step / done / deviation / warning cues,
        questions to a human, and answers, each with its trigger and evidence.

Evidence state: every precondition of the current step is tracked as
confirmed / conflict / unknown together with its source (video@t, human@t).

Policy (rule baseline, deliberately simple and inspectable):
  * cue step k+1 as soon as step k looks finished (anticipatory) or k+1 is seen;
  * if vision points at a step further ahead in the SOP (possible skip / deviation)
    or the person has been on a step much longer than usual, the decision depends
    on something vision cannot settle -> ask a human (mode="ask") or act on the
    best visual guess (mode="noask");
  * a critical precondition that is in conflict -> warning cue; unknown and
    worth asking -> confirmation question. A "no" escalates to the supervisor.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .protocols import PRECONDITIONS

ANSWER_LATENCY = 3.0  # seconds between asking and the answer arriving (simulated)


# --------------------------------------------------------------------------- humans
class Human:
    """Answers questions. Returns (answer, answered_by) or None if nobody answered."""

    def answer(self, q: dict) -> tuple[str, str] | None:
        return None


class OracleHuman(Human):
    """Simulated operator: answers step-identity questions from FineBio ground truth.
    It cannot answer precondition questions (the labels do not contain them)."""

    def __init__(self, gt: dict, canonical: list[str]):
        self.events = sorted([i for i in gt["interrupts"] if i["kind"] != "done"], key=lambda i: i["best_time_sec"])
        self.canon = canonical
        self.map = self._align([e["step"] for e in self.events])

    def _align(self, observed: list[str]) -> list[tuple[int | None, list[int]]]:
        """Map each observed GT step to a canonical index; record canonical steps skipped before it."""
        out, c = [], 0
        for s in observed:
            if c < len(self.canon) and self.canon[c] == s:
                out.append((c, []))
                c += 1
                continue
            hit = next((j for j in range(c + 1, min(len(self.canon), c + 5)) if self.canon[j] == s), None)
            if hit is None:
                out.append((None, []))  # extra step, not in SOP at this point
            else:
                out.append((hit, list(range(c, hit))))
                c = hit + 1
        return out

    def current(self, t: float) -> tuple[int | None, list[int], str]:
        g = max([i for i, e in enumerate(self.events) if e["best_time_sec"] <= t] or [0])
        ci, skipped = self.map[g]
        return ci, skipped, self.events[g]["step"]

    def answer(self, q: dict) -> tuple[str, str] | None:
        if q["kind"] not in ("step_identity", "stalled"):
            return None
        ci, skipped, name = self.current(q["t"] + ANSWER_LATENCY)
        for opt in q["options"]:
            if opt["canon_index"] == ci and opt.get("skipped", False) == bool(skipped) and ci is not None:
                return opt["id"], "oracle"
        for opt in q["options"]:
            if opt["canon_index"] == ci:
                return opt["id"], "oracle"
        return "other:" + str(ci if ci is not None else name), "oracle"


class CombinedHuman(Human):
    """Real answers from the website take precedence; otherwise fall back."""

    def __init__(self, web_answers: dict[str, str], fallback: Human | None = None):
        self.web = web_answers
        self.fallback = fallback

    def answer(self, q: dict) -> tuple[str, str] | None:
        if q["qid"] in self.web:
            return self.web[q["qid"]], "human"
        return self.fallback.answer(q) if self.fallback else None


# --------------------------------------------------------------------------- agent
@dataclass
class Params:
    stride: float = 1.0
    enter_thr: float = 0.5      # match score needed to call a step "seen"
    leave_thr: float = 0.35     # below this the current step is "not seen"
    confirm_ticks: int = 2      # consecutive ticks for a transition / completion
    far_margin: float = 0.2     # how much a further-ahead step must beat k / k+1
    far_ticks: int = 2
    stall_factor: float = 1.5   # stalled if elapsed > stall_factor * p90
    min_frac: float = 0.4       # a step lasts at least min_frac * p10 before completion
    precond_window: float = 4.0


@dataclass
class State:
    k: int = -1
    entered: float = 0.0
    seen_active: bool = False
    cued: set = field(default_factory=set)
    done: bool = False
    away: int = 0
    nxt: int = 0
    far: int = 0
    far_j: int | None = None
    pending: dict | None = None
    asked_stall: set = field(default_factory=set)
    asked_far: set = field(default_factory=set)
    human_confirmed: dict = field(default_factory=dict)  # precondition id -> source
    precond_done: set = field(default_factory=set)


class Agent:
    def __init__(self, protocol: dict, stats: dict, mode: str = "ask", human: Human | None = None,
                 params: Params | None = None, trial_id: str = "", condition: str = ""):
        assert mode in ("ask", "noask")
        self.p = protocol
        self.steps = protocol["steps"]
        self.stats = stats
        self.mode = mode
        self.human = human or Human()
        self.P = params or Params()
        self.trial = trial_id
        self.cond = condition
        self.events: list[dict] = []
        self.questions: list[dict] = []

    # ---- helpers
    def _type(self, j: int) -> str | None:
        return self.steps[j]["type"] if 0 <= j < len(self.steps) else None

    def match(self, o: dict, j: int) -> float:
        ty = self._type(j)
        if ty is None:
            return 0.0
        s = 0.0
        if o.get("step_guess") == ty:
            s = max(s, float(o.get("step_confidence", 0)))
        if o.get("coarse_action") in self.steps[j]["compat"]:
            s = max(s, 0.8 * float(o.get("coarse_confidence", 0)))
        return min(1.0, s)

    def _dur(self, j: int, q: str) -> float:
        st = self.stats.get(self._type(j) or "", {})
        return float(st.get(q, {"p10": 3, "p50": 10, "p90": 25}[q]))

    def _label(self, j: int) -> str:
        s = self.steps[j]
        name = s["type"].replace("_", " ")
        if s["n_occurrences"] > 1:
            name += f" (#{s['occurrence']} of {s['n_occurrences']})"
        return name

    def emit(self, t: float, kind: str, j: int | None, trigger: str, o: dict | None, **extra) -> dict:
        ev = {
            "t": round(t, 2), "kind": kind, "step_index": j,
            "step": self._type(j) if j is not None else None,
            "label": self._label(j) if j is not None and j >= 0 else None,
            "trigger": trigger,
            "evidence": {"t": o["t"], "coarse": o.get("coarse_action"), "guess": o.get("step_guess"),
                         "text": o.get("evidence"), "unclear": o.get("unclear", [])} if o else None,
            **extra,
        }
        self.events.append(ev)
        return ev

    def cue(self, t, j, trigger, o, st: State):
        if j in st.cued or j >= len(self.steps):
            return
        st.cued.add(j)
        pre = {pid: {"status": "unknown", "source": "sop", "text": PRECONDITIONS[pid]["text"]}
               for pid in self.steps[j]["preconditions"]}
        for pid, src in st.human_confirmed.items():
            if pid in pre and PRECONDITIONS[pid]["ask_policy"] == "once":
                pre[pid] = {"status": "confirmed", "source": src, "text": PRECONDITIONS[pid]["text"]}
        self.emit(t, "next_step", j, trigger, o, technique=self.steps[j]["technique"], preconditions=pre)

    def enter(self, t, j, st: State):
        st.k, st.entered, st.seen_active = j, t, False
        st.away = st.nxt = st.far = 0
        st.far_j = None

    # ---- questions
    def ask(self, t, kind, text, options, st: State, o, context) -> dict:
        qid = f"{self.trial}|{self.cond}|{kind}|{st.k}|{t:.1f}"
        q = {"qid": qid, "trial": self.trial, "condition": self.cond, "t": round(t, 2), "kind": kind,
             "text": text, "options": options, "context": context, "status": "pending",
             "frame_t": o["t"] if o else t}
        self.questions.append(q)
        self.emit(t, "question", st.k, kind, o, qid=qid, text=text)
        ans = self.human.answer(q)
        if ans is not None:
            q["answer"], q["answered_by"] = ans
            q["answer_t"] = round(t + ANSWER_LATENCY, 2)
            q["status"] = "answered"
        return q

    def resolve_step_answer(self, t, q, st: State, o):
        a = q["answer"]
        self.emit(t, "answer", st.k, q["answered_by"], o, qid=q["qid"], text=f"Answer: {a}")
        if a.startswith("other:"):
            v = a.split(":", 1)[1]
            if v.isdigit():
                j = int(v)
                if j > st.k:
                    for m in range(st.k + 1, j):
                        st.cued.add(m)
                    self.cue(t, j, f"human said current step is {self._type(j)}", o, st)
                    self.enter(t, j, st)
            return
        opt = next((x for x in q["options"] if x["id"] == a), None)
        if opt is None or opt["canon_index"] is None:
            return
        j = opt["canon_index"]
        if j == st.k:
            st.entered = t  # still on it: restart the stall clock
            return
        if opt.get("skipped"):
            skipped = [self._label(m) for m in range(st.k + 1, j)]
            for m in range(st.k + 1, j):
                st.cued.add(m)
            self.emit(t, "deviation", j, "human confirmed skip", o,
                      expected=[self._type(m) for m in range(st.k + 1, j)], observed=self._type(j),
                      skipped=skipped, technique=self.steps[j]["technique"])
            st.cued.add(j)
        else:
            for m in range(st.k + 1, j):
                st.cued.add(m)  # done but unseen: do not cue retroactively
            self.cue(t, j, "human confirmed step", o, st)
        self.enter(t, j, st)

    # ---- preconditions (evidence state)
    def check_preconditions(self, t, obs_window: list[dict], st: State, o):
        j = st.k
        if j < 0 or j in st.precond_done or not self.steps[j]["preconditions"]:
            return
        if t - st.entered < 1.0:
            return
        st.precond_done.add(j)
        for pid in self.steps[j]["preconditions"]:
            vals = [(x["t"], (x.get("checks") or {}).get(pid, "unclear")) for x in obs_window]
            yes = [ts for ts, v in vals if v == "yes"]
            no = [ts for ts, v in vals if v == "no"]
            spec = PRECONDITIONS[pid]
            if len(no) >= 2 and not yes:
                self.emit(t, "warning", j, f"precondition conflict: {pid}", o, precondition=pid,
                          status="conflict", source=f"video@{no[-1]:.1f}s", text_hint=spec["text"])
            elif yes:
                self.emit(t, "precondition", j, f"{pid} confirmed by video", o, precondition=pid,
                          status="confirmed", source=f"video@{yes[-1]:.1f}s", silent=True)
            elif pid in st.human_confirmed and spec["ask_policy"] == "once":
                self.emit(t, "precondition", j, f"{pid} confirmed earlier by human", o, precondition=pid,
                          status="confirmed", source=st.human_confirmed[pid], silent=True)
            elif self.mode == "ask" and spec["ask_policy"] == "once" and \
                    any(q.get("context", {}).get("precondition") == pid for q in self.questions):
                self.emit(t, "precondition", j, f"{pid}: awaiting earlier confirmation", o, precondition=pid,
                          status="unknown", source="pending question", silent=True)
            elif self.mode == "ask" and spec["ask_policy"] != "never":
                q = self.ask(t, "precondition", spec["ask"], [
                    {"id": "yes", "label": "Yes, confirmed", "canon_index": None},
                    {"id": "no", "label": "No / not sure — hold and hand over to supervisor", "canon_index": None},
                ], st, o, {"precondition": pid, "step": self._type(j)})
                q["blocking"] = False
                if q["status"] == "answered":
                    self._apply_precondition_answer(t, q, pid, st, o)
            else:
                self.emit(t, "precondition", j, f"{pid} unknown (not asked)", o, precondition=pid,
                          status="unknown", source="none", silent=True)

    def _apply_precondition_answer(self, t, q, pid, st, o):
        src = f"{q['answered_by']}@{q['answer_t']:.1f}s"
        if q["answer"] == "yes":
            st.human_confirmed[pid] = src
            self.emit(q["answer_t"], "answer", st.k, q["answered_by"], o, qid=q["qid"],
                      text="Confirmed — go ahead.", precondition=pid, status="confirmed", source=src)
        else:
            self.emit(q["answer_t"], "escalate", st.k, q["answered_by"], o, qid=q["qid"],
                      text=f"Hold. '{PRECONDITIONS[pid]['text']}' is not confirmed — pausing and notifying the responsible person.",
                      precondition=pid, status="conflict", source=src)

    # ---- main loop
    def run(self, obs: list[dict]) -> dict:
        st = State()
        P = self.P
        N = len(self.steps)
        for idx, o in enumerate(obs):
            t = o["t"]
            if st.done:
                break
            if st.k < 0:  # session start: announce the first SOP step
                self.cue(t, 0, "session start (SOP step 1)", o, st)
                self.enter(t, 0, st)
                continue

            # pending blocking question whose answer has now arrived
            if st.pending is not None:
                q = st.pending
                if q["status"] == "answered" and t >= q["answer_t"]:
                    st.pending = None
                    self.resolve_step_answer(t, q, st, o)
                    continue

            k = st.k
            m_cur = self.match(o, k)
            m_next = self.match(o, k + 1)
            far = [(self.match(o, j), j) for j in range(k + 2, min(N, k + 5))]
            m_far, j_far = max(far) if far else (0.0, None)
            elapsed = t - st.entered
            same_type = self._type(k) == self._type(k + 1)

            if m_cur >= P.enter_thr:
                st.seen_active = True
            st.away = st.away + 1 if (m_cur < P.leave_thr or o.get("phase") == "between_steps") else 0
            st.nxt = st.nxt + 1 if (m_next >= P.enter_thr and (m_next > m_cur + 0.05 or same_type)) else 0
            if m_far >= 0.6 and m_far > max(m_cur, m_next) + P.far_margin and j_far == st.far_j:
                st.far += 1
            elif m_far >= 0.6 and m_far > max(m_cur, m_next) + P.far_margin:
                st.far, st.far_j = 1, j_far
            else:
                st.far, st.far_j = 0, None

            window = [x for x in obs[max(0, idx - 8): idx + 1] if x["t"] >= max(st.entered - 1, t - P.precond_window)]
            self.check_preconditions(t, window, st, o)

            # 1) next step seen -> transition (and cue if not cued yet)
            min_dur = P.min_frac * self._dur(k, "p10")
            if k + 1 < N and st.nxt >= P.confirm_ticks and elapsed >= min_dur and \
                    (not same_type or elapsed >= self._dur(k, "p50")):
                self.cue(t, k + 1, f"saw {self._type(k + 1)} ({o.get('coarse_action')})", o, st)
                self.enter(t, k + 1, st)
                continue

            # 2) current step looks finished -> anticipatory cue for k+1 / done
            #    (not while vision points further ahead: that is rule 3's decision)
            if st.seen_active and st.away >= P.confirm_ticks and elapsed >= min_dur and st.far == 0:
                if k + 1 < N and (k + 1) not in st.cued:
                    self.cue(t, k + 1, f"{self._type(k)} looks finished", o, st)
                    if same_type:
                        self.enter(t, k + 1, st)
                    continue
                if k == N - 1 and not st.done:
                    self.emit(t, "done", k, "last step looks finished", o, text_hint=self.p["done_fact"])
                    st.done = True
                    continue

            # 3) vision points further ahead: skip or deviation?
            if st.far >= P.far_ticks and st.far_j is not None and st.pending is None:
                j = st.far_j
                if self.mode == "noask":
                    # act on the visual guess: announce a deviation and jump
                    for m in range(k + 1, j):
                        st.cued.add(m)
                    self.emit(t, "deviation", j, f"vision: {self._type(j)} instead of {self._type(k + 1)}", o,
                              expected=[self._type(m) for m in range(k + 1, j)], observed=self._type(j),
                              technique=self.steps[j]["technique"])
                    st.cued.add(j)
                    self.enter(t, j, st)
                    continue
                if (k, j) not in st.asked_far:
                    st.asked_far.add((k, j))
                    skipped = ", ".join(self._label(m) for m in range(k + 1, j))
                    opts = [
                        {"id": "ahead_done", "label": f"Doing {self._label(j)} now — {skipped} already done", "canon_index": j, "skipped": False},
                        {"id": "ahead_skipped", "label": f"Doing {self._label(j)} now — skipped {skipped}", "canon_index": j, "skipped": True},
                        {"id": "cur", "label": f"Still on {self._label(k)}", "canon_index": k},
                        {"id": "next", "label": f"On {self._label(k + 1)}", "canon_index": k + 1},
                    ]
                    q = self.ask(t, "step_identity",
                                 f"It looks like you are doing '{self._label(j)}', but the protocol expects "
                                 f"'{self._label(k + 1)}' next. Which step are you on?",
                                 opts, st, o, {"expected": self._type(k + 1), "observed": self._type(j)})
                    q["blocking"] = True
                    st.pending = q
                    continue

            # 4) stalled on a step for much longer than usual
            if self.mode == "ask" and st.pending is None and k not in st.asked_stall and \
                    elapsed > P.stall_factor * self._dur(k, "p90") and (k + 1) not in st.cued:
                st.asked_stall.add(k)
                opts = [{"id": "cur", "label": f"Still on {self._label(k)}", "canon_index": k}]
                for j in range(k + 1, min(N, k + 3)):
                    opts.append({"id": f"s{j}", "label": f"Already on {self._label(j)}", "canon_index": j})
                q = self.ask(t, "stalled", f"Are you still on '{self._label(k)}'?", opts, st, o,
                             {"elapsed": round(elapsed, 1), "p90": self._dur(k, "p90")})
                q["blocking"] = True
                st.pending = q

        # end of video: if the last step was reached, close the protocol
        if not st.done and st.k == N - 1 and obs:
            self.emit(obs[-1]["t"], "done", st.k, "end of recording", obs[-1], text_hint=self.p["done_fact"])
        return {"events": self.events, "questions": self.questions}
