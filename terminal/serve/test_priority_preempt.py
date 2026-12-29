"""serve/test_priority_preempt.py - a generation request carrying a validated strata_session is high priority:
queued high requests are admitted before queued low ones, a high request cancels a low one that holds the turn,
and a low request that sent no content runs its whole turn again once the high work is done (mock engine: no GPU,
no pack).

    python -m unittest serve.test_priority_preempt -v
"""
from __future__ import annotations

import http.client
import io
import json
import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, QueueWaitExpired, Service, StrataEngine,  # noqa: E402
                          _Preempted, serve, strata_session_of)
from serve.test_session_composite import FakeEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "serve/chat_template.jinja"


class StepEngine(FakeEngine):
    """FakeEngine that records the prompt ids of every generation and can pause one turn before its first token
    (`hold`), after it (`after_first`) or by prompt (`hold_by_prompt`), each pause a pair of Events used once."""

    def __init__(self, tokenizer, **kw):
        super().__init__(tokenizer, **kw)
        self.prompts = []
        self.hold = None
        self.hold_by_prompt = {}
        self.after_first = None
        self.ping_first = False
        self.admit = False                   # the engine takes the prompt: the queue deadline is cleared, as the real one does

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        with self.lock:
            self.prompts.append(list(ids))
        if self.admit:
            cancel._strata_queue_deadline = None
        hold = self.hold_by_prompt.pop(tuple(ids), None)
        if hold is None:
            hold, self.hold = self.hold, None
        if hold is not None:
            hold[0].set()
            hold[1].wait(10)
        if self.ping_first:
            yield None                      # the engine's heartbeat while it is quiet: a keep-alive, not content
        pause, self.after_first = self.after_first, None
        for i, t in enumerate(super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)):
            yield t
            if i == 0 and pause is not None:
                pause[0].set()
                pause[1].wait(10)


class WaitMixin:
    def until(self, cond, seconds=10.0, what="condition not reached in time"):
        end = time.time() + seconds
        while time.time() < end:
            if cond():
                return
            time.sleep(0.01)
        self.fail(what)


class PriorityTurns(WaitMixin, unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tok = ByteTokenizer()
        self.engine = StepEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate(TEMPLATE))
        self.svc.slot_save_path = self.tmp.name

    def ids_of(self, word):
        return self.tok.encode(word, parse_special=True)

    def session(self, **kw):
        return strata_session_of({"strata_session": kw}, [{"role": "user", "content": "hi"}], self.tmp.name, False)

    def start(self, ids, session=None, sampling=None):
        """Run one request through Service.run in a thread; returns (thread, collected, cancel)."""
        cancel = threading.Event()
        out = []

        def go():
            try:
                for kind, x in self.svc.run(ids, False, None, 64, {} if sampling is None else sampling, cancel,
                                            session=session):
                    out.append((kind, x))
            except BaseException as error:          # kept for the assertion, never swallowed silently
                out.append(("error", error))

        thread = threading.Thread(target=go, daemon=True)
        thread.start()
        return thread, out, cancel

    def waiting(self):
        return sum(len(part) for part in self.svc._turn_queue.waiting)

    def finish_of(self, out):
        return [x["finish"] for kind, x in out if kind == "done"]

    def done_of(self, out):
        return [x for kind, x in out if kind == "done"][0]

    def errors_of(self, out):
        return [x for kind, x in out if kind == "error"]

    def content_of(self, out):
        return "".join(x.text or "" for kind, x in out if kind == "event" and x.kind == "content")

    def terminal_events(self, rid):
        return [row["event"] for row in self.svc.terminal_events if row["request_id"] == rid]

    def patch_run_after_preempt(self, action):
        """Wrap Service._run for the rest of the test so that `action(cancel)` runs right after a turn raised
        _Preempted: the boundary between the turn deciding to run again and Service.run's retry decision.  Installed
        before the request starts, because attempt 1 runs inside the _run call made when its thread began."""
        real_run = self.svc._run

        def wrapped(*args, **kwargs):
            try:
                yield from real_run(*args, **kwargs)
            except _Preempted:
                action(args[5])          # Service.run calls _run(ids, thinking, tools, max_new, sampling, cancel, ...)
                raise

        patcher = mock.patch.object(self.svc, "_run", wrapped)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_queued_high_requests_go_before_queued_low_ones_and_low_ones_keep_arrival_order(self):
        self.svc.fifo.acquire()                     # a control command (a slot save, say) holds the engine
        try:
            low1 = self.start(self.ids_of("low1"))
            self.until(lambda: self.waiting() == 1)
            low2 = self.start(self.ids_of("low2"))
            self.until(lambda: self.waiting() == 2)
            high = self.start(self.ids_of("high"), session=self.session(save="p1"))
            self.until(lambda: self.waiting() == 3)
        finally:
            self.svc.fifo.release()
        for thread, out, _ in (low1, low2, high):
            thread.join(15)
            self.assertEqual(self.errors_of(out), [])
        self.assertEqual(self.engine.prompts, [self.ids_of("high"), self.ids_of("low1"), self.ids_of("low2")])
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertEqual(self.waiting(), 0)
        self.assertIsNone(self.svc._turn_queue.active)

    def test_a_high_request_preempts_the_running_low_request_and_the_low_turn_runs_again(self):
        entered, release = threading.Event(), threading.Event()
        self.engine.hold = (entered, release)
        low = self.start(self.ids_of("low"))
        self.assertTrue(entered.wait(10), "the low request never reached the engine")
        self.assertEqual(self.svc._turn_queue.active[0], self.svc._turn_queue.LOW)
        high = self.start(self.ids_of("high"), session=self.session(save="p1"))
        self.until(lambda: self.waiting() == 1)
        self.assertTrue(low[2].is_set(), "a high request must cancel the low request that holds the turn")
        release.set()
        for thread, out, _ in (low, high):
            thread.join(15)
            self.assertEqual(self.errors_of(out), [])
        self.assertEqual(self.engine.prompts, [self.ids_of("low"), self.ids_of("high"), self.ids_of("low")])
        self.assertEqual(self.finish_of(low[1]), ["stop"], "the preempted low turn must run again from the start")
        self.assertEqual(self.finish_of(high[1]), ["stop"])
        self.assertNotEqual(self.content_of(low[1]), "")
        self.assertEqual(self.content_of(low[1]), self.content_of(high[1]))   # one answer, nothing duplicated
        # one history row and one request id per request: the preempted attempt counted nothing
        rid_low, rid_high = getattr(low[2], "_strata_request_id"), getattr(high[2], "_strata_request_id")
        self.assertEqual(sorted(row["id"] for row in self.svc.history), sorted([rid_low, rid_high]))
        self.assertEqual(self.svc.totals["requests"], 2)
        # the monitoring timeline of the low request: no ghost "cancelled", one final "finished", one id
        self.assertEqual(self.terminal_events(rid_low),
                         ["queued", "admitted", "queued", "admitted", "first_token", "finished"])
        self.assertNotIn(rid_low, self.svc.terminal_requests)
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertEqual(self.waiting(), 0)
        self.assertIsNone(self.svc._turn_queue.active)

    def test_a_queue_keepalive_is_not_content_when_deciding_whether_to_run_again(self):
        entered, release = threading.Event(), threading.Event()
        self.engine.hold = (entered, release)
        self.engine.ping_first = True               # a heartbeat goes out, but no response content
        low = self.start(self.ids_of("low"))
        self.assertTrue(entered.wait(10), "the low request never reached the engine")
        high = self.start(self.ids_of("high"), session=self.session(save="p1"))
        self.until(lambda: low[2].is_set(), what="a high request must cancel the low request that holds the turn")
        release.set()
        for thread, out, _ in (low, high):
            thread.join(15)
            self.assertEqual(self.errors_of(out), [])
        self.assertEqual(self.engine.prompts, [self.ids_of("low"), self.ids_of("high"), self.ids_of("low")])
        self.assertEqual(self.finish_of(low[1]), ["stop"])
        self.assertEqual(self.content_of(low[1]), self.content_of(high[1]))
        self.assertTrue(any(kind == "ping" for kind, _ in low[1]), "the keep-alive is not content")

    def test_a_low_request_that_already_sent_content_is_not_retried(self):
        reached, release = threading.Event(), threading.Event()
        self.engine.after_first = (reached, release)
        low = self.start(self.ids_of("low"))
        self.assertTrue(reached.wait(10), "the low request never sent its first token")
        high = self.start(self.ids_of("high"), session=self.session(save="p1"))
        self.until(lambda: self.waiting() == 1)
        self.assertTrue(low[2].is_set())
        release.set()
        for thread, out, _ in (low, high):
            thread.join(15)
            self.assertEqual(self.errors_of(out), [])
        self.assertEqual(self.engine.prompts, [self.ids_of("low"), self.ids_of("high")])
        self.assertEqual(self.finish_of(low[1]), ["cancel"])
        self.assertEqual(self.finish_of(high[1]), ["stop"])
        self.assertNotEqual(self.content_of(low[1]), "")
        # the cut-short answer is flagged for the HTTP routes: they answer it as a retryable error, not a finish
        self.assertTrue(self.done_of(low[1]).get("preempted"))
        self.assertEqual(self.terminal_events(getattr(low[2], "_strata_request_id"))[-1], "cancelled")
        self.assertNotIn(getattr(low[2], "_strata_request_id"), self.svc.terminal_requests)
        self.assertEqual(sorted(row["finish"] for row in self.svc.history), ["cancel", "stop"])
        self.assertEqual(self.svc.totals["requests"], 2)

    def test_a_client_cancel_is_never_retried(self):
        entered, release = threading.Event(), threading.Event()
        self.engine.hold = (entered, release)
        low = self.start(self.ids_of("low"))
        self.assertTrue(entered.wait(10))
        self.svc.note_client_disconnect(low[2])     # the client hung up while the turn waited for its first token
        release.set()
        low[0].join(15)
        self.assertEqual(self.errors_of(low[1]), [])
        self.assertEqual(self.engine.prompts, [self.ids_of("low")])
        self.assertEqual(self.finish_of(low[1]), ["cancel"])
        self.assertEqual(getattr(low[2], "_strata_cancel_why"), "the client closed its connection")
        self.assertEqual(self.svc.client_disconnect_cancels, 1)
        self.assertIsNone(self.svc._live_note)

    def test_a_preempted_low_request_whose_client_left_is_not_retried(self):
        entered, release = threading.Event(), threading.Event()
        self.engine.hold = (entered, release)
        low = self.start(self.ids_of("low"))
        self.assertTrue(entered.wait(10))
        high = self.start(self.ids_of("high"), session=self.session(save="p1"))
        self.until(lambda: self.waiting() == 1)
        self.assertTrue(low[2].is_set())
        self.svc.note_client_disconnect(low[2])     # its client hung up while the high request was waiting
        release.set()
        for thread, out, _ in (low, high):
            thread.join(15)
            self.assertEqual(self.errors_of(out), [])
        self.assertEqual(self.engine.prompts, [self.ids_of("low"), self.ids_of("high")])
        self.assertEqual(self.finish_of(low[1]), ["cancel"])
        self.assertEqual(self.finish_of(high[1]), ["stop"])
        # the client did leave: its own reason and its own count, not just the preemption's
        self.assertEqual(getattr(low[2], "_strata_cancel_why"), "the client closed its connection")
        self.assertEqual(self.svc.client_disconnect_cancels, 1)

    def test_a_disconnect_after_the_retry_decision_is_not_retried(self):
        """The client hangs up between the turn deciding to run again and the retry taking the turn."""
        entered, release = threading.Event(), threading.Event()
        self.engine.hold = (entered, release)
        self.patch_run_after_preempt(lambda cancel: self.svc.note_client_disconnect(cancel))
        low = self.start(self.ids_of("low"))
        self.assertTrue(entered.wait(10))
        high = self.start(self.ids_of("high"), session=self.session(save="p1"))
        self.until(lambda: low[2].is_set(), what="a high request must cancel the low request that holds the turn")
        release.set()
        for thread, out, _ in (low, high):
            thread.join(15)
            self.assertEqual(self.errors_of(out), [])
        self.assertEqual(self.engine.prompts, [self.ids_of("low"), self.ids_of("high")])
        self.assertEqual(self.finish_of(low[1]), ["cancel"])
        self.assertEqual(self.finish_of(high[1]), ["stop"])
        self.assertTrue(low[2].is_set(), "the cancel the client's disconnect set must stay set")
        rid = getattr(low[2], "_strata_request_id")
        self.assertNotIn(rid, self.svc.terminal_requests, "the monitoring row must not be left behind")
        self.assertEqual(self.terminal_events(rid), ["queued", "admitted", "cancelled"])

    def test_a_drain_cancel_after_the_retry_decision_is_not_retried(self):
        """The server starts draining between the turn deciding to run again and the retry taking the turn."""
        entered, release = threading.Event(), threading.Event()
        self.engine.hold = (entered, release)

        def drain(cancel):
            with self.svc.status_lock:
                self.svc.active_cancels.add(cancel)
            self.svc.cancel_owned_requests()

        self.patch_run_after_preempt(drain)
        low = self.start(self.ids_of("low"))
        self.assertTrue(entered.wait(10))
        high = self.start(self.ids_of("high"), session=self.session(save="p1"))
        self.until(lambda: low[2].is_set(), what="a high request must cancel the low request that holds the turn")
        release.set()
        for thread, out, _ in (low, high):
            thread.join(15)
            self.assertEqual(self.errors_of(out), [])
        self.assertEqual(self.engine.prompts, [self.ids_of("low"), self.ids_of("high")])
        self.assertEqual(self.finish_of(low[1]), ["cancel"])
        self.assertEqual(self.finish_of(high[1]), ["stop"])
        self.assertTrue(getattr(low[2], "_strata_drain_cancel", False))
        self.assertTrue(low[2].is_set(), "a drain cancel must not be cleared by a retry")
        self.assertNotIn(getattr(low[2], "_strata_request_id"), self.svc.terminal_requests)

    def test_a_retry_whose_client_leaves_while_queued_is_cancelled(self):
        entered, release = threading.Event(), threading.Event()
        self.engine.hold = (entered, release)
        h_entered, h_release = threading.Event(), threading.Event()
        self.engine.hold_by_prompt = {tuple(self.ids_of("high")): (h_entered, h_release)}
        low = self.start(self.ids_of("low"))
        self.assertTrue(entered.wait(10))
        high = self.start(self.ids_of("high"), session=self.session(save="p1"))
        self.until(lambda: low[2].is_set(), what="a high request must cancel the low request that holds the turn")
        release.set()
        self.assertTrue(h_entered.wait(10), "the high request never reached its turn")
        self.until(lambda: self.waiting() == 1, what="the preempted low request never queued again")
        self.svc.note_client_disconnect(low[2])     # its client hung up while the retry waited for the turn
        h_release.set()
        for thread, out, _ in (low, high):
            thread.join(15)
            self.assertEqual(self.errors_of(out), [])
        self.assertEqual(self.engine.prompts, [self.ids_of("low"), self.ids_of("high")])
        self.assertEqual(self.finish_of(low[1]), ["cancel"])
        self.assertEqual(self.finish_of(high[1]), ["stop"])
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertEqual(self.waiting(), 0)

    def test_a_queue_deadline_pending_before_engine_admission_is_kept_on_retry(self):
        """The preemption came before the engine saw the prompt: the retry keeps the original absolute deadline."""
        self.svc.queue_timeout_s = 2.0
        h_entered, h_release = threading.Event(), threading.Event()
        self.engine.hold_by_prompt = {tuple(self.ids_of("high")): (h_entered, h_release)}
        entered, release = threading.Event(), threading.Event()
        calls = []

        def ensure():
            calls.append(1)
            if len(calls) == 1:                     # the low request's turn, before it reaches the engine
                entered.set()
                release.wait(10)

        with mock.patch.object(self.svc, "ensure_loaded", ensure):
            low = self.start(self.ids_of("low"))
            self.assertTrue(entered.wait(10), "the low request never reached its turn")
            time.sleep(1.6)                         # most of the queue budget is spent inside the low turn
            high = self.start(self.ids_of("high"), session=self.session(save="p1"))
            self.until(lambda: low[2].is_set(), what="a high request must cancel the low request that holds the turn")
            release.set()
            self.assertTrue(h_entered.wait(10), "the high request never reached its turn")
            started = time.monotonic()
            low[0].join(15)
            waited = time.monotonic() - started
            h_release.set()
            high[0].join(15)
        errors = self.errors_of(low[1])
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], QueueWaitExpired)
        self.assertLess(waited, 0.9, "the retry must keep the deadline still pending at the preemption")
        self.assertEqual(self.errors_of(high[1]), [])
        self.assertEqual(self.finish_of(high[1]), ["stop"])

    def test_a_request_admitted_by_the_engine_gets_a_fresh_queue_window_on_retry(self):
        """The engine took the prompt (it clears the queue deadline), so the retry waits for the turn with a new
        window: high work outlasting the first attempt's remaining budget must not fail it."""
        self.svc.queue_timeout_s = 1.5
        self.engine.admit = True
        entered, release = threading.Event(), threading.Event()
        self.engine.hold = (entered, release)
        h_entered, h_release = threading.Event(), threading.Event()
        self.engine.hold_by_prompt = {tuple(self.ids_of("high")): (h_entered, h_release)}
        low = self.start(self.ids_of("low"))
        self.assertTrue(entered.wait(10), "the low request never reached the engine")
        self.assertIsNone(getattr(low[2], "_strata_queue_deadline", "unset"),
                          "an admitted prompt leaves no queue deadline on the request")
        time.sleep(1.2)                             # most of the first attempt's budget is spent in the engine
        high = self.start(self.ids_of("high"), session=self.session(save="p1"))
        self.until(lambda: low[2].is_set(), what="a high request must cancel the low request that holds the turn")
        release.set()
        self.assertTrue(h_entered.wait(10), "the high request never reached its turn")
        time.sleep(0.9)                             # the high turn outlasts what was left of the first budget
        h_release.set()
        for thread, out, _ in (low, high):
            thread.join(15)
            self.assertEqual(self.errors_of(out), [])
        self.assertEqual(self.engine.prompts, [self.ids_of("low"), self.ids_of("high"), self.ids_of("low")])
        self.assertEqual(self.finish_of(low[1]), ["stop"])
        self.assertEqual(self.finish_of(high[1]), ["stop"])
        self.assertEqual(self.svc.queue_timeouts, 0)

    def test_a_preemption_after_a_natural_finish_does_not_mark_the_done(self):
        """The high request arrived after the low turn had already finished its answer: the complete answer goes back
        as a normal finish, never as the retryable error a cut-short answer gets."""
        real_release = self.svc._release_turn
        arrived = []

        def release_turn(prio, ticket):
            if not arrived:                         # a high request arrives while the finished turn still holds the turn
                arrived.append(self.svc._turn_queue.enter(self.svc._turn_queue.HIGH, threading.Event()))
            real_release(prio, ticket)

        with mock.patch.object(self.svc, "_release_turn", release_turn):
            low = self.start(self.ids_of("low"))
            low[0].join(15)
            self.assertEqual(self.errors_of(low[1]), [])
        done = self.done_of(low[1])
        self.assertTrue(arrived, "the late high request never arrived")
        self.assertTrue(low[2].is_set(), "the late high request did cancel the turn (after its answer was complete)")
        self.assertEqual(done["finish"], "stop")
        self.assertNotIn("preempted", done)
        self.assertNotEqual(self.content_of(low[1]), "")
        rid = getattr(low[2], "_strata_request_id")
        self.assertEqual(self.terminal_events(rid), ["queued", "admitted", "first_token", "finished"])
        self.assertEqual(self.svc.history[-1]["finish"], "stop")
        self.assertEqual(self.svc.totals["requests"], 1)

    def test_two_runs_sharing_one_cancel_get_their_own_request_ids(self):
        """run_with_mcp calls Service.run again for every tool round with the same cancel Event: each run is a request
        of its own, with its own id and its own whole monitoring timeline."""
        cancel = threading.Event()
        ids = []
        for word in ("first", "second"):
            out = list(self.svc.run(self.ids_of(word), False, None, 64, {}, cancel))
            self.assertEqual(self.finish_of(out), ["stop"])
            ids.append(getattr(cancel, "_strata_request_id"))
        self.assertNotEqual(ids[0], ids[1])
        for rid in ids:
            self.assertEqual(self.terminal_events(rid), ["queued", "admitted", "first_token", "finished"])
        self.assertEqual(sorted(row["id"] for row in self.svc.history), sorted(ids))
        self.assertEqual(self.svc.totals["requests"], 2)

    def test_a_retried_turn_publishes_one_first_token_event(self):
        """The first attempt got an engine token that sent no content (a held stop-string prefix) before it was
        preempted: the monitoring row still has one first_token for the whole request."""
        reached, release = threading.Event(), threading.Event()
        self.engine.after_first = (reached, release)
        low = self.start(self.ids_of("low"), sampling={"stop": ["UZ"]})
        self.assertTrue(reached.wait(10), "the low request never sent its first engine token")
        high = self.start(self.ids_of("high"), session=self.session(save="p1"))
        self.until(lambda: low[2].is_set(), what="a high request must cancel the low request that holds the turn")
        release.set()
        for thread, out, _ in (low, high):
            thread.join(15)
            self.assertEqual(self.errors_of(out), [])
        self.assertEqual(self.engine.prompts, [self.ids_of("low"), self.ids_of("high"), self.ids_of("low")])
        self.assertEqual(self.finish_of(low[1]), ["stop"])
        self.assertNotEqual(self.content_of(low[1]), "")
        rid = getattr(low[2], "_strata_request_id")
        events = self.terminal_events(rid)
        # the first attempt's engine token is the one first_token of the whole request; the retry queues and is admitted
        # again and ends it, and publishes no second first_token
        self.assertEqual(events, ["queued", "admitted", "first_token", "queued", "admitted", "finished"])
        self.assertEqual(events.count("first_token"), 1, "the retried attempt must not publish a second first_token")
        self.assertEqual(events.count("finished"), 1, "one finished event for the whole request")

    def test_a_cancelled_session_turn_writes_no_session_and_leaves_no_live_note(self):
        base = self.start(self.ids_of("base"), session=self.session(save="base"))
        base[0].join(15)
        self.assertEqual(self.errors_of(base[1]), [])
        saved = self.done_of(base[1])["session"]["saved"]
        base_file = Path(self.tmp.name) / "base"
        sidecar = Path(self.tmp.name) / "base.tokens.json"
        self.assertEqual(self.svc._live_note["path"], str(base_file))
        base_bytes, sidecar_bytes = base_file.read_bytes(), sidecar.read_bytes()
        # a composite turn of the same session: its client hangs up before the first token went out
        entered, release = threading.Event(), threading.Event()
        self.engine.hold = (entered, release)
        turn = self.start(self.ids_of("turn"), session=self.session(restore="base", save="gone"))
        self.assertTrue(entered.wait(10))
        self.svc.note_client_disconnect(turn[2])
        release.set()
        turn[0].join(15)
        self.assertEqual(self.errors_of(turn[1]), [])
        self.assertEqual(self.finish_of(turn[1]), ["cancel"])
        self.assertIsNone(self.svc._live_note, "a cancelled turn must not keep a live session note")
        self.assertEqual(self.engine.commands, ["GEN", "SAVE", "GEN"], "a cancelled turn must not save")
        self.assertFalse((Path(self.tmp.name) / "gone").exists())
        self.assertFalse((Path(self.tmp.name) / "gone.tokens.json").exists())
        self.assertEqual(base_file.read_bytes(), base_bytes)
        self.assertEqual(sidecar.read_bytes(), sidecar_bytes)
        # the next request restoring that name restores it for real (the cancelled turn reused no live note)
        again = self.start(self.ids_of("again"), session=self.session(restore="base"))
        again[0].join(15)
        self.assertEqual(self.errors_of(again[1]), [])
        restored = self.done_of(again[1])["session"]["restored"]
        self.assertNotIn("skipped", restored)
        self.assertEqual(restored["tokens"], saved["tokens"])
        self.assertEqual(self.engine.commands, ["GEN", "SAVE", "GEN", "RESTORE", "GEN"])


class FakeProc:
    def __init__(self):
        self.stdin = io.StringIO()

    def poll(self):
        return None


def serial_engine() -> StrataEngine:
    """A serial StrataEngine with no process behind it: only the GEN write, one scripted token and the queue-deadline
    admission run.  `silence_s` bounds every wait, so a script that runs short fails rather than hanging."""
    e = StrataEngine.__new__(StrataEngine)
    e.alive = lambda: True
    e.batch, e.multi, e.silence_s, e.can_stop = 0, 0, 2.0, True
    e.lines = queue.Queue()
    e.proc = FakeProc()
    e.sampling_keys = lambda sampling, **kw: ""
    e.exit_code = lambda: 1
    return e


class SerialQueueDeadline(unittest.TestCase):
    """The serial StrataEngine.generate admission boundary of the queue deadline (as generate_batched has it): an
    expired deadline is refused before the prompt is sent; an admitted prompt clears the deadline, so a preempted
    request that runs again waits for the turn with a new window."""

    def patches(self):
        return (mock.patch.object(server.bias_api, "validate_request", lambda *a, **k: None),
                mock.patch.object(server, "refuse_for_split", lambda *a, **k: None),
                mock.patch.object(server, "ENGINE_STALL_S", 0))

    def test_an_admitted_prompt_clears_the_queue_deadline(self):
        e = serial_engine()
        e.lines.put("T 7")
        e.lines.put("DONE 1 3 1.0 1.0 stop")     # the rest of the turn, as the engine prints it: it ends cleanly
        cancel = threading.Event()
        cancel._strata_queue_deadline = time.monotonic() + 60
        p1, p2, p3 = self.patches()
        with p1, p2, p3:
            gen = e.generate([1, 2, 3], 8, {}, cancel)
            self.assertEqual(next(gen), 7)
            self.assertEqual(list(gen), [], "the scripted DONE ends the request")
        self.assertIsNone(cancel._strata_queue_deadline, "the admitted prompt leaves no queue deadline behind")
        written = e.proc.stdin.getvalue()
        self.assertTrue(written.startswith("GEN "), "the prompt reached the engine")
        self.assertNotIn("STOP", written, "a request that ran on to its DONE sends no STOP")

    def test_an_expired_queue_deadline_is_refused_before_the_prompt_is_sent(self):
        e = serial_engine()
        cancel = threading.Event()
        cancel._strata_queue_deadline = time.monotonic() - 1
        p1, p2, p3 = self.patches()
        with p1, p2, p3:
            gen = e.generate([1, 2, 3], 8, {}, cancel)
            with self.assertRaises(QueueWaitExpired):
                next(gen)
        self.assertEqual(e.proc.stdin.getvalue(), "", "an expired request sends neither GEN nor STOP")


class HttpPreempted(WaitMixin, unittest.TestCase):
    """A low request preempted after response content went out must not reach the client as a normal finish: chat
    and messages answer a retryable 503 (JSON, or the stream's error object), responses a 503 JSON or
    response.failed.  A cut-short answer is never "stop" or "end_turn", and never an empty dropped connection."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tok = ByteTokenizer()
        self.engine = StepEngine(self.tok, script="Understood.")
        self.svc = Service(self.engine, self.tok, ChatTemplate(TEMPLATE))
        self.svc.slot_save_path = self.tmp.name
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.port = self.httpd.server_address[1]

    def post(self, path, body, into):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            answer = conn.getresponse()
            into.append((answer.status, answer.read().decode("utf-8", "replace")))
        except BaseException as error:              # kept for the assertion, never swallowed silently
            into.append(("error", error))
        finally:
            conn.close()

    def start_request(self, path, body):
        out = []
        thread = threading.Thread(target=self.post, args=(path, body, out), daemon=True)
        thread.start()
        return thread, out

    def cancels(self):
        with self.svc.status_lock:
            return set(self.svc.active_cancels)

    def one_cancel(self, before):
        with self.svc.status_lock:
            fresh = [c for c in self.svc.active_cancels if c not in before]
        return fresh

    def preempt_after_first_token(self, path, body):
        """Start a low request that sends one content token and then holds the turn; send a high strata_session
        request while it holds it, and let the low request go once the preemption cancelled it."""
        reached, release = threading.Event(), threading.Event()
        self.engine.after_first = (reached, release)
        before = self.cancels()
        low = self.start_request(path, body)
        self.assertTrue(reached.wait(10), "the low request never sent its first token")
        fresh = self.one_cancel(before)
        self.assertEqual(len(fresh), 1, "the low request's cancel was not registered")
        high = self.start_request("/v1/chat/completions",
                                  {"messages": [{"role": "user", "content": "high"}],
                                   "strata_session": {"save": "high.sess"}})
        self.until(lambda: fresh[0].is_set(), what="a high request must cancel the low request that holds the turn")
        release.set()
        return low, high

    def finish(self, low, high):
        for thread, out in (low, high):
            thread.join(20)
            self.assertEqual(len(out), 1, "each request must answer once")
            self.assertNotEqual(out[0][0], "error", out[0][1])
        return low[1][0], high[1][0]

    def test_chat_streaming_reports_a_preempted_generation_as_an_error(self):
        low, high = self.preempt_after_first_token("/v1/chat/completions",
                                                   {"messages": [{"role": "user", "content": "low"}], "stream": True})
        (status, text), (high_status, _) = self.finish(low, high)
        self.assertEqual(status, 200)                  # the stream had started: the error rides in it
        self.assertEqual(high_status, 200)
        lines = text.rstrip().splitlines()
        self.assertEqual(lines[-1], "data: [DONE]")
        chunks = [json.loads(line[len("data: "):]) for line in lines
                  if line.startswith("data: ") and line != "data: [DONE]"]
        for c in chunks:
            for choice in c.get("choices", []):
                self.assertIsNone(choice.get("finish_reason"), "a cut-short answer must not carry a finish_reason")
        errors = [c["error"]["message"] for c in chunks if "error" in c]
        self.assertEqual(len(errors), 1, text)
        self.assertIn("preempted", errors[0])

    def test_chat_non_streaming_reports_a_preempted_generation_as_503(self):
        low, high = self.preempt_after_first_token("/v1/chat/completions",
                                                   {"messages": [{"role": "user", "content": "low"}]})
        (status, text), (high_status, _) = self.finish(low, high)
        self.assertEqual(status, 503, text)
        self.assertEqual(high_status, 200)
        self.assertIn("preempted", json.loads(text)["error"]["message"])

    def test_anthropic_non_streaming_reports_a_preempted_generation_as_503(self):
        low, high = self.preempt_after_first_token("/v1/messages",
                                                   {"messages": [{"role": "user", "content": "low"}],
                                                    "max_tokens": 16})
        (status, text), (high_status, _) = self.finish(low, high)
        self.assertEqual(status, 503, text)
        self.assertEqual(high_status, 200)
        self.assertIn("preempted", json.loads(text)["error"]["message"])

    def test_responses_non_streaming_reports_a_preempted_generation_as_503(self):
        low, high = self.preempt_after_first_token("/v1/responses", {"model": "m", "input": "low"})
        (status, text), (high_status, _) = self.finish(low, high)
        self.assertEqual(status, 503, text)
        self.assertEqual(high_status, 200)
        self.assertIn("preempted", json.loads(text)["error"]["message"])

    def test_responses_streaming_reports_a_preempted_generation_as_response_failed(self):
        low, high = self.preempt_after_first_token("/v1/responses", {"model": "m", "input": "low", "stream": True})
        (status, text), (high_status, _) = self.finish(low, high)
        self.assertEqual(status, 200)
        self.assertEqual(high_status, 200)
        self.assertIn("event: response.failed", text)
        self.assertNotIn("event: response.completed", text)


if __name__ == "__main__":
    unittest.main()
