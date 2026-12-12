"""Core-engine streamed weight-pass scope lifecycle and accounting.

Responsibility: Bracket streamed forwards with weight passes and account for carry-over and cancellation.
Owns: Active and carried passes, phase, end delay and per-scope totals.
Depends on: Core engine pass operations and timing facilities.
Out of scope: Selecting weight layouts or implementing weight transfers.

``WeightPasses`` (exported under both ``WeightPasses`` and ``_WeightPasses``)
runs every model forward that can consume streamed weights inside one weight
pass of the core engine, handling carry-over passes, cancellation, abort on
exception, and per-scope pass totals.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Own per-forward streamed weight-pass lifecycle on the core engine "
        "within phase-bounded scopes, including carry-over, cancellation, "
        "abort handling, and per-scope pass totals."
    ),
    "state_lifetime": "process",
    "owned_mutable_state": (
        "WeightPasses._carried",
        "WeightPasses._carried_produce_only",
        "WeightPasses._current",
        "WeightPasses._phase",
        "WeightPasses.end_delay_s",
        "WeightPasses.totals",
    ),
    "allowed_collaborators": (),
}

from contextlib import contextmanager
import logging
import math
import time


class WeightPasses:
    """Runs every model forward that can consume streamed weights inside one
    weight pass of the core engine.

    A weight pass is one traversal of every installed weight-copy list, i.e.
    one forward; ``get_weights`` fails outside one. Inside ``scope()``,
    ``begin()`` arms the pass of the forward about to run and ``end()`` closes
    it once that forward has consumed its modules. ``begin(carry=True)`` also
    arms the pass of the forward that follows, so the producer can continue
    into its first layers while this one finishes; the next ``begin()`` takes
    that pass instead of arming one. Leaving the scope normally cancels and
    ends a carried pass whose forward will not run. Leaving it by an
    exception aborts every open pass instead: ending one waits for the
    producer to drain it, which a sibling rank stuck in a collective can
    stall until the engine's stall timeout. Either way no pass crosses a phase
    boundary. Pass 0 means nothing is installed and costs no engine call.
    """

    _COUNTED = ("copied", "skipped", "released_on_landing")

    def __init__(self, core_engine, rank):
        self._core_engine = core_engine
        self._rank = rank
        self._phase = None
        self._current = None
        self._carried = None
        self._carried_produce_only = False
        # Debug skew (debug_state.weight_pass_end_delay): this
        # rank sleeps before closing each prefill pass, so its siblings run
        # ahead exactly where a per-rank stop used to strand the node daemon.
        self.end_delay_s = 0.0
        # Summed end_weight_pass reports of the current (or last) scope.
        self.totals = self._empty_totals()

    def set_end_delay(self, seconds: float) -> None:
        """Set this rank's prefill delay, or disable it with zero."""
        if not (
            isinstance(seconds, (int, float))
            and not isinstance(seconds, bool)
            and math.isfinite(seconds)
            and seconds >= 0
        ):
            raise ValueError("weight pass end delay must be finite and non-negative")
        self.end_delay_s = float(seconds)

    @classmethod
    def _empty_totals(cls):
        totals = {name: {} for name in cls._COUNTED}
        totals["passes"] = 0
        totals["carried"] = 0
        return totals

    @classmethod
    def _describe(cls, record):
        def per_type(counts):
            return ",".join(
                f"{name}:{int(counts[name])}" for name in sorted(counts)
            ) or "-"

        return " ".join(
            [f"{name}={per_type(record[name])}" for name in cls._COUNTED]
            + [f"carried={int(record['carried'])}"]
        )

    @contextmanager
    def scope(self, phase):
        """One forward loop; every pass it armed is closed on the way out."""
        if self._phase is not None:
            raise RuntimeError(
                f"Rank {self._rank}: a {phase} weight-pass scope was opened "
                f"inside the {self._phase} one"
            )
        self._phase = phase
        self.totals = self._empty_totals()
        try:
            yield self
        except BaseException as error:
            try:
                self._abort()
            except BaseException:
                # The forward's failure stays the error raised; the cleanup
                # failure becomes its implicit __context__ (not __cause__).
                raise error  # noqa: B904
            raise
        else:
            self.close()
        finally:
            self._phase = None

    def begin(self, carry=False, produce_only=False):
        """Open the pass of the forward about to run.

        produce_only: a group-alignment padding pass -- this rank runs no
        forward; the producer publishes its owned records and declines its
        pulls. The mark happens inside begin_weight_pass (same lock the
        producer reads), so no record is pulled before the pass is marked.
        A pass carried from a real forward must not become produce-only.
        """
        if self._phase is None:
            raise RuntimeError(
                f"Rank {self._rank}: a weight pass was begun outside a scope"
            )
        if self._current is not None:
            raise RuntimeError(
                f"Rank {self._rank}: weight pass {self._current} was not ended "
                "before the next forward began"
            )
        if self._carried is not None:
            if produce_only != self._carried_produce_only:
                raise RuntimeError(
                    f"Rank {self._rank}: pass {self._carried} was carried as "
                    f"produce_only={self._carried_produce_only} and cannot "
                    f"begin as produce_only={produce_only}"
                )
            self._current, self._carried = self._carried, None
        else:
            self._current = self._core_engine.begin_weight_pass(
                produce_only=produce_only
            )
        if carry and self._current != 0:
            self._carried = self._core_engine.begin_weight_pass(
                produce_only=produce_only
            )
            self._carried_produce_only = produce_only

    def end(self):
        """Close the pass of the forward that just ran."""
        if self._current is None:
            raise RuntimeError(f"Rank {self._rank}: no weight pass to end")
        if self._current != 0:
            if self._phase == "prefill" and self.end_delay_s > 0:
                time.sleep(self.end_delay_s)
            self._record(self._core_engine.end_weight_pass(self._current))
        self._current = None

    def close(self):
        """Cancel and end every pass still open: a carried pass whose forward
        will not run."""
        if self._current is not None:
            self._abandon(self._current)
            self._current = None
        if self._carried is not None:
            self._abandon(self._carried)
            self._carried = None
        if self._phase == "decode" and self.totals["passes"]:
            logging.info(
                "[WEIGHT_PASS] rank %d decode passes=%d %s",
                self._rank,
                self.totals["passes"],
                self._describe(self.totals),
            )

    def _abandon(self, pass_id):
        if pass_id != 0:
            self._core_engine.cancel_weight_pass(pass_id)
            self._record(self._core_engine.end_weight_pass(pass_id))

    def _abort(self):
        """Drop the passes of a forward that raised without draining them.

        Draining would make the producer retire every remaining module, and a
        node-daemon module retires only once the daemon hands it over, which
        needs the sibling ranks this one has stopped matching. The producer is
        stopped instead (a stop is bounded), and the engine frees every slot
        and drops every open pass. A producer failure raised by the stop is
        chained, never lost. The producer restarts with the next phase
        install; a distributed schedule cannot be resumed and refuses it.
        """
        open_passes = [p for p in (self._current, self._carried) if p]
        self._current = None
        self._carried = None
        if not open_passes:
            return
        try:
            self._core_engine.stop_h2d_worker()
        finally:
            report = self._core_engine.abort_weight_passes()
            logging.warning(
                "[WEIGHT_PASS] rank %d %s passes %s aborted: %s",
                self._rank,
                self._phase,
                open_passes,
                report,
            )

    def _record(self, report):
        self.totals["passes"] += 1
        for name in self._COUNTED:
            counts = self.totals[name]
            for module_type, count in report[name].items():
                counts[module_type] = counts.get(module_type, 0) + int(count)
        self.totals["carried"] += int(report["carried"])
        # Every rank logs its own passes: node validation compares ranks.
        if self._phase == "prefill":
            logging.info(
                "[WEIGHT_PASS] rank %d pass %d %s",
                self._rank,
                int(report["pass"]),
                self._describe(report),
            )


_WeightPasses = WeightPasses

__all__ = [
    "MODULE_CONTRACT",
    "WeightPasses",
    "_WeightPasses",
]
