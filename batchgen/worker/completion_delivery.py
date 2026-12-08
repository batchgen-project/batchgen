"""CPU-only asynchronous completion fan-in, independent of KV reclamation."""
from __future__ import annotations

from concurrent.futures import Future
from queue import Queue
from threading import Thread

MODULE_CONTRACT = {
    "purpose": "Snapshot completions and sparse logprobs and route them to rank zero without waiting for device offloads.",
    "state_lifetime": "process",
    "owned_mutable_state": (
        "CompletionDeliveryChannel._pending", "CompletionDeliveryChannel._messages",
        "CompletionDeliveryChannel._sent", "CompletionDeliveryChannel._histories",
        "CompletionDeliveryChannel._jobs",
        "CompletionDeliveryChannel._parts",
    ),
    "allowed_collaborators": (),
}


class CompletionDeliveryChannel:
    """One CPU collective in flight; every rank submits in the same step order.

    The previous frame is consumed during the next overlap cycle. Thus a stop
    harvested in t+1 reaches the client by t+2, independently of copy fences.
    Only immutable CPU snapshots cross the background thread. The daemon owns
    no worker or device state and cannot hold worker shutdown open.
    """

    def __init__(self, *, rank, world_size, response_queue, exchange=None):
        self.rank = rank
        self.world_size = world_size
        self.response_queue = response_queue
        self._pending = None
        self._messages = []
        self._parts = {}
        self._sent = {}
        self._histories = {}
        self._jobs = Queue()
        if exchange is None and world_size > 1:
            import torch.distributed as dist
            group = dist.new_group(backend="gloo")

            def exchange(frame):
                frames = [None] * world_size
                dist.all_gather_object(frames, frame, group=group)
                return frames
        self._exchange = exchange
        if world_size > 1:
            Thread(target=self._run, daemon=True, name="decode-completion-fan-in").start()

    def _run(self):
        while True:
            frame, future = self._jobs.get()
            try:
                self._publish(self._exchange(frame))
                future.set_result(None)
            except BaseException as exc:
                future.set_exception(exc)

    def put(self, message):
        self._messages.append(message)

    def _publish(self, frames):
        if self.rank != 0:
            return
        for _, histories in frames:
            for uuid, records in histories.items():
                history = self._histories.setdefault(uuid, {})
                for position, record in records.items():
                    if position in history and history[position] != record:
                        raise RuntimeError("replicated completion logprobs disagree")
                    history[position] = record
        for messages, _ in frames:
            for message in messages:
                history = self._histories.pop(message["request_id"], {})
                if "token_logprobs" in message:
                    message["token_logprobs"] = [
                        history.get(i) for i in range(message["decoded_length"])
                    ]
                if self.response_queue is not None:
                    self.response_queue.put(message)

    @property
    def has_payload(self):
        """CPU snapshot readiness, folded into the next step control vote."""
        return bool(self._messages or self._parts)

    def stage(self, histories=None):
        """Snapshot new logprobs before voting; never submit or wait here."""
        histories = {} if histories is None else histories
        self._sent = {uuid: positions for uuid, positions in self._sent.items() if uuid in histories}
        for uuid, history in histories.items():
            sent = self._sent.setdefault(uuid, set())
            delta = {i: record for i, record in history.records.items() if i not in sent}
            if delta:
                self._parts.setdefault(uuid, {}).update(delta)
                sent.update(delta)

    def advance(self, *, has_completions):
        """Submit only on a globally agreed payload vote, in vote order.

        An empty vote neither submits Gloo work nor waits for an older frame.
        Nonempty frames drain their predecessor before submission; explicit
        recycle/exit drains also surface asynchronous errors.
        """
        if not has_completions:
            if self.has_payload:
                raise RuntimeError("completion vote omitted staged local payload")
            return
        self.drain()
        frame = (self._messages, self._parts)
        self._messages, self._parts = [], {}
        if self.world_size == 1:
            self._publish([frame])
        else:
            self._pending = Future()
            self._jobs.put((frame, self._pending))

    def drain(self):
        """Finish a CPU frame at the next overlap cycle or round teardown."""
        if self._pending is not None:
            self._pending.result()
            self._pending = None
