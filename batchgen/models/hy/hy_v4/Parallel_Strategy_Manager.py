"""HY4 A49B parallel strategy manager — e4 registration stub (FAIL LOUD).

The declared layout matrix (e9: streaming + resident prefill modes,
per-machine-family combinations, refuse-by-name) lands with the
implementation; until then construction refuses by name.
"""


class HyV4ParallelStrategyManager:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "hy_v4 (HY4 A49B) parallel layouts are not declared yet "
            "(e9 pending in batchgen-hy4-a49b-model-support). "
            "No declared layout means no start."
        )
