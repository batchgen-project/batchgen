"""HY4 A49B parallel strategy manager — e9 layout declaration stage.

K5: the layouts this family implements are DECLARED here and read by the
planner before the model is built; a resolved layout outside this table is
refused at start-up by name, and no declared layout means no start.

HY4-A49B declares the same family shape as GLM-5 (the architecture it
reuses per the e8 kernel plan): data-parallel prefill with the attention
weights streamed from host (C2/K4), and in decode a replicated attention
with the routed experts partitioned over the world (C4). Building the
manager is NOT implemented yet — construction still refuses by name until
the serving path lands; the declaration is load-bearing for the planner's
e9 gate only.
"""

from batchgen.parallel_declaration import replicated_prefill_world_ep_decode


class HyV4ParallelStrategyManager:

    # The layouts this family implements (batchgen.parallel_declaration); a
    # resolved layout outside this table is refused at start-up by name.
    SUPPORTED_LAYOUTS = replicated_prefill_world_ep_decode()
    # Same contract as GLM-5: decode prewarm compiles kernels (no graph
    # capture), so the worker runs it before readiness in every lifecycle.
    decode_prewarm_compiles_kernels = True
    NUM_TOTAL_EXPERTS = 256
    NUM_LAYERS = 78
    # HY4-A49B: exactly layer 0 is dense (first_k_dense_replace = 1; GLM-5
    # uses 3 — do not copy that constant).
    FIRST_K_DENSE = 1
    HIDDEN_SIZE = 6144

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "hy_v4 (HY4 A49B) parallel manager BUILD is not implemented yet: "
            "layouts are declared (e9) but the serving path has not landed "
            "(batchgen-hy4-a49b-model-support). Refusing by name."
        )
