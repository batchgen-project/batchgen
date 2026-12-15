#!/usr/bin/env python3
"""Verification for the K3 MXFP4 routed-expert seam (kimi_linear/k3/mxfp4_expert).

STAGED — not part of the CPU workflow. Two independent checks:

  --meta  (no GPU)  Meta-device build of KimiLinearForCausalLM at the REAL K3
                    config, then name-set arithmetic between what each routed
                    expert declares (`named_parameters()`) and what the
                    parameter server serves for its module_key
                    (`build_k3_state_dict_name_map`). Reports the count of
                    unserved expert params; MUST be 0, in BOTH directions
                    (a served tensor with no parameter to land on is the same
                    silent-empty bug seen from the other side).
                    Depth/expert count are shrinkable so the build is seconds.

  --gpu   (GPU 1)   Single-expert numerical check at the real K3 shapes:
                      1. repack_mxfp4_to_marlin_device (device) must be
                         BIT-IDENTICAL to repack_mxfp4_to_marlin_gs32 (the
                         CPU function the frozen oracle gates), so the device
                         twin inherits that validation rather than asserting
                         its own correctness;
                      2. the wrapper's end-to-end expert output vs an
                         oracle-dequant reference built at the KERNEL's
                         precision (bf16 tensor-core GEMMs, bf16 intermediate,
                         fp32 SiTU interior) — kernel-validation.md: "BF16 GEMM
                         ground-truth must also use BF16 tensor core matmul,
                         NOT FP32". The all-fp32 reference is REPORTED as a
                         control, never asserted: it misses the true bf16
                         answer by more than the kernel does, so it measures
                         itself, not the kernel. Gate: RMS-relative err_ratio
                         < 5e-3 (kimi_k3_harness.assert_kernel_err_ratio —
                         the right instrument for a K=3072 reduction output),
                         with the per-element fail_frac and its concentration
                         reported alongside, and two mutation arms proving the
                         bar discriminates;
                      3. the hard-fail negatives: a dropped tensor, a wrong
                         dtype and a wrong shape must each RAISE.

Run (<gpu-host>, GPU 1 — GPU 0 belongs to the model workstream):
    source /root/miniconda3/etc/profile.d/conda.sh && conda activate batchgen
    cd $WS/batchgen
    PYTHONPATH=$WS/fla-src python tests/gpu/verify_k3_mxfp4_expert.py --meta
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$WS/fla-src \
        python tests/gpu/verify_k3_mxfp4_expert.py --gpu
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
CONFIG_JSON = (ROOT / "batchgen" / "models" / "moonshotai" / "kimi_k3"
               / "assets" / "config.json")

K3_LATENT, K3_FFN = 3584, 3072      # routed_expert_hidden_size, moe_intermediate
SCALE_LO, SCALE_HI = 112, 122       # observed K3 E8M0 range (frozen verdict)

_results = []


def report(name, ok, detail=""):
    _results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def measure(out, ref, name):
    """Report BOTH project gates for one comparison; return (err_ratio, fail_frac).

    ``err_ratio``  RMS(out-ref)/RMS(ref) — ``kimi_k3_harness.assert_kernel_err_ratio``,
                   bar 5e-3 (fla's own bar for kernel-vs-reference).
    ``fail_frac``  per-element, ``kimi_k3_harness.assert_bf16_gate``, bar 1e-4.
    ``conc``       share of the per-element failures landing at |ref| < 0.1*RMS,
                   the cancellation-residue positions the harness names as the
                   rounding signature that makes the per-element gate the wrong
                   instrument for a reduction output.
    """
    out = out.float()
    ref = ref.float()
    finite = bool(torch.isfinite(out).all())
    err = (out - ref).abs()
    bad = err > (1e-5 + 1.6e-2 * ref.abs())
    fail_frac = float(bad.float().mean())
    rms = float(ref.pow(2).mean().sqrt())
    err_ratio = float((out - ref).pow(2).mean().sqrt()) / rms
    n_bad = float(bad.float().sum())
    conc = (float(bad[ref.abs() < 0.1 * rms].float().sum()) / n_bad
            if n_bad else 1.0)
    print(f"    {name}: err_ratio={err_ratio:.2e} (bar 5e-3)  "
          f"fail_frac={fail_frac:.2e} (bar 1e-4)  "
          f"fails at |ref|<0.1rms={100 * conc:.0f}%  finite={finite}")
    return err_ratio, fail_frac, finite


def k3_config(num_layers=None, num_experts=None):
    from batchgen.models.moonshotai.kimi_linear.config import KimiLinearConfig

    cfg = KimiLinearConfig.from_json(str(CONFIG_JSON))
    if num_layers is not None:
        lac = dict(cfg.linear_attn_config)
        lac["kda_layers"] = [i for i in lac["kda_layers"] if i <= num_layers]
        lac["full_attn_layers"] = [i for i in lac["full_attn_layers"]
                                   if i <= num_layers]
        cfg.linear_attn_config = lac
        cfg.num_hidden_layers = int(num_layers)
    if num_experts is not None:
        cfg.n_routed_experts = int(num_experts)
    return cfg


# --------------------------------------------------------------------------- #
#  --meta : name-set arithmetic on a meta build                                #
# --------------------------------------------------------------------------- #

def check_meta(num_layers, num_experts):
    from batchgen.models.moonshotai.kimi_linear.k3.tensor_map import (
        build_k3_state_dict_name_map,
    )
    from batchgen.models.moonshotai.kimi_linear.model import KimiLinearForCausalLM

    cfg = k3_config(num_layers, num_experts)
    name_map, _ = build_k3_state_dict_name_map(cfg)

    served = {}
    for ckpt_name, entry in name_map.items():
        served.setdefault(entry["module_key"], set()).add(entry["tensor_key"])

    with torch.device("meta"):
        model = KimiLinearForCausalLM(cfg)

    n_experts_seen = 0
    unserved = 0          # declared by the module, never served -> empty(0)
    unlanded = 0          # served by the engine, no parameter -> dropped
    example = None
    for layer_idx in range(cfg.num_hidden_layers):
        moe = getattr(model.model.layers[layer_idx], "block_sparse_moe", None)
        if moe is None or moe.experts is None:
            continue
        for expert_idx in range(len(moe.experts)):
            module_key = f"routed_expert_{layer_idx}_{expert_idx}"
            have = served.get(module_key, set())
            want = {n for n, _ in moe.experts[expert_idx].named_parameters()}
            n_experts_seen += 1
            unserved += len(want - have)
            unlanded += len(have - want)
            if example is None:
                example = (module_key, sorted(want))

    print(f"    experts inspected: {n_experts_seen} "
          f"({cfg.num_hidden_layers} layers x {cfg.n_routed_experts})")
    print(f"    expert param names: {example[0]} -> {example[1]}")
    print(f"    unserved expert params (module declares, engine never sends): "
          f"{unserved}")
    print(f"    unlanded served tensors (engine sends, no parameter to hold): "
          f"{unlanded}")
    report("meta-build: unserved expert params == 0", unserved == 0,
           f"unserved={unserved}")
    report("meta-build: unlanded served tensors == 0", unlanded == 0,
           f"unlanded={unlanded}")


# --------------------------------------------------------------------------- #
#  --gpu : repack bit-identity, numerical parity, hard-fail negatives          #
# --------------------------------------------------------------------------- #

def rand_expert_weight(K, N, seed):
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (N, K // 2), generator=g,
                           dtype=torch.int16).to(torch.uint8)
    scale = torch.randint(SCALE_LO, SCALE_HI + 1, (N, K // 32), generator=g,
                          dtype=torch.int16).to(torch.uint8)
    return packed, scale


def check_repack_bit_identity(dev):
    from batchgen.ops.moe.marlin_weight_prep import repack_mxfp4_to_marlin_gs32
    from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_expert import (
        repack_mxfp4_to_marlin_device,
    )

    ok = True
    for tag, (K, N) in (("w1/w3 3584x3072", (K3_LATENT, K3_FFN)),
                        ("w2   3072x3584", (K3_FFN, K3_LATENT))):
        packed, scale = rand_expert_weight(K, N, seed=hash(tag) % 2**31)
        cpu_qw, cpu_s = repack_mxfp4_to_marlin_gs32(packed, scale, K, N,
                                                    emit_scale="bf16")
        dev_qw, dev_s = repack_mxfp4_to_marlin_device(
            packed.to(dev), scale.to(dev), K, N)
        same_qw = bool((dev_qw.cpu() == cpu_qw).all())
        same_s = bool((dev_s.cpu().view(torch.int16)
                       == cpu_s.view(torch.int16)).all())
        print(f"    {tag}: qw {tuple(dev_qw.shape)} {dev_qw.dtype} identical="
              f"{same_qw}; scale {tuple(dev_s.shape)} {dev_s.dtype} identical="
              f"{same_s}")
        ok = ok and same_qw and same_s
    report("device repack is BIT-IDENTICAL to the oracle-gated CPU repack", ok)


def situ_ref_fp32(gate_x, up_x):
    """Eager SiTU (kimi_k3/model.py::SituAndMul; beta=4, linear_beta=25)."""
    gate_x = gate_x.float()
    up_x = up_x.float()
    a = 4.0 * torch.tanh(gate_x / 4.0) * torch.sigmoid(gate_x)
    return a * (25.0 * torch.tanh(up_x / 25.0))


def build_wrapped_expert(dev, weights_cpu):
    """A K3MXFP4Expert behind its real wrapper, fed by a stub core engine.

    Exercises the production path end to end: load_weights -> dequantize_weights
    (slot validation) -> apply_weights (assert nothing dropped) ->
    micro_batch_forward -> free_weights.
    """
    from types import SimpleNamespace

    from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_expert import (
        K3MXFP4Expert,
        KimiK3MXFP4ExpertWrapper,
    )

    class StubEngine:
        def __init__(self, served):
            self.served = served
            self.freed = []

        def get_weights(self, module_key):
            return self.served

        def free_weights_buffer(self, module_key):
            self.freed.append(module_key)

    cfg = SimpleNamespace(activation_situ_beta=4.0,
                          activation_situ_linear_beta=25.0)
    module = K3MXFP4Expert(cfg, hidden_size=K3_LATENT,
                           intermediate_size=K3_FFN).to(dev)
    served = {k: v.to(dev).contiguous() for k, v in weights_cpu.items()}
    engine = StubEngine(served)
    engine_config = SimpleNamespace(
        Module_Batching_Config=SimpleNamespace(
            expert_prefill_batch_size_upper_bound=4096,
            expert_decoding_batch_size_upper_bound=2048,
        )
    )
    wrapper = KimiK3MXFP4ExpertWrapper(module, 4, 0, engine, engine_config,
                                       None, persistent=False)
    return wrapper, engine, served


def stored_marlin_slot_weights(raw, dev):
    """Build the uint8 GPU-ring view of the offline-Marlin checkpoint bytes.

    The converted checkpoint metadata exposes ``marlin_qw`` as int32 with its
    true Marlin shape. The prefill GPU ring is allocated from the model's fixed
    checkpoint-order module shape, so core_engine copies the same linear bytes
    into a uint8 ``[N, K//2]`` view; the scale bytes are likewise presented as
    ``[N, K//32]`` even though they are stored in Marlin order.
    """
    from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_expert import (
        repack_mxfp4_to_marlin_device,
    )

    weights = {}
    for name, (packed, scale) in raw.items():
        n_out = packed.shape[0]
        k_in = packed.shape[1] * 2
        marlin_qw, marlin_scale = repack_mxfp4_to_marlin_device(
            packed.to(dev),
            scale.to(dev),
            k_in,
            n_out,
            scale_bf16=False,
        )
        weights[f"{name}.weight_packed"] = (
            marlin_qw.contiguous()
            .view(torch.uint8)
            .reshape(n_out, k_in // 2)
            .cpu()
        )
        weights[f"{name}.weight_scale"] = (
            marlin_scale.contiguous()
            .reshape(n_out, k_in // 32)
            .cpu()
        )
    return weights


def reference_expert(x, dequant_w, swap_gate_up=False, use_silu=False):
    """Reference expert forward at the KERNEL's precision.

    ``kernel-validation.md``: "BF16 GEMM ground-truth must also use BF16 tensor
    core matmul, NOT FP32."  Both GEMMs therefore run in bf16 (fp32 accumulate,
    bf16 result) and the intermediate is rounded to bf16 exactly as the fused S1
    kernel writes it; only the SiTU interior is fp32, which is what the kernel
    does too.  An all-fp32 reference is NOT a valid ground truth here and the
    ``--gpu`` run reports it as a control: it misses the true bf16 answer by
    more than the kernel does.

    ``dequant_w`` values are bf16 and EXACT — an E2M1 magnitude has at most 3
    significant bits and an E8M0 scale is a power of two, so the oracle dequant
    loses nothing in bf16.
    """
    gate_w, up_w = ("w1", "w3") if not swap_gate_up else ("w3", "w1")
    gate_x = (x @ dequant_w[gate_w].t()).float()
    up_x = (x @ dequant_w[up_w].t()).float()
    if use_silu:
        intermediate = gate_x * torch.sigmoid(gate_x) * up_x
    else:
        intermediate = situ_ref_fp32(gate_x, up_x)
    return (intermediate.to(torch.bfloat16) @ dequant_w["w2"].t()).float()


def check_numerics(dev, num_tokens=64):
    from batchgen.ops.moe.mxfp4_oracle_vector import mxfp4_dequantize_oracle

    torch.manual_seed(20260806)
    raw = {}
    for name, (K, N) in (("w1", (K3_LATENT, K3_FFN)),
                         ("w3", (K3_LATENT, K3_FFN)),
                         ("w2", (K3_FFN, K3_LATENT))):
        raw[name] = rand_expert_weight(K, N, seed=hash(name) % 2**31)

    weights_cpu = stored_marlin_slot_weights(raw, dev)

    wrapper, engine, _ = build_wrapped_expert(dev, weights_cpu)
    dequant_w = {n: mxfp4_dequantize_oracle(p, s).to(dev)
                 for n, (p, s) in raw.items()}

    for t in (1, 16, num_tokens, 512):
        engine.freed.clear()
        x = (torch.randn(t, K3_LATENT, device=dev) * 0.5).to(torch.bfloat16)
        out = wrapper(x)
        ref = reference_expert(x, dequant_w)
        print(f"  t={t} out={tuple(out.shape)} {out.dtype} "
              f"ref rms={float(ref.pow(2).mean().sqrt()):.4f}")
        err_ratio, fail_frac, finite = measure(out, ref, "kernel vs bf16 ref")
        report(f"expert output vs oracle-dequant reference (t={t})",
               finite and err_ratio < 5e-3,
               f"err_ratio={err_ratio:.2e} fail_frac={fail_frac:.2e}")

    # Control: the all-fp32 reference the project rule forbids. Reported, never
    # asserted — it exists to show that its disagreement with the TRUE bf16
    # answer is larger than the kernel's, i.e. the instrument, not the kernel.
    xf = x.float()
    fp32_w = {n: w.float() for n, w in dequant_w.items()}
    ref_fp32 = (situ_ref_fp32(xf @ fp32_w["w1"].t(), xf @ fp32_w["w3"].t())
                @ fp32_w["w2"].t())
    print("  control — the FORBIDDEN all-fp32 reference:")
    measure(ref, ref_fp32, "bf16 ref vs fp32 ref  ")
    measure(out, ref_fp32, "kernel  vs fp32 ref  ")

    # The err_ratio bar must have TEETH: a wrong-but-plausible expert has to
    # blow past it, or it is not a gate.
    caught = 0
    mutations = {
        "gate/up (w1/w3) swapped": dict(swap_gate_up=True),
        "SiLU instead of SiTU": dict(use_silu=True),
    }
    for tag, kwargs in mutations.items():
        bad_ratio, _, _ = measure(out, reference_expert(x, dequant_w, **kwargs),
                                  f"mutation: {tag}")
        caught += bad_ratio > 5e-3
    report("err_ratio gate discriminates (mutations blow past 5e-3)",
           caught == len(mutations), f"{caught}/{len(mutations)}")

    report("weight buffer released exactly once per forward",
           engine.freed == ["routed_expert_4_0"], f"freed={engine.freed}")

    # 0-token expert: the MoE layer declares it idle instead of running it, so
    # a 0-token forward is refused before the slot is leased and never
    # launches an M=0 grid.
    engine.freed.clear()
    try:
        wrapper(torch.empty(0, K3_LATENT, device=dev, dtype=torch.bfloat16))
        refused = False
    except ValueError:
        refused = True
    report("0-token expert forward is refused without touching its slot",
           refused and engine.freed == [],
           f"refused={refused} freed={engine.freed}")


def check_negatives(dev):
    from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_layout import (
        K3QuantContractError,
    )

    raw = {}
    for name, (K, N) in (("w1", (K3_LATENT, K3_FFN)),
                         ("w3", (K3_LATENT, K3_FFN)),
                         ("w2", (K3_FFN, K3_LATENT))):
        raw[name] = rand_expert_weight(K, N, seed=hash(name) % 2**31)
    base = {}
    for name, (packed, scale) in raw.items():
        base[f"{name}.weight_packed"] = packed
        base[f"{name}.weight_scale"] = scale

    x = torch.zeros(8, K3_LATENT, device=dev, dtype=torch.bfloat16)

    mutations = {
        "dropped w3.weight_scale": lambda d: d.pop("w3.weight_scale"),
        "w2.weight_packed as bf16": lambda d: d.__setitem__(
            "w2.weight_packed", d["w2.weight_packed"].to(torch.bfloat16)),
        "w1.weight_packed one row short": lambda d: d.__setitem__(
            "w1.weight_packed", d["w1.weight_packed"][:-1].contiguous()),
        "extra unexpected tensor": lambda d: d.__setitem__(
            "w1.weight_zero_point", d["w1.weight_scale"].clone()),
    }
    caught = 0
    for tag, mutate in mutations.items():
        served = dict(base)
        mutate(served)
        wrapper, _, _ = build_wrapped_expert(dev, served)
        try:
            wrapper(x)
            print(f"    {tag}: NO RAISE  <-- silent")
        except K3QuantContractError as exc:
            caught += 1
            print(f"    {tag}: raised  ({str(exc).split(chr(10))[0][:88]})")
        except Exception as exc:                                 # noqa: BLE001
            print(f"    {tag}: raised {type(exc).__name__} (not the contract "
                  f"error): {str(exc)[:88]}")
    report("every slot mutation hard-fails", caught == len(mutations),
           f"{caught}/{len(mutations)}")

    # persistent=True must be refused outright.
    from types import SimpleNamespace

    from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_expert import (
        K3MXFP4Expert,
        KimiK3MXFP4ExpertWrapper,
    )
    cfg = SimpleNamespace(activation_situ_beta=4.0,
                          activation_situ_linear_beta=25.0)
    try:
        KimiK3MXFP4ExpertWrapper(
            K3MXFP4Expert(cfg, K3_LATENT, K3_FFN), 0, 0, None, None, None,
            persistent=True)
        report("persistent=True refused", False, "no raise")
    except K3QuantContractError:
        report("persistent=True refused", True)

    # A config whose SiTU betas disagree with the compiled kernel constants.
    try:
        K3MXFP4Expert(SimpleNamespace(activation_situ_beta=2.0,
                                      activation_situ_linear_beta=25.0),
                      K3_LATENT, K3_FFN)
        report("SiTU beta mismatch refused", False, "no raise")
    except K3QuantContractError:
        report("SiTU beta mismatch refused", True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--layers", type=int, default=None,
                    help="shrink depth for the meta build (default: real 93)")
    ap.add_argument("--experts", type=int, default=None,
                    help="shrink experts/layer for the meta build "
                         "(default: real 896)")
    ap.add_argument("--tokens", type=int, default=64)
    args = ap.parse_args()
    if not (args.meta or args.gpu):
        ap.error("pass --meta and/or --gpu")

    if args.meta:
        print("== meta build: expert name-set arithmetic ==")
        check_meta(args.layers, args.experts)
    if args.gpu:
        if not torch.cuda.is_available():
            sys.exit("--gpu needs CUDA")
        dev = "cuda"
        print(f"== GPU checks on {torch.cuda.get_device_name(0)} ==")
        check_repack_bit_identity(dev)
        check_numerics(dev, args.tokens)
        check_negatives(dev)

    failed = [n for n, ok in _results if not ok]
    print(f"\n{len(_results) - len(failed)}/{len(_results)} checks passed")
    if failed:
        print("FAILED: " + ", ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
