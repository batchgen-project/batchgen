"""SM100 FP8 K-major/BF16-output layout keys for DeepGEMM prewarming.

Port of sgl-project/DeepGEMM v0.1.5.post3, heuristics/sm100.hpp. For a fixed
N, K and SM count, storage/pipeline parameters are functions of this layout.
Normal M is dynamic: only ceil(M / block_m) and the 32/64 thresholds affect
selection. All block_m candidates are multiples of 16. Grouped kernels have
one fixed layout, independent of expected M (unlike Hopper).
"""
from dataclasses import dataclass
from functools import lru_cache


def _ceil(a, b):
    return (a + b - 1) // b


@dataclass(frozen=True)
class Config:
    swap_ab: int
    block_m: int
    block_n: int
    cluster_m: int
    cluster_n: int

    def kernel_key(self):
        return (self.swap_ab, self.block_m, self.block_n, self.cluster_m, self.cluster_n)


def _better(a, b):
    # Preserve the upstream comparator's first-wins tie order.
    aw, au, ac = a
    bw, bu, bc = b
    if (aw == 1 or bw == 1) and aw != bw:
        return aw < bw
    if ac.cluster_m * ac.cluster_n != bc.cluster_m * bc.cluster_n:
        return ac.cluster_m * ac.cluster_n > bc.cluster_m * bc.cluster_n
    if aw != bw:
        return aw < bw
    if au != bu:
        return au > bu
    if ac.block_m + ac.block_n != bc.block_m + bc.block_n:
        return ac.block_m + ac.block_n < bc.block_m + bc.block_n
    return ac.block_m * ac.block_n < bc.block_m * bc.block_n


@lru_cache(maxsize=None)
def best_config(m, n, k, *, num_sms):
    if min(m, n, k, num_sms) <= 0 or num_sms % 2:
        raise ValueError("SM100 prewarm requires positive dimensions and an even SM count")
    best = None
    for swap in (0, 1):
        ms = range(16, 257, 16) if swap else (32 if m <= 32 else 64 if m <= 64 else 128,)
        ns = (128,) if swap else (16, *range(32, (128 if k <= 256 else 256) + 1, 32))
        for cm in (1, 2):
            if swap and cm > 1:
                continue
            for cn in (1, 2):
                if cm * cn > 2 or (not swap and cn > 1) or num_sms % (cm * cn):
                    continue
                for bm in ms:
                    if (bm // cn) % 8 or _ceil(m, bm) % cm:
                        continue
                    for bn in ns:
                        if (bn // cm) % 8 or _ceil(n, bn) % cn:
                            continue
                        sf_m, sf_n = _ceil(bm,128)*128, _ceil(bn,128)*128
                        if 2 * (bm if swap else bn) + sf_m // 32 + sf_n // 32 > 512:
                            continue
                        cfg = Config(swap,bm,bn,cm,cn)
                        blocks = _ceil(m,bm) * _ceil(n,bn)
                        info = (_ceil(blocks,num_sms), blocks % num_sms or num_sms, cfg)
                        if best is None or _better(info,best):
                            best = info
    if best is None:
        raise ValueError("no SM100 FP8 layout candidates")
    return best[2]


@lru_cache(maxsize=None)
def normal_representative_ms(n, k, max_rows, num_sms):
    representatives = {}
    for rows in range(1,max_rows+1,16):
        key = best_config(rows,n,k,num_sms=num_sms).kernel_key()
        representatives.setdefault(key,rows)
    return tuple(representatives.values())
