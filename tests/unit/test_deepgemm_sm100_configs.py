"""CPU metadata checks against the pinned upstream C++ SM100 selector.

The fixture records get_best_config<SM100ArchSpec> from sgl-project/DeepGEMM
v0.1.5.post3 for K-major FP8 inputs, BF16 output and default heuristics.
"""
import json
from pathlib import Path

import pytest

from batchgen_kernels import deepgemm_sm100_configs as configs

CASES = json.loads(Path(__file__).with_name('sm100_config_oracle.json').read_text())


@pytest.mark.parametrize('m,n,k,sms,expected',CASES)
def test_sm100_layout_matches_upstream_cpp(m,n,k,sms,expected):
    assert configs.best_config(m,n,k,num_sms=sms).kernel_key()==tuple(expected)


@pytest.mark.parametrize('n,k',[(128,6144),(576,6144),(4096,2048),(20480,2048)])
def test_representatives_cover_every_reachable_layout(n,k):
    reps=configs.normal_representative_ms(n,k,4097,148)
    represented={configs.best_config(m,n,k,num_sms=148).kernel_key() for m in reps}
    actual={configs.best_config(m,n,k,num_sms=148).kernel_key() for m in range(1,4098)}
    assert represented==actual
    assert len(reps)==len(represented)


def test_sm100_rejects_invalid_device_geometry():
    with pytest.raises(ValueError,match='even SM count'):
        configs.best_config(1,128,128,num_sms=147)
