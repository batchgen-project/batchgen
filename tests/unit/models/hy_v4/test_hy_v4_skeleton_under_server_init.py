"""The publication skeleton keeps true shapes under the server's init patch.

Inside the server process, config_torch_module_initializer replaces every
torch.nn parameter with a zeros(1) placeholder (and no-ops reset_parameters);
the manifest skeleton must suspend that patch or every shape check explodes
with 'expected (1,)'. The patch mutates torch.nn classes process-wide and is
not fully reversible, so this test applies it in a SUBPROCESS and asserts the
child's observations.
"""

import json
import subprocess
import sys

from .test_hy_v4_native_publication import checkpoint, tiny_publication  # noqa: F401

_CHILD = r"""
import json, sys
import torch
from batchgen.utils import config_torch_module_initializer
from batchgen.models.hy.hy_v4.config import load_checkpoint_config
from batchgen.models.hy.hy_v4.hy_v4_parameter_server import _build_skeleton
from pathlib import Path

config = load_checkpoint_config(Path(sys.argv[1]))
config_torch_module_initializer()
placeholder = tuple(torch.nn.Linear(4, 4).weight.shape)
skeleton = _build_skeleton(config)
embed = tuple(dict(skeleton.named_parameters())["model.embed_tokens.weight"].shape)
after = tuple(torch.nn.Linear(4, 4).weight.shape)
print(json.dumps({
    "placeholder": placeholder,
    "embed": embed,
    "patch_restored_after_build": after,
    "vocab": config.vocab_size,
    "hidden": config.hidden_size,
}))
"""


def test_skeleton_shapes_survive_server_module_initializer(tiny_publication):
    directory, config, _ = tiny_publication
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, str(directory)],
        capture_output=True, text=True, timeout=600,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    # The patch was really active in the child...
    assert tuple(got["placeholder"]) == (1,)
    # ...the skeleton still carried true shapes...
    assert tuple(got["embed"]) == (got["vocab"], got["hidden"])
    # ...and the guard put the patch back afterwards.
    assert tuple(got["patch_restored_after_build"]) == (1,)
