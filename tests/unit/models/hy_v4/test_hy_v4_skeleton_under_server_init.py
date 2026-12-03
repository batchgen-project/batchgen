"""The publication skeleton keeps true shapes under the server's init patch.

Inside the server process, config_torch_module_initializer replaces every
torch.nn parameter with a zeros(1) placeholder; the manifest skeleton must
suspend that patch (and restore it afterwards) or every shape check explodes
with 'expected (1,)'.
"""

import torch

from batchgen.utils import config_torch_module_initializer
from batchgen.models.hy.hy_v4.hy_v4_parameter_server import _build_skeleton

from .test_hy_v4_native_publication import checkpoint, tiny_publication  # noqa: F401


def _restore_torch_init():
    for module in list(torch.nn.modules.__dict__.values()):
        if (
            isinstance(module, type)
            and issubclass(module, torch.nn.Module)
            and hasattr(module.__init__, "__wrapped__")
        ):
            module.__init__ = module.__init__.__wrapped__


def test_skeleton_shapes_survive_server_module_initializer(tiny_publication):
    _, config, _ = tiny_publication
    config_torch_module_initializer()
    try:
        # The patch is active: a plain module collapses to placeholders.
        assert tuple(torch.nn.Linear(4, 4).weight.shape) == (1,)
        skeleton = _build_skeleton(config)
        params = dict(skeleton.named_parameters())
        embed = params["model.embed_tokens.weight"]
        assert tuple(embed.shape) == (config.vocab_size, config.hidden_size)
        # The guard restored the patch afterwards.
        assert tuple(torch.nn.Linear(4, 4).weight.shape) == (1,)
    finally:
        _restore_torch_init()
    # Sanity: the restore in this test brought real init back for later tests.
    assert tuple(torch.nn.Linear(4, 4).weight.shape) == (4, 4)
