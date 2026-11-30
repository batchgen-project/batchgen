"""HY4 A49B initializer for the local text checkpoint and meta graph."""

import json
from pathlib import Path

from batchgen.config.config import ModelConfig

from .config import HyV4Config
from .hy_v4_parameter_server import HyV4ParameterServer


def _load_config(checkpoint_path: Path) -> HyV4Config:
    config_path = checkpoint_path / "config.json"
    with config_path.open(encoding="utf-8") as stream:
        hf_config = json.load(stream)
    if not isinstance(hf_config, dict):
        raise ValueError(f"HyV4Initializer: expected a JSON object in {config_path}")
    model_type = hf_config.get("model_type")
    if model_type not in ("hy_v4_vl", "hy_v4"):
        raise ValueError(f"HyV4Initializer: unsupported model_type={model_type!r} in {config_path}")
    if "text_config" in hf_config:
        text_config = hf_config["text_config"]
        if not isinstance(text_config, dict) or text_config.get("model_type") != "hy_v4":
            raise ValueError(f"HyV4Initializer: expected text_config.model_type='hy_v4' in {config_path}")
    return HyV4Config.from_hf(hf_config)


class HyV4Initializer:
    """Resolve the checkpoint and expose the draft's host-side engine inputs."""

    def __init__(self, input_arguments):
        checkpoint_dir = getattr(input_arguments, "cache_dir", None)
        if not checkpoint_dir:
            raise NotImplementedError(
                "HyV4Initializer.__init__ requires a local checkpoint directory "
                "in cache_dir. Refusing by name."
            )
        self.checkpoint_path = Path(checkpoint_dir)
        if not self.checkpoint_path.is_dir():
            raise FileNotFoundError(f"HY4 checkpoint directory does not exist: {self.checkpoint_path}")
        if getattr(input_arguments, "debug_num_layers", None) is not None:
            raise NotImplementedError("HyV4Initializer.__init__: debug_num_layers is not implemented")

        self.model_name = input_arguments.huggingface_ckpt_name
        self.loaded_model_config = _load_config(self.checkpoint_path)
        self.loaded_model_config._name_or_path = self.model_name
        # The host server validates the config and constructs the meta graph
        # before resolving checkpoint names and shapes against it.
        self.parameter_server = HyV4ParameterServer(self.checkpoint_path, self.loaded_model_config)
        self.skeleton = self.parameter_server.skeleton
        self.skeleton_state_dict = self.parameter_server.skeleton_state_dict
        self.model_config = self._parse_model_config()

    def _parse_model_config(self):
        rich = self.loaded_model_config
        model_config = ModelConfig()
        model_config.model_type = rich.model_type
        model_config.num_hidden_layers = rich.num_hidden_layers
        model_config.num_local_experts = rich.num_local_experts
        model_config.num_attention_heads = rich.num_attention_heads
        model_config.num_key_value_heads = rich.num_key_value_heads
        model_config.hidden_size = rich.hidden_size
        model_config.intermediate_size = rich.intermediate_size
        model_config.head_dim = rich.qk_head_dim
        model_config.compressed_kv_dim = rich.compressed_kv_dim
        model_config.first_k_dense_replace = rich.first_k_dense_replace
        return model_config

    @property
    def planner(self):
        raise NotImplementedError("HyV4Initializer.planner: phase planning is not implemented")

    def get_server_layout(self):
        raise NotImplementedError("HyV4Initializer.get_server_layout: phase layout is not implemented")

    @property
    def engine_config(self):
        return self._default_engine_config()

    def _default_engine_config(self):
        raise NotImplementedError(
            "HyV4Initializer._default_engine_config: engine_config projection is not implemented"
        )

    def get_cuda_graph_adapter(self):
        raise NotImplementedError(
            "HyV4Initializer.get_cuda_graph_adapter: CUDA graph capture and replay are not implemented"
        )

    def Init(self, weights_storage):
        raise NotImplementedError(
            "HyV4Initializer.Init: device weight leases, host KV lifecycle, sparse attention, "
            "iHC serving and grouped expert execution are not implemented"
        )
