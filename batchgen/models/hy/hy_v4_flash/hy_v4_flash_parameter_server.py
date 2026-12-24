"""Own the node's shared host text weights and publish them to worker processes."""
from pathlib import Path
from threading import Lock
from uuid import uuid4

from ..hy_v4.hy_v4_native import NativeParameterServer
from .config import load_serving_config
from .hy_v4_flash_publication import build_publication_manifest


class HyV4FlashParameterServer:
    def __init__(self, model_name, cache_dir, converted_ckpt_dir, enable_hugetlbfs,
                 enable_thp, debug_num_layers=None,
                 allowed_numa_nodes=()):
        if debug_num_layers is not None:
            raise ValueError("hy_v4_flash requires the complete released layer schedule")
        self.cache_dir = Path(cache_dir)
        self.converted_ckpt_dir = Path(converted_ckpt_dir or self.cache_dir / "converted_ckpt")
        self.config = load_serving_config(self.cache_dir)
        expected = {"tencent/hy4-flash": "bf16", "tencent/hy4-flash-fp8": "fp8"}
        if expected.get(model_name.lower(), self.config.quantization) != self.config.quantization:
            raise ValueError(f"{model_name}: checkpoint precision is {self.config.quantization}")
        self.enable_hugetlbfs = enable_hugetlbfs
        self.enable_thp = enable_thp
        self.allowed_numa_nodes = allowed_numa_nodes
        self.parameter_server = None
        self._lock = Lock()

    def Init(self):
        with self._lock:
            if self.parameter_server is None:
                manifest = build_publication_manifest(self.cache_dir, self.config)
                manifest.validate_converted(self.converted_ckpt_dir)
                owner = NativeParameterServer(self.enable_hugetlbfs, self.enable_thp, self.allowed_numa_nodes)
                labels = (f"/shm_{uuid4()}", f"/shm_{uuid4()}")
                owner.Init(*labels, manifest.reservation_bytes, str(self.converted_ckpt_dir),
                           manifest.name_map, [s.json_name for s in manifest.shards], [])
                self._labels = labels
                self.parameter_server = owner
            return self._labels
