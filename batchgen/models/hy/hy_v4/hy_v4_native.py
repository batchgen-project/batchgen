"""HY4 boundary to the shared native weight publisher and reader."""

from batchgen.eventlog.process import native_log_level

from .weight_map import refuse_deferred_key


def load_core_engine(operation):
    try:
        from batchgen.runtime.native_loader import core_engine
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"HY4 {operation}: native module batchgen.core_engine is unavailable"
        ) from exc
    return core_engine


class NativeParameterServer:
    """Own the pybind object and expose the manager's four owner accessors."""

    def __init__(self, enable_hugetlbfs, enable_thp, allowed_numa_nodes=()):
        operation = "Parameter_Server construction for Init"
        native = load_core_engine(operation)
        try:
            constructor = native.Parameter_Server
        except AttributeError as exc:
            raise RuntimeError(
                f"HY4 {operation}: native module batchgen.core_engine has no Parameter_Server"
            ) from exc
        args = (native_log_level(), enable_hugetlbfs, enable_thp)
        if allowed_numa_nodes:
            args += (allowed_numa_nodes,)
        self._owner = constructor(*args)

    def Init(self, *args):
        try:
            self._owner.Init(*args)
        except BaseException:
            # The binding exposes destruction, with no explicit close method.
            self._owner = None
            raise

    def byte_size(self):
        return self._owner.byte_size()

    def get_skeleton_state_dict(self):
        return self._owner.get_skeleton_state_dict()

    def weights_memfd_fd(self):
        return self._owner.weights_memfd_fd()

    def tensor_meta_memfd_fd(self):
        return self._owner.tensor_meta_memfd_fd()


def initialize_engine(config, model_config, storage):
    native = load_core_engine("initializer.Init")
    engine = native.batchgen(config, model_config, storage)
    engine.Init()
    return engine


class PublishedWeights:
    """Borrow host tensor views from the attached worker storage."""

    def __init__(self, weights_storage, skeleton_state_dict, *, load_dfly: bool = False):
        self._weights_storage = weights_storage
        self.skeleton_state_dict = skeleton_state_dict
        self.load_dfly = load_dfly
        self.dfly_state_dict = (
            {name: tensor for name, tensor in skeleton_state_dict.items()
             if name.startswith("model.dfly_layers.")}
            if load_dfly else None
        )
        if load_dfly and not self.dfly_state_dict:
            raise ValueError("HY4 load_dfly requested but resident DFly weights are missing")

    def get_weights(self, key):
        refuse_deferred_key(key, load_dfly=self.load_dfly)
        if self.load_dfly and key in ("dfly", "dfly_drafter", "model.dfly_layers"):
            return self.dfly_state_dict.copy()
        try:
            return self._weights_storage.get_tensor(key)
        except RuntimeError as exc:
            if str(exc) != "Module key not found in storage.":
                raise
            raise KeyError(f"HY4 parameter server has no module key {key!r}") from exc

    def free_weights_buffer_async(self, key):
        """Host views borrow worker storage and require no per-module release."""
        refuse_deferred_key(key, load_dfly=self.load_dfly)
