"""Shared torch initialization, position-ID, and GPU memory cleanup utilities."""

import gc
import torch
# import pynvml
import logging
import functools
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable

MODULE_CONTRACT = {
    "purpose": "Provide shared torch initialization context, GPU memory reporting, and model memory cleanup helpers.",
    "state_lifetime": "process",
    "owned_mutable_state": ("_preserve_module_shapes",),
    "allowed_collaborators": (),
}


_preserve_module_shapes = ContextVar("preserve_module_shapes", default=False)


@contextmanager
def preserve_module_shapes():
	"""Build owned parameters or metadata without host-weight placeholders.

	The server's initializer patch remains installed. This construction scope
	is local to the current context, nests safely, and restores on exceptions.
	Checkpoint consumers still load every parameter before using the module.
	"""
	token = _preserve_module_shapes.set(True)
	try:
		yield
	finally:
		_preserve_module_shapes.reset(token)


# def get_gpu_memory_usage(device:int):
#     pynvml.nvmlInit()
#     handle = pynvml.nvmlDeviceGetHandleByIndex(device)
#     mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
#     pynvml.nvmlShutdown()
#     # return {
#     #     "total": mem_info.total / 1024**3,
#     #     "used": mem_info.used / 1024**3,
#     #     "free": mem_info.free / 1024**3,
#     #     "usage": mem_info.used / mem_info.total * 100
#     # }
#     return mem_info.total / 1024**3, mem_info.used / 1024**3, mem_info.free / 1024**3, mem_info.used / mem_info.total * 100


# def get_gpu_memory_usage():
#     pynvml.nvmlInit()
    
#     # Get number of GPUs
#     # device_count = pynvml.nvmlDeviceGetCount()
    
#     # for i in range(device_count):
#     for i in range(1):
#         handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        
#         # Get memory info
#         mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)

#         logging.info(f"GPU {i}:")
#         logging.info(f"  Total memory: {mem_info.total / 1024**3:.2f} GB")
#         logging.info(f"  Used memory: {mem_info.used / 1024**3:.2f} GB")
#         logging.info(f"  Free memory: {mem_info.free / 1024**3:.2f} GB")
#         logging.info(f"  Usage: {mem_info.used / mem_info.total * 100:.1f}%")

#         # Get additional info
#         name = pynvml.nvmlDeviceGetName(handle).decode('utf-8')
#         logging.info(f"  Device: {name}")

#     pynvml.nvmlShutdown()

def config_torch_module_initializer():
	def do_nothing_decorator(orig_func: Callable) -> Callable:
		@functools.wraps(orig_func)
		def do_nothing(*args, **kwargs):
			pass

		return do_nothing

	def param_init_decorator(orig_param_init: Callable) -> Callable:
		@functools.wraps(orig_param_init)
		def archer_param_init(cls, *args, **kwargs):
			orig_param_init(cls, *args, **kwargs)
			if _preserve_module_shapes.get():
				return

			for name, param in cls.named_parameters(recurse=False):
				param.data = torch.zeros(
					1, dtype=torch.bfloat16, device=param.device
				)

			# for name, buf in cls.named_buffers(recurse=False):
			# 	buf.data = torch.zeros(1, dtype=torch.bfloat16, device=buf.device)

		return archer_param_init

	# for all the modules in torch.nn, add post_init method
	# assert False, torch.nn.modules.__dict__
	for name, module in torch.nn.modules.__dict__.items():
		if not isinstance(module, type):
			continue
		if not issubclass(module, torch.nn.modules.module.Module):
			continue
		if name in [
			"Module",
			"Sequential",
			"ModuleDict",
			"ModuleList",
			"ParameterList",
			"ParameterDict",
		]:
			continue
		module._old_init = module.__init__
		module.__init__ = param_init_decorator(module.__init__)

		if hasattr(module, "reset_parameters"):
			module._old_reset_parameters = module.reset_parameters
			module.reset_parameters = do_nothing_decorator(
				module.reset_parameters
			)
	
def torch_gpu_mem_usage(rank):
	"""
		Return current GPU memory used by Torch in GB.
	"""
	if not torch.cuda.is_available():
		return 0.0

	mem = torch.cuda.memory_allocated(device=rank) / (1024 ** 3)
	return mem

def create_position_ids_from_attention_mask(
	attention_mask: torch.Tensor,
) -> torch.Tensor:
	"""
	attention_mask: shape [batch_size, seq_len], with values in {0, 1}.
	Returns position_ids: same shape, where
	  - tokens with attention_mask=0 get position_id=1
	  - tokens with attention_mask=1 get a cumsum starting at 0
	"""
	# Cumulative sum along the sequence dimension
	cumsum = attention_mask.cumsum(dim=-1)
	# Shift by -1 and clamp at 0 so first 1-based token starts at 0
	position_ids = torch.clamp(cumsum - 1, min=0)
	# Zero out positions where mask=0, then replace those with 1
	position_ids = position_ids * attention_mask
	position_ids = position_ids + (attention_mask.eq(0) * (-1))
	return position_ids


def deep_free_model_memory(model, device=None):
	"""Release model memory without CPU transfer overhead.

	Previous implementation moved model to CPU before deletion, causing
	unnecessary PCIe traffic for large models. This minimal approach:
	1. Synchronizes CUDA to ensure pending ops complete
	2. Deletes model reference directly
	3. Releases memory back to CUDA allocator

	Args:
		model: PyTorch model to free
		device: Optional CUDA device for synchronization
	"""
	if model is None:
		return None

	# Ensure all GPU operations complete before deletion
	if torch.cuda.is_available():
		if device is not None:
			torch.cuda.synchronize(device)
		else:
			torch.cuda.synchronize()

	# Delete model directly without CPU transfer
	del model

	# Release memory
	if torch.cuda.is_available():
		torch.cuda.empty_cache()
	gc.collect()
	if torch.cuda.is_available():
		torch.cuda.empty_cache()

	return None
