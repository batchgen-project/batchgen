import logging
from typing import Tuple

import torch
import triton

from batchgen_kernels.triton.act_quant_1d import act_quant_kernel


def act_quant(x: torch.Tensor, block_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
	"""
	Quantizes the input tensor `x` using block-wise quantization.

	Args:
		x (torch.Tensor): The input tensor to be quantized. Must be contiguous and its last dimension size must be divisible by `block_size`.
		block_size (int, optional): The size of the blocks to be used for quantization. Default is 128.

	Returns:
		Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
			- The quantized tensor with dtype `torch.float8_e4m3fn`.
			- A tensor of scaling factors with dtype `torch.float32`.
	"""
	assert x.is_contiguous(), 'Input tensor must be contiguous'
	assert x.size(-1) % block_size == 0, f'Last dimension size must be divisible by block_size (block_size={block_size})'
	y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
	s = x.new_empty(*x.size()[:-1], x.size(-1) // block_size, dtype=torch.float32)
	grid = lambda meta: (triton.cdiv(x.numel(), meta['BLOCK_SIZE']), )
	act_quant_kernel[grid](x, y, s, BLOCK_SIZE=block_size)
	return y, s


if __name__ == "__main__":
	logging.basicConfig(level=logging.INFO)
	logger = logging.getLogger(__name__)

	device = torch.device('cuda:0')
	dtype = torch.bfloat16
	weight_dtype = torch.float8_e4m3fn
	activation_dtype = torch.float8_e4m3fn
	scale_dtype = torch.float32
	block_size = 128

	bsz = 384
	dim = 7168

	x = torch.randn(bsz, dim, dtype=dtype, device=device)
	x_warm_up = torch.randn(bsz, dim, dtype=dtype, device=device)

	#warm-up
	for _ in range(10):
		__ = act_quant(x_warm_up, block_size=block_size)

	torch.cuda.synchronize(device=device)

	start = torch.cuda.Event(enable_timing=True)
	end = torch.cuda.Event(enable_timing=True)
	start.record()
	quantized_x, scale = act_quant(x, block_size=block_size)
	end.record()
	torch.cuda.synchronize(device=device)
	logger.info(f"act_quant took {start.elapsed_time(end)} ms")