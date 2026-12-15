"""One-dimensional activation quantization for the standalone comparison."""

import triton
import triton.language as tl


@triton.jit
def act_quant_kernel(x_ptr, y_ptr, s_ptr, BLOCK_SIZE: tl.constexpr):
	"""
	Quantizes the input tensor `x_ptr` and stores the result in `y_ptr` and the scaling factor in `s_ptr`.

	Args:
		x_ptr (triton.Pointer): Pointer to the input tensor.
		y_ptr (triton.Pointer): Pointer to the output tensor where quantized values will be stored.
		s_ptr (triton.Pointer): Pointer to the output tensor where scaling factors will be stored.
		BLOCK_SIZE (tl.constexpr): The size of the block to be processed by each program instance.

	Returns:
		None
	"""
	pid = tl.program_id(axis=0)
	offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
	x = tl.load(x_ptr + offs).to(tl.float32)
	s = tl.max(tl.abs(x)) / 448.
	y = x / s
	y = y.to(y_ptr.dtype.element_ty)
	tl.store(y_ptr + offs, y)
	tl.store(s_ptr + pid, s)
