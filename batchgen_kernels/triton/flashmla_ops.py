"""Weight dequantization, KV writes and query projection for FlashMLA."""

import triton
import triton.language as tl


@triton.jit
def weight_dequant_kernel(x_ptr, s_ptr, y_ptr, M, N,
						  stride_sm, stride_sn,  # <--- Add these arguments
						  BLOCK_SIZE: tl.constexpr):
	pid_m = tl.program_id(axis=0)
	pid_n = tl.program_id(axis=1)

	# 1. Calculate offsets for X (Weights)
	offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
	offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
	offs = offs_m[:, None] * N + offs_n[None, :]
	mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

	# 2. Load X
	x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)

	# 3. Load S (Scales) using explicit strides
	# We assume s is shape (Ceil(M/B), Ceil(N/B))
	# No mask needed here IF s is sized to match the grid (using cdiv).
	# If s is sized using floor div, you are missing data for the edges.
	s_offset = pid_m * stride_sm + pid_n * stride_sn
	s = tl.load(s_ptr + s_offset)

	# 4. Compute and Store
	y = x * s
	tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def quantize_and_scatter_kernel(
	input_bf16_ptr,           # [bsz, 1, total_dim] - input
	output_fp8_ptr,           # [bsz, max_seq_len, total_dim] - output
	scale_ptr,                # [bsz, max_seq_len, num_blocks] - output
	position_ids_ptr,         # [bsz, 1]
	bsz,
	max_seq_len,
	total_dim,
	quant_block_size: tl.constexpr,
	BLOCK_SIZE: tl.constexpr,
):
	"""
	Quantize bf16 input to fp8 and write directly to target position in cache.
	Eliminates fancy indexing overhead.
	"""
	batch_idx = tl.program_id(0)
	quant_block_idx = tl.program_id(1)

	# Constants
	FP8_SAFE_MAX: tl.constexpr = 440.0
	FP8_E4M3_MIN_NORMAL: tl.constexpr = 1.52587890625e-05
	EPSILON: tl.constexpr = 1e-12

	pos_id = tl.load(position_ids_ptr + batch_idx)

	# Input offset: [bsz, 1, total_dim] with seq_dim=1
	input_offset = batch_idx * total_dim

	# Output offset: [bsz, max_seq_len, total_dim]
	output_offset = batch_idx * max_seq_len * total_dim + pos_id * total_dim

	# This quantization block's range
	block_start = quant_block_idx * quant_block_size
	block_end = tl.minimum(block_start + quant_block_size, total_dim)

	# Find amax for this block
	amax = 0.0
	for i in range(block_start, block_end, BLOCK_SIZE):
		offsets = i + tl.arange(0, BLOCK_SIZE)
		mask = (offsets >= block_start) & (offsets < block_end)

		data = tl.load(input_bf16_ptr + input_offset + offsets, mask=mask, other=0.0)
		data_fp32 = data.to(tl.float32)
		amax = tl.maximum(amax, tl.max(tl.abs(data_fp32)))

	# Compute scale
	amax = tl.maximum(amax, FP8_E4M3_MIN_NORMAL)
	scale = tl.maximum(amax / FP8_SAFE_MAX, EPSILON)

	# Store scale
	num_blocks = (total_dim + quant_block_size - 1) // quant_block_size
	scale_offset = batch_idx * max_seq_len * num_blocks + pos_id * num_blocks + quant_block_idx
	tl.store(scale_ptr + scale_offset, scale)

	# Quantize and store
	for i in range(block_start, block_end, BLOCK_SIZE):
		offsets = i + tl.arange(0, BLOCK_SIZE)
		mask = (offsets >= block_start) & (offsets < block_end)

		data = tl.load(input_bf16_ptr + input_offset + offsets, mask=mask, other=0.0)
		data_fp32 = data.to(tl.float32)

		# Quantize
		data_scaled = data_fp32 / scale
		data_scaled = tl.minimum(data_scaled, FP8_SAFE_MAX)
		data_scaled = tl.maximum(data_scaled, -FP8_SAFE_MAX)
		data_fp8 = data_scaled.to(tl.float8e4nv)

		# Write directly to target position
		tl.store(output_fp8_ptr + output_offset + offsets, data_fp8, mask=mask)


@triton.jit
def fused_query_kernel(
	# Input pointers
	q_ptr,
	kv_b_proj_ptr,
	# Output pointer (in-place modification of q)
	output_ptr,
	# Dimensions
	bsz,
	q_len,
	num_heads,
	qk_nope_head_dim,
	qk_rope_head_dim,
	kv_lora_rank,
	# Strides
	q_stride_b, q_stride_s, q_stride_h, q_stride_d,
	kv_b_stride_h, kv_b_stride_d, kv_b_stride_r,
	out_stride_b, out_stride_s, out_stride_h, out_stride_d,
	# Block sizes
	BLOCK_SIZE_S: tl.constexpr,
):
	# Get program IDs for batch, sequence, head
	pid_b = tl.program_id(0)
	pid_s = tl.program_id(1)
	pid_h = tl.program_id(2)

	# Early exit if out of bounds
	if pid_b >= bsz or pid_h >= num_heads:
		return

	# Calculate sequence indices for this block
	seq_start = pid_s * BLOCK_SIZE_S

	# Base pointers for this batch and head
	q_base = q_ptr + pid_b * q_stride_b + pid_h * q_stride_h
	kv_b_base = kv_b_proj_ptr + pid_h * kv_b_stride_h
	out_base = output_ptr + pid_b * out_stride_b + pid_h * out_stride_h

	# Process each sequence position in the block
	for s_idx in range(BLOCK_SIZE_S):
		actual_seq = seq_start + s_idx
		# Use conditional execution instead of break
		if actual_seq < q_len:
			# Calculate pointers for this sequence position
			q_seq_base = q_base + actual_seq * q_stride_s
			out_seq_base = out_base + actual_seq * out_stride_s

			# Load q_nope part (first qk_nope_head_dim elements)
			q_nope = tl.load(q_seq_base + tl.arange(0, qk_nope_head_dim) * q_stride_d,
						   mask=tl.arange(0, qk_nope_head_dim) < qk_nope_head_dim)

			# Compute einsum: kv_b_proj @ q_nope for each lora rank
			# Store results in the first kv_lora_rank positions (overwriting q_nope)
			for r in range(kv_lora_rank):
				# Load the r-th column of kv_b_proj for this head
				kv_col = tl.load(kv_b_base + tl.arange(0, qk_nope_head_dim) * kv_b_stride_d + r * kv_b_stride_r,
							   mask=tl.arange(0, qk_nope_head_dim) < qk_nope_head_dim)

				# Compute dot product and store in-place
				dot_result = tl.sum(kv_col * q_nope)
				tl.store(out_seq_base + r * out_stride_d, dot_result)

			# q_pe part remains untouched at positions [kv_lora_rank:]
