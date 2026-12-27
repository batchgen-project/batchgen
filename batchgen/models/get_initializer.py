from batchgen.config.config import HostPagedKVConfig
from batchgen.models.hy import FLASH_MODEL_NAMES
from batchgen.models.model_identifiers import is_deepseek_v41_flash

KIMI_K25_BACKEND_NAME_PATTERNS = (
	"moonshotai/kimi-k2.5",
	"moonshotai/kimi-k2.6",
	"kimi-k2.5",
	"kimi_k2.5",
	"kimi-k25",
	"kimi_k25",
	"kimi-k2.6",
	"kimi_k2.6",
	"kimi-k26",
	"kimi_k26",
)


def _is_kimi_k25_backend_model(model_name: str) -> bool:
	model_lower = model_name.strip().lower()
	return any(pattern in model_lower for pattern in KIMI_K25_BACKEND_NAME_PATTERNS)

def _primary_kv_initializer(model_name: str):
	if "kimi-linear" in model_name or "kimi-k3" in model_name:
		from batchgen.models.moonshotai.kimi_linear.kimi_initializer import (
			KimiLinearInitializer,
		)
		return KimiLinearInitializer
	return None


def resolve_primary_kv_layout(
	model_name: str, kv_dtype: str | None
) -> HostPagedKVConfig | None:
	"""Resolve a registered primary KV layout before allocating the host region."""
	model_lower = model_name.lower()
	initializer = _primary_kv_initializer(model_lower)
	if initializer is None:
		return None
	return initializer.resolve_primary_kv_layout(model_name, kv_dtype)


def get_initializer(model_name:str):
	model_lower = model_name.lower()
	if is_deepseek_v41_flash(model_name):
		from batchgen.models.deepseek.deepseekv41_flash.deepseekv41_flash_initializer import (
			DeepSeekV41FlashInitializer,
		)
		return DeepSeekV41FlashInitializer
	if "minimax" in model_lower or "minimax-m2.5" in model_lower:
		from batchgen.models.minimax.minimax_m25.minimax_m25_initializer import (
			MiniMaxM25Initializer,
		)
		return MiniMaxM25Initializer
	elif (initializer := _primary_kv_initializer(model_lower)) is not None:
		return initializer
	elif _is_kimi_k25_backend_model(model_name):
		from batchgen.models.moonshotai.kimi_k25.kimi_initializer import (
			KimiK25Initializer,
		)
		return KimiK25Initializer
	elif "deepseek-v4" in model_lower:
		from batchgen.models.deepseek.deepseekv4_flash.deepseekv4_flash_initializer import (
			DeepSeekV4FlashInitializer,
		)
		return DeepSeekV4FlashInitializer
	elif model_lower in [
		"deepseek-ai/deepseek-r1",
		"deepseek-ai/deepseek-v3",
	]:
		from batchgen.models.deepseek.deepseekv3.deepseekv3_initializer import (
			DeepseekV3Initializer,
		)
		return DeepseekV3Initializer
	elif "gpt-oss-120b" in model_lower:
		from batchgen.models.openai.gpt_oss_120b.gpt_oss_initializer import (
			GptOssInitializer,
		)
		return GptOssInitializer
	elif "glm-5" in model_lower:
		from batchgen.models.glm.glm5.glm5_initializer import GLM5Initializer
		return GLM5Initializer
	elif model_lower in [
		"tencent/hy4",
		"tencent/hy4-fp8",
		"hy4-a49b",
	]:
		# Exact names only: a bare "hy4" substring would also match
		# hy4-flash, which is a different architecture (own package).
		from batchgen.models.hy.hy_v4.hy_v4_initializer import HyV4Initializer
		return HyV4Initializer
	elif model_lower in FLASH_MODEL_NAMES:
		from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import (
			HyV4FlashInitializer,
		)
		return HyV4FlashInitializer
	else:
		raise ValueError(f"Unsupported model name: {model_name}")
