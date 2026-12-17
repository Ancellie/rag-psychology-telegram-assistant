"""
LLM backend selection.

get_llm(config) -> BaseLLM is the one place that knows how to turn config
into a concrete backend instance. Everything else in the project —
retriever, prompt builder, Telegram bot — imports only BaseLLM and calls
get_llm(config); it never imports LocalHFModel or GroqLLM directly.

Backend classes are imported lazily inside each branch so using a remote
API backend (e.g. Groq on macOS) never pulls in CUDA-only dependencies
such as bitsandbytes.
"""

import config
from .client import BaseLLM


def get_llm(cfg=config) -> BaseLLM:
    """Construct the BaseLLM implementation selected by config.LLM_PROVIDER."""
    provider = getattr(cfg, "LLM_PROVIDER", "huggingface").strip().lower()

    if provider == "huggingface":
        from .huggingface_llm import LocalHFModel
        from .quantization import build_quantization_config

        return LocalHFModel(
            model_name=cfg.HF_LLM_MODEL_NAME,
            device=cfg.HF_LLM_DEVICE,
            max_new_tokens=cfg.HF_LLM_MAX_NEW_TOKENS,
            temperature=cfg.HF_LLM_TEMPERATURE,
            do_sample=cfg.HF_LLM_DO_SAMPLE,
            torch_dtype=cfg.HF_LLM_TORCH_DTYPE,
            enable_thinking=cfg.HF_LLM_ENABLE_THINKING,
            quantization_config=build_quantization_config(cfg),
        )

    if provider == "groq":
        from .groq_llm import GroqLLM

        return GroqLLM(
            api_key=cfg.GROQ_API_KEY,
            model_name=cfg.GROQ_MODEL_NAME,
            max_tokens=cfg.GROQ_MAX_TOKENS,
            temperature=cfg.GROQ_TEMPERATURE,
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER: {provider!r}. "
        f"Supported providers: 'huggingface', 'groq'."
    )
