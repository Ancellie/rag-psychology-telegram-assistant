"""
GroqLLM: remote Groq API backend for the LLM layer.

Responsibility: turn a BuiltPrompt into an Answer using Groq's Chat Completions
API. Conforms to BaseLLM so the rest of the pipeline (PromptBuilder,
RAGPipeline, TelegramBot) works identically whether running a local Hugging Face
model or Groq over HTTPS.
"""

import time

from groq import Groq

from ..debug import debug_generation
from ..prompt.models import BuiltPrompt
from .client import BaseLLM
from .models import Answer


class GroqLLM(BaseLLM):
    """Wraps the Groq Chat Completions client as a BaseLLM."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        max_tokens: int = 2000,
        temperature: float = 0.3,
    ):
        if not api_key or not api_key.strip():
            raise ValueError(
                "GROQ_API_KEY is missing or empty. Set it in .env / config.py "
                "before using LLM_PROVIDER='groq'."
            )
        if not model_name or not model_name.strip():
            raise ValueError(
                "GROQ_MODEL_NAME is missing or empty. Set it in .env / config.py "
                "before using LLM_PROVIDER='groq'."
            )

        self.model_name = model_name.strip()
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = Groq(api_key=api_key.strip())

    def generate(self, prompt: BuiltPrompt) -> Answer:
        """
        Send BuiltPrompt messages to Groq Chat Completions and return an Answer.

        Raises RuntimeError on API or network failures, matching LocalHFModel's
        exception contract.
        """
        messages = [
            {"role": "system", "content": prompt.system},
            {
                "role": "user",
                "content": f"Context:\n{prompt.context}\n\nQuestion: {prompt.user}",
            },
        ]

        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        except Exception as e:
            raise RuntimeError(
                f"GroqLLM generation failed (model={self.model_name}): {e}"
            ) from e
        latency = time.perf_counter() - start

        raw_text = response.choices[0].message.content or ""
        text = raw_text.strip()

        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None

        answer = Answer(
            text=text,
            chunks_used=prompt.chunks_used,
            truncated=prompt.truncated,
            model_name=f"groq:{self.model_name}",
            latency_seconds=latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

        debug_generation(answer, raw_text=raw_text)

        return answer
