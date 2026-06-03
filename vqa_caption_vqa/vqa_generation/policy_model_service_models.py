"""
Lightweight vLLM model wrapper used by InfoMax data-synthesis scripts.

Usage:
    mp = Model_policy(llm_name="Qwen/Qwen2.5-32B-Instruct", parallel_size=4)
    outputs = mp.llm.generate(prompts, sampling_params)

`llm_name` accepts either:
    * a Hugging Face repo id (e.g. ``"Qwen/Qwen2.5-32B-Instruct"``),
    * a local model directory,
    * one of the short aliases in ``MODEL_ALIASES`` below.

To use a model not listed here, simply pass its full HF repo id or local path.
"""

import os

from vllm import LLM


# Convenience short-name -> HF repo id mapping for models referenced in the
# InfoMax experiments. Extend this dict (or pass a full path) for new models.
MODEL_ALIASES = {
    "Qwen2.5-32B-Instruct": "Qwen/Qwen2.5-32B-Instruct",
    "Qwen2.5-VL-32B-Instruct": "Qwen/Qwen2.5-VL-32B-Instruct",
    "Qwen2.5-7B-Instruct": "Qwen/Qwen2.5-7B-Instruct",
    "Qwen2.5-14B-Instruct": "Qwen/Qwen2.5-14B-Instruct",
    "Qwen2.5-72B-Instruct": "Qwen/Qwen2.5-72B-Instruct",
    "Qwen3-32B": "Qwen/Qwen3-32B",
    "Qwen3-30B-A3B-Instruct-2507": "Qwen/Qwen3-30B-A3B-Instruct-2507",
}


def resolve_model(llm_name: str) -> str:
    """Resolve a short alias / HF id / local path to something vLLM can load."""
    if llm_name in MODEL_ALIASES:
        return MODEL_ALIASES[llm_name]
    # Already a HF repo id (org/name) or an existing local path.
    if "/" in llm_name or os.path.exists(llm_name):
        return llm_name
    raise ValueError(
        f"Unknown model name: {llm_name!r}. "
        f"Pass a HF repo id, a local path, or add an alias in MODEL_ALIASES."
    )


class Model_policy:
    """Thin wrapper that initialises a vLLM ``LLM`` instance.

    Parameters
    ----------
    llm_name : str
        Model alias, HF repo id, or local model directory.
    parallel_size : int
        Tensor-parallel size passed to vLLM.
    **kwargs
        Forwarded to :class:`vllm.LLM` (e.g. ``dtype``, ``max_model_len``,
        ``gpu_memory_utilization``, ``trust_remote_code`` ...).
    """

    def __init__(self, llm_name: str = "Qwen/Qwen2.5-32B-Instruct",
                 parallel_size: int = 1, max_num_seqs: int = 1024, **kwargs):
        self.llm_name = llm_name
        model_path = resolve_model(llm_name)

        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=parallel_size,
            max_num_seqs=max_num_seqs,
            trust_remote_code=kwargs.pop("trust_remote_code", True),
            **kwargs,
        )
