"""Lets vLLM load DeepSeek-V4 as an embedding model.

vLLM removes the output layer of an embedding model, but then fails on that layer's weight
in the checkpoint. This plugin skips the weight. It does nothing unless the environment
variable ``TRACE_ATE_DEEPSEEK_EMBED`` is 1, which the extraction sets when needed.
"""

import os


def register() -> None:
    """Called by vLLM when it starts."""
    if os.environ.get("TRACE_ATE_DEEPSEEK_EMBED") != "1":
        return
    from vllm import ModelRegistry
    from vllm.models.deepseek_v4.nvidia.model import DeepseekV4ForCausalLM

    class DeepseekV4WithoutHead(DeepseekV4ForCausalLM):
        def load_weights(self, weights):
            skip = {"head.weight", "model.head.weight"}
            return super().load_weights((n, w) for n, w in weights if n not in skip)

    ModelRegistry.register_model("DeepseekV4ForCausalLM", DeepseekV4WithoutHead)
