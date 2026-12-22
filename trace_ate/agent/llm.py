"""The connection to a served model."""

from __future__ import annotations

import importlib
import json
import logging
import re
import urllib.request
from dataclasses import dataclass, replace

from trace_ate.options import option

from .backends import Backend, LLMGateway
from .sampling import MODEL_PROFILES, SamplingPreset, resolve_sampling

log = logging.getLogger(__name__)


@dataclass
class ServerOptions:
    """Which model to call, where, and how to decode."""

    model: str = option("gpt-oss-20b", "served model name")
    profile: str = option("gpt-oss", "decoding presets to use", choices=tuple(MODEL_PROFILES))
    sampling_mode: str | None = option(None, "preset within the profile (default: its own)")
    base_url: str = option("http://127.0.0.1:8000/v1", "OpenAI-compatible endpoint",
                           scheduling=True)
    max_inflight: int = option(16, "concurrent requests", scheduling=True)
    request_timeout: float = option(600.0, "seconds allowed per request", scheduling=True)
    backend_factory: str | None = option(
        None, "MODULE:CALLABLE returning a trace_ate.agent.backends.Backend to use instead "
              "of an endpoint")


@dataclass(frozen=True)
class LLM:
    """A connected model together with its decoding settings."""

    backend: Backend
    model: str
    profile: str
    sampling: SamplingPreset
    sampling_mode: str
    base_url: str | None = None

    @classmethod
    def connect(cls, options: ServerOptions) -> LLM:
        """Connect to the server described by ``options``."""
        mode, sampling = resolve_sampling(options.profile, options.sampling_mode)
        if options.backend_factory:
            module, _, name = options.backend_factory.partition(":")
            backend, base_url = getattr(importlib.import_module(module), name)(), None
        else:
            base_url = options.base_url
            backend = LLMGateway(base_url, options.model, options.max_inflight,
                                 options.request_timeout)
        return cls(backend, options.model, options.profile, sampling, mode, base_url)

    def metered(self) -> LLM:
        """The same model with its own token counter."""
        return replace(self, backend=self.backend.view())

    @property
    def client(self):
        """The client that agents use to hold a conversation."""
        return self.backend.agent_client

    def count_tokens(self, messages: list, tools: list | None = None, *,
                     template_options: bool = True) -> int | None:
        """Prompt length in tokens, as counted by vLLM; None if the server cannot tell.

        ``template_options`` includes what the sampling settings add to the prompt.
        """
        if self.base_url is None:
            return None
        payload = {"model": self.model, "messages": messages, "add_generation_prompt": True}
        if tools:
            payload["tools"] = tools
        if template_options and self.sampling.chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = self.sampling.chat_template_kwargs
        url = re.sub(r"/v1/?$", "", self.base_url.rstrip("/")) + "/tokenize"
        request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return int(json.load(response)["count"])
        except Exception as exc:
            log.warning("%s unusable (%r); estimating prompt size from characters", url, exc)
            return None
