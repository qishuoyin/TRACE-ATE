"""Decoding settings of each model family."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SamplingPreset:
    """Temperature and the other decoding settings of a request."""
    temperature: float
    top_p: float
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    thinking: bool = True
    chat_template_kwargs: dict | None = None
    reasoning_effort: str | None = None

    def as_create_kwargs(self) -> dict:
        """The settings as arguments of the chat API."""
        extra = {
            "top_k": self.top_k,
            "min_p": self.min_p,
            "repetition_penalty": self.repetition_penalty,
        }
        if self.chat_template_kwargs is not None:
            extra["chat_template_kwargs"] = self.chat_template_kwargs
        kwargs = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "presence_penalty": self.presence_penalty,
            "extra_body": extra,
        }
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        return kwargs


@dataclass(frozen=True)
class ModelProfile:
    """The settings of one model family, by mode, e.g. ``"thinking"`` or ``"instruct"``."""
    presets: dict[str, SamplingPreset]   # mode name -> preset
    default_mode: str


MODEL_PROFILES: dict[str, ModelProfile] = {
    "qwen3.6": ModelProfile(
        presets={
            "thinking": SamplingPreset(temperature=0.6, top_p=0.95, top_k=20,
                                       thinking=True,
                                       chat_template_kwargs={"enable_thinking": True}),
            "instruct": SamplingPreset(temperature=0.7, top_p=0.8, top_k=20,
                                       presence_penalty=1.5, thinking=False,
                                       chat_template_kwargs={"enable_thinking": False}),
        },
        default_mode="instruct",
    ),
    "qwen3-4b-instruct": ModelProfile(
        presets={
            "instruct": SamplingPreset(temperature=0.7, top_p=0.8, top_k=20,
                                       min_p=0.0, thinking=False),
        },
        default_mode="instruct",
    ),
    "glm-5.2": ModelProfile(
        presets={
            "thinking": SamplingPreset(temperature=1.0, top_p=0.95, top_k=-1,
                                       thinking=True),
        },
        default_mode="thinking",
    ),
    "deepseek-v4": ModelProfile(
        presets={
            "thinking": SamplingPreset(
                temperature=1.0, top_p=0.95, top_k=-1, thinking=True,
                chat_template_kwargs={"thinking": True,
                                      "reasoning_effort": "high"}),
        },
        default_mode="thinking",
    ),
    "gemma-4-12b-it": ModelProfile(
        presets={
            "thinking": SamplingPreset(temperature=1.0, top_p=0.95, top_k=64,
                                       thinking=True,
                                       chat_template_kwargs={"enable_thinking": True}),
            "instruct": SamplingPreset(temperature=1.0, top_p=0.95, top_k=64,
                                       thinking=False,
                                       chat_template_kwargs={"enable_thinking": False}),
        },
        default_mode="thinking",
    ),
    "gpt-oss": ModelProfile(
        presets={
            "thinking": SamplingPreset(
                temperature=1.0, top_p=1.0, top_k=-1, thinking=True,
                reasoning_effort="high"),
            "medium": SamplingPreset(
                temperature=1.0, top_p=1.0, top_k=-1, thinking=True,
                reasoning_effort="medium"),
            "high": SamplingPreset(
                temperature=1.0, top_p=1.0, top_k=-1, thinking=True,
                reasoning_effort="high"),
            "low": SamplingPreset(
                temperature=1.0, top_p=1.0, top_k=-1, thinking=True,
                reasoning_effort="low"),
        },
        default_mode="thinking",
    ),
}

DEFAULT_PROFILE = "qwen3.6"
DEFAULT_SAMPLING = MODEL_PROFILES[DEFAULT_PROFILE].presets[
    MODEL_PROFILES[DEFAULT_PROFILE].default_mode]


def resolve_sampling(profile: str, mode: str | None) -> tuple[str, SamplingPreset]:
    """The settings of a profile and mode; ``mode=None`` selects the profile's default."""
    if profile not in MODEL_PROFILES:
        raise ValueError(f"unknown model profile '{profile}'; "
                         f"available: {sorted(MODEL_PROFILES)}")
    prof = MODEL_PROFILES[profile]
    m = mode or prof.default_mode
    if m not in prof.presets:
        raise ValueError(f"profile '{profile}' has no mode '{m}'; "
                         f"available: {sorted(prof.presets)}")
    return m, prof.presets[m]


def cheapest_preset(profile: str, mode: str) -> tuple[str, SamplingPreset]:
    """Settings for simple bulk work: without reasoning, if the model allows that."""
    presets = MODEL_PROFILES[profile].presets
    direct = sorted(name for name, preset in presets.items() if not preset.thinking)
    default = MODEL_PROFILES[profile].default_mode
    name = default if default in direct else (direct[0] if direct else mode)
    return name, presets[name]
