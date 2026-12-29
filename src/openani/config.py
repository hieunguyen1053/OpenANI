"""Local, JSON-serializable configuration for the OpenANI model family."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar


def _positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _number(value: float) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


@dataclass(frozen=True)
class OpenANIAudioConfig:
    """Waveform analysis, convolution stages and discrete acoustic codebooks."""

    num_audio_channels: int = 1
    num_mel_bins: int = 80
    audio_window_size: int = 18250
    window_length: int = 500
    hop_length: int = 250
    conv_dim: tuple[int, ...] = (64, 128, 256)
    conv_kernel: tuple[int, ...] = (7, 4, 4)
    conv_stride: tuple[int, ...] = (1, 2, 2)
    num_residual_blocks: tuple[int, ...] = (2, 2, 3)
    residual_kernel_size: tuple[int, ...] = (7, 7, 15)
    squeeze_dim: tuple[int, ...] = (32, 64, 64)
    codebook_size: int = 1024
    codebook_dim: int = 256
    num_codebooks: int = 3

    def __post_init__(self) -> None:
        for name in (
            "num_audio_channels",
            "num_mel_bins",
            "audio_window_size",
            "window_length",
            "hop_length",
            "codebook_size",
            "codebook_dim",
            "num_codebooks",
        ):
            _positive_int(name, getattr(self, name))
        for name in (
            "conv_dim",
            "conv_kernel",
            "conv_stride",
            "num_residual_blocks",
            "residual_kernel_size",
            "squeeze_dim",
        ):
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)) or len(values) != 3:
                raise ValueError(f"{name} must contain three stage values")
            for value in values:
                _positive_int(name, value)
            object.__setattr__(self, name, tuple(values))
        if self.num_audio_channels != 1:
            raise ValueError("The waveform input must be mono (num_audio_channels=1)")
        if self.num_codebooks < 2:
            raise ValueError("num_codebooks must include HuBERT and BEATs")
        if any(k % 2 == 0 for k in self.residual_kernel_size):
            raise ValueError("residual_kernel_size must be odd to preserve the residual length")
        if self.num_mel_frames < 1 or self.num_audio_tokens < 1:
            raise ValueError("audio_window_size is too short for the configured audio encoder")

    @property
    def num_mel_frames(self) -> int:
        return (self.audio_window_size - self.window_length) // self.hop_length + 1

    @property
    def conv_padding(self) -> tuple[int, ...]:
        return tuple((kernel - 1) // 2 for kernel in self.conv_kernel)

    @property
    def num_audio_tokens(self) -> int:
        length = self.num_mel_frames
        for kernel, stride, pad in zip(self.conv_kernel, self.conv_stride, self.conv_padding, strict=True):
            length = (length + 2 * pad - kernel) // stride + 1
        return length


@dataclass(frozen=True)
class OpenANIGenerationConfig:
    """Default Euler schedule and conditioning for a generation call."""

    num_inference_steps: int = 4
    t_start: float = 0.001
    t_end: float = 1.0
    solver: str = "euler"
    face_style_id: int = 23
    body_style_id: int = 17
    cmd_strength: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        _positive_int("num_inference_steps", self.num_inference_steps)
        if self.solver != "euler":
            raise ValueError("Only the euler solver is supported")
        if not (_number(self.t_start) and _number(self.t_end) and 0 <= self.t_start < self.t_end <= 1):
            raise ValueError("Expected 0 <= t_start < t_end <= 1")
        if (
            not isinstance(self.cmd_strength, (tuple, list))
            or len(self.cmd_strength) != 2
            or not all(_number(x) and 0 <= x <= 1 for x in self.cmd_strength)
        ):
            raise ValueError("cmd_strength must contain translation and yaw strengths in [0, 1]")
        object.__setattr__(self, "cmd_strength", tuple(self.cmd_strength))

    @property
    def time_points(self) -> tuple[float, ...]:
        step = (self.t_end - self.t_start) / self.num_inference_steps
        return tuple(self.t_start + i * step for i in range(self.num_inference_steps)) + (self.t_end,)


@dataclass(frozen=True)
class OpenANIConfig:
    """Architecture, motion representation and generation defaults for one checkpoint."""

    model_type: ClassVar[str] = "openani"

    hidden_size: int = 256
    intermediate_size: int = 682
    num_attention_heads: int = 4
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    time_embedding_dim: int = 64
    num_face_denoiser_layers: int = 5
    num_body_denoiser_layers: int = 8
    num_body_encoder_layers: int = 8
    num_body_decoder_layers: int = 8
    num_inbetween_layers: int = 6
    inbetween_block_counts: tuple[int, ...] = (2, 5)

    face_feature_dim: int = 52
    num_joints: int = 61
    joint_rotation_dim: int = 6
    joint_velocity_dim: int = 3
    root_feature_dim: int = 9
    output_rotation_dim: int = 4
    root_position_dim: int = 3
    body_latent_dim: int = 32
    num_body_regions: int = 8
    num_global_tokens: int = 1
    num_prefix_tokens: int = 8
    num_face_styles: int = 97
    num_body_styles: int = 83
    num_face_style_tokens: int = 2
    num_body_style_tokens: int = 4

    fps: float = 30
    num_history_frames: int = 4
    num_output_frames: int = 12
    audio_config: OpenANIAudioConfig = field(default_factory=OpenANIAudioConfig)
    generation_config: OpenANIGenerationConfig = field(default_factory=OpenANIGenerationConfig)

    def __post_init__(self) -> None:
        for name, cls in (
            ("audio_config", OpenANIAudioConfig),
            ("generation_config", OpenANIGenerationConfig),
        ):
            value = getattr(self, name)
            if isinstance(value, dict):
                object.__setattr__(self, name, cls(**value))
            elif not isinstance(value, cls):
                raise ValueError(f"{name} must be a {cls.__name__} or a dictionary")
        for name in (
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "time_embedding_dim",
            "num_face_denoiser_layers",
            "num_body_denoiser_layers",
            "num_body_encoder_layers",
            "num_body_decoder_layers",
            "num_inbetween_layers",
            "face_feature_dim",
            "body_latent_dim",
            "num_global_tokens",
            "num_prefix_tokens",
            "num_face_styles",
            "num_body_styles",
            "num_face_style_tokens",
            "num_body_style_tokens",
            "num_history_frames",
            "num_output_frames",
        ):
            _positive_int(name, getattr(self, name))
        for name in ("fps", "rms_norm_eps", "initializer_range"):
            value = getattr(self, name)
            if not _number(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.hidden_size % self.num_attention_heads or self.head_dim % 2:
            raise ValueError(
                "hidden_size must be divisible by num_attention_heads with an even head_dim for RoPE"
            )
        if self.time_embedding_dim % 2:
            raise ValueError("time_embedding_dim must be even for sine/cosine pairs")
        if self.hidden_act not in ("silu", "gelu", "relu"):
            raise ValueError("hidden_act must be silu, gelu or relu")
        counts = self.inbetween_block_counts
        if not isinstance(counts, (list, tuple)) or not counts:
            raise ValueError("inbetween_block_counts must be a nonempty sequence")
        for count in counts:
            _positive_int("inbetween_block_counts", count)
        if len(set(counts)) != len(counts):
            raise ValueError("inbetween_block_counts must be unique")
        object.__setattr__(self, "inbetween_block_counts", tuple(counts))

        # The region map, rotation conversion and root integrator implement one rig.
        for name, required in (
            ("num_joints", 61),
            ("num_body_regions", 8),
            ("joint_rotation_dim", 6),
            ("joint_velocity_dim", 3),
            ("root_feature_dim", 9),
            ("output_rotation_dim", 4),
            ("root_position_dim", 3),
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) != required:
                raise ValueError(f"The OpenANI skeleton requires {name}={required}")
        if self.num_prefix_tokens != self.num_body_regions:
            raise ValueError(
                "The history pooler requires one prefix token per body region (num_prefix_tokens=8)"
            )
        for name, count in (("face_style_id", self.num_face_styles), ("body_style_id", self.num_body_styles)):
            index = getattr(self.generation_config, name)
            if type(index) is not int or not 0 <= index < count:
                raise ValueError(f"{name} must be an integer in [0, {count})")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def rotary_width(self) -> int:
        return self.head_dim // 2

    @property
    def body_feature_dim(self) -> int:
        return self.root_feature_dim + self.num_joints * (self.joint_rotation_dim + self.joint_velocity_dim)

    @property
    def body_pose_dim(self) -> int:
        return self.root_position_dim + self.num_joints * self.output_rotation_dim

    @property
    def num_body_latents(self) -> int:
        return self.num_global_tokens + self.num_body_regions

    @property
    def motion_codebook_size(self) -> int:
        # Each of the two conditioning streams reserves its first row.
        return 2 * (self.audio_config.codebook_size + 1)

    @property
    def face_sequence_length(self) -> int:
        return (
            self.audio_config.num_audio_tokens
            + self.num_face_style_tokens
            + self.num_history_frames
            + self.num_output_frames
        )

    @property
    def body_sequence_length(self) -> int:
        audio_tokens = (self.audio_config.num_audio_tokens + 1) // 2
        return audio_tokens + self.num_prefix_tokens + 2 + self.num_body_style_tokens + self.num_body_latents

    @property
    def body_encoder_sequence_length(self) -> int:
        return self.body_decoder_sequence_length + self.num_body_regions

    @property
    def body_decoder_sequence_length(self) -> int:
        return (
            self.num_global_tokens + self.num_prefix_tokens + self.num_output_frames * self.num_body_regions
        )

    def to_dict(self) -> dict:
        def json_fields(items):
            return {key: list(value) if isinstance(value, tuple) else value for key, value in items}

        return {
            "model_type": self.model_type,
            "architectures": ["OpenANIModel"],
            **asdict(self, dict_factory=json_fields),
        }

    @classmethod
    def from_dict(cls, values: dict) -> OpenANIConfig:
        if not isinstance(values, dict):
            raise ValueError("Expected a JSON object for OpenANIConfig")
        data = values.copy()
        if data.pop("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Expected model_type='openani'")
        if data.pop("architectures", ["OpenANIModel"]) != ["OpenANIModel"]:
            raise ValueError("Expected architectures=['OpenANIModel']")
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError(f"Invalid OpenANI configuration: {exc}") from exc

    def to_json_file(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> OpenANIConfig:
        try:
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except ValueError as exc:
            raise ValueError(f"Invalid configuration in {path}: {exc}") from exc

    def save_pretrained(self, directory: str | Path) -> None:
        """Save config.json in a local checkpoint directory."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.to_json_file(path / "config.json")

    @classmethod
    def from_pretrained(cls, directory: str | Path) -> OpenANIConfig:
        """Read config.json from a local checkpoint directory or JSON path."""
        path = Path(directory)
        if path.is_dir() or (not path.exists() and path.suffix != ".json"):
            path = path / "config.json"
        return cls.from_json_file(path)


# Immutable defaults shared by standalone modules and legacy class attributes.
DEFAULT_CONFIG = OpenANIConfig()
