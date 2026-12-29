from __future__ import annotations

from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from openani.config import DEFAULT_CONFIG, OpenANIAudioConfig, OpenANIConfig


def _apply_rotary(
    value: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
) -> torch.Tensor:
    """Apply the model's split-half rotary embedding to [batch, heads, time, dim]."""
    first, second = value.chunk(2, dim=-1)
    cosine = cosine.unsqueeze(0)
    sine = sine.unsqueeze(0)
    return torch.cat(
        (first * cosine - second * sine, second * cosine + first * sine),
        dim=-1,
    )


class ValueResidualAttention(nn.Module):
    """Multi-head attention with the learned per-head value residual mixer."""

    def __init__(self, config: OpenANIConfig = DEFAULT_CONFIG) -> None:
        super().__init__()
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        width = config.hidden_size
        self.query_projection = nn.Linear(width, width, bias=False)
        self.key_value_projection = nn.Linear(width, 2 * width, bias=False)
        self.value_residual_mix = nn.Linear(width, self.heads, bias=True)
        self.output_projection = nn.Linear(width, width, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        base_value: torch.Tensor,
        rotary_cosine: torch.Tensor,
        rotary_sine: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, sequence, width = hidden.shape

        query = self.query_projection(hidden).view(batch, sequence, self.heads, self.head_dim).transpose(1, 2)
        key, value = self.key_value_projection(hidden).chunk(2, dim=-1)
        key = key.view(batch, sequence, self.heads, self.head_dim).transpose(1, 2)
        value = value.view(batch, sequence, self.heads, self.head_dim).transpose(1, 2)

        value_mix = self.value_residual_mix(hidden).sigmoid().transpose(1, 2).unsqueeze(-1)
        value = value + value_mix * (base_value.transpose(1, 2) - value)

        query = _apply_rotary(query, rotary_cosine, rotary_sine)
        key = _apply_rotary(key, rotary_cosine, rotary_sine)

        scores = torch.matmul(query, key.transpose(-2, -1)) * (self.head_dim**-0.5)
        weights = torch.softmax(scores + attention_mask, dim=-1)
        attended = torch.matmul(weights, value).transpose(1, 2).reshape(batch, sequence, width)
        return self.output_projection(attended)


class GatedFeedForward(nn.Module):
    def __init__(self, config: OpenANIConfig = DEFAULT_CONFIG) -> None:
        super().__init__()
        width, inner = config.hidden_size, config.intermediate_size
        self.activation = {"silu": F.silu, "gelu": F.gelu, "relu": F.relu}[config.hidden_act]
        self.gate_projection = nn.Linear(width, inner, bias=True)
        self.value_projection = nn.Linear(width, inner, bias=True)
        self.output_projection = nn.Linear(inner, width, bias=True)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        gate = self.activation(self.gate_projection(hidden))
        value = self.value_projection(hidden)
        return self.output_projection(gate * value)


class TransformerBlock(nn.Module):
    """Pre-normalized value-residual attention followed by a gated MLP."""

    def __init__(self, config: OpenANIConfig = DEFAULT_CONFIG) -> None:
        super().__init__()
        self.attention_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention = ValueResidualAttention(config)
        self.feedforward_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.feedforward = GatedFeedForward(config)

    def forward(
        self,
        hidden: torch.Tensor,
        base_value: torch.Tensor,
        rotary_cosine: torch.Tensor,
        rotary_sine: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attention_input = self.attention_norm(hidden)
        hidden = hidden + self.attention(
            attention_input, base_value, rotary_cosine, rotary_sine, attention_mask
        )
        return hidden + self.feedforward(self.feedforward_norm(hidden))


class ConditionedTransformerBlock(nn.Module):
    """Transformer block with per-token time-conditioned scales and residual gates."""

    def __init__(self, sequence_length: int, config: OpenANIConfig = DEFAULT_CONFIG) -> None:
        super().__init__()
        # The denoiser normalizes each token by its RMS and applies only the
        # per-token scale emitted by the conditioning path. There is no learned
        # affine weight in these norms.
        self.attention_norm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=False
        )
        self.attention = ValueResidualAttention(config)
        self.feedforward_norm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=False
        )
        self.feedforward = GatedFeedForward(config)
        self.modulation = nn.Parameter(
            torch.zeros(sequence_length, 4, config.hidden_size), requires_grad=True
        )

    def forward(
        self,
        hidden: torch.Tensor,
        base_value: torch.Tensor,
        time_modulation: torch.Tensor,
        rotary_cosine: torch.Tensor,
        rotary_sine: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        modulation = self.modulation.unsqueeze(0) + time_modulation
        attention_scale, attention_gate, feedforward_scale, feedforward_gate = modulation.unbind(dim=2)

        attention_input = self.attention_norm(hidden) * (1.0 + attention_scale)
        attention_update = self.attention(
            attention_input, base_value, rotary_cosine, rotary_sine, attention_mask
        )
        hidden = hidden + attention_gate.sigmoid() * attention_update

        feedforward_input = self.feedforward_norm(hidden) * (1.0 + feedforward_scale)
        feedforward_update = self.feedforward(feedforward_input)
        return hidden + feedforward_gate.sigmoid() * feedforward_update


def _fixed_parameter(shape: tuple[int, ...]) -> nn.Parameter:
    return nn.Parameter(torch.zeros(shape, dtype=torch.float32), requires_grad=False)


class TimeEmbedding(nn.Module):
    """Sinusoidal time features followed by the learned conditioning MLP."""

    def __init__(self, config: OpenANIConfig = DEFAULT_CONFIG) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.frequencies = _fixed_parameter((config.time_embedding_dim // 2,))
        self.input_projection = nn.Linear(config.time_embedding_dim, config.hidden_size, bias=True)
        self.output_projection = nn.Linear(config.hidden_size, 4 * config.hidden_size, bias=True)
        self.output_bias = _fixed_parameter((4 * config.hidden_size,))

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        phase = time.clamp(1.0e-4, 0.9999).unsqueeze(-1) * self.frequencies
        embedding = torch.cat((phase.sin(), phase.cos()), dim=-1)
        output = self.output_projection(F.silu(self.input_projection(embedding)))
        return (output + self.output_bias).reshape(-1, 1, 4, self.hidden_size)


def _rms_channels(norm: nn.RMSNorm, value: torch.Tensor) -> torch.Tensor:
    return norm(value.transpose(1, 2)).transpose(1, 2)


class AudioProcessor(nn.Module):
    input_names = ("audio",)
    output_names = ("mel_spec",)

    def __init__(self, config: OpenANIAudioConfig = DEFAULT_CONFIG.audio_config) -> None:
        super().__init__()
        bins = config.window_length // 2 + 1
        self.real_filter = nn.Conv1d(
            config.num_audio_channels, bins, config.window_length, stride=config.hop_length, bias=False
        )
        self.imaginary_filter = nn.Conv1d(
            config.num_audio_channels, bins, config.window_length, stride=config.hop_length, bias=False
        )
        self.mel_filterbank = _fixed_parameter((config.num_mel_bins, bins))
        self.log_mean = _fixed_parameter((config.num_mel_bins, 1))

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        waveform = audio.unsqueeze(1)
        real = self.real_filter(waveform).squeeze(1)
        imaginary = self.imaginary_filter(waveform).squeeze(1)
        power = real.square() + imaginary.square()
        mel_power = torch.matmul(self.mel_filterbank, power)
        minimum_power = mel_power.new_tensor(1.0e-5)
        log_epsilon = mel_power.new_tensor(torch.finfo(torch.float32).tiny)
        log_mel = torch.log(torch.maximum(mel_power, minimum_power) + log_epsilon)
        return (log_mel - self.log_mean) * 0.1503420174


class AudioResidualBlock(nn.Module):
    def __init__(
        self, channels: int, kernel_size: int, squeeze_width: int, eps: float = DEFAULT_CONFIG.rms_norm_eps
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.input_norm = nn.RMSNorm(channels, eps=eps)
        self.depthwise = nn.Conv1d(
            channels, channels, kernel_size, padding=padding, groups=channels, bias=False
        )
        self.gate_projection = nn.Conv1d(channels, 2 * channels, 1, bias=False)
        self.squeeze_down = nn.Linear(channels, squeeze_width, bias=True)
        self.squeeze_up = nn.Linear(squeeze_width, channels, bias=True)
        self.expand = nn.Conv1d(channels, 2 * channels, 1, bias=False)
        self.compress = nn.Conv1d(2 * channels, channels, 1, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        normalized = _rms_channels(self.input_norm, value)
        gate, gate_logits = self.gate_projection(self.depthwise(normalized)).chunk(2, dim=1)
        hidden = gate * gate_logits.sigmoid()
        squeeze = self.squeeze_down(hidden.mean(dim=-1))
        squeeze = F.silu(squeeze)
        channel_gate = self.squeeze_up(squeeze).sigmoid().unsqueeze(-1)
        hidden = hidden * channel_gate
        hidden = self.expand(hidden)
        hidden = F.silu(hidden)
        return value + self.compress(hidden)


class AudioResidualHead(nn.Module):
    def __init__(
        self,
        channels: int = DEFAULT_CONFIG.audio_config.codebook_dim,
        eps: float = DEFAULT_CONFIG.rms_norm_eps,
    ) -> None:
        super().__init__()
        self.input_norm = nn.RMSNorm(channels, eps=eps)
        self.depthwise = nn.Conv1d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.output_projection = nn.Conv1d(channels, channels, 1, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        normalized = _rms_channels(self.input_norm, value)
        hidden = self.depthwise(normalized)
        hidden = F.silu(hidden)
        return value + self.output_projection(hidden)


class AudioEncoder(nn.Module):
    input_names = ("mel_spec",)
    output_names: tuple[str, ...] = (
        "q_acoustic",
        "q_hubert",
        "q_beats",
        "idx_acoustic",
        "idx_hubert",
        "idx_beats",
    )

    def __init__(
        self,
        config: OpenANIAudioConfig = DEFAULT_CONFIG.audio_config,
        *,
        eps: float = DEFAULT_CONFIG.rms_norm_eps,
    ) -> None:
        super().__init__()
        stem, stage1, stage2 = config.conv_dim
        width = config.codebook_dim
        if config.num_codebooks != 3:
            streams = tuple(f"acoustic_{i}" for i in range(config.num_codebooks - 2)) + ("hubert", "beats")
            self.output_names = tuple(f"{kind}_{name}" for kind in ("q", "idx") for name in streams)

        def convolution(index: int, channels: int) -> nn.Conv1d:
            return nn.Conv1d(
                channels,
                config.conv_dim[index],
                config.conv_kernel[index],
                stride=config.conv_stride[index],
                padding=config.conv_padding[index],
                bias=False,
            )

        def blocks(index: int, channels: int) -> nn.ModuleList:
            return nn.ModuleList(
                AudioResidualBlock(
                    channels, config.residual_kernel_size[index], config.squeeze_dim[index], eps
                )
                for _ in range(config.num_residual_blocks[index])
            )

        self.stem = convolution(0, config.num_mel_bins)
        self.stem_norm = nn.RMSNorm(stem, eps=eps)
        self.stage1_downsample = convolution(1, stem)
        self.stage1_blocks = blocks(0, stage1)
        self.stage2_downsample_norm = nn.RMSNorm(stage1, eps=eps)
        self.stage2_downsample = convolution(2, stage1)
        self.stage2_blocks = blocks(1, stage2)
        self.projection_norm = nn.RMSNorm(stage2, eps=eps)
        self.projection = nn.Conv1d(stage2, width, 1, bias=False)
        self.temporal_blocks = blocks(2, width)
        self.heads = nn.ModuleList(AudioResidualHead(width, eps) for _ in range(config.num_codebooks))
        self.codebooks = nn.ModuleList(
            nn.Embedding(config.codebook_size, width) for _ in range(config.num_codebooks)
        )

    @staticmethod
    def _quantize(value: torch.Tensor, codebook: nn.Embedding) -> tuple[torch.Tensor, torch.Tensor]:
        values = value.transpose(1, 2)
        table = codebook.weight
        squared_distance = (
            values.square().sum(dim=-1, keepdim=True)
            + table.square().sum(dim=-1).view(1, 1, -1)
            - 2.0 * F.linear(values, table)
        )
        indices = squared_distance.argmin(dim=-1).to(torch.int32)
        return F.embedding(indices.to(torch.int64), table), indices

    def forward(self, mel_spec: torch.Tensor) -> tuple[torch.Tensor, ...]:
        hidden = self.stem(mel_spec)
        hidden = _rms_channels(self.stem_norm, hidden)
        hidden = self.stage1_downsample(hidden)
        for block in self.stage1_blocks:
            hidden = block(hidden)
        hidden = self.stage2_downsample(_rms_channels(self.stage2_downsample_norm, hidden))
        for block in self.stage2_blocks:
            hidden = block(hidden)
        hidden = self.projection(_rms_channels(self.projection_norm, hidden))
        for block in self.temporal_blocks:
            hidden = block(hidden)

        embeddings: list[torch.Tensor] = []
        indices: list[torch.Tensor] = []
        for head, codebook in zip(self.heads, self.codebooks, strict=True):
            quantized, token_indices = self._quantize(head(hidden), cast(nn.Embedding, codebook))
            embeddings.append(quantized)
            indices.append(token_indices)
        return (*embeddings, *indices)


# (checkpoint name, first joint, exclusive end). Both projections must agree
# on the region order. The root token also carries the root feature channels.
_BODY_REGIONS = (
    ("root", 0, 1),
    ("spine", 1, 9),
    ("upper_arm_31_34", 31, 35),
    ("wrist_35_52", 35, 53),
    ("upper_arm_9_12", 9, 13),
    ("wrist_13_30", 13, 31),
    ("leg_57_60", 57, 61),
    ("leg_53_56", 53, 57),
)


def _region_dim(config: OpenANIConfig, start: int, end: int) -> int:
    joint_dim = config.joint_rotation_dim + config.joint_velocity_dim
    return (end - start) * joint_dim + (config.root_feature_dim if start == 0 else 0)


class BodyFeatureTokenizer(nn.Module):
    """Project each anatomical region to one pose token."""

    region_order = tuple(name for name, _, _ in _BODY_REGIONS)

    def __init__(self, config: OpenANIConfig = DEFAULT_CONFIG) -> None:
        super().__init__()
        self.config = config
        for name, start, end in _BODY_REGIONS:
            self.add_module(
                f"{name}_projection", nn.Linear(_region_dim(config, start, end), config.hidden_size)
            )

    def split_regions(self, body_features: torch.Tensor) -> tuple[torch.Tensor, ...]:
        c = self.config
        root, rotation, velocity = body_features.split(
            (c.root_feature_dim, c.num_joints * c.joint_rotation_dim, c.num_joints * c.joint_velocity_dim),
            dim=-1,
        )
        joints = torch.cat(
            (
                rotation.unflatten(-1, (c.num_joints, c.joint_rotation_dim)),
                velocity.unflatten(-1, (c.num_joints, c.joint_velocity_dim)),
            ),
            dim=-1,
        )
        tokens = []
        for name, start, end in _BODY_REGIONS:
            features = joints[:, :, start:end].flatten(2)
            if start == 0:
                features = torch.cat((root, features), dim=-1)
            tokens.append(getattr(self, f"{name}_projection")(features))
        return tuple(tokens)

    def forward(self, body_features: torch.Tensor) -> torch.Tensor:
        return torch.stack(self.split_regions(body_features), dim=2)


class BodyEmbedding(nn.Module):
    input_names = ("body_pose_vec",)
    output_names = ("history_embed",)

    def __init__(self, config: OpenANIConfig = DEFAULT_CONFIG) -> None:
        super().__init__()
        self.tokenizer = BodyFeatureTokenizer(config)

    def forward(self, body_pose_vec: torch.Tensor) -> torch.Tensor:
        return self.tokenizer(body_pose_vec)


class BodyPrefixPooler(nn.Module):
    input_names = ("history_embed",)
    output_names = ("prefix_tokens",)

    def __init__(self, config: OpenANIConfig = DEFAULT_CONFIG) -> None:
        super().__init__()
        self.config = config
        width, queries = config.hidden_size, config.num_prefix_tokens
        keys = config.num_history_frames * config.num_body_regions
        self.query_tokens = nn.Parameter(torch.empty(queries, width))
        nn.init.normal_(self.query_tokens, std=config.initializer_range)
        self.query_norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        self.key_norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        self.query_projection = nn.Linear(width, width, bias=False)
        self.key_value_projection = nn.Linear(width, 2 * width, bias=False)
        self.output_projection = nn.Linear(width, width, bias=False)
        query_shape = (config.num_attention_heads, queries, config.rotary_width)
        key_shape = (config.num_attention_heads, keys, config.rotary_width)
        self.query_rotary_cosine = _fixed_parameter(query_shape)
        self.query_rotary_sine = _fixed_parameter(query_shape)
        self.key_rotary_cosine = _fixed_parameter(key_shape)
        self.key_rotary_sine = _fixed_parameter(key_shape)
        self.attention_mask = _fixed_parameter((queries, keys))

    def forward(self, history_embed: torch.Tensor) -> torch.Tensor:
        c = self.config
        memory = history_embed.flatten(1, 2)
        pooled_history = history_embed.mean(dim=1)
        query = self.query_projection(self.query_norm(pooled_history + self.query_tokens))
        key, value = self.key_value_projection(self.key_norm(memory)).chunk(2, dim=-1)

        heads = (c.num_attention_heads, c.head_dim)
        query = query.unflatten(-1, heads).transpose(1, 2)
        key = key.unflatten(-1, heads).transpose(1, 2)
        value = value.unflatten(-1, heads).transpose(1, 2)
        query = _apply_rotary(query, self.query_rotary_cosine, self.query_rotary_sine)
        key = _apply_rotary(key, self.key_rotary_cosine, self.key_rotary_sine)

        scores = torch.matmul(query, key.transpose(-2, -1)) * (c.head_dim**-0.5)
        weights = torch.softmax(scores + self.attention_mask, dim=-1)
        attended = torch.matmul(weights, value).transpose(1, 2).flatten(2)
        return pooled_history + self.output_projection(attended)


class _MotionTransformer(nn.Module):
    """Build the shared stack in place to preserve the checkpoint's module names."""

    def __init__(self, config: OpenANIConfig) -> None:
        super().__init__()
        self.config = config

    def _init_positions(self, length: int, *, shared_rotary: bool = False) -> None:
        c = self.config
        shape = (length, c.rotary_width) if shared_rotary else (c.num_attention_heads, length, c.rotary_width)
        self.rotary_cosine = _fixed_parameter(shape)
        self.rotary_sine = _fixed_parameter(shape)
        self.attention_mask = _fixed_parameter((length, length))

    def _init_stack(
        self, length: int, depth: int, *, conditioned: bool = False, shared_rotary: bool = False
    ) -> None:
        c = self.config
        self.input_norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.value_residual_projection = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self._init_positions(length, shared_rotary=shared_rotary)
        self.layers = nn.ModuleList(
            ConditionedTransformerBlock(length, c) if conditioned else TransformerBlock(c)
            for _ in range(depth)
        )

    def _transform(self, hidden: torch.Tensor, time_modulation: torch.Tensor | None = None) -> torch.Tensor:
        c = self.config
        base_value = self.value_residual_projection(self.input_norm(hidden)).unflatten(
            -1, (c.num_attention_heads, c.head_dim)
        )
        for layer in self.layers:
            if time_modulation is None:
                hidden = layer(hidden, base_value, self.rotary_cosine, self.rotary_sine, self.attention_mask)
            else:
                hidden = layer(
                    hidden,
                    base_value,
                    time_modulation,
                    self.rotary_cosine,
                    self.rotary_sine,
                    self.attention_mask,
                )
        return hidden


class BodyEncoder(_MotionTransformer):
    input_names = ("body_feats", "prefix_tokens")
    output_names = ("z",)

    def __init__(
        self, config: OpenANIConfig = DEFAULT_CONFIG, *, tokenizer: BodyFeatureTokenizer | None = None
    ) -> None:
        super().__init__(config)
        width = config.hidden_size
        self.tokenizer = tokenizer if tokenizer is not None else BodyFeatureTokenizer(config)
        self.global_token = nn.Parameter(torch.empty(1, config.num_global_tokens, width))
        self.latent_queries = nn.Parameter(torch.empty(1, config.num_body_regions, width))
        nn.init.normal_(self.global_token, std=config.initializer_range)
        nn.init.normal_(self.latent_queries, std=config.initializer_range)
        self._init_stack(config.body_encoder_sequence_length, config.num_body_encoder_layers)
        self.output_norm = nn.LayerNorm(width, eps=config.rms_norm_eps)
        self.global_latent_projection = nn.Linear(width, config.body_latent_dim)
        self.group_latent_projection = nn.Linear(width, config.body_latent_dim)

    def forward(self, body_feats: torch.Tensor, prefix_tokens: torch.Tensor) -> torch.Tensor:
        batch = body_feats.shape[0]
        c = self.config
        pose_tokens = self.tokenizer(body_feats).flatten(1, 2)
        hidden = torch.cat(
            (
                self.global_token.expand(batch, -1, -1),
                prefix_tokens,
                pose_tokens,
                self.latent_queries.expand(batch, -1, -1),
            ),
            dim=1,
        )
        hidden = self._transform(hidden)
        output_tokens = torch.cat((hidden[:, : c.num_global_tokens], hidden[:, -c.num_body_regions :]), dim=1)
        output_tokens = self.output_norm(output_tokens)
        global_latent = self.global_latent_projection(output_tokens[:, : c.num_global_tokens])
        group_latents = self.group_latent_projection(output_tokens[:, c.num_global_tokens :])
        return torch.cat((global_latent, group_latents), dim=1)


class BodyDecoder(_MotionTransformer):
    input_names = ("z", "prefix_tokens")
    output_names = ("decoded_body",)
    root_head: nn.Linear
    joint_index: torch.Tensor

    def __init__(self, config: OpenANIConfig = DEFAULT_CONFIG) -> None:
        super().__init__(config)
        width = config.hidden_size
        self.global_latent_projection = nn.Linear(config.body_latent_dim, width, bias=False)
        self.group_latent_projection = nn.Linear(config.body_latent_dim, width, bias=False)
        self._init_stack(config.body_decoder_sequence_length, config.num_body_decoder_layers)
        self.output_norm = nn.LayerNorm(width, eps=config.rms_norm_eps)
        joint_order = []
        for name, start, end in _BODY_REGIONS:
            self.add_module(f"{name}_head", nn.Linear(width, _region_dim(config, start, end)))
            joint_order.extend(range(start, end))
        self.register_buffer("joint_index", torch.tensor(joint_order).argsort(), persistent=False)

    def forward(self, z: torch.Tensor, prefix_tokens: torch.Tensor) -> torch.Tensor:
        c = self.config
        global_token = self.global_latent_projection(z[:, : c.num_global_tokens])
        group_tokens = self.group_latent_projection(z[:, c.num_global_tokens :])
        frame_tokens = group_tokens.unsqueeze(1).expand(-1, c.num_output_frames, -1, -1).flatten(1, 2)
        hidden = self._transform(torch.cat((global_token, prefix_tokens, frame_tokens), dim=1))
        poses = hidden[:, c.num_global_tokens + c.num_prefix_tokens :]
        frame_hidden = self.output_norm(poses.unflatten(1, (c.num_output_frames, c.num_body_regions)))

        root_and_pelvis = self.root_head(frame_hidden[:, :, 0])
        joint_dim = c.joint_rotation_dim + c.joint_velocity_dim
        root, pelvis = root_and_pelvis.split((c.root_feature_dim, joint_dim), dim=-1)
        regions = [pelvis.unsqueeze(2)]
        for index, (name, start, end) in enumerate(_BODY_REGIONS[1:], 1):
            features = getattr(self, f"{name}_head")(frame_hidden[:, :, index])
            regions.append(features.unflatten(-1, (end - start, joint_dim)))
        joints = torch.cat(regions, dim=2).index_select(2, self.joint_index)
        rotations = joints[..., : c.joint_rotation_dim].flatten(2)
        angular_velocity = joints[..., c.joint_rotation_dim :].flatten(2)
        return torch.cat((root, rotations, angular_velocity), dim=-1)


class _Denoiser(_MotionTransformer):
    time_embedding: TimeEmbedding
    output_norm: nn.RMSNorm

    def _denoise(self, hidden: torch.Tensor, t: torch.Tensor, state_count: int) -> torch.Tensor:
        batch, length, width = hidden.shape
        # Only the motion tokens receive time modulation.
        time_token = self.time_embedding(t).expand(batch, state_count, -1, -1)
        context = hidden.new_zeros((batch, length - state_count, 4, width))
        hidden = self._transform(hidden, torch.cat((context, time_token), dim=1))
        return self.output_norm(hidden[:, -state_count:])


class BodyDenoiser(_Denoiser):
    input_names = (
        "x_t",
        "t",
        "prefix_tokens",
        "q_hubert",
        "q_beats",
        "style_one_hot",
        "cmd_root_xz",
        "cmd_root_yaw",
        "cmd_strength",
    )
    output_names = ("velocity",)

    def __init__(self, config: OpenANIConfig = DEFAULT_CONFIG) -> None:
        super().__init__(config)
        width = config.hidden_size
        self.global_state_projection = nn.Linear(config.body_latent_dim, width, bias=False)
        self.group_state_projection = nn.Linear(config.body_latent_dim, width, bias=False)
        self.time_embedding = TimeEmbedding(config)
        self.audio_projection = nn.Conv1d(width, width, 3, stride=2, padding=1, groups=width, bias=False)
        self.root_xz_projection = nn.Linear(3, width)
        self.root_xz_output = nn.Linear(width, width)
        self.root_yaw_projection = nn.Linear(2, width)
        self.root_yaw_output = nn.Linear(width, width)
        self.style_projection = nn.Linear(config.num_body_styles, config.num_body_style_tokens * width)
        self._init_stack(config.body_sequence_length, config.num_body_denoiser_layers, conditioned=True)
        self.output_norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        self.global_velocity_projection = nn.Linear(width, config.body_latent_dim)
        self.group_velocity_projection = nn.Linear(width, config.body_latent_dim)
        self.hubert_weight = 0.3737375438
        self.beats_weight = 0.6262624264

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        prefix_tokens: torch.Tensor,
        q_hubert: torch.Tensor,
        q_beats: torch.Tensor,
        style_one_hot: torch.Tensor,
        cmd_root_xz: torch.Tensor,
        cmd_root_yaw: torch.Tensor,
        cmd_strength: torch.Tensor,
    ) -> torch.Tensor:
        c = self.config
        global_state = self.global_state_projection(x_t[:, : c.num_global_tokens])
        group_state = self.group_state_projection(x_t[:, c.num_global_tokens :])
        motion_state = torch.cat((global_state, group_state), dim=1)

        audio = self.hubert_weight * q_hubert + self.beats_weight * q_beats
        audio = self.audio_projection(audio.transpose(1, 2)).transpose(1, 2)

        strength = cmd_strength.clamp(0.0, 1.0)
        root_xz = torch.cat((4.0 * torch.tanh(0.25 * cmd_root_xz) * strength[:, :1], strength[:, :1]), dim=-1)
        root_yaw = torch.cat(
            (4.0 * torch.tanh(0.25 * cmd_root_yaw) * strength[:, 1:2], strength[:, 1:2]), dim=-1
        )
        root_tokens = torch.stack(
            (
                self.root_xz_output(F.silu(self.root_xz_projection(root_xz))),
                self.root_yaw_output(F.silu(self.root_yaw_projection(root_yaw))),
            ),
            dim=1,
        )
        style_tokens = self.style_projection(style_one_hot).unflatten(
            -1, (c.num_body_style_tokens, c.hidden_size)
        )
        hidden = torch.cat((audio, prefix_tokens, root_tokens, style_tokens, motion_state), dim=1)
        motion = self._denoise(hidden, t, c.num_body_latents)
        global_velocity = self.global_velocity_projection(motion[:, : c.num_global_tokens])
        group_velocity = self.group_velocity_projection(motion[:, c.num_global_tokens :])
        return torch.cat((global_velocity, group_velocity), dim=1)


class FaceDenoiser(_Denoiser):
    input_names = ("x_t", "t", "history_feats", "q_hubert", "q_beats", "style_one_hot")
    output_names = ("velocity",)

    def __init__(self, config: OpenANIConfig = DEFAULT_CONFIG) -> None:
        super().__init__(config)
        width = config.hidden_size
        self.state_projection = nn.Linear(config.face_feature_dim, width)
        self.history_projection = nn.Linear(config.face_feature_dim, width)
        self.time_embedding = TimeEmbedding(config)
        self.style_projection = nn.Linear(config.num_face_styles, config.num_face_style_tokens * width)
        self.audio_projection = nn.Conv1d(width, width, 3, padding=1, groups=width, bias=False)
        self._init_stack(
            config.face_sequence_length, config.num_face_denoiser_layers, conditioned=True, shared_rotary=True
        )
        self.output_norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        self.output_projection = nn.Linear(width, config.face_feature_dim)
        self.hubert_weight = 0.7037681341
        self.beats_weight = 0.2962318659

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        history_feats: torch.Tensor,
        q_hubert: torch.Tensor,
        q_beats: torch.Tensor,
        style_one_hot: torch.Tensor,
    ) -> torch.Tensor:
        c = self.config
        state_tokens = self.state_projection(x_t)
        history_tokens = self.history_projection(history_feats)
        style_tokens = self.style_projection(style_one_hot).unflatten(
            -1, (c.num_face_style_tokens, c.hidden_size)
        )
        audio = self.hubert_weight * q_hubert + self.beats_weight * q_beats
        audio = self.audio_projection(audio.transpose(1, 2)).transpose(1, 2)
        hidden = torch.cat((audio, style_tokens, history_tokens, state_tokens), dim=1)
        return self.output_projection(self._denoise(hidden, t, c.num_output_frames))


def _load_inbetween_queries(
    module: InbetweenModel, state: dict[str, torch.Tensor], prefix: str, *_: object
) -> None:
    """Fold the repeated queries in older checkpoints into one learned block."""
    key = prefix + "query_tokens"
    queries = state.get(key)
    if queries is None or module.block_count == 1:
        return
    if queries.shape == (1, module.query_count, module.config.hidden_size):
        blocks = queries.unflatten(1, (module.block_count, module.config.num_body_latents))
        if not torch.equal(blocks, blocks[:, :1].expand_as(blocks)):
            raise RuntimeError(f"Conflicting repeated queries in {key}")
        state[key] = blocks[:, 0].clone()


class InbetweenModel(_MotionTransformer):
    """One transition network with a fixed attention layout for each block count."""

    input_names = ("x", "root_cond", "start_window_cond", "end_window_cond")
    output_names = ("latents",)

    def __init__(
        self,
        block_count: int,
        config: OpenANIConfig = DEFAULT_CONFIG,
        *,
        shared: InbetweenModel | None = None,
    ) -> None:
        super().__init__(config)
        width = config.hidden_size
        self.block_count = block_count
        self.query_count = block_count * config.num_body_latents
        self.register_load_state_dict_pre_hook(_load_inbetween_queries)
        # Two control tokens, one prefix at each endpoint, and the output queries.
        length = 2 + 2 * config.num_prefix_tokens + self.query_count
        if shared is not None:
            self._init_positions(length)
            self.tie_weights(shared)
            return

        self.root_xz_projection = nn.Linear(2, width)
        self.root_xz_output = nn.Linear(width, width)
        self.root_yaw_projection = nn.Linear(1, width)
        self.root_yaw_output = nn.Linear(width, width)
        self.query_tokens = nn.Parameter(torch.empty(1, config.num_body_latents, width))
        nn.init.normal_(self.query_tokens, std=config.initializer_range)
        self._init_stack(length, config.num_inbetween_layers)
        self.output_norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        self.global_latent_projection = nn.Linear(width, config.body_latent_dim)
        self.group_latent_projection = nn.Linear(width, config.body_latent_dim)

    def tie_weights(self, shared: InbetweenModel) -> None:
        """Reuse every learned layer and query while keeping this length's RoPE and mask."""
        self.query_tokens = shared.query_tokens
        for name, layer in shared.named_children():
            self.add_module(name, layer)

    def forward(
        self,
        x: torch.Tensor,
        root_cond: torch.Tensor,
        start_window_cond: torch.Tensor,
        end_window_cond: torch.Tensor,
    ) -> torch.Tensor:
        del x
        c = self.config
        root_xz = 4.0 * torch.tanh(root_cond[:, :2] * 0.25)
        root_yaw = 4.0 * torch.tanh(root_cond[:, 2:3] * 0.25)
        control_tokens = torch.stack(
            (
                self.root_xz_output(F.silu(self.root_xz_projection(root_xz))),
                self.root_yaw_output(F.silu(self.root_yaw_projection(root_yaw))),
            ),
            dim=1,
        )
        batch = root_cond.shape[0]
        queries = self.query_tokens.expand(batch, self.block_count, -1, -1).flatten(1, 2)
        hidden = torch.cat((control_tokens, start_window_cond, end_window_cond, queries), dim=1)
        hidden = self._transform(hidden)
        query_hidden = self.output_norm(hidden[:, -self.query_count :]).unflatten(
            1, (self.block_count, c.num_body_latents)
        )
        global_latent = self.global_latent_projection(query_hidden[:, :, : c.num_global_tokens])
        group_latents = self.group_latent_projection(query_hidden[:, :, c.num_global_tokens :])
        return torch.cat((global_latent, group_latents), dim=2).flatten(1, 2)


class InbetweenC2(InbetweenModel):
    def __init__(
        self, config: OpenANIConfig = DEFAULT_CONFIG, *, shared: InbetweenModel | None = None
    ) -> None:
        super().__init__(block_count=2, config=config, shared=shared)


class InbetweenC5(InbetweenModel):
    def __init__(
        self, config: OpenANIConfig = DEFAULT_CONFIG, *, shared: InbetweenModel | None = None
    ) -> None:
        super().__init__(block_count=5, config=config, shared=shared)
