from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from torch import nn

from openani.architectures import (
    AudioEncoder,
    AudioProcessor,
    BodyDecoder,
    BodyDenoiser,
    BodyEmbedding,
    BodyEncoder,
    BodyPrefixPooler,
    FaceDenoiser,
    InbetweenC2,
    InbetweenC5,
    InbetweenModel,
    _load_inbetween_queries,
)
from openani.config import DEFAULT_CONFIG, OpenANIConfig

# Editable checkouts keep the checkpoint beside src/. Installed packages
# resolve the same weights/ directory relative to the caller's working directory.
_PACKAGE = Path(__file__).resolve().parent
_WEIGHT_ROOT = _PACKAGE.parents[1] / "weights" if _PACKAGE.parent.name == "src" else Path("weights")


def _tied_weights_match(source: str, a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    # The released float32 codebooks agree within 3e-8. Use the body copy
    # to keep decoded motion unchanged.
    if source == "body_codebook.weight":
        return torch.allclose(a, b, rtol=0, atol=3e-8)
    return torch.equal(a, b)


def _load_tied_weights(model: OpenANIModel, state: dict[str, torch.Tensor], prefix: str, *_: object) -> None:
    """Accept any name for a shared tensor while keeping strict loading."""
    # Compare the same single block even when legacy checkpoints repeat it
    # different numbers of times under each transition name.
    for count in model.config.inbetween_block_counts:
        name = f"inbetween_c{count}"
        _load_inbetween_queries(getattr(model, name), state, f"{prefix}{name}.")

    # Find and validate the source first. A checkpoint may have kept only
    # the last of several aliases.
    for target, source in model.all_tied_weights_keys.items():
        key, alias = prefix + source, prefix + target
        if alias not in state:
            continue
        if key in state and not _tied_weights_match(source, state[key], state[alias]):
            raise RuntimeError(f"Conflicting tied weights: {key} and {alias}")
        state.setdefault(key, state[alias])

    for target, source in model.all_tied_weights_keys.items():
        if prefix + source in state:
            state[prefix + target] = state[prefix + source]


def _retie_weights(model: OpenANIModel, *_: object) -> None:
    # Loading with assign=True can replace a tied Parameter with distinct objects.
    model.tie_weights()


class OpenANIModel(nn.Module):
    """One PyTorch module that owns and composes the complete model family."""

    config_class = OpenANIConfig
    # Target -> source. Transition names also depend on the configured block counts.
    _tied_weights_keys = {
        "body_enc.tokenizer": "body_embedding.tokenizer",
        "face_codebook": "body_codebook",
    }
    face_codebook: nn.Embedding

    # Preserve class-level access to the release dimensions. Instances use their own config.
    fps = DEFAULT_CONFIG.fps
    frame_count = DEFAULT_CONFIG.num_output_frames
    bone_count = DEFAULT_CONFIG.num_joints
    pose_size = DEFAULT_CONFIG.body_pose_dim
    body_feature_size = DEFAULT_CONFIG.body_feature_dim

    def __init__(self, config: OpenANIConfig | None = None) -> None:
        super().__init__()
        if config is None:
            config = DEFAULT_CONFIG
        self.config = config
        self.generation_config = config.generation_config
        self.fps = config.fps
        self.frame_count = config.num_output_frames
        self.bone_count = config.num_joints
        self.pose_size = config.body_pose_dim
        self.body_feature_size = config.body_feature_dim
        self.audio_proc = AudioProcessor(config.audio_config)
        self.audio_enc = AudioEncoder(config.audio_config, eps=config.rms_norm_eps)
        self.face_denoiser = FaceDenoiser(config)
        self.body_embedding = BodyEmbedding(config)
        self.body_prefix_pooler = BodyPrefixPooler(config)
        self.body_enc = BodyEncoder(config, tokenizer=self.body_embedding.tokenizer)
        self.body_denoiser = BodyDenoiser(config)
        self.body_dec = BodyDecoder(config)
        self._tied_weights_keys = self._tied_weights_keys.copy()
        shared: InbetweenModel | None = None
        for count in config.inbetween_block_counts:
            name = f"inbetween_c{count}"
            variant = {2: InbetweenC2, 5: InbetweenC5}.get(count)
            transition = (
                variant(config, shared=shared) if variant else InbetweenModel(count, config, shared=shared)
            )
            self.add_module(name, transition)
            if shared is None:
                shared = transition
            else:
                self._tied_weights_keys[name] = f"inbetween_c{shared.block_count}"

        self.body_codebook = nn.Embedding(config.motion_codebook_size, config.hidden_size)
        self.face_mean = nn.Parameter(torch.zeros(config.face_feature_dim), requires_grad=False)
        self.face_scale = nn.Parameter(torch.ones(config.face_feature_dim), requires_grad=False)
        self.body_mean = nn.Parameter(torch.zeros(config.body_feature_dim), requires_grad=False)
        self.body_scale = nn.Parameter(torch.ones(config.body_feature_dim), requires_grad=False)

        generation = self.generation_config
        face_style = torch.zeros(1, config.num_face_styles)
        face_style[0, generation.face_style_id] = 1
        body_style = torch.zeros(1, config.num_body_styles)
        body_style[0, generation.body_style_id] = 1
        self.face_style = nn.Parameter(face_style, requires_grad=False)
        self.body_style = nn.Parameter(body_style, requires_grad=False)
        self.time_points = nn.Parameter(
            torch.tensor(generation.time_points, dtype=torch.float32), requires_grad=False
        )

        self.tie_weights()
        self.register_load_state_dict_pre_hook(_load_tied_weights)
        self.register_load_state_dict_post_hook(_retie_weights)

    def tie_weights(self) -> None:
        """Share modules under their original names and record the parameter aliases."""
        self.all_tied_weights_keys: dict[str, str] = {}
        for target, source in self._tied_weights_keys.items():
            module = self.get_submodule(source)
            if isinstance(module, InbetweenModel):
                self.get_submodule(target).tie_weights(module)
            else:
                self.set_submodule(target, module)
            for name, param in module.named_parameters():
                if self.get_parameter(f"{target}.{name}") is param:
                    self.all_tied_weights_keys[f"{target}.{name}"] = f"{source}.{name}"

    def _apply(self, fn, recurse: bool = True):
        # Moving between devices can replace the shared query Parameter.
        super()._apply(fn, recurse=recurse)
        self.tie_weights()
        return self

    @staticmethod
    def _normalize(value: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return (value - mean) / scale

    @staticmethod
    def _restore(value: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return value * scale + mean

    def encode_audio(self, audio: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return the shared HuBERT/BEATs pair in both face and body slots."""
        samples = self.config.audio_config.audio_window_size
        if audio.ndim != 2 or audio.shape[1] != samples:
            raise ValueError(f"audio must have shape [batch, {samples}]")
        mel_spec = self.audio_proc(audio)
        idx_hubert, idx_beats = self.audio_enc(mel_spec)[-2:]
        hubert = self.body_codebook(idx_hubert.to(torch.int64) + 1)
        beats = self.body_codebook(idx_beats.to(torch.int64) + self.config.audio_config.codebook_size + 2)
        return hubert, beats, hubert, beats

    def make_prefix(self, body_history: torch.Tensor, *, normalized: bool = False) -> torch.Tensor:
        """Pool recent body features into the prefix consumed by the body models."""
        frames = self.config.num_history_frames
        if body_history.ndim != 3 or body_history.shape[1:] != (frames, self.body_feature_size):
            raise ValueError(f"body_history must have shape [batch, {frames}, {self.body_feature_size}]")
        history = (
            body_history if normalized else self._normalize(body_history, self.body_mean, self.body_scale)
        )
        return self.body_prefix_pooler(self.body_embedding(history))

    def project_body(self, body_features: torch.Tensor) -> torch.Tensor:
        """Encode and decode a concatenated history and output window."""
        history = self.config.num_history_frames
        frames = history + self.frame_count
        if body_features.ndim != 3 or body_features.shape[1:] != (frames, self.body_feature_size):
            raise ValueError(f"body_features must have shape [batch, {frames}, {self.body_feature_size}]")
        normalized = self._normalize(body_features, self.body_mean, self.body_scale)
        prefix_tokens = self.make_prefix(normalized[:, :history], normalized=True)
        latent = self.body_enc(normalized[:, history:], prefix_tokens)
        decoded = self.body_dec(latent, prefix_tokens)
        return self._restore(decoded, self.body_mean, self.body_scale)

    def interpolate(
        self,
        latent: torch.Tensor,
        root_cond: torch.Tensor,
        start_window_cond: torch.Tensor,
        end_window_cond: torch.Tensor,
        *,
        blocks: int | None = None,
    ) -> torch.Tensor:
        """Predict a transition using a configured block count (the last by default)."""
        counts = self.config.inbetween_block_counts
        if blocks is None:
            blocks = counts[-1]
        if type(blocks) is not int or blocks not in counts:
            raise ValueError(f"blocks must be one of {counts}")
        transition = getattr(self, f"inbetween_c{blocks}")
        return transition(latent, root_cond, start_window_cond, end_window_cond)

    def forward(
        self,
        audio: torch.Tensor,
        face_history: torch.Tensor,
        body_history: torch.Tensor,
        face_noise: torch.Tensor,
        body_noise: torch.Tensor,
        ground: torch.Tensor,
        cmd_root_xz: torch.Tensor,
        cmd_root_yaw: torch.Tensor,
        cmd_strength: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Generate a configured motion window from audio, history and initial states.

        History uses raw face/body features. Ground is [x, z, yaw]. Output
        poses contain translation followed by WXYZ quaternions in joint order.
        """
        c = self.config
        face_hubert, face_beats, body_hubert, body_beats = self.encode_audio(audio)
        batch = audio.shape[0]
        if cmd_strength is None:
            cmd_strength = audio.new_tensor(c.generation_config.cmd_strength).expand(batch, -1)
        for name, tensor, shape in (
            ("face_history", face_history, (batch, c.num_history_frames, c.face_feature_dim)),
            ("body_history", body_history, (batch, c.num_history_frames, c.body_feature_dim)),
            ("face_noise", face_noise, (batch, c.num_output_frames, c.face_feature_dim)),
            ("body_noise", body_noise, (batch, c.num_body_latents, c.body_latent_dim)),
            ("ground", ground, (batch, 3)),
            ("cmd_root_xz", cmd_root_xz, (batch, 2)),
            ("cmd_root_yaw", cmd_root_yaw, (batch, 1)),
            ("cmd_strength", cmd_strength, (batch, 2)),
        ):
            if tensor.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")

        prefix_tokens = self.make_prefix(body_history)
        normalized_face_history = self._normalize(face_history, self.face_mean, self.face_scale)

        face_state = face_noise
        body_state = body_noise
        for step_index in range(self.time_points.numel() - 1):
            time = self.time_points[step_index : step_index + 1]
            step = self.time_points[step_index + 1] - self.time_points[step_index]
            face_velocity = self.face_denoiser(
                face_state,
                time,
                normalized_face_history,
                face_hubert,
                face_beats,
                self.face_style.expand(batch, -1),
            )
            body_velocity = self.body_denoiser(
                body_state,
                time,
                prefix_tokens,
                body_hubert,
                body_beats,
                self.body_style.expand(batch, -1),
                cmd_root_xz,
                cmd_root_yaw,
                cmd_strength,
            )
            face_state = face_state + step * face_velocity
            body_state = body_state + step * body_velocity

        face = self._restore(face_state, self.face_mean, self.face_scale).clamp(0.0, 1.0)
        body_features = self._restore(
            self.body_dec(body_state, prefix_tokens), self.body_mean, self.body_scale
        )
        body_pose = self.decode_body(body_features, ground)
        return {"face": face, "body_features": body_features, "body_pose": body_pose}

    def decode_body(self, features: torch.Tensor, ground: torch.Tensor) -> torch.Tensor:
        """Integrate decoded local body features into world-space poses."""
        if features.ndim != 3 or features.shape[1:] != (self.frame_count, self.body_feature_size):
            raise ValueError(
                f"features must have shape [batch, {self.frame_count}, {self.body_feature_size}]"
            )
        if ground.shape != (features.shape[0], 3):
            raise ValueError("ground must have shape [batch, 3] as x, z, yaw")

        batch_size = features.shape[0]
        positions: list[torch.Tensor] = []
        rotations: list[torch.Tensor] = []
        x, z, yaw = ground[:, 0], ground[:, 1], ground[:, 2]

        start = self.config.root_feature_dim
        rotation_dim = self.config.joint_rotation_dim
        end = start + rotation_dim * self.bone_count
        for frame_index in range(self.frame_count):
            value = features[:, frame_index]
            if frame_index:
                cosine, sine = torch.cos(yaw), torch.sin(yaw)
                x = x + (cosine * value[:, 0] + sine * value[:, 1]) / self.fps
                z = z + (cosine * value[:, 1] - sine * value[:, 0]) / self.fps
                angle = yaw + value[:, 2] / self.fps
                yaw = torch.atan2(torch.sin(angle), torch.cos(angle))

            cosine, sine = torch.cos(yaw), torch.sin(yaw)
            position = torch.stack(
                (
                    x + cosine * value[:, 3] + sine * value[:, 5],
                    value[:, 4],
                    z + cosine * value[:, 5] - sine * value[:, 3],
                ),
                dim=-1,
            )
            columns = value[:, start:end].reshape(batch_size, self.bone_count, rotation_dim)
            joint_rotations = self._rotations_from_columns(columns)
            heading = torch.stack(
                (torch.cos(yaw * 0.5), torch.zeros_like(yaw), torch.sin(yaw * 0.5), torch.zeros_like(yaw)),
                dim=-1,
            )
            pelvis = self._quaternion_multiply(heading, joint_rotations[:, 0])
            joint_rotations = torch.cat((pelvis[:, None], joint_rotations[:, 1:]), dim=1)
            positions.append(position)
            rotations.append(joint_rotations)

        position_batch = torch.stack(positions, dim=1)
        rotation_batch = torch.stack(rotations, dim=1).flatten(2)
        return torch.cat((position_batch, rotation_batch), dim=-1)

    @staticmethod
    def _rotations_from_columns(columns: torch.Tensor) -> torch.Tensor:
        first = torch.nn.functional.normalize(columns[..., :3], p=2, dim=-1, eps=1e-8)
        second = columns[..., 3:]
        third = torch.nn.functional.normalize(torch.cross(first, second, dim=-1), p=2, dim=-1, eps=1e-8)
        a, d, g = first.unbind(-1)
        c, f, k = third.unbind(-1)
        b = f * g - k * d
        e = k * a - c * g
        h = c * d - f * a
        trace = a + e + k

        q0 = torch.stack((1 + trace, h - f, c - g, d - b), dim=-1)
        q1 = torch.stack((h - f, 1 + a - e - k, b + d, c + g), dim=-1)
        q2 = torch.stack((c - g, b + d, 1 + e - a - k, f + h), dim=-1)
        q3 = torch.stack((d - b, c + g, f + h, 1 + k - a - e), dim=-1)
        choose_0 = trace > 0
        choose_1 = (a > e) & (a > k)
        choose_2 = e > k
        result = torch.where(
            choose_0[..., None],
            q0,
            torch.where(choose_1[..., None], q1, torch.where(choose_2[..., None], q2, q3)),
        )
        return torch.nn.functional.normalize(result, p=2, dim=-1, eps=1e-8)

    @staticmethod
    def _quaternion_multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        w, x, y, z = left.unbind(-1)
        a, b, c, d = right.unbind(-1)
        return torch.stack(
            (
                w * a - x * b - y * c - z * d,
                w * b + x * a + y * d - z * c,
                w * c - x * d + y * a + z * b,
                w * d + x * c - y * b + z * a,
            ),
            dim=-1,
        )

    def save_pretrained(
        self, directory: str | Path, *, weights: Literal["pt", "safetensors"] = "safetensors"
    ) -> None:
        """Save the config and checkpoint, storing shared weights only once."""
        if weights not in ("pt", "safetensors"):
            raise ValueError("weights must be 'pt' or 'safetensors'")
        root = Path(directory)
        self.config.save_pretrained(root)
        path = root / f"openani.{weights}"
        if weights == "pt":
            torch.save(self.state_dict(), path)
        else:
            from safetensors.torch import save_model

            save_model(self, str(path))

    @classmethod
    def from_pretrained(
        cls,
        directory: str | Path,
        *,
        weights: Literal["pt", "safetensors"] = "safetensors",
        device: str | torch.device = "cpu",
        config: OpenANIConfig | str | Path | None = None,
    ) -> OpenANIModel:
        """Load a local checkpoint and its config, with defaults for legacy directories."""
        if weights not in ("pt", "safetensors"):
            raise ValueError("weights must be 'pt' or 'safetensors'")
        root = Path(directory)
        path = root / f"openani.{weights}"
        if not path.is_file():
            raise FileNotFoundError(path)
        if config is None and (root / "config.json").exists():
            config = root / "config.json"
        if isinstance(config, (str, Path)):
            config = OpenANIConfig.from_pretrained(config)
        if weights == "pt":
            state = torch.load(path, map_location="cpu", weights_only=True)
        else:
            from safetensors.torch import load_file

            state = load_file(str(path), device="cpu")

        model = cls(config)
        if config is not None:
            # These three legacy tensors encode generation defaults. Explicit
            # config takes priority without relaxing validation of learned weights.
            for key in ("face_style", "body_style", "time_points"):
                if key in state:
                    default = getattr(model, key)
                    if state[key].shape == default.shape or (key == "time_points" and state[key].ndim == 1):
                        state[key] = default.detach()

        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        return model


def load_model(
    *,
    weights: Literal["pt", "safetensors"] = "safetensors",
    device: str | torch.device = "cpu",
    weight_root: str | Path = _WEIGHT_ROOT,
    config: OpenANIConfig | str | Path | None = None,
) -> OpenANIModel:
    """Load weights and optional config.json from the same directory."""
    return OpenANIModel.from_pretrained(weight_root, weights=weights, device=device, config=config)


__all__ = ["OpenANIModel", "load_model"]
