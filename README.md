# OpenANI: Audio-Conditioned Face and Body Motion

## Abstract

OpenANI is a PyTorch implementation of a modular audio-to-motion system. The
model maps a short audio window, recent face and body history, an initial latent
state, and optional root-motion commands to a twelve-frame animation segment.
Its architecture combines acoustic tokenization, history encoding, conditioned
transformer denoisers, body reconstruction, and transition interpolation. The
repository provides a single composed model. The Base checkpoint is
available on [Hugging Face](https://huggingface.co/hieunguyen1053/OpenANI)
in PyTorch and Safetensors formats.

## 1. Introduction

Audio-driven animation requires the motion generator to coordinate acoustic
features with the recent state of the character. OpenANI represents this task
as a set of components with explicit tensor interfaces. The audio path produces
codebook-indexed features; face and body branches condition on those features
and their own histories; a body decoder converts latent motion back to body
features and world-space poses.

The implementation is organized around PyTorch modules. Repeated transformer
blocks use `nn.ModuleList`; projections, convolutions, embeddings, and
normalization use built-in `torch.nn` classes. Model-level modules express the
attention and conditioning equations in ordinary `forward` methods.

## 2. Architecture

The table shows the released model's interfaces for a single example.

| Component | Role | Main interface |
| --- | --- | --- |
| `AudioProcessor` | Converts a waveform window to mel features | `[1, 18250]` → `[1, 80, 72]` |
| `AudioEncoder` | Produces three acoustic embeddings and token indices | `[1, 80, 72]` → three `[1, 18, 256]` embeddings and three `[1, 18]` indices |
| `BodyEmbedding` | Encodes four frames of body history as region tokens | `[1, 4, 558]` → `[1, 4, 8, 256]` |
| `BodyPrefixPooler` | Pools body history into prefix tokens | `[1, 4, 8, 256]` → `[1, 8, 256]` |
| `BodyEncoder` | Maps body features and prefix tokens to a motion latent | `[1, 12, 558]` plus prefix → `[1, 9, 32]` |
| `BodyDecoder` | Reconstructs body features from latent motion and prefix | `[1, 9, 32]` plus prefix → `[1, 12, 558]` |
| `FaceDenoiser` | Predicts face-latent velocity | `[1, 12, 52]` → `[1, 12, 52]` |
| `BodyDenoiser` | Predicts body-latent velocity with root commands | `[1, 9, 32]` → `[1, 9, 32]` |
| `InbetweenModel` | Predicts a two-block (`InbetweenC2`) or five-block (`InbetweenC5`) transition | `[1, 9 × blocks, 32]` → `[1, 9 × blocks, 32]` |

### 2.1 Attention blocks

Attention has width 256 and four heads of width 64. Each block contains query
and key/value projections, rotary position features, a per-head value-residual
mixer, an output projection, and a gated feed-forward network of width 682.
The denoisers add time-conditioned feature scales and residual gates. Their
normalization uses RMS without an affine parameter before the conditioning
scale is applied.

### 2.2 End-to-end inference

The released model accepts an 18,250-sample audio window, four frames each of
face and body history, face and body initial states, a ground anchor, and body
root commands. It performs four denoising updates and returns face values,
decoded body features, and world-space body poses. `make_prefix`,
`project_body`, `decode_body`, and `interpolate` expose the corresponding
subsystems for callers that need finer control.

## 3. PyTorch implementation

`src/openani/architectures.py` defines the components and their reusable
blocks. `src/openani/model.py` owns `OpenANIModel` and the `load_model` entry
point. Repeated layers are named module lists and are called in order; state
keys follow the component and module names, for example
`body_denoiser.layers.0.attention.query_projection.weight`.

The audio encoder uses nearest-neighbor lookup to produce discrete token
IDs. The face and body denoisers condition on embeddings of the HuBERT
and BEATs IDs.

## 4. Loading a checkpoint

From the repository root, install the package and download one checkpoint
from [hieunguyen1053/OpenANI](https://huggingface.co/hieunguyen1053/OpenANI).

```bash
uv sync
uvx hf download hieunguyen1053/OpenANI openani.safetensors --local-dir weights
```

`load_model()` reads [weights/config.json](weights/config.json) alongside
`openani.safetensors`. Use `weights="pt"` for `openani.pt` or set `weight_root`
to a different local directory. Editable installs use the repository's
`weights/` directory. Wheel installs look for `weights/` in the working
directory. Older directories without a config use the released architecture.
A malformed config raises an error.

This example uses a silent waveform and placeholder history to check the
interface. Supply real audio and recent motion for generation.

```python
import torch
from openani import load_model

model = load_model(weights="safetensors", device="cpu")
c = model.config
with torch.inference_mode():
    result = model(
        audio=torch.zeros(1, c.audio_config.audio_window_size),
        face_history=torch.zeros(1, c.num_history_frames, c.face_feature_dim),
        body_history=torch.zeros(1, c.num_history_frames, c.body_feature_dim),
        face_noise=torch.randn(1, c.num_output_frames, c.face_feature_dim),
        body_noise=torch.randn(1, c.num_body_latents, c.body_latent_dim),
        ground=torch.zeros(1, 3),
        cmd_root_xz=torch.zeros(1, 2),
        cmd_root_yaw=torch.zeros(1, 1),
        cmd_strength=torch.zeros(1, 2),
    )

face = result["face"]                  # [1, 12, 52]
body_features = result["body_features"]  # [1, 12, 558]
body_pose = result["body_pose"]        # [1, 12, 247]
```

## 5. Configuration

`OpenANIConfig` stores the architecture and motion layout. Its nested
`audio_config` describes the convolution stages, input window and codebooks.
`generation_config` supplies the Euler schedule, style IDs and default command
strengths. All three are saved in one `config.json`. These local helpers use
Python dataclasses and do not require Transformers.

To try another architecture, copy the immutable config and construct a fresh
model. The following example writes only the new config to a separate directory.

```python
from dataclasses import replace
from openani import OpenANIConfig, OpenANIModel

base = OpenANIConfig.from_pretrained("weights")
tiny = replace(
    base,
    hidden_size=128,
    intermediate_size=341,
    num_attention_heads=2,
    num_face_denoiser_layers=3,
    num_body_denoiser_layers=4,
    num_body_encoder_layers=4,
    num_body_decoder_layers=4,
    num_inbetween_layers=3,
)
model = OpenANIModel(tiny)
tiny.save_pretrained("weights/tiny")
```

The constructor allocates the model without loading weights. It uses zero
placeholders for the mel filterbank, rotary tables and attention masks.
Pretrained inference requires a matching checkpoint. The loader checks state
keys and trained tensor shapes strictly.

These example configurations keep the same motion layout, audio encoder and
window lengths. Layer counts are listed in the order face denoiser, body
denoiser, body encoder, body decoder and transition network. Totals include
frozen parameters. Only Base has a released checkpoint.

| Example | Hidden size | FFN size | Heads | Layers | Parameters |
| --- | ---: | ---: | ---: | --- | ---: |
| Tiny | 128 | 341 | 2 | 3 / 4 / 4 / 4 / 3 | 8,557,954 |
| Small | 192 | 512 | 3 | 4 / 6 / 6 / 6 / 4 | 17,426,936 |
| Base | 256 | 682 | 4 | 5 / 8 / 8 / 8 / 6 | 34,580,210 |
| Large | 512 | 1365 | 8 | 10 / 16 / 12 / 12 / 8 | 196,542,526 |

### Configuration constraints

| Setting | Constraint |
| --- | --- |
| `hidden_size`, `num_attention_heads` | Each head must have an even integer width for rotary features. |
| `body_latent_dim`, `num_global_tokens` | The encoder, decoder, denoiser and transition models share these dimensions. |
| `num_joints`, `num_body_regions`, `num_prefix_tokens` | The current rig has 61 joints in eight regions, with one history token per region. |
| `num_history_frames`, `num_output_frames`, `audio_config.audio_window_size` | Each model uses fixed window lengths. The config derives sequence lengths and attention shapes. |

To change generation defaults while keeping the same architecture, pass a
config object or a local JSON path to `load_model(config=...)`. For example,
the following code selects a different face style and uses six Euler steps.

```python
from dataclasses import replace
from openani import OpenANIConfig, load_model

base = OpenANIConfig.from_pretrained("weights")
generation = replace(base.generation_config, num_inference_steps=6, face_style_id=0)
model = load_model(config=replace(base, generation_config=generation))
```

When a config is present, its style IDs and time schedule take precedence over
the corresponding legacy checkpoint tensors. An explicit `cmd_strength` input
overrides the configured pair for that call.

## 6. Training

To [train OpenANI from scratch](docs/training.md), start with
`OpenANIModel(OpenANIConfig())`. You can build the model without an
existing OpenANI checkpoint. The audio CNN and all motion modules learn
from scratch. Only the three audio codebooks use pretrained initialization.

The [dataset guide](docs/dataset.md) shows how to align 15 kHz audio
with 30 fps motion, encode the 61-joint skeleton and 52 facial controls,
and sample training windows without crossing recording boundaries.

1. **Audio tokenization** trains the CNN and fine-tunes the Acoustic,
   HuBERT and BEATs codebooks.
2. **Motion autoencoding** compresses 12 body frames into nine latent tokens
   conditioned on four history frames.
3. **Conditional flow matching** trains the face and body denoisers to
   predict velocity from audio, motion history and style.
4. **Motion inbetweening** predicts two or five blocks of motion from
   the poses at both endpoints.

Stages 1 and 2 can run independently. Stage 3 needs synchronized audio and
motion. Stage 4 depends only on the motion autoencoder.

## 7. Scope and limitations

The repository includes the PyTorch modules and a training guide. Supply
your own datasets and training loop. The guide gives example objectives and
optimizer settings for new runs. The tensor shapes above describe Base.
Other configurations require compatible weights.
