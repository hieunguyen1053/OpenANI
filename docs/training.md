# Training OpenANI from scratch

Start with a fresh **Base** model, audio recordings and motion sequences.
You do not need an existing OpenANI checkpoint. Train the audio CNN and
all motion modules from scratch. Initialize the three audio codebooks from
SpecVQGAN, Spin-HuBERT and BEATs, then fine-tune them with the CNN.

This guide follows a new run from the first data split to the final
checkpoint. The repository provides the PyTorch modules. Use the example
objectives and optimizer settings below to build your own training loop.

## Training overview

```mermaid
flowchart TD
    A[Audio clips] --> S1[1. Audio tokenizer]
    M[Body motion clips] --> S2[2. Motion autoencoder]
    S1 -->|HuBERT and BEATs IDs| S3[3. Conditional flow matching]
    S2 -->|History prefixes and body latents| S3
    P[Synchronized audio, face and body windows] --> S3
    S2 -->|Endpoint prefixes and latent targets| S4[4. Motion inbetweening]
    T[Motion transitions] --> S4
```

Stages 1 and 2 can run in parallel. Only Stage 3 requires audio paired
with motion. Stage 4 can start as soon as the body representation is stable.

## Prepare the training data

Use a recording as the unit of storage and a window as the unit of training.
Assign whole recordings to splits before extracting windows. The
[dataset guide](dataset.md) covers the recording layout, channel order,
pose conversion, root commands and transition sampling.

| Data | Use | What to retain |
| --- | --- | --- |
| Audio clips | Stage 1 | Mono audio and sample timestamps |
| Body motion sequences | Stages 2 and 4 | Joint order, root motion and contiguous frames for both sides of a transition |
| Paired performances | Stage 3 | Synchronized speech, face coefficients, body features, style IDs and root controls |

### Build a synchronized example

Align mono audio at **15,000 Hz** with motion at **30 fps**. Frame `k`
starts at audio sample `s = 500 * k` after aligning the recording clocks.
Use four history frames and predict the next 12 frames (0.4 seconds).
All slices below exclude the upper bound.

| Slice | General rule | Example for `k = 30` |
| --- | --- | --- |
| Audio context and target | `pcm[s-7125:s+11125]` with boundary padding | `pcm[7875:26125]` |
| Face history / target | `face[k-4:k]` / `face[k:k+12]` | Frames 26–29 / 30–41 |
| Body history / target | `body[k-5:k-1]` / `body[k-1:k+11]` | Rows 25–28 / 29–40 |
| Raw body poses for both | `pose[k-5:k+12]` | Poses 25–41 |

Body row `i` describes the motion from pose `i` to pose `i+1`, so it
aligns with `face[i+1]`. The extra pose supplies the first velocity.
Encode 17 consecutive poses into 16 feature rows, then split the rows
into four for history and twelve for supervision. Face coefficients
already describe individual frames and need no extra frame.

The audio window includes 7,125 samples before the target, 6,000 during
it and 5,125 after it. Advancing 12 frames moves the window by 6,000
samples, leaving 12,250 samples of overlap. Pad audio only at recording
boundaries. See the [window extraction example](dataset.md#align-audio-and-motion)
for safe handling of the first and last windows.

Shapes below omit the batch dimension.

| Signal | Base shape | Meaning |
| --- | --- | --- |
| Mono waveform | `[18250]` | One window of audio context |
| Log-mel features | `[80, 72]` | 80 frequency bands, 72 time positions |
| Each audio stream | `[18, 256]` and `[18]` | Quantized vectors and their integer IDs |
| Face history / target | `[4, 52]` / `[12, 52]` | Facial coefficients |
| Body history / target | `[4, 558]` / `[12, 558]` | Root, rotation and angular velocity features |
| Face / body style | `[97]` / `[83]` | Branch-specific one-hot vectors |
| Root commands | `[2]`, `[1]`, `[2]` | Planar command, yaw command and their strengths |

The audio frontend uses a 500-sample analysis window and a 250-sample hop.
With no additional padding, `1 + (18250 - 500) / 250 = 72`. Two stride-2
convolutions reduce the time axis to 18.

### Normalize the features

Compute per-channel face and body means and scales on the training split
before extracting overlapping windows. Use each valid frame once,
protect constant channels with a positive scale floor, and reuse the same
statistics for validation and inference. The model applies
$x_{\mathrm{norm}}=(x-\mu)/s$ and restores units with $x=s x_{\mathrm{norm}}+\mu$.
Pass raw history to `make_prefix()` or set `normalized=True` for history
that has already been standardized.

## Initialize a new model

### Build the architecture

Set the seed before constructing the model. The default configuration
matches [Base](../weights/config.json) and allocates 34,580,210 parameters.

```python
import torch
from openani import OpenANIConfig, OpenANIModel

torch.manual_seed(42)
config = OpenANIConfig()
model = OpenANIModel(config)
model.train()
```

### Initialize the frontend and motion inputs

The constructor allocates several fixed tensors as zero placeholders.
Populate them in your training setup before the first forward pass.

| Component | Setup | Check before training |
| --- | --- | --- |
| Audio frontend | Build the windowed real and imaginary Fourier filters and the mel filterbank at 15 kHz. Estimate log-mel means from training audio. | Distinct clips produce distinct, finite `[80, 72]` features. |
| Face and body | Copy the training statistics into `face_mean`, `face_scale`, `body_mean` and `body_scale`. | Normalization followed by rescaling recovers the input within floating-point tolerance. |
| Attention | Construct rotary sine and cosine tables and additive masks for each sequence length, including both transition lengths. | Sine and cosine encode valid positions and every query can attend to at least one key. |
| Denoiser time inputs | Set the sinusoidal frequencies for each denoiser and initialize its fixed output bias. | Two distinct time values produce different embeddings. |

For the training recipe below, freeze the audio frontend after setup.
The real and imaginary filters are convolution weights, so explicitly
disable their gradients or leave them out of the optimizer.

### Seed the audio codebooks

| Stream | Pretrained checkpoint | Source tensor within the model state | Destination in OpenANI |
| --- | --- | --- | --- |
| Acoustic | [SpecVQGAN, VGGSound](https://github.com/v-iashin/SpecVQGAN#codebooks) | `quantize.embedding.weight` | `audio_enc.codebooks.0.weight` |
| HuBERT | [Spin-HuBERT, 1,024 clusters](https://huggingface.co/datasets/vectominist/spin_ckpt/tree/main) | `loss_module.codebook.weight` | `audio_enc.codebooks.1.weight` |
| BEATs | [BEATs Tokenizer, Iter3+ AS2M](https://github.com/microsoft/unilm/blob/master/beats/README.md) | `quantize.embedding.weight` | `audio_enc.codebooks.2.weight` |

Extract the model state dictionaries from the VGGSound codebook checkpoint,
`spin_hubert_1024.ckpt` and the BEATs **tokenizer** checkpoint. Pass those
dictionaries to the helper below in stream order. Copy the rows before
creating the Stage 1 optimizer so token IDs retain their original meaning.

```python
@torch.no_grad()
def initialize_audio_codebooks(model, specvqgan, spin, beats):
    sources = (
        specvqgan["quantize.embedding.weight"],
        spin["loss_module.codebook.weight"],
        beats["quantize.embedding.weight"],
    )
    tables = model.audio_enc.codebooks
    for table, source in zip(tables, sources, strict=True):
        if source.shape != table.weight.shape:
            raise ValueError(f"Expected {table.weight.shape}, got {source.shape}")
    for table, source in zip(tables, sources, strict=True):
        table.weight.copy_(source)
```

Each Base table has shape `[1024, 256]`. The copy leaves these parameters
trainable. Keep the motion embedding at its random initialization until
Stage 3.

## Stage 1. Audio tokenizer

The Acoustic, HuBERT and BEATs heads use one [CNN backbone](../src/openani/architectures.py)
so supervision from all three streams shapes the features extracted from
each mel window. Each head produces 18 vectors.
For a head output $z$ and its table $E$, the tokenizer selects the closest row
by squared Euclidean distance.

$$
i = \underset{0 \leq j < 1024}{\arg\min}\ \lVert z-E_j\rVert_2^2,
\qquad q=E_i.
$$

The encoder returns all three streams. Motion generation consumes only
the HuBERT and BEATs IDs.

### Train the CNN and codebooks

The discrete index selection in `AudioEncoder._quantize` blocks gradients
to the head. Expose the pre-quantization vectors in a training wrapper.
Use a straight-through estimator for the vector passed to downstream losses,
with $\operatorname{sg}$ denoting stop-gradient.

$$
q_{\mathrm{ST}} = z + \operatorname{sg}(q-z)
$$

In the forward pass this equals the selected code vector. In the backward
pass the downstream gradient reaches the head and backbone. A separate
codebook term updates the selected row, while a commitment term pulls the
head output toward that row.

$$
\mathcal L_{\mathrm{VQ}} =
\lVert \operatorname{sg}(z)-q\rVert_2^2
+ \beta \lVert z-\operatorname{sg}(q)\rVert_2^2
$$

Average the VQ loss over streams, positions and samples. Two additional
training signals can provide acoustic and semantic supervision.

- **Reconstruction.** Decode the acoustic straight-through vectors into
  an `[80, 72]` mel window with a training-only decoder. Use mean absolute
  error against the input mel features.
- **Optional teacher supervision.** Run frozen Spin-HuBERT and BEATs
  teachers on the same audio interval with their own preprocessing.
  Align continuous features by timestamp to the 18 student positions.
  Pool any frequency axis and project to a common width if needed.
  Minimize mean cosine distance between corresponding teacher and student
  features. Copying codebook rows alone does not perform distillation.

$$
\mathcal L_{\mathrm{audio}} =
\lambda_{\mathrm{VQ}}\mathcal L_{\mathrm{VQ}} +
\lambda_{\mathrm{rec}}\mathcal L_{\mathrm{rec}} +
\lambda_{\mathrm{teacher}}\mathcal L_{\mathrm{teacher}}
$$

If the teacher weight is zero, only the acoustic branch receives a
reconstruction signal. The VQ loss alone does not enforce speech content
or sound-event semantics in the other two heads. In that experiment,
check both streams on held-out speech and sound events before freezing
the tokenizer.

Save the frontend, CNN, heads and three codebooks together. Freeze the
tokenizer before producing Stage 3 IDs so a given ID keeps its meaning
throughout motion training. Leave the reconstruction decoder and teachers
out of the inference model.

## Stage 2. Motion autoencoder

`BodyEmbedding` and `BodyEncoder` use the same eight region projections so
each body region has a consistent representation across history and target frames.
The root region includes the pelvis and root features. The remaining
regions cover the spine, both arms, both hands and both legs.

1. `BodyEmbedding` maps four history frames to `[4, 8, 256]`.
   `BodyPrefixPooler` compresses them into a prefix $P$ of shape `[8, 256]`.
2. `BodyEncoder` tokenizes the next 12 frames and conditions on $P$.
   It returns a deterministic latent $Z$ of shape `[9, 32]`, with one
   global token followed by eight region tokens.
3. `BodyDecoder` consumes $Z$ and the same $P$ to reconstruct `[12, 558]`.

### Train on motion reconstruction

Start with mean absolute reconstruction error on normalized features.
For temporal consistency, compare first differences, prepending the last
history frame to both sequences so the first difference spans the boundary.

$$
\mathcal L_{\mathrm{motion}} =
\operatorname{MAE}(\hat X,X)
+ \lambda_v \operatorname{MAE}(\Delta\hat X,\Delta X)
+ \lambda_R \mathcal L_{\mathrm{rot}}
+ \lambda_p \mathcal L_{\mathrm{pos}}
+ \lambda_f \mathcal L_{\mathrm{foot}}
$$

Evaluate geometric terms after restoring physical units. For rotation loss,
compare the angles between predicted and reference joint rotations.
With a rig and bone offsets, use forward kinematics to measure joint position
error. With foot contact labels, penalize foot displacement during contact.
Disable terms whose supervision is unavailable. Validate decoded motion over
consecutive windows as well as isolated reconstructions.

Save the region projections, prefix pooler, body encoder and decoder
together with the body statistics. Freeze them for Stages 3 and 4. If
Stages 1 and 2 ran in separate processes, load only the trained components
from each run into the model for Stage 3. Loading either complete state
last would overwrite the other stage with untrained parameters.

## Stage 3. Conditional flow matching

Each paired sample provides an audio window, four history frames and
12 target frames for both face and body. The face branch predicts velocity
in normalized coefficient space. The body branch predicts velocity in the
latent space learned in Stage 2.

### Audio conditioning

The face and body denoisers use one randomly initialized `[2050, 256]`
embedding table so the motion losses from both branches shape how each
audio token is represented. Each source ID is in `0..1023`.

| Source | Motion table row | Example for ID 7 |
| --- | --- | --- |
| HuBERT | `id + 1` | 8 |
| BEATs | `id + 1026` | 1033 |

Rows 0 and 1025 are reserved for padding. Each stream yields an
`[18, 256]` tensor. Each branch mixes the two streams with its own weights before
temporal projection. The face branch keeps 18 audio positions and the
body branch reduces them to nine.

| Branch | Clean target | Conditioning |
| --- | --- | --- |
| Face | `[12, 52]` normalized coefficients | Audio, face history, face style and time |
| Body | `[9, 32]` encoded target | Audio, history prefix, body style, planar and yaw commands, command strengths and time |

Gradients from the embedding lookup stop at the integer IDs. The three
Stage 1 codebooks have their own training objective.

### Train the velocity predictors

For each branch, draw Gaussian noise $x_0$ with the shape of its clean
target $x_1$ and sample $t$ uniformly on $[0,1]$. Use the linear path

$$
x_t=(1-t)x_0+t x_1,\qquad u_t=x_1-x_0.
$$

Given the branch conditions $c$, predict the velocity at that point.
Compute a mean over elements within each branch before weighting the
two losses so their different output sizes do not set their relative weight.

$$
\mathcal L_b =
\mathbb E\left[\operatorname{MSE}
\left(v_{\theta,b}(x_t,t,c),u_t\right)\right],
\qquad b\in\{\mathrm{face},\mathrm{body}\}
$$

$$
\mathcal L_{\mathrm{generation}} =
\lambda_{\mathrm{face}}\mathcal L_{\mathrm{face}}+
\lambda_{\mathrm{body}}\mathcal L_{\mathrm{body}}
$$

For each minibatch, encode the body target with its history prefix and
normalize the face target. Both targets have shape `[batch, tokens, channels]`.
The following helper samples a time per example and broadcasts it over
tokens and channels.

```python
def sample_flow_pair(target):
    noise = torch.randn_like(target)
    t = torch.rand(target.size(0), device=target.device, dtype=target.dtype)
    state = torch.lerp(noise, target, t[:, None, None])
    return state, t, target - noise
```

1. Call `sample_flow_pair` once for each target. Pass each noisy state,
   its time vector and its conditions directly to `face_denoiser` or
   `body_denoiser`. Reserve `OpenANIModel.forward()` for generation.
2. Compute the two velocity losses, backpropagate their weighted sum and
   update the denoisers and motion embedding together.
3. To enforce unit-length embeddings, normalize active rows after the
   optimizer step and keep padding rows 0 and 1025 at zero.

If you cache outputs from frozen modules, store the audio IDs, body prefix
and target latent. Look up the motion embeddings on every step so both
losses still reach the table.

## Stage 4. Motion inbetweening

The transition network predicts body latents from two endpoint prefixes
and a three-component root command. Each prefix has shape `[8, 256]`.
C2 and C5 use the same Transformer and nine learned queries per block so
examples of either duration train the network to connect poses. Rotary
tables and attention masks depend on the sequence length.

| Variant | Blocks | Predicted latents | Decoded frames | Duration at 30 fps |
| --- | ---: | --- | ---: | ---: |
| C2 | 2 | `[18, 32]` | 24 | 0.8 s |
| C5 | 5 | `[45, 32]` | 60 | 2.0 s |

The `latent` argument of `interpolate()` is retained for interface
compatibility. The current transition network uses its learned queries
and endpoint conditions to make the prediction. It ignores the supplied
latent values.

### Train across transition lengths

Sample a length per batch. Build the [endpoint conditions](dataset.md#build-transition-examples)
from motion on either side of the gap. Encode each consecutive 12-frame target block
using its own preceding four frames. Concatenate the resulting `[9, 32]`
targets in time order. Give the predictor only the two endpoint prefixes
and the root command. Compare its prediction $\hat Z$ to the concatenated
target $Z$.

$$
\mathcal L_{\mathrm{transition}} =
\operatorname{MSE}(\hat Z,Z)
+ \lambda_b\mathcal L_{\mathrm{boundary}}
+ \lambda_v\mathcal L_{\mathrm{velocity}}
$$

For the extra terms, decode the predicted blocks in sequence, updating the
prefix from the latest four decoded frames. Compare the first and last
predicted poses with their corresponding reference poses. Compare velocity
across both joins with the reference velocity. Keep gradients through the
frozen decoder to the predicted latents when using these losses.

Save the transition network after evaluating both lengths. When running
this stage alongside Stage 3, combine its trained transition parameters
with the Stage 3 model before exporting.

## Training configuration

Use the following settings as starting points for a new run. Tune them
on the validation split and log the selected values for each stage.

| Stage | Update | Keep fixed | Learning rate | Effective batch |
| --- | --- | --- | ---: | ---: |
| 1. Audio | CNN, heads, codebooks and training-only decoder | Frontend and any teachers | `2e-4`, codebooks `1e-5` | 128 |
| 2. Motion | Region tokenizer, prefix pooler, encoder and decoder | Feature statistics | `2e-4` | 256 |
| 3. Generation | Motion embedding and both denoisers | Audio tokenizer and motion autoencoder | `1e-4` | 128 |
| 4. Transitions | Transition network and queries | Motion autoencoder | `1e-4` | 256 |

Use AdamW with weight decay `0.01`, linear warmup over the first 5% of
updates and cosine decay thereafter. Clip the global gradient norm at
`1.0`. Count effective batch size across devices and accumulation steps.
Use BF16 where supported and compute nearest-neighbor distances in FP32.
For an exponential moving average of model weights, try decay `0.999`
in Stages 1, 2 and 4 and `0.9999` in Stage 3.

Evaluate held-out audio reconstruction and code usage, body reconstruction
and foot sliding, face and body synchronization, and discontinuities at
transition boundaries. Track C2 and C5 separately. Compare generation runs
on the same clips with the same initial noise and solver schedule.

## Optional extensions

These experiments are independent of the four-stage baseline.

- **Latent normalization.** Estimate latent scales on the training split.
  Apply the same scaling to flow targets and invert it before body decoding.
  Save the scales with the model if this changes the inference path.
- **Condition dropout and classifier-free guidance.** Train with selected
  conditions masked out. At inference, combine conditioned and unconditioned
  velocities and measure the extra cost of a second network evaluation.
- **Flow distillation.** Train a student against trajectories from a teacher
  with more solver steps. Compare the student and teacher on identical
  inputs and noise to measure the effect of reducing the step count.
- **Variational motion encoding.** Add mean and log-variance heads, sample
  during training and regularize the posterior. This changes the deterministic
  encoder and requires a compatible training and checkpoint configuration.
- **Codebook monitoring.** Count assignments per stream over held-out audio.
  Track unused rows and the entropy of the assignment distribution to detect
  collapse even when the aggregate reconstruction loss improves.

## Validate and export the trained model

Base uses four Euler updates over the configured interval from `0.001` to
`1.0`. Starting from face and body noise, each update advances the state by

$$
x_{t_{i+1}}=x_{t_i}+(t_{i+1}-t_i)v_\theta(x_{t_i},t_i,c).
$$

Restore face coefficients to their original scale and clamp to `[0, 1]`.
Decode the body latent with its history prefix, restore feature units and
integrate the root motion. For the next window, retain the last four face
frames and **body feature** frames. The `[12, 247]` world-space poses are
for playback. The history encoder expects `[4, 558]` body features.

Run validation with the assembled model in evaluation mode. Export the
trained `OpenANIModel` with its fixed tensors and normalization statistics.
To resume training, separately save the active stage, step, optimizer,
scheduler and any moving averages alongside the training weights.

```python
from openani import load_model

model.eval()
model.save_pretrained("export/base")
inference_model = load_model(weight_root="export/base")
```

The default export writes `config.json` and `openani.safetensors`.
Pass `weights="pt"` to both calls for `openani.pt`. Check the reloaded
model on a fixed input and identical noise, including both transition
lengths. See the [inference example](../README.md#4-loading-a-checkpoint)
for the full input and output interface.

## References

- [SpecVQGAN](https://github.com/v-iashin/SpecVQGAN) and its [VGGSound configuration](https://github.com/v-iashin/SpecVQGAN/blob/main/configs/vggsound_codebook.yaml)
- [Spin — Speaker-invariant Clustering](https://github.com/vectominist/spin#pre-trained-models)
- [BEATs — Audio Pre-Training with Acoustic Tokenizers](https://github.com/microsoft/unilm/blob/master/beats/README.md)
- [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
