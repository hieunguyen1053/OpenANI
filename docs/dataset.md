# Building an OpenANI dataset

Use one timeline for speech, facial expressions and skeletal motion. Keep
the continuous tracks intact and index training examples by the first frame
to predict. This lets the [four training stages](training.md#training-overview)
reuse a recording at different window lengths.

## Organize recordings

A practical layout stores one set of arrays per take and a small index
per split. The names below are an example. The model consumes tensors and
has no dependency on the storage format.

```text
dataset/
  schema.json
  splits/
    train.jsonl
    validation.jsonl
    test.jsonl
  recordings/
    take_0001/
      audio.npy
      face.npy
      pose.npy
      body.npy
      ground.npy
  stats/
    normalization.npz
```

Use `schema.json` for the sample rate, frame rate, channel names, joint
names, parents and coordinate convention. Keep recording IDs unique across
splits. Group clips cut from the same performance before splitting. Store
only the tracks needed for each stage.

| Array | Shape | Contents |
| --- | --- | --- |
| `audio.npy` | `[S]` | Mono float32 PCM at 15 kHz |
| `face.npy` | `[T, 52]` | Facial controls in model order, before character-specific remapping |
| `pose.npy` | `[T, 247]` | Pelvis XYZ and 61 local WXYZ quaternions at 30 fps |
| `body.npy` | `[T-1, 558]` | Unnormalized body features. Row `i` ends at pose `i+1`. |
| `ground.npy` | `[T, 3]` | Per-pose ground X, Z and heading in radians |

Here `S` counts samples and `T` counts motion frames. Keep raw poses so
you can rebuild velocities, change window lengths and check the decoder.
For a paired take, align timestamps before assigning index zero. Resample
translations and facial channels linearly and interpolate joint rotations
on the shortest quaternion arc. Split at camera cuts, missing motion or
clock discontinuities. Never compute velocities across a cut.

An example Stage 3 index entry selects a window and its style labels.

```json
{"recording": "take_0001", "first_target_frame": 30, "face_style": 23, "body_style": 17}
```

Store integer style labels and expand them into separate 97-way face and
83-way body one-hot vectors when batching. The example uses the Base
inference defaults. Assign labels from the recording metadata when
training multiple styles. Keep a stable label map across splits.

## Align audio and motion

After synchronization, frame `k` starts at sample `500 * k`. The 12-frame
target occupies **6,000 samples**. The input extends beyond the target
on both sides so the encoder can use nearby speech.

| Window interval | Samples | Duration | Content |
| --- | ---: | ---: | --- |
| `[0, 5125)` | 5,125 | 341.7 ms | Earlier context |
| `[5125, 7125)` | 2,000 | 133.3 ms | Four history frames |
| `[7125, 13125)` | 6,000 | 400 ms | Twelve target frames |
| `[13125, 18250)` | 5,125 | 341.7 ms | Lookahead |

Resample the continuous track before slicing. For streaming compatibility,
convert 44.1 kHz input to 24 kHz first. At 24 kHz, two 4,800-sample
packets cover one target. The 24-to-15 kHz converter uses five output
phases per eight input samples, a Hann-windowed sinc filter with width 6
and rolloff 0.99, and 20 input samples of filter history. Preserve phase
and filter state across packets. For sample-level parity, keep the causal
filter delay and emit five samples per complete group of eight. A packet
or phrase boundary inside a take adds no silence.

Use zero padding only for context beyond the ends of a take. Require a
complete 12-frame target for the training example below. For streaming
evaluation, track the valid duration of the final partial block and
exclude predictions beyond that duration from metrics and transition
history.

```python
import torch

def paired_window(pcm, face, body, k):
    """Slice one training example from aligned, unnormalized CPU tensors."""
    if pcm.ndim != 1 or face.ndim != 2 or face.shape[1] != 52:
        raise ValueError("Expected mono PCM and 52 face channels")
    if body.shape != (len(face) - 1, 558):
        raise ValueError("Expected one body row per consecutive pose pair")
    s = 500 * k
    if k < 5 or k + 12 > len(face) or s + 6000 > len(pcm):
        raise ValueError("Incomplete motion history or target")

    left, right = s - 7125, s + 11125
    start, stop = max(0, left), min(len(pcm), right)
    audio = pcm.new_zeros(18250)
    audio[start - left : stop - left] = pcm[start:stop]
    # Row zero describes the change from pose 0 to pose 1.
    rows = body[k - 5 : k + 11]
    return {
        "audio": audio,
        "face_history": face[k - 4 : k],
        "face_target": face[k : k + 12],
        "body_history": rows[:4],
        "body_target": rows[4:],
    }
```

For `k = 30`, the target begins at sample 15,000. The function reads
`pcm[7875:26125]`, `face[26:42]` and `body[25:41]`. The first body
target row is `body[29]`, which encodes the change from pose 29 to pose
30. Its timestamp matches `face[30]`. Verify the alignment on a pair of
adjacent windows before running a full export.

```python
pcm = torch.arange(27000, dtype=torch.float32)  # Sample indices for testing
face = torch.zeros(54, 52)
body = torch.arange(53, dtype=torch.float32)[:, None].expand(-1, 558)
a = paired_window(pcm, face, body, 30)
b = paired_window(pcm, face, body, 42)
assert a["audio"][7125] == 15000
assert a["body_target"][0, 0] == 29
assert torch.equal(a["audio"][6000:], b["audio"][:-6000])
assert torch.equal(a["body_target"][-4:], b["body_history"])
assert b["audio"][13125:].count_nonzero() == 0
```

## Encode facial controls

Keep all 52 coefficients in the range `[0, 1]` before standardization.
Map by channel name before stacking frames. The following ranges are
inclusive. Within each range, read names from left to right.

| Indices | Channels |
| --- | --- |
| 0–6 | `eyeBlinkLeft`, `eyeLookDownLeft`, `eyeLookInLeft`, `eyeLookOutLeft`, `eyeLookUpLeft`, `eyeSquintLeft`, `eyeWideLeft` |
| 7–13 | `eyeBlinkRight`, `eyeLookDownRight`, `eyeLookInRight`, `eyeLookOutRight`, `eyeLookUpRight`, `eyeSquintRight`, `eyeWideRight` |
| 14–17 | `jawForward`, `jawRight`, `jawLeft`, `jawOpen` |
| 18–24 | `mouthClose`, `mouthFunnel`, `mouthPucker`, `mouthRight`, `mouthLeft`, `mouthSmileLeft`, `mouthSmileRight` |
| 25–30 | `mouthFrownLeft`, `mouthFrownRight`, `mouthDimpleLeft`, `mouthDimpleRight`, `mouthStretchLeft`, `mouthStretchRight` |
| 31–36 | `mouthRollLower`, `mouthRollUpper`, `mouthShrugLower`, `mouthShrugUpper`, `mouthPressLeft`, `mouthPressRight` |
| 37–40 | `mouthLowerDownLeft`, `mouthLowerDownRight`, `mouthUpperUpLeft`, `mouthUpperUpRight` |
| 41–45 | `browDownLeft`, `browDownRight`, `browInnerUp`, `browOuterUpLeft`, `browOuterUpRight` |
| 46–51 | `cheekPuff`, `cheekSquintLeft`, `cheekSquintRight`, `noseSneerLeft`, `noseSneerRight`, `tongueOut` |

Keep the two blink channels independent. If a rig cannot express a control,
retain its column and mask missing supervision for that channel. Apply
character-specific curves and corrective shapes at playback.

## Encode skeletal motion

### Joint order and coordinate frame

Retarget the skeleton to the following depth-first order. Store joint
rotations relative to their parents. When starting from global rotations,
compute $q_{\mathrm{local}}=q_{\mathrm{parent}}^{-1}q_{\mathrm{joint}}$
and keep the pelvis rotation in world space until heading removal.
Normalize each quaternion and reject zero-length or non-finite rotations.

| Indices | Joints in order |
| --- | --- |
| 0 | Pelvis |
| 1–8 | Spine 01–05, neck 01–02, head |
| 9–12, 31–34 | Left arm, then right arm. Each contains clavicle, upper arm, lower arm, hand. |
| 13–30, 35–52 | Left fingers, then right fingers. Each hand has 18 finger joints. |
| 53–56, 57–60 | Left leg, then right leg. Each contains thigh, calf, foot, ball. |

For each hand, order the digits as thumb, index, middle, ring and pinky.
Use segments 01–03 for every digit. Insert the metacarpal before segment
01 for the middle, ring and pinky fingers. Both clavicles descend from
spine 05. Both thighs descend from the pelvis.

Use Y as the up axis. For a glTF track in the playback coordinate frame,
map pelvis position to `(-x, y, -z)` and local XYZW rotations to
`(w, -x, y, -z)`. Skip this conversion for data already in model
coordinates. Pack each frame as three position values followed by 61 WXYZ
quaternions, giving `3 + 61 * 4 = 247` values.

### Convert pose pairs to body features

For each frame, rotate the forward axis $(0,0,1)$ by the pelvis rotation
and by the accumulated rotation through spine 03 (joints 0 through 3).
Project both forward vectors onto XZ. Estimate heading from their weighted
sum, then remove that heading from the pelvis by left multiplication.

$$
f=0.4 f_{\mathrm{pelvis}}+0.6 f_{\mathrm{spine03}},
\qquad \psi=\operatorname{atan2}(f_x,f_z),
\qquad q'_0=q_y(-\psi)q_0.
$$

Save $(x,z,\psi)$ in the ground track before removing heading. For each
pair of consecutive frames, rotate the horizontal displacement into the
**previous** heading frame. With $c=\cos\psi_{i-1}$ and $s=\sin\psi_{i-1}$,

$$
v_x=30(c\,\Delta x-s\,\Delta z),\qquad
v_z=30(s\,\Delta x+c\,\Delta z),\qquad
\omega_y=30\,\operatorname{atan2}(\sin\Delta\psi,\cos\Delta\psi).
$$

Write the following values to `body[i-1]` for the pair ending at pose `i`.
The horizontal position is carried by the ground track, so the local
pelvis offset and velocity retain only their vertical components here.

| Python slice | Values | Width |
| --- | --- | ---: |
| `0:3` | Local planar velocities `vx, vz` and yaw rate in radians per second | 3 |
| `3:6` | Pelvis offset `(0, y_i, 0)` | 3 |
| `6:9` | Pelvis velocity `(0, 30 * (y_i - y_prev), 0)` | 3 |
| `9:375` | First two rotation matrix columns per joint, first column XYZ followed by second column XYZ | 366 |
| `375:558` | Shortest-arc angular velocity XYZ per joint, in radians per second | 183 |

Use heading-corrected pelvis rotations and local rotations for all other
joints. For each joint form $d=q_i q_{i-1}^{-1}$. Negate all components
if its scalar component is negative. Convert the resulting quaternion to
an axis-angle rotation vector and multiply by 30. This keeps a change
from $q$ to $-q$ from appearing as a full turn. Store all 61 rotation
vectors of width six before the 61 angular velocity vectors.

### Root controls and history

Keep the ground anchor separate from standardized features.
`decode_body()` places the first frame at the supplied anchor and starts
integrating velocity at the second frame. To round-trip recorded features
for `[k, k+12)`, use `ground[k]`. During continuous generation, carry the
last predicted ground state into the next block.

For motion with explicit steering, save planar and yaw commands plus
separate strengths in `[0, 1]`. For free motion, set both strengths
to zero. To create examples of steering back to the origin, use the
current ground position, heading and the first three training scales
`s_x, s_z, s_yaw`. Set inactive commands to zero.

| Control | Active value | Activation and release |
| --- | --- | --- |
| Planar X and Z | Clip `-x / (2.4 * s_x)` and `-z / (2.4 * s_z)` independently to ±1.5 | Activate above 0.70 horizontal distance and release at or below 0.595 |
| Yaw | Clip `wrap(-yaw) / (2.4 * s_yaw)` to ±0.7, with the angle wrapped to ±π | Activate above 25° absolute error and release at or below 15° |

Compute these flags in time order before shuffling examples. Use this
policy only for sequences with the corresponding goal. A displacement
observed after the target begins is unavailable to a live steering policy.

For supervised training, use the preceding four recorded frames. For
continuous evaluation, feed back the last four clipped facial predictions
and the last four decoded body **feature** rows. Normalize each history
once. At a cold start, a 17-pose idle sequence can supply the initial
body state. Project its 16 feature rows through the autoencoder, take
the last five decoded poses and re-encode them into four history rows.
Use four consecutive idle face frames, or a neutral face if unavailable.

## Build transition examples

For a gap of `L = 12 * blocks` frames starting at `k`, select a contiguous
motion interval with context on both sides. Use `blocks = 2` or `5`.
Keep the target motion separate from both endpoint inputs.

| Track | Pose slice | Purpose |
| --- | --- | --- |
| Start | `pose[k-5:k]` | Five poses give four incoming feature rows. Anchor on the final pose. |
| Target | `pose[k:k+L]` | Each 12-frame block supplies nine target latent tokens. Include the preceding pose when computing velocities. |
| End | `pose[k+L:k+L+13]` | An anchor and 12 subsequent poses supply the outgoing motion context. |

For an end window from raw idle motion, prepend four copies of its anchor
to the 13 poses. Project the resulting 16 feature rows through the
autoencoder. Take the first four decoded poses for the end prefix. Use
the first forward difference for the initial velocities while retaining
the first pose's own orientation and height. Normalize both endpoint
histories and pool each into eight prefix tokens.

Compute the relative XZ displacement in the start heading frame and wrap
the heading change to ±π. Divide each component by the duration `L / 30`
and its corresponding body scale to form `root_cond`. The 60-frame case
spans two seconds. For a 24-frame training example, use 0.8 seconds.

Decode blocks in order and update the prefix from the previous block's
last four feature rows. Concatenate the decoded blocks before integrating
root motion so the velocity at each internal boundary is included.

## Validate a split

- Check for duplicate recording IDs across splits, missing timestamps,
  non-finite samples, invalid joint order and out-of-range style IDs.
- Verify that advancing 12 frames preserves all 12,250 overlap samples.
  Inspect speech and mouth movement together at several points in long
  takes to catch a drifting audio clock.
- Encode and decode a sequence with constant speed and a yaw crossing
  ±π. Compare positions and absolute quaternion dot products. Equivalent
  rotations have an absolute dot product near one.
- Compute statistics on valid training frames only. Keep padded audio,
  missing labels and incomplete motion targets out of the corresponding
  statistics and losses.
