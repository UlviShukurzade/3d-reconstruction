# GenRecon on Modal — phone walkthrough video → 3D property model

A serverless GPU pipeline that turns a single handheld phone video of an interior into a
textured 3D mesh (GLB), built for a real-estate use case: an agent walks a property once,
and gets back a model.

<p align="center">
  <img src="docs/img/example.jpg" width="900"
       alt="Two panels side by side. Left, labelled Video Capture: a frame from the input phone
            video showing a desk in a room corner, with a monitor, angled lamp, laptop, flowers
            and loaded shelves above. Right, labelled Reconstruction: the same corner rendered
            from the generated 3D mesh at a matching angle, with the desk, chair, monitor, lamp
            and flowers recovered and the fine shelf clutter softened.">
</p>

<p align="center">
  <sub><b>One handheld phone walkthrough, no depth sensor, no rig.</b> Desk, chair, monitor, lamp
  and flower stems hold their shape; small high-frequency clutter on the shelves softens — which
  is exactly what the quality levers in <a href="docs/HIGH_IMPACT_HINTS.md">HIGH_IMPACT_HINTS.md</a>
  are ranked against.</sub>
</p>

## What is mine and what is not

The generative backend is **[GenRecon](https://github.com/kasothaphie/GenRecon)** (TUM),
which reconstructs a scene as conditional 3D generation over overlapping chunks on top of
Trellis.2. I did not train it and I do not claim it.

**What I built is everything around it** — the part that decides whether the model produces
a building or produces mush:

- a single-file Modal driver that builds the pinned CUDA stack, caches it, and runs the
  whole thing on an A100-80GB with no servers to manage;
- the input pipeline: video → frame selection → camera solve → **a world-alignment stage
  that is the difference between working and not working**;
- three independent camera-pose paths, one of which exists specifically to remove a
  non-commercial dependency from the critical path;
- verified backups, so an experiment can never silently destroy the previous one;
- a written commercial-license audit of the whole dependency chain.

## The problem that actually had to be solved

GenRecon was trained on scenes that are **gravity-aligned, floor-anchored, and metric**, cut
into chunks of roughly 2.7–3.0 m. Feed it anything else and it degrades badly.

COLMAP, run on a phone video, gives you none of that. Its world is anchored to whichever
camera happened to be first, at an arbitrary tilt, at an arbitrary scale — structure from
motion recovers geometry only up to a similarity transform. There is no floor, no gravity,
no metres.

Bridging that gap is the project. `_align_and_scale_colmap` does it in four steps:

1. **Pre-filter the sparse cloud** — reprojection error ≤ 2.0, track length ≥ 4, auto-relaxing
   on sparse clouds. Window reflections and glare fail both tests, and those outliers were
   what skewed the floor estimate and the scene extent.
2. **Find gravity** — rotate the median camera-up vector to +z, snapping to the nearest axis
   when within 45°, with the minimum-camera-spread axis as a second vote.
3. **Recover metric scale** — anchor so that the median camera height above the 1st-percentile
   floor is 1.5 m, which sits mid-band in the 0.5–2.2 m range the model was trained on.
4. **Refuse to continue if it did not work** — the resulting chunk size must land in
   2.2–3.8 m. It is a hard gate at *both* prepare and reconstruct, because the expensive
   mistake is discovering a bad world after paying for the GPU.

That gate is the single most valuable line of code here. An early run went out at **12.18 m
chunks** and produced mush at roughly four times the GPU cost. The gate makes that failure
impossible to repeat, and `--force` exists for the genuinely tall rooms.

## Pipeline

```mermaid
%%{init: {'flowchart': {'wrappingWidth': 340, 'nodeSpacing': 45, 'rankSpacing': 55, 'curve': 'basis'}}}%%
flowchart TD
    V["📱 <b>phone walkthrough video</b><br/><i>any device, any OS</i>"]
    Z["📦 <b>NeRFCapture .zip</b><br/><i>ARKit VIO poses</i>"]

    subgraph CPU ["CPU container — ~1/10 the hourly cost of GPU"]
        direction TB
        FF["<b>frame extraction</b><br/>HDR (PQ / HLG) → tone-map to SDR BT.709<br/>sample at 4× fps, keep the sharpest frame per<br/>window by variance of Laplacian → clean 2 fps"]
        C1["<b>COLMAP SfM</b><br/>OPENCV, one shared camera<br/>BSD · 30–60 min"]
        C3["<b>MASt3R-SfM</b><br/>learned solver · GPU-minutes<br/>⚠ non-commercial, eval only"]
        NC["<b>NeRFCapture converter</b><br/>y-up → z-up · portrait auto-upright<br/>from gravity · fixed-pose triangulation"]
        AL["<b>_align_and_scale_colmap</b> — the hard part<br/>filter reproj err ≤ 2.0, track ≥ 4 · median camera-up → +z<br/>anchor floor so camera height = 1.5 m"]
        G{"chunk size<br/>2.2 – 3.8 m ?"}

        FF --> C1
        FF --> C3
        C1 --> AL
        C3 --> AL
        AL --> G
        NC -->|"already metric<br/>+ gravity-aligned"| G
    end

    V --> FF
    Z --> NC

    G -->|yes| RC
    G -->|no| X["⛔ <b>abort before any GPU spend</b>"]

    RC["<b>GenRecon</b> on A100-80GB · chunked generative reconstruction<br/><i>upstream, TUM</i>"]
    BK["<b>texture bake</b> · 4096² per chunk"]
    RC --> BK

    BK --> OUT["✅ <b>scene.glb</b> — 300k faces web · 1.5M hero"]

    classDef mine fill:#dbeafe,stroke:#1d4ed8,stroke-width:1px,color:#0f172a
    classDef upstream fill:#ede9fe,stroke:#6d28d9,stroke-width:1px,color:#0f172a
    classDef gate fill:#fed7aa,stroke:#c2410c,stroke-width:2px,color:#0f172a
    classDef bad fill:#fecaca,stroke:#b91c1c,stroke-width:1px,color:#0f172a
    classDef good fill:#bbf7d0,stroke:#15803d,stroke-width:2px,color:#0f172a
    classDef io fill:#f1f5f9,stroke:#475569,stroke-width:1px,color:#0f172a

    class FF,C1,C3,NC,AL mine
    class RC,BK upstream
    class G gate
    class X bad
    class OUT good
    class V,Z io

    style CPU fill:#fbfcfe,stroke:#cbd5e1,stroke-width:1px,color:#475569
```

<sup>Blue = built here · purple = upstream GenRecon · amber = the gate that refuses bad input before it costs GPU time.</sup>

Everything up to the gate runs on CPU, at roughly a tenth the hourly cost of a GPU
container. Nothing reaches the A100 until the inputs have been proven good — and the
ARKit path bypasses the alignment heuristic entirely, because its poses arrive metric and
gravity-aligned already.

## Three ways to get camera poses

| Path | Solver | Time | Why it exists |
|---|---|---|---|
| `modal_genrecon.py` | COLMAP, OPENCV single shared camera | CPU, 30–60 min | Default. BSD-licensed, commercially clean. One camera constrained by every frame gives a far better focal estimate than per-frame calibration — which directly sharpens the projected conditioning. |
| `modal_nerfcapture.py` | ARKit VIO, no SfM at all | minutes | Poses arrive already metric and gravity-aligned, so the entire alignment heuristic is skipped. Only a y-up→z-up rotation and fixed-pose triangulation. **This is the commercially clean long-term path.** |
| `modal_mast3r.py` | MASt3R-SfM | GPU minutes | The upstream authors' own smartphone solver. Registers frames on blurry or textureless captures where COLMAP fails. ⚠ CC BY-NC-SA — evaluation only. |

The NeRFCapture converter was the fiddliest piece: the app always exports
landscape-sensor-oriented images regardless of how the phone was held, so the converter
**detects the hold from the ARKit gravity vector and auto-uprights portrait captures** —
rotating the PNGs, swapping `fx`/`fy`, remapping `cx`/`cy`, and right-multiplying the
camera-to-world matrix by `Rz(∓90°)`. I verified the pairing numerically with a 200-trial
synthetic projection test rather than by eye, because an axis convention bug of this kind
produces output that looks plausible and is wrong.

## Engineering notes worth reading

- **The build is the artifact.** torch 2.6 / cu126 with flash-attn 2.7.3 — and specifically
  the `cxx11abiTRUE` wheel, since the FALSE-ABI wheel dies at the first attention call with
  an undefined-symbol error. Image layers are ordered so new dependencies append at the end
  and never invalidate the 20–60 minute CUDA compile.
- **Backups that are actually verified.** Every destructive action first backs the previous
  experiment up to Drive via rclone and **aborts unless the backup verifies** by md5. Closing
  that loop caught a real gap: the GLB had been uploading unverified, because renaming it for
  generational storage hid it from `rclone check`. It now gets an explicit hash comparison.
- **A silent-failure guard.** The chunk cache is cleared before every run, because the
  upstream assembler will otherwise resume from stale per-chunk GLBs and hand back a
  confident, wrong result. Identical scene bounds across two different runs is the tell.
- **Cheap iteration.** `--action bake` re-runs only the GLB conversion from saved tensors, so
  changing decimation or smoothing costs seconds instead of a full reconstruction.

## Honest status

This is a working research prototype, not a product.

Quality is bounded by, in order: pose accuracy, the sharpness of the single conditioning
frame each chunk happens to draw, and bake decimation. The metric-scale anchor is still a
heuristic (1.5 m camera height); the ARKit path in `modal_nerfcapture.py` is the principled
replacement for it.

Capture technique turned out to matter as much as anything in the code — enough that
[`docs/HIGH_IMPACT_HINTS.md`](docs/HIGH_IMPACT_HINTS.md) ends with a capture checklist derived
from the training distribution. Three of my own early takes failed for reasons that were
entirely avoidable: one shot under a single lamp at night, one panned so fast it collapsed
into seconds of motion blur, one aimed at blank walls with no structure in frame.

## Running it

```bash
pip install modal && modal token new
modal run modal_genrecon.py::main --action setup                   # once: build image + checkpoints
modal volume put genrecon-data ./room.mp4 /scenes/myroom/video.mp4
modal run modal_genrecon.py::main --action prepare --scene myroom  # CPU: frames + COLMAP + alignment
modal run modal_genrecon.py::main --action run --scene myroom      # GPU: reconstruct + bake
modal volume get genrecon-data /outputs/myroom/scene.glb ./scene.glb
```

Requires a Modal account and a Hugging Face token (DINOv3 is a gated repo). The first build
compiles CUDA extensions and takes 20–60 minutes; every run afterwards starts in seconds.

## Repo map

```
modal_genrecon.py          the whole pipeline — image, prepare, reconstruct, bake, backup
modal_nerfcapture.py       ARKit poses → GenRecon layout, no SfM
modal_mast3r.py            MASt3R-SfM pose path (non-commercial, evaluation only)
CLAUDE.md                  working notes + the invariants that must never regress
docs/PIPELINE_NOTES.md     how this pipeline works, and why each decision was made
docs/HIGH_IMPACT_HINTS.md  quality levers ranked by expected gain + capture checklist
docs/LICENSE_AUDIT.md      component-by-component commercial-use analysis
```

## License

My code is MIT — see [LICENSE](LICENSE).

**The assembled pipeline is not commercially usable**, and that is deliberate to state up
front. The texture bake depends on nvdiffrast, whose NVIDIA license permits research and
evaluation only, and it runs on every single reconstruction. The optional MASt3R path is
CC BY-NC-SA. Research, evaluation, personal, and portfolio use are permitted by every
license in the chain.

[NOTICE](NOTICE) lists every third-party component. [docs/LICENSE_AUDIT.md](docs/LICENSE_AUDIT.md)
works through what would have to change to clear a commercial path — including the finding
that the nvdiffrast dependency is forward-only, and therefore replaceable with a
BSD-licensed rasterizer in days rather than being a rebuild.
