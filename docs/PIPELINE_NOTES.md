# Our Modal Pipeline — Notes on modal_genrecon.py

Companion doc: [HIGH_IMPACT_HINTS.md](HIGH_IMPACT_HINTS.md).

## What it is

Single-file Modal driver for GenRecon on A100-80GB (sm_80, pinned stack as-written).
App `genrecon`, Volume `genrecon-data` mounted at `/data`:

```
/data/scenes/<name>/{video.*, rgb/, colmap/, colmap_ws/}
/data/outputs/<name>/{scene.glb, to_glb_inputs.pt, chunk_inputs.pt, chunks/, ...}
/data/checkpoints/{ss,shape,tex}/{config.json, ckpts/*.pt}   # training-run layout the loader wants
/data/hf_cache, /data/torch_ext
```

Actions: `setup` (download ckpts) | `prepare` (ffmpeg + COLMAP + alignment, CPU container) |
`run` (reconstruct + bake, GPU) | `bake` (re-bake GLB only from saved .pt inputs — cheap).

## Design decisions that matter (and why)

1. **Image is the cached CUDA build** (torch 2.6/cu126, flash-attn 2.7.3 cxx11abiTRUE — the
   FALSE-ABI wheel crashes with `undefined symbol _ZN3c105Error`), GenRecon cloned to
   `/opt/GenRecon` at build time. Repo drift requires an image rebuild (currently HEAD
   `eaf1468`, no drift).
2. **Explicit COLMAP pipeline, not automatic_reconstructor**, for one key reason:
   `--ImageReader.single_camera 1` + OPENCV model. One shared camera constrained by all
   frames → much more accurate focal than per-frame calibration → sharper projected
   conditioning. Sequential matcher (video order) with overlap 20 + quadratic long-range
   pairs; keeps the largest of multiple mapper models.
3. **`_align_and_scale_colmap`** (the make-or-break fix): GenRecon assumes a z-up,
   floor-anchored, ~metric world (established by reading the upstream training toolkit). Raw COLMAP is anchored
   to the first camera (arbitrary tilt/scale). We: **pre-filter points3D.txt (reproj error
   ≤ 2.0, track ≥ 4 — auto-relaxes to error-only, then off, if it would gut a sparse cloud;
   filtered rows are dropped from the rewritten model)**, run `colmap
   model_orientation_aligner` (best-effort), then rotate median-camera-up → +z (snap to
   nearest axis when within 45°, using min-camera-spread axis as a second vote), then scale
   so median camera height above the 1% floor percentile = **1.5 m** (training cameras were
   0.5–2.2 m, so 1.5 is mid-band). Prints the sanity gate: `chunk_size @1.08 ≈ X m` — and
   since 2026-07-19 this is a **HARD gate**: prepare raises outside [2.2, 3.8] m, and
   reconstruct re-checks the same bound from the aligned points3D.txt before spending GPU
   (`--force` bypasses both, for genuinely tall rooms). The filter matters for the scale
   too: reflection/glare outliers used to skew the floor percentile and the z-extent
   (room2's 12.18 m chunks).
4. **HDR guard in frame extraction** (added 2026-07-19): ffprobe detects PQ (`smpte2084`) /
   HLG (`arib-std-b67`) transfer; if HDR, tone-maps to SDR BT.709 via
   zscale→linear→hable→bt709 chain, falling back to plain extraction (with warning) if
   ffmpeg lacks zimg. Reason: Samsung/Pixel/iPhone HDR video dumped straight to JPEG is
   washed out → poisons DINO conditioning + texture stage. **Untested on Modal yet — check
   the log on first HDR clip** (room3.MOV is HLG 10-bit — the natural test).
4b. **Sharpest-frame extraction** (added 2026-07-19): frames are extracted at `fps × 4`
   into `rgb_dense/`, then per window of 4 the max variance-of-Laplacian frame (computed
   at ~1 MP grayscale) is kept and renumbered sequentially into `rgb/` (sequential_matcher
   stays valid; dense dir deleted). Composes with the HDR chain (same `-vf`, higher fps).
   Log line: `sharpest-frame pick: N frames @ 2 fps from 4N candidates; kept lapvar
   median=X min=Y` — a very low min still means an all-blurred window (re-shoot).
5. **Stale-chunk guard**: `<out>/chunks/` cleared before every run/bake (chunked_to_glb
   silently resumes from stale per-chunk GLBs otherwise).
6. **reconstruct flags** = README smartphone recipe exactly:
   `--mode Iphone --num_imgs_per_scene 999 --chunk_size_factor 1.08 --stat_std_ratio 3.0
   --radius_nb_points 7 --radius_m 0.2 --pipeline_config configs/pipelines/texture.json
   --proj_batch_voxels 2048`. We do NOT pass `--center_crop` (two-crop expansion active ✓).
7. **Bake**: we pass `--simplify_threshold 300000` (vs repo CLI default 2,000,000) — a
   10–17× decimation trade for web-sized GLBs ("soft edges"). `bake` action re-runs cheaply
   with any `--simplify`.

## Device support

Nothing iPhone-specific anywhere (mode name is historical). Any phone video works:
ffmpeg → COLMAP(OPENCV, single camera) → alignment → Iphone mode (which undistorts OPENCV
models itself). Android caveats live in the capture checklist (HIGH_IMPACT_HINTS §capture):
lock 1.0× lens, no pinch-zoom mid-take (breaks single_camera), no Samsung "Super Steady"
(ultrawide + warping), SDR preferred (HDR now tone-mapped), 4K30 is plenty (everything is
conditioned at 512px; 4K only helps COLMAP features).

## New run-action flags (2026-07-19)

`--action run` now also accepts: `--seed N` (rerolls per-chunk cond2d picks — polish dial),
`--save-imgs` (dumps `chunk_XXX/cond2d.png` audit images), `--min-points N` (passes
`--min_points_per_chunk` for dropped-chunk rescue), `--force` (bypass chunk-size gate).
`--action prepare` accepts `--force` too.

## Google Drive backups (2026-07-19) — evidence-destruction fix

prepare/run/bake overwrite the previous experiment in place (outputs/, colmap/). Instead of
a tag/versioning scheme on the volume (storage cost, provenance sprawl), history now lives
on Drive: before any destructive action, `main()` probes the volume client-side
(`vol.listdir`) and, if prior files exist, runs `backup_scene` (CPU container, rclone) and
**aborts the action unless the backup verifies** (`rclone check`, local md5 vs Drive md5).
`--skip-backup` opts out; `--action backup --scene X` runs one manually.

- One-time setup (user's own OAuth, done locally — never paste the token anywhere else):
  `brew install rclone && rclone authorize "drive"`, then
  `modal secret create gdrive-backup RCLONE_CONFIG_GDRIVE_TYPE=drive
  RCLONE_CONFIG_GDRIVE_SCOPE=drive RCLONE_CONFIG_GDRIVE_TOKEN='<token JSON>'`.
  rclone is configured purely via those env vars; rclone itself is image layer 9
  (appended last — no expensive rebuild).
- Drive layout: `GenRecon-backups/<scene>/<gen-tag>/` with gen-tag = args.json mtime +
  seed (= generation identity). `scene.glb` is stored as `scene-<mtime>.glb`, so re-bakes
  (300k web / 1.5M hero) accumulate under the same generation instead of clobbering.
- Incremental: rclone skips unchanged files, so repeated backups of the same experiment
  are near-free; the big `.pt` files upload once per generation.
- **Verification** (2026-07-19): every non-GLB file is `rclone check`ed (local md5 vs Drive
  md5); `scene.glb` is renamed to `scene-<mtime>.glb` via `copyto` so `check` can't see it —
  it's verified by an explicit `rclone hashsum md5` compare instead (this closed a real gap:
  the GLB used to be uploaded unverified). `--action verify --scene X` re-runs all checks
  against the existing backup with no upload/delete (exit 0 = OK, non-zero = MISMATCH).
- **Auto-delete** (2026-07-19): `--action backup --scene X --purge` deletes `/outputs/<scene>`
  from the volume ONLY after copy + check + GLB-md5 all pass (reclaims the ~0.5–1 GB `.pt`
  + GLB per generation). `colmap/` is kept (tiny text; lets you re-run without a fresh COLMAP
  solve). The AUTOMATIC pre-action backup never purges — `bake` needs `to_glb_inputs.pt` on
  the volume. After a purge, re-baking requires restoring from Drive first:
  `rclone copy <dest> /data/outputs/<scene> --exclude scene.glb --exclude 'chunks/**'`.
- NOT backed up (re-derivable from the source video): `rgb/` frames, `colmap_ws/`
  (raw solve + database.db), `chunks/` (a cache we clear by design). Keep the source
  videos safe yourself (they're local in `videos/` + on the volume).
- Fresh scenes skip the whole machinery (nothing to protect) — new users don't need the
  secret until their second run of a scene.

## NeRFCapture path (2026-07-19) — `modal_nerfcapture.py`

Separate Modal script (imports `image`/`vol` from modal_genrecon — main driver untouched)
that converts the free NeRFCapture iOS app's offline zip export into the standard
`/scenes/<name>/{rgb,colmap}` layout. ARKit poses are metric + gravity-aligned, so:
NO SfM, NO rescaling — only y-up→z-up rotation, fixed-pose `point_triangulator`
(minutes), the err≤2/track≥4 point filter, and the same chunk-size gate (validator
mode). Then normal `run`/`bake`/`backup`.

Format gotchas (verified from app source): `frames[].file_path` has no `.png` extension
(converter handles both); offline **depth export is broken upstream** (SplaTAM#59) —
`*.depth.png` ignored, cloud always comes from triangulation; images are always
landscape-sensor-oriented — the converter **detects the hold from ARKit gravity and
auto-uprights portrait captures** (rotates PNGs 90° + swaps fx/fy, remaps cx/cy, and
right-multiplies c2w by Rz(∓90°); pairing verified numerically, 200-trial synthetic
projection test). Portrait hold is the teaser's own technique — right call for small
rooms. Conversion math: `c2w_cv = W·M·diag(1,-1,-1)` with W = y-up→z-up, then invert
to w2c (`t = -R·C`). Sanity check in the log: camera height above floor should print
~1.0–1.8 m — axis bugs blow this up immediately.

## MASt3R-SfM path (2026-07-20) — `modal_mast3r.py`

The authors' own smartphone solver (their script was never released; GenRecon repo
re-checked 2026-07-20, still frozen at eaf1468). Standalone Modal script: extends the
shared image with naver/mast3r (+dust3r), runs `sparse_global_alignment`
(`swin-5` pairs, `shared_intrinsics=True`, metric ViT-L checkpoint via HF into
hf_cache), writes `<scene>/colmap_mast3r/` (PINHOLE, ERROR=0 + empty tracks — exactly
what Iphone mode's disabled filters were built for), then the SAME
`_align_and_scale_colmap` + gate. Consume with `--action run --colmap-subdir
colmap_mast3r`. Uses existing rgb/ frames when present (identical-frames A/B vs
COLMAP); plain 2 fps extraction fallback otherwise. Logs the metric-checkpoint camera
height before the 1.5 m re-anchor (scale sanity comparison). Runtime: GPU minutes vs
COLMAP's CPU 30–60 min; registers all frames on blur/textureless captures.
**⚠ LICENSE: mast3r code AND weights are CC BY-NC-SA (non-commercial). Experiment
only — a commercial product needs a Naver license or a different solver.**

## Known gaps / next levers

- Scale anchor is a heuristic (1.5 m camera height). Robust alternative long-term: ARCore/
  ARKit capture app → gravity-aligned metric poses for free, skip SfM.
- MASt3R-SfM fallback when COLMAP fails (authors' own path; layout `<scene>/rgb` +
  `<scene>/colmap_mast3r/*.txt`, PINHOLE, needs same alignment pass).
- HDR tone-map chain + sharpest-frame selection still unverified on Modal (first
  prepare run of room3.MOV exercises both).
- Test scenes so far: three rooms (capture videos are kept local — they are real
  interiors and are not committed). **Every output produced before the alignment fixes
  landed — 12.18 m chunks, factor 1.11, no point pre-filter — is NOT valid quality
  evidence** and is superseded. The capture-quality audit of those takes, against the
  authors' own teaser capture, is in HIGH_IMPACT_HINTS §capture.
