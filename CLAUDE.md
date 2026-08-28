# CLAUDE.md — GenRecon Modal project

App for real-estate agents: phone walkthrough video → near-true 3D GLB of the property.
Backend = TUM's GenRecon (Trellis.2-based chunked scene generation) running on Modal.
This directory holds the Modal driver + local test artifacts; the GenRecon repo itself is
cloned INSIDE the Modal image at `/opt/GenRecon` (rebuild image to pick up repo changes).

## Read first

All hard-won knowledge lives in `docs/` — consult before touching quality-relevant code:

- `docs/HIGH_IMPACT_HINTS.md` — ranked quality levers + capture checklist. Start here.
- `docs/PIPELINE_NOTES.md` — how OUR modal_genrecon.py works and why.
- `docs/LICENSE_AUDIT.md` — ⚠ COMMERCIAL BLOCKERS. Prototype/portfolio use is fully
  licensed; a PAID product is NOT (nvdiffrast non-commercial at bake, checkpoint +
  training-data provenance). Read before any commercialization move or "ship it" advice.

## Files

- `modal_genrecon.py` — the entire pipeline (image build, checkpoint setup, prepare =
  ffmpeg+COLMAP+alignment, reconstruct, bake). Single file by design.
- `videos/`, `output/` — local captures and downloaded GLBs. Gitignored: they are large,
  and the captures are real interiors. Never read them into context.
- Volume `genrecon-data`: `/data/scenes/<name>/`, `/data/outputs/<name>/`, `/data/checkpoints/`.

## Commands

```
modal run modal_genrecon.py::main --action setup                    # once: checkpoints
modal volume put genrecon-data ./room.mp4 /scenes/<name>/video.mp4
modal run modal_genrecon.py::main --action prepare --scene <name>   # CPU: frames+COLMAP+align
modal run modal_genrecon.py::main --action run --scene <name>       # GPU: reconstruct+bake
modal run modal_genrecon.py::main --action run --scene <name> --save-imgs --seed 43  # + cond2d audit / seed reroll
modal run modal_genrecon.py::main --action bake --scene <name> --simplify 1500000  # re-bake only
modal run modal_genrecon.py::main --action backup --scene <name>            # manual Drive backup
modal run modal_genrecon.py::main --action backup --scene <name> --purge    # backup, verify, then delete /outputs/<name> from volume
modal run modal_genrecon.py::main --action verify --scene <name>            # check volume vs Drive backup (no writes)
# --force bypasses the chunk-size gate (prepare & run); --min-points N rescues dropped chunks
# prepare/run/bake AUTO-BACKUP the previous experiment to Google Drive first and abort if
# the backup fails (needs `gdrive-backup` Modal secret — see PIPELINE_NOTES §backups);
# --skip-backup opts out. AUTO-backup never purges; --purge is manual-only (bake needs
# to_glb_inputs.pt on the volume). scene.glb is md5-verified (copyto hides it from check).
modal volume get genrecon-data /outputs/<name>/scene.glb ./scene.glb
# NeRFCapture path (ARKit poses, no SfM — portrait hold OK, auto-uprighted):
modal volume put genrecon-data ./capture.zip /scenes/<name>/nerfcapture.zip
modal run modal_nerfcapture.py::main --action prepare --scene <name>   # then normal run/bake
# MASt3R-SfM path (authors' smartphone solver; GPU; NON-COMMERCIAL license — testing only):
modal run modal_mast3r.py::main --action prepare --scene <name>        # writes colmap_mast3r/
modal run modal_genrecon.py::main --action run --scene <name> --colmap-subdir colmap_mast3r
```

## Invariants — do not break

1. **z-up + metric world**: GenRecon assumes floor-anchored, gravity-aligned, ~metric COLMAP
   models (trained on 2.7–3.0 m chunks). `_align_and_scale_colmap` enforces this (incl.
   point pre-filter err≤2.0/track≥4). Gate: `chunk_size @1.08 ≈ X m` must be ≈ 2.7–3.0 m —
   HARD-enforced at prepare and run since 2026-07-19 (`--force` bypass); never remove it.
2. **Always clear `<out>/chunks/` before reconstruct/bake** (already in code) — the bake
   silently resumes from stale per-chunk GLBs otherwise.
3. **COLMAP images.txt is strictly 2 lines per image and the POINTS2D line may be EMPTY** —
   never pair header/points lines by filtering blank lines; NAME may contain spaces
   (split maxsplit=9).
4. Keep the README smartphone flags on reconstruct: `--mode Iphone --num_imgs_per_scene 999
   --chunk_size_factor 1.08 --stat_std_ratio 3.0 --radius_nb_points 7 --radius_m 0.2
   --pipeline_config configs/pipelines/texture.json --proj_batch_voxels 2048`, and never add
   `--center_crop` (would halve the conditioning pool).
5. flash-attn must be the **cxx11abiTRUE** wheel (official torch 2.6 wheels are TRUE-ABI);
   the FALSE wheel fails at the first attention call.
6. Modal image layers are ordered for cache survival — append new deps as NEW `.run_commands`
   layers at the end; don't edit early layers casually (20–60 min rebuild).

## Conventions

- "Iphone" mode is generic (any phone). Don't fork GenRecon for device support; fix inputs
  in `prepare_scene` instead.
- Quality debugging order: prepare log gate → `chunk_layout.png` → `clean_points.ply` →
  `--save_imgs` cond2d audit → seed reroll → sampler/bake knobs. (Rationale in
  docs/HIGH_IMPACT_HINTS.md.)
- GPU time is the expensive resource: validate inputs on the CPU container first; use
  `--action bake` for anything that only changes GLB conversion.
