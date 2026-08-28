# High-Impact Hints — ranked by expected quality gain

Derived from a deep-dive on the GenRecon paper and its upstream source — the training
distribution, the chunker, the conditioning selector, the sampler, and the bake.

## Tier 1 — make-or-break (already handled, never regress)

1. **z-up, floor-anchored, ~metric COLMAP world.** The model only ever saw 2.7–3.0 m,
   floor-anchored, gravity-aligned chunks. Sanity gate before any GPU run:
   `prepare` must print `chunk_size @1.08 ≈ 2.7–3.0 m`. Wrong frame/scale = shredded output.
2. **`texture.json` pipeline config** (tex CFG 5.0). The only diff vs original.json, and the
   authors' setting for real captures. Without it, textures go muddy.
3. **Clear `<out>/chunks/` before every run/bake** — chunked_to_glb silently reassembles
   stale per-chunk GLBs (identical bounds across runs = the tell).
4. **Two-crop expansion on** (do NOT pass `--center_crop`) — doubles the conditioning pool
   and covers the full sensor FOV.

## Tier 2 — biggest remaining wins

5. **Pre-filter COLMAP points: reproj error ≤ 2.0, track length ≥ 4.** `Iphone` mode disables
   these (built for MASt3R's error=0 output); with real COLMAP we run unprotected — and
   window reflections are exactly what fails both tests. Add to `_align_and_scale_colmap`'s
   points3D.txt rewrite (row: `ID X Y Z R G B ERROR TRACK…`, track_len=(len−8)//2).
   Fixes bounds/floor/chunk-size skew in mirror/window-heavy rooms.
   **[DONE 2026-07-19** in modal driver, with auto-relax on sparse clouds; plus a HARD
   chunk-size gate (2.2–3.8 m, `--force` bypass) at both prepare and reconstruct.]
6. **Bake a hero-quality GLB tier: `--simplify_threshold 1000000`–`2000000`.** Repo CLI
   default is 2M faces/chunk; our 300k web setting decimates the ~5 mm generation 10–17×
   ("soft edges"). `bake` action makes this a cheap re-run. Texture 4096²/chunk is already max.
   **Judge quality only on a ≥1M bake — the 300k web tier hides real detail.**
7. **Audit conditioning with `--save_imgs` once per scene.** Each chunk's quality hangs on
   ONE random visible (≥40% projected area) frame → `chunk_XXX/cond2d.png`. Blurry pick =
   mushy chunk. Log line `falling back to closest camera` = chunk at risk.
   `--seed` rerolls change the picks — a legitimate per-scene polish dial (2–3 seeds, keep best).
   [2026-07-19: both flags now pass through `--action run` (`--save-imgs`, `--seed N`).]
8. **Sharpest-frame extraction.** Replace blind `fps=2` with extract-at-4×, keep the
   sharpest frame (variance of Laplacian) per window. Directly upgrades cond2d picks and
   COLMAP features. **[DONE 2026-07-19** in `prepare_scene`; logs kept-lapvar median/min.]

## Tier 3 — situational dials

9. **`--occ_threshold`** (default −1.0, logits): raise toward 0.0 to kill floaters/blobs in
   unobserved corners (the paper's hallucination mode); lower toward −2.0 to fill holes /
   recover thin structures.
10. **`--smooth_iters 3` at bake** if flat walls show the voxel "quilt" in raking light —
    feature-preserving Taubin (off by default, locks creases >25°). Iterate fast with
    `--dump_geometry_plys`.
11. **Dropped chunks = missing rooms.** `chunk_layout.png` dashed boxes; fix with more capture
    coverage there or `--min_points_per_chunk 200` (default 500).
12. **Ceiling z-extent trap**: delta_z comes from point-cloud percentiles (z 0.2–99.97).
    Textureless ceilings → too-short chunks → sliced ceilings. Capture a few upward-tilted
    frames catching fixtures/wall-tops; don't inflate chunk_size_factor to compensate.
13. **Steps experiment**: authors used 12 (Trellis.2 default). Copy texture.json → steps 25
    for all stages; occasionally crisper texture, linear GPU cost, untested by authors.

## Capture checklist (what the training distribution demands — bake into app UX)

Ground truth for "what good looks like": the authors' own teaser (`teaser_iphone.mp4`,
analyzed 2026-07-19) — ONE 56.9 s continuous **portrait** take of a small bright hotel
room, phone held two-handed at chest height, slow body rotation + small steps, deliberate
up-tilts to the slanted ceiling/skylight, always ~1–2 m off the furniture. That capture is
what produced the flat-wall, crisp-furniture teaser GLB.

- Main lens only (≈23–26 mm equiv is inside the trained 20–35 mm FF band). Never ultrawide.
  Portrait orientation is fine (the teaser is portrait); -90° displaymatrix autorotates.
- **No pinch-zoom mid-take** (lens switch breaks COLMAP single_camera). Samsung: no "Super
  Steady" (ultrawide + warping). SDR video preferred (HDR is now tone-mapped in prepare).
- 4K30, slow steady movement, good light (indoor 30 fps ≈ 1/30 s shutter → blur kills cond2d).
  **Daylight or all room lights on; never a single-lamp night capture (room1 failure);
  avoid bare bulbs/bright screens in frame** (flare, exposure swings, glare points).
- Camera height ~0.8–1.8 m (trained 0.5–2.2 m), keep ~0.5–1 m off walls/furniture (trained
  ≥0.15–0.2 m, targets ≥0.8 m away). **Never let a blank wall fill the frame** — hold
  mid-room standoff so every frame contains structure (room3 failure: ~80%-white-wall frames).
- Cover every region from multiple angles (per-chunk F-score is monotonic in views: 1→8 views
  takes 0.63→0.97); occasional up-tilt for ceiling points.
- **60–120 s per room — treat 60 s as a hard minimum** (teaser: 57 s for a ~10 m² room; our
  19–36 s takes panned 2–3× too fast and show seconds-long blur collapses); ~2 fps
  extraction ≈ trained density (1.5 imgs/m²).
- Known-weak content: glass, mirrors, >5 m ceilings (paper limitations).

## Expectation calibration

Paper numbers (ScanNet++: Chamfer 6.9 cm, F@10cm 0.78) used 8 DSLR views + high-grade COLMAP.
A phone walkthrough gives MORE per-chunk evidence than their benchmarks — our ceiling is set by
(a) pose accuracy, (b) cond2d frame sharpness, (c) bake decimation, in that order.
