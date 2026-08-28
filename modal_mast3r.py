"""
MASt3R-SfM prepare for GenRecon (the authors' own smartphone path — their
run_mast3r_sfm.py was never released; GenRecon repo still frozen at eaf1468,
re-verified 2026-07-20. This is our implementation).

Learned SfM: robust where COLMAP dies (textureless walls, blur, sparse coverage),
registers ALL frames, GPU-minutes instead of CPU-hour. Writes the COLMAP text
model to /scenes/<name>/colmap_mast3r/ then runs the SAME alignment + gate as the
main driver. Reconstruct against it with:

  uv run modal run modal_mast3r.py::main --action prepare --scene <name>
  uv run modal run modal_genrecon.py::main --action run --scene <name> --colmap-subdir colmap_mast3r

Uses frames from <scene>/rgb/ if present (run the normal prepare first for
identical-frames A/B); falls back to a plain 2 fps ffmpeg extraction otherwise.

LICENSE WARNING: mast3r code AND checkpoints are CC BY-NC-SA 4.0 —
NON-COMMERCIAL ONLY. Fine for this experiment; do NOT ship in the product
without a Naver license.
"""

import modal

from modal_genrecon import image, vol, VOL_PATH, GPU_TYPE, _align_and_scale_colmap

# mast3r + dust3r on top of the cached GenRecon image (appended layers, cache-safe).
# curope CUDA kernels: best-effort build (nvcc present, arch 8.0); dust3r falls
# back to a slower pytorch RoPE automatically if the build failed.
mast3r_image = (
    image
    .run_commands(
        "git clone --recursive https://github.com/naver/mast3r /opt/mast3r",
        "pip install -r /opt/mast3r/requirements.txt "
        "-r /opt/mast3r/dust3r/requirements.txt",
        "cd /opt/mast3r/dust3r/croco/models/curope && "
        "python setup.py build_ext --inplace || "
        "echo 'curope build failed - slow pytorch RoPE fallback will be used'",
    )
    .env({"PYTHONPATH": "/opt/mast3r:/opt/mast3r/dust3r"})
    # container deserializes this module remotely -> modal_genrecon must import there
    .add_local_python_source("modal_genrecon")
)

app = modal.App("genrecon-mast3r")

MODEL_ID = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
MAX_POINTS = 200_000


@app.function(image=mast3r_image, gpu=GPU_TYPE, cpu=8.0, memory=32768,
              volumes={VOL_PATH: vol}, timeout=60 * 60)
def prepare_mast3r(scene: str, window: int = 5, force: bool = False):
    """frames -> MASt3R-SfM (sparse global alignment) -> colmap_mast3r/ text model
    -> same z-up/metric alignment + chunk-size gate as the COLMAP path."""
    import os, glob, subprocess, shutil
    import numpy as np
    import torch
    from PIL import Image as PILImage

    os.environ["HF_HOME"] = f"{VOL_PATH}/hf_cache"   # checkpoint cached on the volume
    root = f"{VOL_PATH}/scenes/{scene}"
    imgs_dir = f"{root}/rgb"

    # frames: prefer the main prepare's output (sharpest-frame + HDR handled there)
    if not (os.path.isdir(imgs_dir) and glob.glob(f"{imgs_dir}/*")):
        vids = sorted(glob.glob(f"{root}/video.*"))
        assert vids, f"no rgb/ frames and no video.* in {root}"
        print("[mast3r] rgb/ missing -> plain 2 fps extraction (for sharpest-frame "
              "+ HDR tone-map, run modal_genrecon prepare first)")
        os.makedirs(imgs_dir, exist_ok=True)
        r = subprocess.run(["ffmpeg", "-y", "-i", vids[0], "-vf", "fps=2",
                            "-qscale:v", "2", f"{imgs_dir}/%04d.jpg"])
        assert r.returncode == 0, "ffmpeg extraction failed"

    filelist = sorted(glob.glob(f"{imgs_dir}/*.jpg") + glob.glob(f"{imgs_dir}/*.png"))
    n = len(filelist)
    assert n >= 10, f"only {n} frames in {imgs_dir}"
    W0, H0 = PILImage.open(filelist[0]).size
    print(f"[mast3r] {n} frames @ {W0}x{H0}")

    # ── MASt3R-SfM: pairwise matching + sparse global alignment ──
    from mast3r.model import AsymmetricMASt3R
    from mast3r.image_pairs import make_pairs
    from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
    from dust3r.utils.image import load_images

    model = AsymmetricMASt3R.from_pretrained(MODEL_ID).to("cuda").eval()
    vol.commit()   # persist the freshly downloaded checkpoint in hf_cache

    images = load_images(filelist, size=512, verbose=False)
    graph = f"swin-{window}" if n > window + 1 else "complete"
    pairs = make_pairs(images, scene_graph=graph, prefilter=None, symmetrize=True)
    print(f"[mast3r] scene_graph={graph} -> {len(pairs)} pairs")

    cache = "/tmp/mast3r_cache"
    shutil.rmtree(cache, ignore_errors=True); os.makedirs(cache)
    scene_ga = sparse_global_alignment(
        filelist, pairs, cache, model,
        shared_intrinsics=True,          # one phone lens, like COLMAP single_camera
        opt_depth=True, matching_conf_thr=5.0,
    )

    c2w = scene_ga.get_im_poses().detach().cpu().numpy()          # cam2world, OpenCV cam
    focals = scene_ga.get_focals().detach().cpu().numpy().reshape(-1)
    pps = scene_ga.get_principal_points().detach().cpu().numpy()  # at 512-res

    # map intrinsics from dust3r's 512-long-side (+ center crop to /16) back to full res
    s = 512.0 / max(W0, H0)
    Wp, Hp = round(W0 * s), round(H0 * s)
    W2, H2 = (Wp // 16) * 16, (Hp // 16) * 16
    ox, oy = (Wp - W2) / 2.0, (Hp - H2) / 2.0
    f0 = float(np.median(focals)) / s
    cx0 = (float(np.median(pps[:, 0])) + ox) / s
    cy0 = (float(np.median(pps[:, 1])) + oy) / s
    print(f"[mast3r] shared intrinsics @ full res: f={f0:.1f} pp=({cx0:.1f},{cy0:.1f})")

    # sparse-ish cloud: dense anchor points, confidence-masked, capped
    pts3d, depthmaps, confs = scene_ga.get_dense_pts3d(clean_depth=True)
    all_pts = []
    for p, c in zip(pts3d, confs):
        p = p.detach().cpu().numpy().reshape(-1, 3)
        c = c.detach().cpu().numpy().reshape(-1)
        all_pts.append(p[c > 2.0])
    pts = np.concatenate(all_pts, axis=0)
    if len(pts) > MAX_POINTS:
        pts = pts[np.random.default_rng(0).choice(len(pts), MAX_POINTS, replace=False)]
    print(f"[mast3r] point cloud: {len(pts)} pts (conf > 2.0)")
    assert len(pts) > 5000, "MASt3R produced almost no confident points — bad capture?"

    # metric sanity BEFORE our heuristic rescale (metric checkpoint should be ~right):
    centers = c2w[:, :3, 3]
    up_guess = -np.median(np.stack([c2w[i, :3, 1] for i in range(n)]), axis=0)
    up_guess /= np.linalg.norm(up_guess)
    cam_above = np.median(centers @ up_guess) - np.percentile(pts @ up_guess, 1.0)
    print(f"[mast3r] metric-checkpoint camera height ≈ {cam_above:.2f} m "
          "(sane: 1.0-1.8; alignment below re-anchors to 1.5 m regardless)")

    # ── write COLMAP text model ──
    out = f"{root}/colmap_mast3r"
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    with open(f"{out}/cameras.txt", "w") as f:
        f.write(f"1 PINHOLE {W0} {H0} {f0:.6f} {f0:.6f} {cx0:.6f} {cy0:.6f}\n")
    def R_to_quat(R):   # robust incl. the 180-degree (qw ~ 0) case
        qw = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
        if qw > 1e-8:
            return (qw, (R[2, 1] - R[1, 2]) / (4 * qw),
                    (R[0, 2] - R[2, 0]) / (4 * qw), (R[1, 0] - R[0, 1]) / (4 * qw))
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
        q = [0.0, 0.0, 0.0, 0.0]; q[1 + i] = s / 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + j] = (R[j, i] + R[i, j]) / s; q[1 + k] = (R[k, i] + R[i, k]) / s
        return tuple(q)

    with open(f"{out}/images.txt", "w") as f:
        for i, path in enumerate(filelist, 1):
            R = c2w[i - 1, :3, :3].T                     # w2c
            t = -R @ c2w[i - 1, :3, 3]
            qw, qx, qy, qz = R_to_quat(R)
            f.write(f"{i} {qw:.9f} {qx:.9f} {qy:.9f} {qz:.9f} "
                    f"{t[0]:.9f} {t[1]:.9f} {t[2]:.9f} 1 {os.path.basename(path)}\n\n")
    with open(f"{out}/points3D.txt", "w") as f:
        for i, p in enumerate(pts, 1):                   # ERROR=0, empty track —
            f.write(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} 200 200 200 0.0\n")
            # exactly what Iphone mode was built for (its filters expect MASt3R)

    # ── same alignment + gate as the COLMAP path (rotate up->+z, scale to 1.5 m) ──
    dz = _align_and_scale_colmap(out)
    chunk_m = dz * 1.08
    if not (2.2 <= chunk_m <= 3.8):
        msg = (f"chunk-size gate FAILED: {chunk_m:.2f} m (trained ≈ 2.7-3.0). "
               "Inspect the cloud / capture coverage; --force to bypass.")
        if force:
            print(f"[gate] {msg} — continuing (--force)")
        else:
            raise RuntimeError(msg)
    vol.commit()
    print(f"[mast3r] ready: {out}\n  next: modal run modal_genrecon.py::main "
          f"--action run --scene {scene} --colmap-subdir colmap_mast3r")
    print("[mast3r] REMINDER: CC BY-NC-SA weights — experiment only, not for the product.")


@app.local_entrypoint()
def main(action: str = "prepare", scene: str = "", window: int = 5, force: bool = False):
    if action == "prepare":
        assert scene, "pass --scene <name>"
        prepare_mast3r.remote(scene, window, force)
    else:
        raise SystemExit("action must be: prepare")
