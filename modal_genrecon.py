"""
GenRecon on Modal — A100 (sm_80), cheapest + zero-port path.

WHY THIS SHAPE
--------------
* A100 80GB = compute capability 8.0, which GenRecon's PINNED stack supports as-written
  (torch 2.6 / cu126, flash-attn 2.7.3). No Blackwell forward-port, no arch patching.
* The heavy CUDA build lives in the Image and is CACHED after the first build — you pay the
  ~20-60 min compile once. Every run after that starts in seconds.
* Checkpoints + your scenes + outputs live on a persistent Volume, versioned separately from
  the image (they're large and change independently).

ONE-TIME SETUP
--------------
  pip install modal
  modal token new                       # authenticate
  modal run modal_genrecon.py::main --action setup      # builds image + downloads checkpoints

UPLOAD A SCENE  (raw phone photos OR video)
-------------------------------------------
  # a) a folder of images:
  modal volume put genrecon-data ./my_room /scenes/my_room/images
  # b) or a single video — upload it, then let COLMAP prep it:
  modal volume put genrecon-data ./my_room.mp4 /scenes/my_room/video.mp4

PREP CAMERA POSES  (runs ffmpeg if needed, then COLMAP)
------------------------------------------------------
  modal run modal_genrecon.py::main --action prepare --scene my_room

RECONSTRUCT  → produces /outputs/my_room/scene.glb on the Volume
---------------------------------------------------------------
  modal run modal_genrecon.py::main --action run --scene my_room

DOWNLOAD THE RESULT
-------------------
  modal volume get genrecon-data /outputs/my_room/scene.glb ./scene.glb

NOTE: verify the three checkpoint URLs/filenames against the TUM listing
(https://kaldir.vc.cit.tum.de/genrecon/) — adjust CKPT_URLS below if they differ.
The first `run` also JIT-compiles nvdiffrast into the Volume cache, so run #1 is slower.
"""

import modal

# ---- config -------------------------------------------------------------------
CUDA_ARCH = "8.0"                 # A100 = sm_80. (H100 -> "9.0"; both use the pinned stack.)
GPU_TYPE  = "A100-80GB"           # cheapest sensible option for this workload
VOL_PATH  = "/data"

CKPT_URLS = {
    "sparse_structure.pt": "https://kaldir.vc.cit.tum.de/genrecon/sparse_structure.pt",
    "shape_slat.pt":       "https://kaldir.vc.cit.tum.de/genrecon/shape_slat.pt",
    "texture_slat.pt":     "https://kaldir.vc.cit.tum.de/genrecon/texture_slat.pt",
}

# ---- image (the cached CUDA build) --------------------------------------------
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.2-devel-ubuntu22.04", add_python="3.10"
    )
    .apt_install(
        "git", "wget", "cmake", "build-essential", "ninja-build",
        "libjpeg-dev", "libx11-6", "ffmpeg", "colmap",
    )
    # arch pinned so extensions compile for sm_80 on the (GPU-less) build machine.
    # TORCH_EXTENSIONS_DIR only matters at RUNTIME (nvdiffrast JIT-compiles on first use);
    # the Volume isn't mounted during image build, and nothing JIT-compiles then — that's fine.
    .env({"TORCH_CUDA_ARCH_LIST": CUDA_ARCH,
          "FORCE_CUDA": "1",
          "TORCH_EXTENSIONS_DIR": f"{VOL_PATH}/torch_ext"})  # JIT cache -> Volume (runtime)
    # 1) torch first, so extensions build against it
    .run_commands(
        "pip install torch==2.6.0 torchvision==0.21.0 "
        "--index-url https://download.pytorch.org/whl/cu126"
    )
    # 2) basic python deps (mirrors setup.sh --basic)
    .run_commands(
        "pip install imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja "
        "trimesh transformers==4.57.3 gradio==6.0.1 tensorboard pandas lpips zstandard "
        "kornia timm Pillow",
        "pip install 'git+https://github.com/EasternJournalist/utils3d.git"
        "@9a4eb15e4021b67b12c460c7057d642626897ec8'",
    )
    # 3) flash-attn — use the OFFICIAL prebuilt wheel (torch2.6 / cu12 / cp310 / cxx11abi FALSE)
    #    so nothing compiles on Modal's CPU builder. MAX_JOBS caps RAM if it ever falls back
    #    to source. If this wheel 404s, check the v2.7.3 release page for the right tag:
    #    https://github.com/Dao-AILab/flash-attention/releases/tag/v2.7.3
    .run_commands(
        "pip install "
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/"
        "flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl "
        "|| MAX_JOBS=4 pip install flash-attn==2.7.3 --no-build-isolation"
    )
    # 4) clone GenRecon (pulls the o-voxel submodule via --recursive)
    .run_commands(
        "git clone -b main --recursive "
        "https://github.com/kasothaphie/GenRecon.git /opt/GenRecon"
    )
    # 5) build tooling that --no-build-isolation builds need but don't get automatically.
    #    - wheel: fixes "error: invalid command 'bdist_wheel'"
    #    - clang: Modal's standalone Python was built with clang, so distutils links
    #      extensions with clang++ ("error: command 'clang++' failed: No such file or
    #      directory"). Installed HERE (late layer) so torch/flash-attn caches survive.
    .run_commands(
        "apt-get update && apt-get install -y clang",
        "pip install wheel setuptools ninja",
    )
    # 6) the five CUDA extensions, all built for sm_80
    .run_commands(
        "pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git",
        "pip install --no-build-isolation "
        "git+https://github.com/JeffreyXiang/nvdiffrec.git@renderutils",
        "pip install --no-build-isolation git+https://github.com/JeffreyXiang/CuMesh.git",
        "pip install --no-build-isolation git+https://github.com/JeffreyXiang/FlexGEMM.git",
        "pip install --no-build-isolation /opt/GenRecon/o-voxel",
    )
    # 7) runtime deps the inference code imports that setup.sh --basic missed
    #    (matplotlib/plyfile: top-level imports; open3d: LAZY import inside
    #    get_chunks._get_clean_points — needs libgl/libgomp to import headless.
    #    Appended LAST so all cached layers above are untouched)
    .run_commands(
        "apt-get update && apt-get install -y libgl1 libgomp1",
        "pip install matplotlib plyfile open3d",
    )
    # 8) FIX flash-attn ABI: torch 2.6 official wheels use CXX11_ABI=1 (see
    #    -D_GLIBCXX_USE_CXX11_ABI=1 in the extension build logs), but layer 3
    #    installed the cxx11abiFALSE wheel -> "undefined symbol: _ZN3c105Error..."
    #    at first real attention call. Reinstall the TRUE-ABI wheel as a final
    #    layer so all cached layers above survive.
    .run_commands(
        "pip install --force-reinstall --no-deps "
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/"
        "flash_attn-2.7.3+cu12torch2.6cxx11abiTRUE-cp310-cp310-linux_x86_64.whl"
    )
    # 9) rclone, for Google Drive backups (backup_scene). Ubuntu's packaged 1.53
    #    is 2020-vintage; use the current upstream deb. Appended LAST: cache-safe.
    .run_commands(
        "wget -q https://downloads.rclone.org/rclone-current-linux-amd64.deb "
        "-O /tmp/rclone.deb && apt-get install -y /tmp/rclone.deb && rm /tmp/rclone.deb"
    )
)

app = modal.App("genrecon")
vol = modal.Volume.from_name("genrecon-data", create_if_missing=True)


# ---- 1. download checkpoints (run once) ---------------------------------------
@app.function(image=image, volumes={VOL_PATH: vol}, timeout=60 * 30)
def download_checkpoints():
    import os, subprocess
    dst = f"{VOL_PATH}/checkpoints"
    os.makedirs(dst, exist_ok=True)
    for name, url in CKPT_URLS.items():
        out = f"{dst}/{name}"
        if os.path.exists(out) and os.path.getsize(out) > 0:
            print(f"[skip] {name} already present"); continue
        print(f"[get ] {name}")
        # wget with retries — the TUM host occasionally rate-limits
        subprocess.run(
            ["wget", "-c", "--tries=5", "--timeout=60", "-O", out, url], check=True
        )
        # sanity: a real checkpoint is hundreds of MB; a tiny file is an error page
        size_mb = os.path.getsize(out) / 1e6
        if size_mb < 10:
            raise RuntimeError(
                f"{name} is only {size_mb:.1f} MB — likely a failed download or wrong "
                f"URL. Verify against https://kaldir.vc.cit.tum.de/genrecon/ and fix "
                "CKPT_URLS at the top of this file."
            )
    vol.commit()
    print("checkpoints ready:", os.listdir(dst))


# ---- 2a. gravity-align + metric-scale the COLMAP model -------------------------
# GenRecon's Iphone-mode chunker assumes a z-up, roughly-metric world: it derives
# chunk_size from the floor→ceiling z-extent (trained chunks ≈ 3 m) and cleans the
# point cloud with metric radii. COLMAP's automatic_reconstructor instead anchors
# the world to the FIRST CAMERA (arbitrary tilt, arbitrary scale) — feeding that in
# produced 12 m sideways chunks and a shredded point cloud. This rewrites the TXT
# model so z is up and units are ~meters.
def _align_and_scale_colmap(txt_dir: str, assumed_cam_height_m: float = 1.5):
    import numpy as np, shutil

    def quat_to_R(qw, qx, qy, qz):
        return np.array([
            [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
            [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
            [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy)],
        ])

    def R_to_quat(R):
        qw = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
        if qw > 1e-8:
            qx = (R[2, 1] - R[1, 2]) / (4*qw); qy = (R[0, 2] - R[2, 0]) / (4*qw)
            qz = (R[1, 0] - R[0, 1]) / (4*qw)
        else:  # rare 180° case
            i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
            j, k = (i + 1) % 3, (i + 2) % 3
            s = np.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
            q = [0.0, 0.0, 0.0, 0.0]; q[1 + i] = s / 4
            q[0] = (R[k, j] - R[j, k]) / s
            q[1 + j] = (R[j, i] + R[i, j]) / s; q[1 + k] = (R[k, i] + R[i, k]) / s
            qw, qx, qy, qz = q
        return qw, qx, qy, qz

    # ── parse images.txt: strictly 2 lines per image (header, then POINTS2D —
    # which is EMPTY for images with no 2D points, so never pair by filtering
    # blank lines) ──
    with open(f"{txt_dir}/images.txt") as f:
        img_lines = f.readlines()
    cam_ups, cam_centers, hdr_info = [], [], []
    i = 0
    while i < len(img_lines):
        s = img_lines[i].strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        parts = img_lines[i].strip().split(maxsplit=9)   # strip: keep NAME newline-free
        qw, qx, qy, qz = (float(x) for x in parts[1:5])
        t = np.array([float(parts[5]), float(parts[6]), float(parts[7])])
        R = quat_to_R(qw, qx, qy, qz)
        cam_ups.append(-R.T[:, 1])           # phone "up" in world coords
        cam_centers.append(-R.T @ t)
        hdr_info.append((i, R, t, parts))
        i += 2                                # skip the POINTS2D line, even when blank
    cam_ups = np.array(cam_ups); cam_centers = np.array(cam_centers)

    # ── parse + pre-filter points3D.txt ──
    # Row: ID X Y Z R G B ERROR TRACK(IMAGE_ID POINT2D_IDX)*. GenRecon's Iphone mode
    # has its reproj-error/track filters DISABLED (built for MASt3R's error=0 output),
    # so with real COLMAP we must filter here: bad triangulations (window reflections,
    # screen glare, sky) inflate the z-extent percentiles -> oversized chunks
    # (the room2 12.18 m failure) and a skewed floor/scale estimate.
    MAX_REPROJ_ERR, MIN_TRACK_LEN = 2.0, 4   # authors' ScanNet values
    pt_rows = []   # (raw_line, xyz|None, err, track_len)
    n_pts = 0
    with open(f"{txt_dir}/points3D.txt") as f:
        for line in f:
            st = line.strip()
            if not st or st.startswith("#"):
                pt_rows.append((line, None, 0.0, 0))
                continue
            p = st.split()
            xyz = [float(p[1]), float(p[2]), float(p[3])]
            err, track = float(p[7]), (len(p) - 8) // 2
            n_pts += 1
            pt_rows.append((line, xyz, err, track))

    def _kept(err_max, track_min):
        return [x is not None and e <= err_max and t >= track_min
                for _, x, e, t in pt_rows]
    keep = _kept(MAX_REPROJ_ERR, MIN_TRACK_LEN)
    if sum(keep) < max(2000, 0.1 * n_pts):
        print("[align] track filter would gut the cloud; relaxing to error-only")
        keep = _kept(MAX_REPROJ_ERR, 0)
    if sum(keep) < max(1000, 0.05 * n_pts):
        print("[align] WARNING: point filter disabled entirely (cloud too sparse) — "
              "z-extent may be inflated if reflections are present")
        keep = [x is not None for _, x, _, _ in pt_rows]
    print(f"[align] point pre-filter (err<={MAX_REPROJ_ERR}, track>={MIN_TRACK_LEN}): "
          f"kept {sum(keep)}/{n_pts}")
    pts = np.array([x for (_, x, _, _), k in zip(pt_rows, keep) if k and x is not None])

    # ── choose the up direction ──
    # Signal 1: median camera-up (phones are held roughly upright).
    up_med = np.median(cam_ups, axis=0); up_med /= np.linalg.norm(up_med)
    # Signal 2: walkthroughs stay at one height → camera spread is smallest along up.
    spread = cam_centers.max(0) - cam_centers.min(0)
    ax = int(np.argmin(spread))
    ax_vec = np.zeros(3); ax_vec[ax] = np.sign(up_med[ax]) or 1.0
    # Agreeing signals → snap to the axis; else trust camera-up directly.
    up = ax_vec if abs(float(up_med @ ax_vec)) > np.cos(np.radians(45)) else up_med
    print(f"[align] camera-up(median)={up_med.round(3)}, min-spread axis={'xyz'[ax]}, "
          f"chosen up={up.round(3)}")

    # minimal rotation taking `up` → +z
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(up, z); c = float(up @ z)
    if np.linalg.norm(v) < 1e-8:
        R_a = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R_a = np.eye(3) + vx + vx @ vx / (1 + c)

    # ── metric scale from camera height above floor ──
    pts_a = pts @ R_a.T
    cams_a = cam_centers @ R_a.T
    z_floor = np.percentile(pts_a[:, 2], 1.0)
    cam_h = float(np.median(cams_a[:, 2]) - z_floor)
    if cam_h <= 0.05:
        print(f"[align] WARNING: implausible camera height {cam_h:.3f}; keeping scale=1")
        s = 1.0
    else:
        s = assumed_cam_height_m / cam_h
    print(f"[align] camera height above floor = {cam_h:.2f} units -> scale {s:.3f}")

    # ── apply world transform X' = s·R_a·X and rewrite the TXT model ──
    for i, R, t, parts in hdr_info:
        R_new = R @ R_a.T
        t_new = s * t
        qw, qx, qy, qz = R_to_quat(R_new)
        parts[1:5] = [f"{q:.9f}" for q in (qw, qx, qy, qz)]
        parts[5:8] = [f"{x:.9f}" for x in t_new]
        img_lines[i] = " ".join(parts) + "\n"
    with open(f"{txt_dir}/images.txt", "w") as f:
        f.writelines(img_lines)

    k = 0
    with open(f"{txt_dir}/points3D.txt", "w") as f:
        for (line, xyz, _, _), kp in zip(pt_rows, keep):
            if xyz is None:
                f.write(line); continue
            if not kp:
                continue                      # filtered row: drop from the model
            p = line.strip().split()
            p[1:4] = [f"{x:.9f}" for x in (s * R_a @ pts[k])]
            k += 1
            f.write(" ".join(p) + "\n")

    # ── report what the chunker will see ──
    pz = s * pts_a[:, 2]
    dz = np.percentile(pz, 99.97) - np.percentile(pz, 0.2)
    print(f"[align] scene z-extent (floor→ceiling proxy) = {dz:.2f} m "
          f"-> chunk_size @1.08 ≈ {dz*1.08:.2f} m (trained ≈ 3 m)")
    return dz

# ---- 2. prepare camera poses (ffmpeg if video, then COLMAP) -------------------
# NOTE: runs on CPU — COLMAP here is CPU-only anyway, and CPU containers cost ~10x
# less than an idle A100. Give it decent cores so SfM doesn't crawl.
@app.function(image=image, cpu=16.0, memory=32768, volumes={VOL_PATH: vol},
              timeout=60 * 90)
def prepare_scene(scene: str, fps: int = 2, force: bool = False):
    """Turns /scenes/<scene>/(images|video.mp4) into a COLMAP text model at
    /scenes/<scene>/colmap/{cameras,images,points3D}.txt — the layout --mode Iphone expects
    (matches the script's --colmap_subdir default of 'colmap')."""
    import os, subprocess, glob
    # Ubuntu's colmap links Qt even for CLI commands; without a display it
    # SIGABRTs ("qt.qpa.xcb: could not connect to display"). Force headless:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    root = f"{VOL_PATH}/scenes/{scene}"
    imgs = f"{root}/rgb"  # Iphone mode expects <scene>/rgb/ (verified in inference/get_images.py)

    # extract frames if only a video was uploaded (any container ffmpeg reads:
    # video.mp4, video.mov, video.MOV, ... — upload as /scenes/<scene>/video.<ext>)
    if not (os.path.isdir(imgs) and glob.glob(f"{imgs}/*")):
        vids = sorted(glob.glob(f"{root}/video.*"))
        assert vids, f"no rgb/ frames and no video.* in {root}"
        os.makedirs(imgs, exist_ok=True)
        # Sharpest-frame extraction: blind fps=N sampling regularly hands a
        # motion-blurred frame to a chunk as its ONE cond2d view. Extract at
        # OVERSAMPLE x density, then keep the sharpest frame (variance of
        # Laplacian) per window — same final density, far sharper frames.
        OVERSAMPLE = 4
        dense = f"{root}/rgb_dense"
        os.makedirs(dense, exist_ok=True)
        # HDR guard: Samsung/Pixel/iPhone videos are often HDR10+ (PQ) or HLG.
        # Dumping those straight to JPEG yields washed-out, color-shifted frames
        # that degrade the DINO conditioning and the texture stage. Detect the
        # transfer function and tone-map to SDR BT.709 before extraction.
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=color_transfer", "-of", "csv=p=0", vids[0]],
            capture_output=True, text=True,
        )
        transfer = (probe.stdout or "").strip().lower()
        vf_sdr = f"fps={fps * OVERSAMPLE}"
        vf_hdr = (f"fps={fps * OVERSAMPLE},zscale=t=linear:npl=100,format=gbrpf32le,"
                  "zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
                  "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
        if transfer in ("smpte2084", "arib-std-b67"):
            print(f"[prep] HDR video detected (transfer={transfer}); tone-mapping to SDR")
            chains = [vf_hdr, vf_sdr]   # fall back to plain if ffmpeg lacks zimg
        else:
            chains = [vf_sdr]
        for i_chain, vf in enumerate(chains):
            for stale in glob.glob(f"{dense}/*"):   # clear partial output of a failed attempt
                os.remove(stale)
            r = subprocess.run(["ffmpeg", "-y", "-i", vids[0], "-vf", vf,
                                "-qscale:v", "2",   # high-quality JPEGs (default ~5 is soft)
                                f"{dense}/%05d.jpg"])
            if r.returncode == 0:
                break
            if i_chain + 1 < len(chains):
                print("[prep] tone-map chain failed (ffmpeg built without zimg?); "
                      "retrying plain extraction — expect muted colors from HDR source")
        else:
            raise RuntimeError(f"ffmpeg frame extraction failed for {vids[0]}")

        import shutil as _sh
        import cv2
        import numpy as np
        dense_frames = sorted(glob.glob(f"{dense}/*.jpg"))
        assert dense_frames, f"ffmpeg produced no frames from {vids[0]}"

        def _sharpness(p):
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            h, w = g.shape
            if max(h, w) > 960:                     # metric on ~1MP: robust + fast
                sc = 960 / max(h, w)
                g = cv2.resize(g, (int(w * sc), int(h * sc)),
                               interpolation=cv2.INTER_AREA)
            return float(cv2.Laplacian(g, cv2.CV_32F).var())

        picked, scores = [], []
        for i0 in range(0, len(dense_frames), OVERSAMPLE):
            win = dense_frames[i0:i0 + OVERSAMPLE]
            svals = [_sharpness(p) for p in win]
            j = int(np.argmax(svals))
            picked.append(win[j]); scores.append(svals[j])
        for stale in glob.glob(f"{imgs}/*"):
            os.remove(stale)
        for n, src_p in enumerate(picked, 1):       # renumber sequentially: keeps
            _sh.copy(src_p, f"{imgs}/{n:04d}.jpg")  # sequential_matcher valid
        _sh.rmtree(dense, ignore_errors=True)
        print(f"[prep] sharpest-frame pick: {len(picked)} frames @ {fps} fps from "
              f"{len(dense_frames)} candidates; kept lapvar median="
              f"{float(np.median(scores)):.0f} min={min(scores):.0f}")

    ws = f"{root}/colmap_ws"
    os.makedirs(ws, exist_ok=True)
    if os.path.isdir(f"{ws}/sparse/0"):
        print("[prep] reusing existing COLMAP solve at sparse/0 (delete colmap_ws to redo)")
    else:
        # Explicit pipeline instead of automatic_reconstructor for ONE key reason:
        # --ImageReader.single_camera 1. All frames come from the same phone lens,
        # but the automatic pipeline calibrates an independent camera per frame,
        # giving noisy focals -> blurry projected conditioning downstream. A shared
        # camera constrained by every frame is far more accurate.
        db = f"{ws}/database.db"
        subprocess.run(["colmap", "feature_extractor",
                        "--database_path", db, "--image_path", imgs,
                        "--ImageReader.single_camera", "1",
                        "--ImageReader.camera_model", "OPENCV",
                        "--SiftExtraction.max_num_features", "8192",
                        # CPU container: no GPU/OpenGL context, so disable SiftGPU
                        "--SiftExtraction.use_gpu", "0"], check=True)
        # video walkthrough -> sequential matching; generous overlap window plus
        # quadratic long-range pairs stand in for loop detection (no vocab tree).
        subprocess.run(["colmap", "sequential_matcher",
                        "--database_path", db,
                        "--SequentialMatching.overlap", "20",
                        "--SequentialMatching.quadratic_overlap", "1",
                        "--SiftMatching.use_gpu", "0"], check=True)
        os.makedirs(f"{ws}/sparse", exist_ok=True)
        subprocess.run(["colmap", "mapper",
                        "--database_path", db, "--image_path", imgs,
                        "--output_path", f"{ws}/sparse"], check=True)
        # mapper can emit several disconnected models (sparse/0, sparse/1, ...);
        # keep the one that registered the most images.
        import shutil as _sh
        models = sorted(glob.glob(f"{ws}/sparse/[0-9]*"))
        if len(models) > 1:
            def _n_imgs(m):
                r = subprocess.run(["colmap", "model_converter", "--input_path", m,
                                    "--output_path", m, "--output_type", "TXT"])
                if r.returncode != 0:
                    return -1
                with open(f"{m}/images.txt") as f:
                    return sum(1 for l in f if l.strip() and not l.startswith("#")) // 2
            counts = {m: _n_imgs(m) for m in models}
            best = max(counts, key=counts.get)
            print(f"[prep] mapper produced {len(models)} models {counts}; keeping {best}")
            if best != f"{ws}/sparse/0":
                _sh.rmtree(f"{ws}/sparse/0")
                _sh.move(best, f"{ws}/sparse/0")

    # COLMAP writes sparse/0 ONLY if SfM succeeded — fail loudly with advice if not.
    sparse0 = f"{ws}/sparse/0"
    if not os.path.isdir(sparse0):
        raise RuntimeError(
            f"COLMAP produced no model at {sparse0}. This usually means the capture has "
            "too little overlap or too much blur. Re-shoot with slower motion, ~2 fps "
            "extraction, and generous overlap between viewpoints, then re-run prepare."
        )

    # Manhattan-world alignment first (vanishing points → axis-aligned walls).
    # Best-effort: if it fails, the python step below still fixes up/scale from
    # camera statistics alone.
    aligned = f"{ws}/sparse_aligned"
    model_for_txt = sparse0
    os.makedirs(aligned, exist_ok=True)
    try:
        subprocess.run(["colmap", "model_orientation_aligner",
                        "--image_path", imgs,
                        "--input_path", sparse0,
                        "--output_path", aligned], check=True)
        model_for_txt = aligned
    except subprocess.CalledProcessError:
        print("[align] model_orientation_aligner failed; falling back to raw model")

    colmap_txt = f"{root}/colmap"
    os.makedirs(colmap_txt, exist_ok=True)
    subprocess.run(["colmap", "model_converter",
                    "--input_path", model_for_txt,
                    "--output_path", colmap_txt, "--output_type", "TXT"], check=True)

    # z-up + ~metric units — GenRecon's chunker breaks hard without this.
    dz = _align_and_scale_colmap(colmap_txt)

    # HONEST success check: count registered images in the model (images.txt has
    # 2 lines per registered image, after the 4-line comment header). A "model"
    # with a handful of images is a failed solve that happens to have files.
    n_frames = len(glob.glob(f"{imgs}/*"))
    with open(f"{colmap_txt}/images.txt") as f:
        n_registered = sum(1 for l in f if l.strip() and not l.startswith("#")) // 2
    print(f"COLMAP registered {n_registered}/{n_frames} frames")
    if n_registered < max(10, n_frames * 0.3):
        raise RuntimeError(
            f"COLMAP only registered {n_registered} of {n_frames} frames — the solve "
            "effectively failed. Causes: fast panning, motion blur, low light, or "
            "textureless walls. Try re-running prepare with --fps 4 for denser frames, "
            "or re-shoot: 60-90s, slow steady movement, good lighting, lots of overlap."
        )

    # HARD chunk-size gate. The model only ever saw 2.7-3.0 m floor-anchored chunks;
    # room2's 12.18 m chunks (pre-filter era) produced mush at 4x GPU cost. Refuse to
    # hand a bad world to the GPU stage. --force bypasses (e.g. genuine 4 m lofts).
    chunk_m = dz * 1.08
    if not (2.2 <= chunk_m <= 3.8):
        msg = (
            f"chunk-size gate FAILED: chunk_size @1.08 = {chunk_m:.2f} m "
            "(trained ≈ 2.7-3.0 m). The scaled point cloud does not look like a "
            "single room story. Check, in order: [align] point pre-filter counts "
            "above (reflection-heavy scene?), clean capture coverage of floor AND "
            "ceiling, registered-frame %, then inspect clean_points.ply after a "
            "--force run. Re-run with --force only if the room genuinely has this "
            "ceiling height."
        )
        if force:
            print(f"[gate] {msg} — continuing (--force)")
        else:
            raise RuntimeError(msg)
    vol.commit()
    print("poses ready:", os.listdir(colmap_txt))


# ---- 3. reconstruct → scene.glb ----------------------------------------------
@app.function(image=image, gpu=GPU_TYPE, cpu=16.0, memory=65536, volumes={VOL_PATH: vol}, timeout=60 * 60,
              secrets=[modal.Secret.from_name("huggingface")])
def reconstruct(scene: str, mode: str = "Iphone", seed: int = 42, save_imgs: bool = False,
                min_points: int = 0, force: bool = False, colmap_subdir: str = "colmap"):
    import os, subprocess, shutil
    import numpy as np
    os.environ["MPLBACKEND"] = "Agg"            # headless matplotlib
    os.environ["HF_HOME"] = f"{VOL_PATH}/hf_cache"  # cache multi-GB HF downloads on the Volume
    root = f"{VOL_PATH}/scenes/{scene}"

    # Re-check the prepare gate before spending GPU time (scenes prepared with an
    # older driver skipped it — that's how room2's 12.18 m chunks reached the GPU).
    p3d = f"{root}/{colmap_subdir}/points3D.txt"
    assert os.path.exists(p3d), f"{p3d} missing — run prepare first"
    zs = [float(l.split(maxsplit=4)[3]) for l in open(p3d)
          if l.strip() and not l.startswith("#")]
    dz = float(np.percentile(zs, 99.97) - np.percentile(zs, 0.2))
    print(f"[gate] chunk_size @1.08 ≈ {dz * 1.08:.2f} m (trained ≈ 2.7-3.0 m)")
    if not (2.2 <= dz * 1.08 <= 3.8) and not force:
        raise RuntimeError(
            f"chunk-size gate FAILED at reconstruct: {dz * 1.08:.2f} m. Re-run "
            "prepare with the current driver (point pre-filter + alignment), or "
            "pass --force for genuinely tall rooms."
        )
    # Shim for scenes prepared before the rgb/ fix: Iphone mode requires <scene>/rgb/
    if not os.path.isdir(f"{root}/rgb") and os.path.isdir(f"{root}/images"):
        shutil.move(f"{root}/images", f"{root}/rgb")
        vol.commit()

    # The loader requires a training-run layout: <run>/config.json + <run>/ckpts/model.pt
    # (load_train_config walks one dir up from the ckpt). TUM ships bare .pt files, so
    # build the layout on the volume, pairing each ckpt with its repo training config.
    ck = f"{VOL_PATH}/checkpoints"
    runs = {
        "ss":    ("sparse_structure.pt", "/opt/GenRecon/configs/gen/ss_flow_img/genrecon.json"),
        "shape": ("shape_slat.pt",       "/opt/GenRecon/configs/gen/slat_flow_img2shape/genrecon_512.json"),
        "tex":   ("texture_slat.pt",     "/opt/GenRecon/configs/gen/slat_flow_imgshape2tex/genrecon_512.json"),
    }
    for run, (pt, cfg) in runs.items():
        run_dir = f"{ck}/{run}"
        os.makedirs(f"{run_dir}/ckpts", exist_ok=True)
        if os.path.exists(f"{ck}/{pt}"):                      # migrate flat file
            shutil.move(f"{ck}/{pt}", f"{run_dir}/ckpts/{pt}")
        if not os.path.exists(f"{run_dir}/config.json"):
            shutil.copy(cfg, f"{run_dir}/config.json")
        assert os.path.exists(f"{run_dir}/ckpts/{pt}"), f"missing checkpoint {run_dir}/ckpts/{pt}"
    vol.commit()
    out  = f"{VOL_PATH}/outputs/{scene}"
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.environ["TORCH_EXTENSIONS_DIR"], exist_ok=True)

    # Stale-cache guard: chunked_to_glb resumes from <out>/chunks/chunk_NNN.glb
    # if present. Those were baked from the PREVIOUS run's inputs — with new
    # poses/points they'd get silently reassembled into scene.glb. Clear them.
    shutil.rmtree(f"{out}/chunks", ignore_errors=True)

    subprocess.run([
        "python", "reconstruct_scene.py",
        "--mode", mode,
        "--path", root,
        "--output_path", out,
        "--ss_ckpt",    f"{ck}/ss/ckpts/sparse_structure.pt",
        "--shape_ckpt", f"{ck}/shape/ckpts/shape_slat.pt",
        "--tex_ckpt",   f"{ck}/tex/ckpts/texture_slat.pt",
        "--num_imgs_per_scene", "999",
        # README-recommended smartphone-video settings: gentler outlier filters
        # (tuned for sparse phone-video COLMAP clouds) + the trained chunk ratio.
        "--chunk_size_factor", "1.08",
        "--stat_std_ratio", "3.0",
        "--radius_nb_points", "7",
        "--radius_m", "0.2",
        "--pipeline_config", "configs/pipelines/texture.json",
        "--proj_batch_voxels", "2048",
        # --seed rerolls the per-chunk cond2d view picks (legit polish dial: 2-3
        # seeds, keep best); --save_imgs dumps chunk_XXX/cond2d.png for the audit.
        "--seed", str(seed),
        # default "colmap"; "colmap_mast3r" consumes the modal_mast3r.py solve
        "--colmap_subdir", colmap_subdir,
    ]
    + (["--save_imgs"] if save_imgs else [])
    + (["--min_points_per_chunk", str(min_points)] if min_points > 0 else []),
    cwd="/opt/GenRecon", check=True)

    subprocess.run([
        "python", "chunked_to_glb.py",
        "--inputs",       f"{out}/to_glb_inputs.pt",
        "--chunk_inputs", f"{out}/chunk_inputs.pt",
        "--output_dir",   out,
        "--simplify_threshold", "300000",

    ], cwd="/opt/GenRecon", check=True)

    vol.commit()
    print("done ->", f"{out}/scene.glb")


# ---- 3b. re-bake scene.glb from existing to_glb_inputs.pt (skips generation) --
@app.function(image=image, gpu=GPU_TYPE, cpu=16.0, memory=65536, volumes={VOL_PATH: vol}, timeout=60 * 60,
              secrets=[modal.Secret.from_name("huggingface")])
def bake_glb(scene: str, simplify: int = 300_000):
    """simplify = per-chunk face cap at bake time. Chunks come out of the remesh
    at ~3-5M faces; 300k (default) decimates ~10-17x -> soft edges, small GLB.
    Repo default 5M ~= no decimation but a multi-GB file. 1M is a good middle."""
    import os, subprocess, shutil
    os.environ["MPLBACKEND"] = "Agg"
    out = f"{VOL_PATH}/outputs/{scene}"
    assert os.path.exists(f"{out}/to_glb_inputs.pt"), f"no to_glb_inputs.pt in {out} — run reconstruct first"
    os.makedirs(os.environ["TORCH_EXTENSIONS_DIR"], exist_ok=True)
    shutil.rmtree(f"{out}/chunks", ignore_errors=True)   # stale-cache guard (see reconstruct)
    subprocess.run([
        "python", "chunked_to_glb.py",
        "--inputs",       f"{out}/to_glb_inputs.pt",
        "--chunk_inputs", f"{out}/chunk_inputs.pt",
        "--output_dir",   out,
        "--simplify_threshold", str(simplify),
    ], cwd="/opt/GenRecon", check=True)
    vol.commit()
    print("done ->", f"{out}/scene.glb")


# ---- 4. backup outputs to Google Drive (rclone) --------------------------------
# One-time setup (locally, YOUR OAuth — never share the token in chat/code):
#   brew install rclone
#   rclone authorize "drive"        # opens browser, prints a token JSON when done
#   modal secret create gdrive-backup \
#     RCLONE_CONFIG_GDRIVE_TYPE=drive \
#     RCLONE_CONFIG_GDRIVE_SCOPE=drive \
#     RCLONE_CONFIG_GDRIVE_TOKEN='<paste the token JSON>'
# rclone reads the remote entirely from those env vars — no config file needed.
@app.function(image=image, cpu=4.0, memory=8192, volumes={VOL_PATH: vol},
              timeout=60 * 120, secrets=[modal.Secret.from_name("gdrive-backup")])
def backup_scene(scene: str, purge: bool = False, verify_only: bool = False):
    """Incremental, checksum-verified backup of everything prepare/run/bake would
    overwrite: /outputs/<scene> (minus chunks/, which is a cache we clear by design)
    plus /scenes/<scene>/colmap (the aligned model that produced those outputs).

    Drive layout: GenRecon-backups/<scene>/<gen-tag>/ where gen-tag identifies the
    GENERATION (args.json mtime + seed). scene.glb is stored as scene-<mtime>.glb so
    re-bakes (300k web vs 1.5M hero) accumulate instead of clobbering each other.
    Re-running on an unchanged experiment is a cheap no-op (rclone skips matches).
    NOT backed up (re-derivable from the source video): rgb/ frames, colmap_ws/
    (raw solve + database.db). Keep the videos themselves safe yourself.

    verify_only=True: no upload/delete — just check the volume against the existing
    Drive backup and report OK/MISMATCH (used by `--action verify`).
    purge=True: AFTER every copy AND checksum passes, delete /outputs/<scene> from
    the volume to reclaim storage (colmap/ is kept — it's tiny text and lets you
    re-run without a fresh COLMAP solve). Restore later with:
      rclone copy <dest> /data/outputs/<scene>  (excluding the renamed scene-*.glb)
    Only reachable via `--action backup --purge`; the automatic pre-action backup
    NEVER purges (bake needs to_glb_inputs.pt on the volume)."""
    import os, subprocess, json, datetime, shutil

    def ts(path):
        return datetime.datetime.utcfromtimestamp(
            os.path.getmtime(path)).strftime("%Y%m%d-%H%M%S")

    def md5(x):   # local path or gdrive: remote — Drive returns its stored md5, no download
        r = subprocess.run(["rclone", "hashsum", "md5", x],
                           capture_output=True, text=True, check=True)
        toks = r.stdout.split()
        return toks[0] if toks else ""

    out = f"{VOL_PATH}/outputs/{scene}"
    colmap = f"{VOL_PATH}/scenes/{scene}/colmap"
    have_out = os.path.isdir(out) and bool(os.listdir(out))
    have_colmap = os.path.isdir(colmap) and bool(os.listdir(colmap))
    if not (have_out or have_colmap):
        print(f"[{'verify' if verify_only else 'backup'}] nothing on the volume for "
              f"scene '{scene}'")
        return ""

    if have_out and os.path.exists(f"{out}/args.json"):
        with open(f"{out}/args.json") as f:
            seed = json.load(f).get("seed", "na")
        tag = f"{ts(f'{out}/args.json')}-seed{seed}"
    elif have_out:
        tag = "untagged"
    else:
        tag = "prepare-only"
    dest = f"gdrive:GenRecon-backups/{scene}/{tag}"
    rc = ["rclone", "--transfers", "8", "--drive-chunk-size", "64M",
          "--stats-one-line", "--stats", "30s"]
    glb = f"{out}/scene.glb"
    glb_remote = f"{dest}/scene-{ts(glb)}.glb" if os.path.exists(glb) else None
    excl = ["--exclude", "scene.glb", "--exclude", "chunks/**"]

    # ── verify-only path: check what's on the volume against Drive, no writes ──
    if verify_only:
        ok = True
        if have_out:
            ok &= subprocess.run(rc + ["check", "--one-way", out, dest] + excl).returncode == 0
            if glb_remote:
                same = md5(glb) == md5(glb_remote)
                print(f"[verify] scene.glb md5 {'match' if same else 'MISMATCH'}")
                ok &= same
        if have_colmap:
            ok &= subprocess.run(rc + ["check", "--one-way", colmap,
                                       f"{dest}/colmap"]).returncode == 0
        print(f"[verify] {scene} vs {dest}: {'OK' if ok else 'MISMATCH'}")
        return dest if ok else ""

    # ── backup path: copy, then verify EVERYTHING (incl. the renamed GLB) ──
    print(f"[backup] {scene} -> {dest}")
    if have_out:
        if glb_remote:   # versioned by its own mtime: bakes accumulate
            subprocess.run(rc + ["copyto", glb, glb_remote], check=True)
            if md5(glb) != md5(glb_remote):   # copyto+check misses renamed files — verify by hash
                raise RuntimeError(f"[backup] scene.glb md5 mismatch: {glb} vs {glb_remote}")
        subprocess.run(rc + ["copy", out, dest] + excl, check=True)
        subprocess.run(rc + ["check", "--one-way", out, dest] + excl, check=True)
    if have_colmap:
        subprocess.run(rc + ["copy", colmap, f"{dest}/colmap"], check=True)
        subprocess.run(rc + ["check", "--one-way", colmap, f"{dest}/colmap"], check=True)
    print(f"[backup] verified -> {dest}")

    # ── purge: only after copy+check+glb-md5 all passed above ──
    if purge and have_out:
        freed = sum(os.path.getsize(os.path.join(d, f))
                    for d, _, fs in os.walk(out) for f in fs
                    if os.path.exists(os.path.join(d, f)))
        shutil.rmtree(out, ignore_errors=True)
        vol.commit()
        print(f"[backup] purged /outputs/{scene} (~{freed/1e9:.2f} GB freed); "
              f"colmap kept. Restore: rclone copy {dest} {out} {' '.join(excl)}")
    return dest


# ---- entrypoint ---------------------------------------------------------------
@app.local_entrypoint()
def main(action: str = "setup", scene: str = "", mode: str = "Iphone", fps: int = 2,
         simplify: int = 300_000, seed: int = 42, save_imgs: bool = False,
         min_points: int = 0, force: bool = False, skip_backup: bool = False,
         purge: bool = False, colmap_subdir: str = "colmap"):

    def _has_prior(sc: str) -> bool:
        """Client-side probe: does the volume hold files a destructive action would
        overwrite? Fresh scenes return False so new users never need the Drive secret."""
        for p in (f"/outputs/{sc}", f"/scenes/{sc}/colmap"):
            try:
                if any(True for _ in vol.listdir(p)):
                    return True
            except Exception as e:
                if "not found" not in str(e).lower():
                    return True   # can't prove it's empty -> attempt backup loudly
        return False

    def _backup_first(sc: str):
        try:
            dest = backup_scene.remote(sc)
            if dest:
                print(f"[backup] previous experiment safe at {dest}")
        except Exception as e:
            raise SystemExit(
                "[backup] FAILED — refusing to overwrite the previous experiment "
                f"without a verified backup.\n  reason: {e}\n"
                "  one-time setup (your OAuth, done locally):\n"
                '    brew install rclone && rclone authorize "drive"\n'
                "    modal secret create gdrive-backup \\\n"
                "      RCLONE_CONFIG_GDRIVE_TYPE=drive RCLONE_CONFIG_GDRIVE_SCOPE=drive \\\n"
                "      RCLONE_CONFIG_GDRIVE_TOKEN='<token JSON printed by authorize>'\n"
                "  or pass --skip-backup to proceed destructively."
            )

    if action == "setup":
        download_checkpoints.remote()
    elif action == "prepare":
        assert scene, "pass --scene <name>"
        if not skip_backup and _has_prior(scene):
            _backup_first(scene)
        prepare_scene.remote(scene, fps, force)
    elif action == "run":
        assert scene, "pass --scene <name>"
        if not skip_backup and _has_prior(scene):
            _backup_first(scene)
        reconstruct.remote(scene, mode, seed, save_imgs, min_points, force, colmap_subdir)
    elif action == "bake":
        assert scene, "pass --scene <name>"
        if not skip_backup and _has_prior(scene):
            _backup_first(scene)
        bake_glb.remote(scene, simplify)
    elif action == "backup":
        assert scene, "pass --scene <name>"
        # --purge deletes /outputs/<scene> from the volume AFTER the backup verifies.
        dest = backup_scene.remote(scene, purge=purge)
        print(f"[backup] -> {dest or 'nothing to back up'}")
    elif action == "verify":
        assert scene, "pass --scene <name>"
        dest = backup_scene.remote(scene, verify_only=True)
        raise SystemExit(0 if dest else "[verify] MISMATCH or no backup found")
    else:
        raise SystemExit(
            "action must be one of: setup | prepare | run | bake | backup | verify")
