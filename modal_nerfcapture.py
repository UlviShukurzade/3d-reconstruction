"""
NeRFCapture -> GenRecon converter (ARKit poses, no SfM).

Consumes the offline .zip export of the free NeRFCapture iOS app
(github.com/jc211/NeRFCapture): ARKit poses are METRIC and GRAVITY-ALIGNED, so this
path skips COLMAP SfM entirely — only a fast fixed-pose point triangulation runs.
Writes the standard /scenes/<name>/{rgb,colmap} layout; the existing
modal_genrecon.py run/bake/backup actions work unchanged (and are NOT touched).

USAGE
-----
  # capture with NeRFCapture (LANDSCAPE hold!), export zip from the iOS Files app
  uv run modal volume put genrecon-data ./capture.zip /scenes/<name>/nerfcapture.zip
  uv run modal run modal_nerfcapture.py::main --action prepare --scene <name>
  uv run modal run modal_genrecon.py::main --action run --scene <name>     # unchanged

FORMAT FACTS (verified from the app source, 2026-07-19)
-------------------------------------------------------
* zip = <timestamp>/transforms.json + images/N.png (RGB 1920x1440, landscape sensor
  orientation regardless of phone hold). frames[].file_path has NO ".png" extension.
* transform_matrix = raw ARKit camera-to-world; OpenGL camera (-Z forward, +Y up);
  world is y-up, metric. No distortion -> PINHOLE.
* Offline depth export is BROKEN upstream (SplaTAM#59) -> *.depth.png is ignored.
"""

import modal

from modal_genrecon import image, vol, VOL_PATH   # reuse cached image + volume

# the container deserializes this module remotely -> it must be able to import
# modal_genrecon there too (cheap runtime layer, no image rebuild)
image = image.add_local_python_source("modal_genrecon")

app = modal.App("genrecon-nerfcapture")

MAX_REPROJ_ERR, MIN_TRACK_LEN = 2.0, 4            # same filter as modal_genrecon


@app.function(image=image, cpu=8.0, memory=16384, volumes={VOL_PATH: vol},
              timeout=60 * 45)
def prepare_nerfcapture(scene: str, force: bool = False):
    """nerfcapture.zip -> rgb/ + colmap/{cameras,images,points3D}.txt (z-up, metric).
    ARKit gives exact scale+gravity, so unlike prepare_scene there is NO rescaling —
    only a y-up->z-up world rotation, fixed-pose triangulation, filter and gate."""
    import os, glob, json, shutil, subprocess, zipfile
    import numpy as np

    os.environ["QT_QPA_PLATFORM"] = "offscreen"   # headless colmap (Qt-linked)
    root = f"{VOL_PATH}/scenes/{scene}"
    imgs = f"{root}/rgb"
    zips = sorted(glob.glob(f"{root}/nerfcapture*.zip"))
    assert zips, f"no nerfcapture*.zip in {root} — upload it first"

    # ── 1. unzip + locate transforms.json (usually under a timestamp subdir) ──
    work = f"{root}/nerfcapture_raw"
    shutil.rmtree(work, ignore_errors=True)
    # Integrity check first: a truncated transfer (common with large zips over
    # chat apps) has a valid zip HEADER but no central directory -> confusing
    # BadZipFile deep in extract. testzip() also catches mid-file corruption.
    try:
        with zipfile.ZipFile(zips[0]) as z:
            bad = z.testzip()
            assert bad is None, f"corrupt entry in zip: {bad}"
            z.extractall(work)
    except zipfile.BadZipFile:
        sz = os.path.getsize(zips[0]) / 1e6
        raise RuntimeError(
            f"{zips[0]} ({sz:.0f} MB) is not a complete zip — the upload/transfer was "
            "truncated (valid start, missing central directory). NeRFCapture writes "
            "transforms.json at the END, so a cut-off file loses the poses entirely. "
            "Re-send the capture via Drive/iCloud/AirDrop (not a chat app that may "
            "truncate), confirm the byte size matches the sender's, re-upload, retry."
        )
    tj = glob.glob(f"{work}/**/transforms.json", recursive=True)
    assert tj, (f"no transforms.json inside {zips[0]} — zip may be partially "
                "recovered/truncated (NeRFCapture writes it last). Re-send a complete file.")
    src_dir = os.path.dirname(tj[0])
    with open(tj[0]) as f:
        meta = json.load(f)
    frames = meta["frames"]
    assert frames, "transforms.json has no frames"

    # ── 2. pose conversion first (frame writing needs the upright-rotation choice) ──
    def rotmat2qvec(R):   # COLMAP read_write_model.py (QW QX QY QZ)
        Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
        K = np.array([
            [Rxx - Ryy - Rzz, 0, 0, 0],
            [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
            [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
            [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
        eigvals, eigvecs = np.linalg.eigh(K)
        qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
        return -qvec if qvec[0] < 0 else qvec

    W = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])   # y-up -> z-up world
    F = np.diag([1.0, -1.0, -1.0])                           # GL cam -> OpenCV cam
    c2w_R, centers = [], []
    for fr in frames:
        M = np.array(fr["transform_matrix"], dtype=np.float64)
        c2w_R.append(W @ M[:3, :3] @ F)   # right-multiply F: flip Y/Z camera COLUMNS
        centers.append(W @ M[:3, 3])      # camera center (meters, z-up)
    centers = np.array(centers)

    fx = meta.get("fl_x", frames[0]["fl_x"]); fy = meta.get("fl_y", frames[0]["fl_y"])
    cx = meta.get("cx", frames[0]["cx"]);     cy = meta.get("cy", frames[0]["cy"])
    w_ = int(meta.get("w", frames[0]["w"]));  h_ = int(meta.get("h", frames[0]["h"]))

    # ── 3. upright the frames: NeRFCapture always saves landscape-SENSOR images.
    # Portrait hold (the teaser's own technique — right call for small rooms) gives
    # sideways frames, a domain shift for the DINO conditioning. Detect the hold from
    # ARKit gravity and rotate images + intrinsics + poses together.
    # Image rot 90 CW  <=> R_c2w' = R_c2w @ Rz(-90), fx<->fy, cx' = h-1-cy, cy' = cx
    #   (new cam x-axis = old -y, y-axis = old +x  ->  p_old = Rz(-90) @ p_new)
    # Image rot 90 CCW <=> R_c2w' = R_c2w @ Rz(+90), fx<->fy, cx' = cy, cy' = w-1-cx
    def Rz(deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    z_w = np.array([0, 0, 1.0])
    def up_score(Rot):   # how well camera-up (-y col) aligns with world +z
        return float(np.median([-(R @ Rot)[:, 1] @ z_w for R in c2w_R]))

    choices = {
        "none": (np.eye(3), None),
        "cw":   (Rz(-90), "ROTATE_270"),   # PIL ROTATE_270 = 90 deg clockwise
        "ccw":  (Rz(90),  "ROTATE_90"),
    }
    hold = max(choices, key=lambda k: up_score(choices[k][0]))
    Rfix, pil_op = choices[hold]
    if up_score(Rfix) < np.cos(np.radians(45)):
        print("[nerfcap] WARNING: camera-up ambiguous (tilted/upside-down capture?) — "
              "proceeding without rotation; inspect rgb/ frames manually.")
        Rfix, pil_op, hold = np.eye(3), None, "none"
    if hold != "none":
        c2w_R = [R @ Rfix for R in c2w_R]
        fx, fy = fy, fx
        if hold == "cw":
            cx, cy = (h_ - 1) - cy, cx
        else:
            cx, cy = cy, (w_ - 1) - cx
        w_, h_ = h_, w_
        print(f"[nerfcap] portrait hold detected -> rotating frames 90 {hold} "
              f"(now {w_}x{h_} upright)")

    w2c_list = [(R.T, -R.T @ C) for R, C in zip(c2w_R, centers)]  # t=-R@C, never C

    # ── 4. frames -> rgb/000N.png (file_path may lack ".png"; skip depth PNGs) ──
    from PIL import Image
    shutil.rmtree(imgs, ignore_errors=True)
    os.makedirs(imgs, exist_ok=True)
    names = []
    for n, fr in enumerate(frames, 1):
        p = fr["file_path"]
        cand = [os.path.join(src_dir, p), os.path.join(src_dir, p + ".png")]
        src = next((c for c in cand if os.path.isfile(c)), None)
        assert src, f"frame image not found for file_path={p!r}"
        name = f"{n:04d}.png"
        if pil_op is None:
            shutil.copy(src, f"{imgs}/{name}")
        else:
            Image.open(src).transpose(getattr(Image, pil_op)).save(f"{imgs}/{name}")
        names.append(name)
    print(f"[nerfcap] {len(names)} frames -> rgb/ (hold={hold})")

    # ── 5. write the fixed-pose input model ──
    model_in = f"{root}/colmap_nerfcap_in"
    shutil.rmtree(model_in, ignore_errors=True); os.makedirs(model_in)
    with open(f"{model_in}/cameras.txt", "w") as f:
        f.write(f"1 PINHOLE {w_} {h_} {fx} {fy} {cx} {cy}\n")
    with open(f"{model_in}/images.txt", "w") as f:
        # IMAGE_IDs 1..N in sorted-name order = the order feature_extractor ingests
        for i, ((R, t), name) in enumerate(zip(w2c_list, names), 1):
            q = rotmat2qvec(R)
            f.write(f"{i} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} "
                    f"{t[0]:.9f} {t[1]:.9f} {t[2]:.9f} 1 {name}\n\n")  # empty POINTS2D
    open(f"{model_in}/points3D.txt", "w").close()

    # ── 5. triangulate with poses HELD FIXED (minutes, not an SfM solve) ──
    ws = f"{root}/colmap_nerfcap_ws"
    shutil.rmtree(ws, ignore_errors=True); os.makedirs(ws)
    db = f"{ws}/database.db"
    subprocess.run(["colmap", "feature_extractor",
                    "--database_path", db, "--image_path", imgs,
                    "--ImageReader.single_camera", "1",
                    "--ImageReader.camera_model", "PINHOLE",
                    "--ImageReader.camera_params", f"{fx},{fy},{cx},{cy}",
                    "--SiftExtraction.max_num_features", "8192",
                    "--SiftExtraction.use_gpu", "0"], check=True)
    subprocess.run(["colmap", "sequential_matcher",
                    "--database_path", db,
                    "--SequentialMatching.overlap", "20",
                    "--SequentialMatching.quadratic_overlap", "1",
                    "--SiftMatching.use_gpu", "0"], check=True)
    model_out = f"{ws}/triangulated"
    os.makedirs(model_out, exist_ok=True)
    subprocess.run(["colmap", "point_triangulator",
                    "--database_path", db, "--image_path", imgs,
                    "--input_path", model_in, "--output_path", model_out], check=True)
    colmap_txt = f"{root}/colmap"
    shutil.rmtree(colmap_txt, ignore_errors=True); os.makedirs(colmap_txt)
    subprocess.run(["colmap", "model_converter", "--input_path", model_out,
                    "--output_path", colmap_txt, "--output_type", "TXT"], check=True)

    # ── 6. filter + gate (validator — NO rescale: ARKit scale/gravity are exact) ──
    kept, total, zs = [], 0, []
    with open(f"{colmap_txt}/points3D.txt") as f:
        lines = f.readlines()
    with open(f"{colmap_txt}/points3D.txt", "w") as f:
        for line in lines:
            st = line.strip()
            if not st or st.startswith("#"):
                f.write(line); continue
            p = st.split(); total += 1
            if float(p[7]) <= MAX_REPROJ_ERR and (len(p) - 8) // 2 >= MIN_TRACK_LEN:
                f.write(line); zs.append(float(p[3])); kept.append(1)
    if len(kept) < max(1000, 0.05 * total):   # gutted -> keep all, warn
        print("[nerfcap] WARNING: point filter would gut the cloud; keeping all points")
        with open(f"{colmap_txt}/points3D.txt", "w") as f:
            f.writelines(lines)
        zs = [float(l.split(maxsplit=4)[3]) for l in lines
              if l.strip() and not l.startswith("#")]
    print(f"[nerfcap] triangulated {total} pts; filter kept {len(kept)}")
    assert len(zs) > 500, f"only {len(zs)} 3D points — capture too sparse/blurry"

    zs = np.array(zs)
    z_floor = np.percentile(zs, 1.0)
    cam_h = float(np.median(centers[:, 2]) - z_floor)
    dz = float(np.percentile(zs, 99.97) - np.percentile(zs, 0.2))
    print(f"[nerfcap] camera height above floor = {cam_h:.2f} m (sane: 1.0-1.8)")
    print(f"[nerfcap] scene z-extent = {dz:.2f} m -> chunk_size @1.08 ≈ {dz*1.08:.2f} m "
          f"(trained ≈ 3 m)")
    if not (2.2 <= dz * 1.08 <= 3.8):
        msg = (f"chunk-size gate FAILED: {dz*1.08:.2f} m. With exact ARKit poses this "
               "usually means bad triangulation (reflections/sky through windows) or a "
               "genuinely tall space. Inspect the cloud; --force to bypass.")
        if force:
            print(f"[nerfcap] {msg} — continuing (--force)")
        else:
            raise RuntimeError(msg)

    shutil.rmtree(work, ignore_errors=True)   # unzipped raw copy no longer needed
    vol.commit()
    print(f"[nerfcap] poses ready: {os.listdir(colmap_txt)} — now run "
          f"modal_genrecon.py::main --action run --scene {scene}")


@app.local_entrypoint()
def main(action: str = "prepare", scene: str = "", force: bool = False):
    if action == "prepare":
        assert scene, "pass --scene <name>"
        prepare_nerfcapture.remote(scene, force)
    else:
        raise SystemExit("action must be: prepare")
