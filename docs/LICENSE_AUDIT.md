# License Audit — commercial-use viability

Decision record. **Question answered: can a paid product (real-estate phone video →
3D GLB service) be built on this stack?**

**Bottom line: not as-is.** Research, evaluation, personal, and portfolio use — what
this repository is for — are permitted by every license below. The wall is at the
first paying customer. Three things would have to clear before money changes hands.
None of them is the base generative model (Trellis.2 is MIT), so it is fixable:
engineering plus a risk decision, not a rebuild.

Sources are primary (LICENSE files, model cards, dataset agreements) as of mid-2026.
**Re-verify before relying on any of this — licenses change. Not legal advice.**

## The stack, layer by layer

| Component | Role | License | Commercial? |
|---|---|---|---|
| GenRecon **code** | generative backend | MIT | ✅ yes |
| **Trellis.2-4B** | base generative model | MIT (weights incl.) | ✅ yes |
| DINOv3 | view conditioning (inference) | DINOv3 License (Meta) | ✅ yes, w/ AUP |
| SAGE-10k | main training data (shape+tex) | Apache-2.0 | ✅ yes |
| CuMesh / FlexGEMM / o-voxel / xatlas / utils3d | inference native deps | MIT | ✅ yes |
| COLMAP / GLOMAP | structure from motion | BSD | ✅ yes |
| **nvdiffrast + nvdiffrec** | **texture bake (inference)** | NVIDIA Source Code License | 🔴 **no — non-commercial** |
| Released checkpoints (.pt) | model weights | README says MIT; host states no terms | 🟡 ambiguous |
| 3D-FRONT | occupancy-stage training data | "research only" | 🔴 taints `sparse_structure.pt` |
| MASt3R / DUSt3R | optional pose solver (`modal_mast3r.py`) | CC BY-NC-SA 4.0 | 🔴 **no — non-commercial** |

## The three blockers (hardest first)

### 1. 🔴 nvdiffrast — NVIDIA non-commercial, and it runs at INFERENCE

The license restricts use to research or evaluation purposes, with no direct or
indirect monetary gain. nvdiffrec (renderutils) carries the identical clause.

This is not a train-only dependency — it runs on **every reconstruction**. The
per-chunk 4096² texture bake calls `dr.RasterizeCudaContext()` + `dr.rasterize(...)`
in `o-voxel/o_voxel/postprocess.py::to_glb`, reached via `chunked_to_glb.py`.

**Confirmed forward-only** (read `postprocess.py` directly): `to_glb()` has no
`.backward()`, no optimizer, no gradient loop — the only loop batches faces for
memory. Two calls: `dr.rasterize` (texel→triangle) and `dr.interpolate` (barycentric
interpolation of vertex positions). That is a standard texture bake, not
differentiable rendering — which is what makes it replaceable.

**Fix (days, not weeks):** swap for PyTorch3D (BSD) `rasterize_meshes`, a direct
equivalent that returns `pix_to_face` + barycentrics — set up an orthographic UV
"camera". Alternatively a ~150-line custom UV barycentric rasterizer, or a commercial
nvdiffrast license from NVIDIA. `dr.interpolate` is trivial to replicate.

### 2. 🟡 Released checkpoints — no clear commercial grant

The upstream README states the model and code are released under MIT, which
plausibly covers the weights and is a real intent signal. But the checkpoint host
states no terms, there is no separate checkpoint notice, and MIT ships "AS IS" with
no warranty — meaning no guarantee of clean title (see blocker 3).

**Fix:** written commercial confirmation from the upstream authors, or retrain from
the MIT `train.py` on SAGE-10k (Apache) — feasible, but real ML compute.

### 3. 🟡 Training-data taint on the occupancy checkpoint

The occupancy / sparse-structure stage was trained partly on 3D-FRONT, whose
agreement prohibits using the datasets, derivative works, or results obtained from
them for commercialization or for providing external services. A paid API is an
external service.

Whether a trained weight is a "result" or "derivative" of its training data is
genuinely unsettled law, so this is **material risk, not certainty**. It clouds
`sparse_structure.pt` specifically; the shape and texture checkpoints are SAGE-only
and clean.

**Fix:** retrain the occupancy stage SAGE-only, or on another commercially cleared
dataset.

## Not blockers (verified clean)

GenRecon code (MIT), Trellis.2-4B weights (MIT), DINOv3 (commercial permitted —
honor the Acceptable Use Policy and keep the notice), SAGE-10k (Apache-2.0),
CuMesh / FlexGEMM / o-voxel / xatlas / utils3d (MIT), COLMAP (BSD).

## Pose-solver note — why the capture path matters for licensing

MASt3R **and** DUSt3R are both Naver CC BY-NC-SA, so DUSt3R is not a license escape
(same license, technically weaker). `modal_mast3r.py` is a prototype-only tool.

**Commercially clean SfM = COLMAP / GLOMAP (BSD) only.**

A native ARKit/ARCore capture path removes learned SfM from the commercial path
entirely: device VIO poses are a first-party OS API (no research license), plus
COLMAP `point_triangulator` (BSD, poses held fixed) for the sparse cloud. That
cleanses the *pose* stage — it does not touch blockers 1–3, which are downstream.
`modal_nerfcapture.py` is the first step down that path.

## Clearance checklist, if this were ever commercialized

- [x] Confirm nvdiffrast usage is forward-only (read `postprocess.py`) — done, confirmed.
- [ ] Swap nvdiffrast for a permissive rasterizer, or license it from NVIDIA.
- [ ] Obtain written commercial clarification on the checkpoints from the authors.
- [ ] Decide on the occupancy training-data taint: accept the risk, or retrain.
- [ ] Product pose path = ARKit/ARCore VIO + COLMAP triangulation (drop MASt3R).
- [ ] Re-verify every license at launch.

## Do-nothing-and-stay-legal

Everything above is a **commercialization** gate. As a research prototype or
portfolio project, the current stack is fully within license. No action is required
unless and until there is a paying customer.
