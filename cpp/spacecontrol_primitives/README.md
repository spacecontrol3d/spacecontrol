# scpr — SpaceControl primitives in C++ (CPU + Vulkan)

A portable C++17 port of the **primitive/conditioning layer** of
[SpaceControl](https://github.com/spacecontrol3d/spacecontrol) (MIT).
It runs on CPU and on Vulkan (graphics **and** compute), with partial CPU
offload. The game itself is unchanged; this is an offline authoring tool.

## What is ported

| SpaceControl (Python) | C++ port |
|---|---|
| `gui_text_image.py:add_superquadric_compact_rot_mat` / `create_superquadric_mesh` | `scpr::makeSuperquadric` — same f/g signed-power math, pole zeroing, `det(rotation)<0` u-reversal, identical triangle list |
| `merge_meshes` + AABB center/scale normalization in `generate()` | `scpr::mergeMeshes`, `scpr::normalizeMesh` |
| `spatial_control_mesh.ply` export | `scpr::savePly` / `saveObj` |
| `gui/utils.py:voxelize_sq_francis` (64³ grid, bounds ±0.5) | `scpr::voxelize` (CPU, surface by triangle sampling; `solid` fills interior by exterior flood fill, correct for unions of overlapping primitives) |
| spatial-control preview | `scpr::renderCpuPPM` (software rasterizer) and `scpr::renderVulkanPPM` (offscreen Vulkan render + readback, no swapchain) |
| spatial-control voxel grid | `scpr::voxelizeVulkan`: **Vulkan compute shaders** evaluate the implicit superquadric field per voxel (inside pass) and extract the surface (surface pass) |

**Not ported:** the TRELLIS sparse-structure encoder, flow models, VAE/Gaussian
decoders, text/image encoders. They need model weights and CUDA-only kernels
(spconv, kaolin, gsplat, …). This library emits their inputs instead:
`spatial_control_mesh.ply`, `spatial_control_voxlized.ply`,
`spatial_control_grid.u8` (raw res³ bytes) and `spatial_control_meta.txt`
(normalization center/scale, voxel backend, active count). Latent
normalization mean/std remain in `gui/pipeline.json`.

## Partial CPU offload (llama.cpp-inspired)

Inspired by llama.cpp's `ggml_backend_offload_op` / backend scheduler: each
stage is assigned to a backend, with data moved only when needed.

* **CPU:** template parsing, superquadric mesh generation (needed for AABB
  normalization and PLY/OBJ export), normalization transform, file writers.
* **Vulkan compute:** per-voxel implicit-field evaluation and surface
  extraction (`shaders/sq_inside.comp`, `shaders/sq_surface.comp`).
* **Vulkan graphics:** offscreen preview render (`shaders/tri.vert/.frag`).
* **Readback:** only the voxel grid (CPU writers need it) and the preview
  image (PPM output).

## Building

```bash
cd cpp/spacecontrol_primitives
bash build.sh        # compiles shaders with glslang, builds demo + tests, runs tests
```

`build.sh` expects MinGW g++ at `/c/msys64/ucrt64/bin/g++.exe` (override with
`CXX`) and the Vulkan SDK at `/c/Users/bennm/VulkanSDK/1.3.283.0` (override
with `VULKAN_SDK`). On MSYS2, make sure `/c/msys64/ucrt64/bin` is on `PATH`
so `libmpfr-6.dll` etc. can be found. Vulkan is loaded **dynamically**
(`vulkan-1.dll`), so no import library is needed and the CPU build works
without a GPU.

Templates are exported from the cloned SpaceControl repo (needs numpy):

```bash
python tools/export_templates.py ../.. templates   # run from this directory; repo root is ../..
python3 tests/make_reference.py tests/reference_sq.csv                   # stdlib only
```

## Running

```bash
# CPU only
./scpr_demo.exe templates/sofa.csv out_cpu --cpu

# Vulkan, let it pick the first graphics device
./scpr_demo.exe templates/sofa.csv out_auto

# Vulkan, explicit device ordinal
./scpr_demo.exe templates/sofa.csv out_gpu0 --gpu 0
./scpr_demo.exe templates/sofa.csv out_gpu1 --gpu 1     # RX 6900 XT on this host

# other templates / options
./scpr_demo.exe templates/chair.csv out_chair --gpu 1 --sq-res 100 --res 64
./scpr_demo.exe templates/sofa.csv out_solid --gpu 1 --solid
```

Outputs per run: `spatial_control_mesh.ply/.obj`, `spatial_control_voxlized.ply`,
`spatial_control_grid.u8`, `spatial_control_meta.txt`, `preview.ppm`.

## GPU / device indexing (important)

* `--gpu N` selects the **Vulkan physical-device ordinal** returned by
  `vkEnumeratePhysicalDevices` — **0-based**: `GPU0`, `GPU1`, …, exactly as
  `vulkaninfo --summary` lists them. The tool prints every device with its
  ordinal and name **before** selecting, e.g. `GPU0: AMD Radeon RX 9070 XT`,
  `GPU1: AMD Radeon RX 6900 XT`, then `selected: …`.
* There is **one Vulkan instance** here; "Vulkan0/Vulkan1" does not refer to
  separate instances in this code — it refers to the physical devices above.
* Windows numbering can differ: Task Manager / Device Manager often start at
  "GPU 1", and other libraries may be 0- or 1-based. **Do not assume the
  ordinals match.** Use the printed device names (or `SCPR_GPU=6900`, a name
  substring) to disambiguate instead of relying on a number.
* `-1` (default) = first device with a graphics/compute queue, or the
  `SCPR_GPU` name match if set.

## Verification notes

* `test_scpr.exe` compares superquadric vertices against a pure-Python
  reference (`tests/reference_sq.csv`), checks triangle counts, normalization
  invariants, and voxel grids: **all pass**.
* During bring-up, testing caught and fixed: a missing compute→transfer
  barrier before readback (device-dependent voxel counts), missing std430
  row padding in the rotation params, and an R·d vs Rᵀ·d mistake in the
  world→local transform.
* After fixes, Vulkan compute voxelization is **bit-identical across GPUs**
  and matches an independent Python evaluation of the implicit field
  (sofa: 24915 active voxels on both GPUs and in Python). CPU mesh-based
  voxelization uses a different algorithm, so counts differ somewhat
  (surface: triangle coverage vs interior boundary; solid: flood fill vs
  analytic inside test).

## License

MIT (repo-root `LICENSE`). Derived from SpaceControl (MIT); original
SpaceControl authors retain their copyright. No model weights are included.
