# scpr — SpaceControl primitives in C++ (CPU + Vulkan)

A portable C++17 port of the **primitive/conditioning layer** of
[SpaceControl](https://github.com/spacecontrol3d/spacecontrol) (MIT).
It runs on CPU and on Vulkan (graphics **and** compute), with partial CPU
offload. The game itself is unchanged; this is an offline authoring tool.

## What is ported

| SpaceControl (Python) | C++ port |
|---|---|
| `gui_text_image.py:add_superquadric_compact_rot_mat` / `create_superquadric_mesh` | `scpr::makeSuperquadric` — same f/g signed-power math, pole zeroing, `det(rotation)<0` u-reversal, and triangle list for valid inputs |
| `merge_meshes` + AABB center/scale normalization in `generate()` | `scpr::mergeMeshes`, `scpr::normalizeMesh` |
| `spatial_control_mesh.ply` export | `scpr::savePly` / `saveObj` |
| `gui/utils.py:voxelize_sq_francis` (64³ grid, bounds ±0.5) | `scpr::voxelize` (CPU, surface by triangle sampling; `solid` fills interior by exterior flood fill) |
| spatial-control preview | `scpr::renderCpuPPM` (software rasterizer) and `scpr::renderVulkanPPM` (offscreen Vulkan render + readback, no swapchain) |
| spatial-control voxel grid | `scpr::voxelizeVulkan`: **Vulkan compute shaders** evaluate the implicit superquadric field per voxel (inside pass) and extract the surface (surface pass) |

**Not ported:** the TRELLIS sparse-structure encoder, flow models, VAE/Gaussian
decoders, text/image encoders. They need model weights and CUDA-only kernels
(spconv, kaolin, gsplat, …). This library emits their inputs instead:
`spatial_control_mesh.ply`, `spatial_control_voxlized.ply`,
`spatial_control_grid.u8` (raw res³ bytes) and `spatial_control_meta.txt`
(normalization center/scale, voxel backend, active count). Latent
normalization mean/std remain in `gui/pipeline.json`.

The public API rejects malformed meshes, non-finite transforms, non-positive
scales/exponents, and invalid resolutions with exceptions instead of silently
creating NaNs or out-of-bounds indices. The demo reports these errors and
returns a nonzero exit status.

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
bash build.sh        # shaders + demo + unit/CLI tests
bash build.sh test   # CPU unit tests only; no Vulkan SDK required
```

The script auto-detects `g++`, MSYS2, and a Vulkan SDK. Overrides are available
for non-standard installations:

```bash
CXX=/path/to/g++ VULKAN_SDK=/path/to/VulkanSDK bash build.sh
# Or provide the individual tools/headers directly:
GLSLANG=/path/to/glslangValidator VULKAN_INCLUDE=/path/to/include bash build.sh
```

On MSYS2, make sure `/c/msys64/ucrt64/bin` is on `PATH` so compiler runtime
DLLs can be found (the script does this automatically when that directory
exists). Vulkan is loaded **dynamically** (`vulkan-1.dll` on Windows,
`libvulkan.so` on Linux), so no import library or GPU is needed for CPU use.
The default build compiles the SPIR-V files; do not edit only the `.spv`
artifacts when changing a shader.

Templates can be exported from a cloned SpaceControl repository (the export
script needs numpy; the reference generator does not):

```bash
python3 tools/export_templates.py ../../research/spacecontrol templates
python3 tests/make_reference.py tests/reference_sq.csv
```

## Running

Run from this directory so the default template and `shaders/` paths resolve.
On Windows the executables have an `.exe` suffix; on Linux they do not.

```bash
# CPU only
./scpr_demo.exe templates/sofa.csv out_cpu --cpu

# Vulkan, let it pick the first suitable device
./scpr_demo.exe templates/sofa.csv out_auto

# Vulkan, explicit zero-based device ordinal
./scpr_demo.exe templates/sofa.csv out_gpu0 --gpu 0
./scpr_demo.exe templates/sofa.csv out_gpu1 --gpu 1

# other templates / options
./scpr_demo.exe templates/chair.csv out_chair --sq-res 100 --res 64
./scpr_demo.exe templates/sofa.csv out_solid --solid
./scpr_demo.exe --help
```

Outputs per run: `spatial_control_mesh.ply/.obj`,
`spatial_control_voxlized.ply`, `spatial_control_grid.u8`,
`spatial_control_meta.txt`, and `preview.ppm`. The raw grid contains one byte
per voxel in C-order `[x,y,z]` (`(x * res + y) * res + z`, z fastest), matching
SpaceControl's dense torch tensor and the TRELLIS pipeline's contiguous tensor
copy. Voxel centers span `[-0.5, 0.5]`; the normalized mesh has its AABB
centered at the origin and its largest extent equal to one.

If invoking the demo from another working directory, pass an explicit template
path and set `SCPR_SHADER_DIR` to the directory containing the four `.spv`
files (normally this directory's `shaders/` subdirectory).

## GPU / device indexing (important)

* `--gpu N` selects the **Vulkan physical-device ordinal** returned by
  `vkEnumeratePhysicalDevices` — **0-based**: `GPU0`, `GPU1`, …, exactly as
  `vulkaninfo --summary` lists them. The tool prints every device with its
  ordinal and name **before** selecting it.
* There is **one Vulkan instance** here; `GPU0/GPU1` refers to physical
  devices, not separate instances.
* Windows numbering can differ: Task Manager / Device Manager often start at
  "GPU 1", and other libraries may be 0- or 1-based. **Do not assume the
  ordinals match.** Use the printed device names (or `SCPR_GPU=6900`, a name
  substring) to disambiguate instead of relying on a number.
* `-1` (default) selects the first device with the required queue capability,
  or the `SCPR_GPU` name match if set. Graphics rendering requires a graphics
  queue; compute voxelization requires a compute queue.

## Verification notes

* `bash build.sh test` compares superquadric vertices against a pure-Python
  reference (`tests/reference_sq.csv`), and checks triangle counts,
  normalization, grid layout, solid filling, invalid inputs, writers, and CPU
  image orientation.
* The full `bash build.sh` also runs `tests/test_cli.py`, covering valid CPU
  output generation and malformed command-line/CSV cases.
* Vulkan compute uses explicit compute→compute and compute→transfer barriers
  before readback, padded std430 rotation rows, and the world→local `Rᵀ·d`
  transform. CPU mesh voxelization intentionally uses a different algorithm
  from the analytic GPU field, so active-voxel counts can differ; compare
  backends within the same algorithm before treating counts as a regression.

## License

MIT; see this directory's `LICENSE` and the repo-root `LICENSE`. Derived from
SpaceControl (MIT), copyright Microsoft Corporation; original SpaceControl
authors retain their copyright. No model weights are included.
