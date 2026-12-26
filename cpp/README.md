# C++ ports

This directory contains experimental C++17 ports of parts of the SpaceControl
and TRELLIS authoring stack. The upstream Python/CUDA implementation remains
the reference implementation; these ports are offline authoring tools, not a
claim of complete numerical or feature parity.

- `spacecontrol_primitives/`: superquadric mesh generation, normalization,
  PLY/OBJ export, CPU voxelization, and CPU/Vulkan preview/voxelization tools.
- `trellis_cpp/`: C++ CLIP/tokenizer, flow sampling, sparse mesh decoding,
  FlexiCubes extraction, and GLB output. The real path is text-only and uses
  external checkpoints; CPU/OpenBLAS is the reference backend. Vulkan matmul
  support does not imply full-pipeline Vulkan generation.

See the README and `docs/` under each directory for build instructions,
supported operations, tests, and limitations.

## Data and artifacts

No external model checkpoints, tokenizer downloads, generated GLB assets,
executables, or build outputs are included in this commit. The small files under
`trellis_cpp/tests/data/` are deterministic synthetic oracle fixtures used by
the C++ tests; they are not production model weights. Supply real checkpoints
separately and follow their respective licences and provenance requirements.

The repository's existing upstream licence and notices remain applicable.
