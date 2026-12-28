# Architecture

## Two explicit pipelines

```
trellis-cli / trellis-gui
        |
   pipeline::runPipeline
        |
        +-- real: --weights / --real
        |       +-- tokenizer + CLIP text tower
        |       +-- dense SS flow -> Euler/CFG sampling
        |       +-- dense SS decoder -> occupancy logits
        |       +-- sparse slat flow -> denormalized slats
        |       +-- sparse slat mesh decoder -> 101-channel cube features
        |       +-- sparse FlexiCubes -> mesh + decoded RGB
        |       +-- glTF 2.0 GLB (POSITION/NORMAL/COLOR_0)
        |
        +-- demo: --demo (synthetic only)
                +-- deterministic synthetic weights
                +-- demo DiT / dense SS field
                +-- marching tetrahedra / texture-atlas path
                +-- optional spatial-control experiments
```

There is no implicit real-to-demo fallback.  Real mode constructs model
objects with `allowSynthetic=false`; `WeightStore::synthetic()` is checked in
the strict loader and demo statistics are explicitly marked.  A no-weight
invocation without `--demo` is rejected.

The real path uses separate `WeightStore` instances for CLIP, SS flow, SS
decoder, slat flow, and mesh decoder.  Tensor names are checkpoint-local:
for example, `blocks.0...` in one role must never resolve to another role's
weights.  `findCheckpointFile` resolves the published layout recursively and
rejects ambiguous matches; `.safetensors.incomplete` files are not loaded.

## Strict checkpoint mapping

`src/models/dit/trellis_flow.cpp`, `slat_flow.cpp`,
`src/models/vae/trellis_decoders.cpp`, and `slat_mesh.cpp` contain the
checkpoint name/shape maps and strict constructors.  `SafeTensorsFile`
stores header metadata and reads payloads on demand.  Header-only inspection
is useful for checkpoint diagnostics, while `isComplete()` verifies every
declared payload byte before real inference.

The strict maps currently cover:

| Role | Tensors |
|---|---:|
| SS flow XL | 625 |
| Slat flow XL | 624 |
| SS decoder | 74 |
| Slat mesh decoder | 120 |

A metadata map pass proves names and shapes only.  Numerical correctness is
checked separately by the independent upstream-PyTorch CPU oracles in
`tests/data`; see `SUPPORTED.md`.

## Numerical semantics

- CLIP text uses the upstream byte-level BPE `</w>` end-of-word marker,
  regex-like token pieces, EOS unknowns, and causal self-attention.  The
  shared transformer has an explicit `causalAttention` flag so CLIP text is
  causal while image towers remain non-causal.  The external CLIP forward was
  compared with Hugging Face, not merely checked for output shape.
- The SS flow port implements patchify/unpatchify, position embeddings,
  timestep MLP, adaLN modulation, self/cross attention, Q/K RMS norm, and
  the upstream `cat(cos, sin)` timestep layout.  It is distinct from the
  older synthetic demo DiT.
- Sparse downsample reproduces upstream `scatter_reduce(..., reduce='mean')`
  with zero-initialized `include_self=True`: the denominator is
  `count + 1`, including for previously empty bins.  This unusual behavior
  is intentionally preserved.
- Sparse submanifold convolution validates the checkpoint's `[OC,3,3,3,IC]`
  layout.  Slat residual modulation implements upstream `SiLU -> Linear`
  with first-half scale and second-half shift.
- SS and slat sampling use independent `EulerGuidanceIntervalSampler`
  instances and the manifest's CFG interval/strength/rescale settings.
- FlexiCubes uses the 101-channel layout SDF `[0:8]`, deformation `[8:32]`,
  weights `[32:53]`, and color `[53:101]`.  Sparse boundary cubes, inactive
  defaults, learned dual vertices, and upstream quad splitting are retained.
  Interpolation follows the reference's exact `p0*w1 - p1*w0` numerator and
  `w1 - w0` denominator, including its endpoint conventions.  Ambiguous
  complementary cases use the original problem-config map for inversion;
  consulting already-mutated adjacent case IDs is incorrect.

The C++ reference computes in fp32.  It is not bit-identical to upstream
FP16/CUDA kernels; oracle tolerances are strict numerical comparisons, not
permission to substitute a different graph.

## Backend

`Backend` selects CPU operations and dynamically loads Vulkan when requested.
CPU matmul/linear/attention/FFT operations are the reference implementation.
The optional OpenBLAS path calls `cblas_sgemm` when a DLL is supplied with
`--blas` or `TRELLIS_OPENBLAS`.  Vulkan device enumeration and matmul parity
are implemented, but **other operators and the complete pipeline remain
CPU-only**.  No full Vulkan generation claim is made.

## Output and postprocessing

The real decoder emits vertex colors directly as glTF `COLOR_0`; no synthetic
texture is inserted.  The GLB writer emits buffer views, accessors,
POSITION/NORMAL/COLOR_0 attributes, and triangle indices.  The separate demo
path retains its flat texture-atlas behavior.  Upstream xatlas UV
parametrization, pymeshfix repair, and multiview texture baking are not
currently part of real inference.

## GUI and tooling

Dear ImGui is not vendored.  `trellis-gui.exe` is a small C++ HTTP server
with an HTML/JavaScript client; the browser is only a client.  The Python
scripts in `tests/data` generate development oracles and are not inference
dependencies.  Checkpoint downloads and hash verification are external
provenance steps, not a hidden Python runtime in the C++ executables.
