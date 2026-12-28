# Real pelican run and validation record

> **Semantic status:** the short-prompt result was later judged not reliably
> pelican-like. It is retained for structural and provenance evidence only and
> is not approved as a production pelican. See the top-level
> `GAME_ASSET_ARTIST_WORKFLOW.md` for the revised description and review loop.

## Structurally validated artifact (not production-approved)

`build/pelican_real.glb` is the output of the corrected, full 25-step external-
weight run for the prompt `a pelican`.  It is not a one-voxel, prefix, demo, or
smoke-test mesh.  The source run wrote `build/pelican_real_25step.glb`; the
structurally validated copy is a byte-for-byte copy of that output.

- Size: **13,436,876 bytes**
- SHA-256: `774de7bcab0eeecbf32ec18b5dfa6dc7f7d45b3c55aab5e5b61b6fd792371cda`
- Mesh: **224,562 vertices / 445,962 triangles / 1,337,886 indices**
- Log: `build/pelican_real_25step_final.log`
- Multi-view previews: `build/pelican_real_25step_zbuffer.png` and
  `build/pelican_real_25step_views.png`

### Exact command used for the source run

```bash
./trellis-cli.exe \
  --text 'a pelican' \
  --weights weights \
  --tokenizer weights/clip \
  --pipeline assets/pipeline.json \
  --steps 25 \
  --blas 'C:/Users/bennm/AppData/Local/Programs/Python/Python310/Lib/site-packages/scipy.libs/libopenblas_v0.3.20-571-g3dec11c6-gcc_10_3_0-c2315440d6b6cef5037bad648efc8c59.dll' \
  --out build/pelican_real_25step.glb
```

The structurally validated file was produced with:

```bash
cp build/pelican_real_25step.glb build/pelican_real.glb
```

The run used the external checkpoints and tokenizer listed in
`assets/PROVENANCE.md`, C++ CPU fp32 inference (FP16 checkpoint values converted
to fp32), and native OpenBLAS GEMM with 20 threads.  It was not a Vulkan
generation.

## Superseded outputs — do not use

- The pre-fix `build/pelican_real.glb` and `build/pelican_real_5step.glb` were
  five-step smoke outputs produced before the CLIP causal-attention, CLIP BPE,
  and FlexiCubes ambiguous-case fixes.  The old `pelican_real.glb` has now been
  replaced by the structurally validated artifact; the five-step file remains superseded.
- Earlier 25-step attempts were stopped after those bugs were found.  No result
  from those attempts is accepted.
- `build/pelican_real_25step_clipfix.log` is a failed attempt that reached slat
  sampling and then exposed the manifest normalization append bug.  The config
  loader now replaces defaults, and the final log completes successfully.
- `build/pelican_real_config_smoke.log` is a one-step run with an empty occupancy
  grid.  It is not final evidence.
- The one-voxel/prefix output is only a smoke test and is not a pelican asset.

## Independent numerical checks

The permanent suite (`./test_trellis.exe`) covers strict real/demo separation,
checkpoint loading, CLIP causal attention and tokenization, SS flow/decoder,
slat flow, slat mesh neural output, both FlexiCubes fixtures, GLB, and Vulkan
matmul parity.  Final scalar and OpenBLAS-enabled runs both passed; logs are
`build/tests_final_scalar.log` and `build/tests_final_openblas.log` (build log:
`build/build_final.log`).  In addition, development-only actual-checkpoint comparisons
were run against upstream PyTorch with identical inputs and published weights:

| Check | Values compared | Maximum absolute difference | Mean absolute difference |
|---|---:|---:|---:|
| Full 28-block SS flow | 32,768 | `5.9009e-6` | `8.6201e-7` |
| Full 28-block slat flow, including three IO residual blocks | 96 | `4.2890e-6` | `1.1531e-6` |
| Full 12-block slat mesh neural decoder | 38,784 | `1.94547e-4` | `3.27393e-6` |

The mesh comparison uses the existing `5e-4` upstream-oracle tolerance and has
identical output coordinates.  A real-decoder-feature FlexiCubes comparison at
a manageable resolution also produced **627 vertices / 1,146 faces**, identical
faces, and maximum vertex/color difference `6.01e-8`.  That upstream fixture
itself has boundary edges and multiple components, so fragmented sparse
FlexiCubes output is not silently repaired or hidden by the C++ port.

Earlier checks remain valid: full external CLIP text forward for `a pelican`
matched Hugging Face within `4.7e-5` maximum absolute difference (mean
`2.2e-6`); medium multi-block SS flow differed by at most `9e-8`; multi-stage SS
decoder differed by at most `1.8e-7`; and the larger adjacent-ambiguity
FlexiCubes fixture had identical topology with maximum difference about
`1.2e-7`.

## Final GLB validation

The structurally validated file passed independent structural and numerical inspection:

- glTF 2.0 header and total length agree with the file size; JSON and BIN chunk
  lengths are `1,072` and `13,435,776` bytes respectively.
- Four nonempty accessors and four buffer views are present.  The primitive has
  `POSITION`, `NORMAL`, `COLOR_0`, and 32-bit indices.
- All position, normal, and color values are finite.  Index range is
  `0..224561`, within the vertex array.
- Bounds are min `[-0.20351394, -0.50120044, -0.44667880]` and max
  `[0.20441139, 0.50059581, 0.45356449]`.
- Normal lengths range from `0.9999998` to `1.0000001`; decoded color components
  range from `0.019896267` to `0.79033935`.
- Multi-view z-buffer renders show a nontrivial bird-like silhouette with a
  beak and wing/appendage structures; this is not a prefix or smoke mesh.

### Observed topology limitations (not hidden)

The mesh is **not watertight**: independent inspection found 803 connected
components (largest 199,580 vertices), 28 boundary edges, no edges shared by
more than two faces, and 12 zero-area triangles.  These are reported as
observed properties of the generated sparse FlexiCubes result, not repaired by
pymeshfix or another postprocessor.  The output uses decoded `COLOR_0` vertex
colors only.  xatlas parametrization, pymeshfix repair, Gaussian/radiance-field
decoding, and upstream multiview texture baking are not claimed.
