#pragma once

#include "trellis/marching.h"
#include "trellis/sparse_ops.h"

#include <string>

namespace trellis {

// Extract the dual-marching-cubes mesh represented by the real slat mesh
// decoder's [points, 101] features.  This is a sparse implementation of the
// same surface/edge grouping and topology rules as upstream FlexiCubes; it
// never invents occupancy or attributes for missing cubes.
MeshData extractFlexiCubes(const SparseTensor& cubeFeatures, bool useColor,
                           std::string* error = nullptr);

}  // namespace trellis
