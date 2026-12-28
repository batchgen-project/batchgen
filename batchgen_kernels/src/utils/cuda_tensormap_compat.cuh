// ---------------------------------------------------------------------------- //
//  BatchGen                                                                      //
//  Copyright (c) 2025-2026 BatchGen Team                                         //
//                                                                               //
//  licensed under the apache license, version 2.0 (the "license");              //
// ---------------------------------------------------------------------------- //
#pragma once

// CUDA 13 removed the UNVERSIONED `PFN_cuTensorMapEncodeTiled` alias; only the
// versioned `PFN_cuTensorMapEncodeTiled_v12000` remains. Every TMA-descriptor
// helper in this tree is written against the unversioned spelling, so the
// compatibility alias is declared ONCE here instead of at each call site: the
// signature is identical, the version suffix only names the ABI the alias was
// introduced with.
#include <cuda.h>
// The PFN_* driver-function typedefs live in cudaTypedefs.h, not cuda.h; the
// files that used the old unversioned spelling got it transitively and this
// header must name the dependency itself.
#include <cudaTypedefs.h>

// The two spellings are TYPEDEFS, not macros, so the preprocessor cannot test
// for them: gate on the toolkit version instead, which is a real macro. CUDA 13
// is where the unversioned alias was removed.
#if CUDA_VERSION >= 13000
using PFN_cuTensorMapEncodeTiled = PFN_cuTensorMapEncodeTiled_v12000;
#endif
