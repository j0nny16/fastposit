#pragma once
// batch.hpp: operations on whole arrays and matrices of posits
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// Include it after posit.hpp. Everything is in namespace sw::universal::posit_batch:
//
//   add, sub, mul, div, sqrt, fma, fmma   element by element, or with one value for all elements
//   transform                             a formula of several operations, all of them rounded
//   convert                               between posit configurations, float and double
//   exp, log, sin, tanh, pow, floor, ...  a mathematical function of every element, see batch/functions.hpp
//   fused_sum, fdp, matmul                fused: every result is the exact sum rounded once
//   products, product_sums                the matrix kernel, for operands already decoded and for threads
//   posit_portable::products              the matrix kernel without vector instructions
//
// The results are bit for bit those of the scalar operators and of the quire. Posits of 8, 16 and 32 bits
// with es <= 3 use AVX2 and FMA when the processor has them, whatever the program is compiled for.
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch/elementwise.hpp>
#include <universal/number/posit/batch/transform.hpp>
#include <universal/number/posit/batch/functions.hpp>
#include <universal/number/posit/batch/products.hpp>
#include <universal/number/posit/batch/portable_products.hpp>
#include <universal/number/posit/batch/dot.hpp>
#include <universal/number/posit/batch/matmul.hpp>
