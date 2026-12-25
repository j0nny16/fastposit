#pragma once
// math_minmax.hpp: min/max functions for posits
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.

namespace sw { namespace universal {

// NaR propagates (#2071, user decision): min and max of NaR and anything are NaR. min(NaR, x) was
// NaR but max(NaR, x) was x, because NaR orders below every posit, which is all that min needs.

template<unsigned nbits, unsigned es, typename bt>
POSIT_NATIVE_INLINE posit<nbits,es,bt> min(posit<nbits,es,bt> x, posit<nbits, es, bt> y) {
	return (x < y) ? x : y;
}

template<unsigned nbits, unsigned es, typename bt>
POSIT_NATIVE_INLINE posit<nbits,es,bt> max(posit<nbits,es,bt> x, posit<nbits, es, bt> y) {
	if constexpr (nbits <= 32u) {
		// one less, and NaR is above every posit: a single comparison, which compilers know how to do for arrays
		const auto rank = [](const posit<nbits, es, bt>& p) { return std::int32_t((p.code() - 1u) << (32u - nbits)); };
		return (rank(x) < rank(y)) ? y : x;
	}
	else {
		if (x.isnar() || y.isnar()) { x.setnar(); return x; }
		return (x < y) ? y : x;
	}
}

}} // namespace sw::universal
