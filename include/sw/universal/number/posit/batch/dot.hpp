#pragma once
// dot.hpp: one fused dot product of two posit arrays, vectorized
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The stages of products.hpp for a single sum, decoded on the fly: a native sum with an error bound
// decides nearly always, a compensated one the rest, and the caller's quire what is left.
#include <cmath>
#include <cstddef>
#include <cstring>
#include <universal/number/posit/batch/products.hpp>

namespace sw { namespace universal { namespace posit_batch {

#if POSIT_BATCH_AVX2

	// eight elements of a strided array, from element i on; zeros past the count
	template<unsigned nbits, unsigned es, typename bt>
	POSIT_AVX2_INLINE eight_doubles load_strided(const posit<nbits, es, bt>* p, std::size_t inc, std::size_t i, std::size_t count) noexcept {
		if (inc == 1u && count >= 8u) return decode_pd<nbits, es>(load_encodings<nbits>(p + i));
		alignas(32) unsigned char part[nbits] = {};
		const std::size_t here = count < 8u ? count : 8u;
		for (std::size_t k = 0; k < here; ++k) std::memcpy(part + k * sizeof(*p), p + (i + k) * inc, sizeof(*p));
		return decode_pd<nbits, es>(load_encodings<nbits>(part));
	}

	/// result = the sum of a[i inca] b[i incb] over i < n, rounded once. False when only a quire can tell:
	/// a NaR among the operands, or a sum closer to a tie than two doubles resolve
	template<unsigned nbits, unsigned es, typename bt>
	POSIT_AVX2 inline bool dot(std::size_t n, const posit<nbits, es, bt>* a, std::size_t inca, const posit<nbits, es, bt>* b, std::size_t incb, posit<nbits, es, bt>& result) noexcept {
		using Posit = posit<nbits, es, bt>;
		static_assert(vectorizable<nbits, es, bt>, "dot: this posit configuration has no vector code");
		const __m256d sign = _mm256_set1_pd(-0.0);
		__m256d s0 = _mm256_setzero_pd(), s1 = s0, m0 = s0, m1 = s0;
		for (std::size_t i = 0; i < n; i += 8u) {
			const eight_doubles x = load_strided(a, inca, i, n - i), y = load_strided(b, incb, i, n - i);
			s0 = _mm256_fmadd_pd(x.lo, y.lo, s0);
			s1 = _mm256_fmadd_pd(x.hi, y.hi, s1);
			m0 = _mm256_fmadd_pd(_mm256_andnot_pd(sign, x.lo), _mm256_andnot_pd(sign, y.lo), m0);
			m1 = _mm256_fmadd_pd(_mm256_andnot_pd(sign, x.hi), _mm256_andnot_pd(sign, y.hi), m1);
		}
		alignas(32) double s[4], m[4];
		_mm256_store_pd(s, _mm256_add_pd(s0, s1));
		_mm256_store_pd(m, _mm256_add_pd(m0, m1));
		const double sum = (s[0] + s[1]) + (s[2] + s[3]);
		// at most n + 4 roundings on the way of any product; the factor covers those of the bound itself
		const double bound = (double(n) + 8.0) * double_lanes::unit * 1.00001 * ((m[0] + m[1]) + (m[2] + m[3]));
		if (!(bound < 1.0e290)) return false;
		result = Posit(sum - bound);
		if (result == Posit(sum + bound)) return true;

		constexpr bool exact_products = nbits <= 16u;
		compensated_sum<exact_products> careful;
		constexpr std::size_t step = compensated_sum<exact_products>::step;
		static_assert(step == 16u);
		alignas(32) double p[step], q[step];
		for (std::size_t i = 0; i < n; i += step) {
			for (std::size_t half = 0; half < step; half += 8u) {
				const std::size_t left = (i + half < n) ? n - i - half : 0u;
				const eight_doubles x = load_strided(a, inca, i + half, left), y = load_strided(b, incb, i + half, left);
				_mm256_store_pd(p + half, x.lo); _mm256_store_pd(p + half + 4, x.hi);
				_mm256_store_pd(q + half, y.lo); _mm256_store_pd(q + half + 4, y.hi);
			}
			careful.add(p, q);
		}
		return settle(careful.total(0.0), result);
	}

#endif // POSIT_BATCH_AVX2

	/// the sum of a[i inca] b[i incb] over i < n, rounded once: fdp for posits in memory
	template<unsigned nbits, unsigned es, typename bt>
	inline posit<nbits, es, bt> fdp(std::size_t n, const posit<nbits, es, bt>* a, std::size_t inca, const posit<nbits, es, bt>* b, std::size_t incb) {
#if POSIT_BATCH_AVX2
		if constexpr (vectorizable<nbits, es, bt>) {
			posit<nbits, es, bt> result;
			if (n >= 4u && available() && dot(n, a, inca, b, incb, result)) return result;
		}
#endif
		quire<posit<nbits, es, bt>> q;
		for (std::size_t i = 0; i < n; ++i) q += quire_mul(a[i * inca], b[i * incb]);
		return quire_resolve(q);
	}
	template<unsigned nbits, unsigned es, typename bt>
	inline posit<nbits, es, bt> fdp(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b) { return fdp(n, a, 1u, b, 1u); }

}}} // namespace sw::universal::posit_batch
