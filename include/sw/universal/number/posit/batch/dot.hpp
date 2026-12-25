#pragma once
// dot.hpp: one fused dot product or sum of posit arrays
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The stages of products.hpp for a single sum, decoded on the fly: a native sum with an error bound
// decides nearly always, a compensated one the rest, and the caller's quire what is left. Few terms, and those
// that are no neighbors, go through the scalar code of scalar_sums.hpp, which does the same.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <universal/number/posit/batch/products.hpp>
#include <universal/number/posit/batch/scalar_sums.hpp>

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

	/// A sum that receives its terms in portions, for the few entries of a matrix that an error bound leaves
	/// open: nearly always exact, and the quire of the same terms when even that is not enough
	template<unsigned nbits, unsigned es, typename bt>
	class exact_sum {
		using Posit = posit<nbits, es, bt>;
		using Sum = compensated_sum<(nbits <= 16u)>;
		static constexpr std::size_t step = Sum::step;
		static_assert(step == 16u);
	public:
		POSIT_AVX2 exact_sum() noexcept {}
		/// adds a[i inca] b[i incb] for i < n; b may be null: 1 for all i
		POSIT_AVX2 void add(std::size_t n, const Posit* a, std::size_t inca, const Posit* b, std::size_t incb) noexcept {
			alignas(32) double x[step], y[step];
			for (std::size_t i = 0; i < n; i += step) {
				for (std::size_t half = 0; half < step; half += 8u) {
					const std::size_t left = (i + half < n) ? n - i - half : 0u;
					const eight_doubles p = load_strided(a, inca, i + half, left);
					_mm256_store_pd(x + half, p.lo); _mm256_store_pd(x + half + 4, p.hi);
					const eight_doubles q = b != nullptr ? load_strided(b, incb, i + half, left) : eight_doubles{ _mm256_set1_pd(1.0), _mm256_set1_pd(1.0) };
					_mm256_store_pd(y + half, q.lo); _mm256_store_pd(y + half + 4, q.hi);
				}
				sum_.add(x, y);
			}
		}
		/// the sum rounded; false when only the quire can tell
		POSIT_AVX2 bool round(Posit& result) const noexcept { return settle(sum_.total(0.0), result); }
	private:
		Sum sum_;
	};

	/// The native sum of a[i] b[i] over i < n, n >= 8, or of a[i] without products, for neighbors in memory. False when its error
	/// bound leaves two posits, or for a NaR. Without errors only if the caller knows that no sum is rounded
	template<bool products, bool errors, unsigned nbits, unsigned es, typename bt>
	POSIT_AVX2 inline bool sum_neighbors(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b, posit_sums::code& result) noexcept {
		static_assert(vectorizable<nbits, es, bt>, "sum_neighbors: this posit configuration has no vector code");
		using Posit = posit<nbits, es, bt>;
		const __m256d sign = _mm256_set1_pd(-0.0);
		// an addition is off by at most the unit roundoff times its result: m0 and m1 add up the magnitudes of the results
		__m256d s0 = _mm256_setzero_pd(), s1 = s0, m0 = s0, m1 = s0;
		const auto load = [](const Posit* p) POSIT_AVX2_STEP { return decode_pd<nbits, es>(load_encodings<nbits>(p)); };
		const auto add = [&](const eight_doubles& x, const Posit* y) POSIT_AVX2_STEP {
			if constexpr (products) {
				const eight_doubles v = load(y);
				s0 = _mm256_fmadd_pd(x.lo, v.lo, s0); s1 = _mm256_fmadd_pd(x.hi, v.hi, s1);
			}
			else { s0 = _mm256_add_pd(x.lo, s0); s1 = _mm256_add_pd(x.hi, s1); }
			if constexpr (errors) { m0 = _mm256_add_pd(m0, _mm256_andnot_pd(sign, s0)); m1 = _mm256_add_pd(m1, _mm256_andnot_pd(sign, s1)); }
		};
		std::size_t i = 0;
		for (; i + 8u <= n; i += 8u) add(load(a + i), b + i);
		if (i < n) {
			// the last eight, with zeros for those that are added already
			alignas(64) static constexpr std::int64_t last[16] = { 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1 };
			const eight_doubles x = load(a + n - 8u);
			const __m256d lo = _mm256_loadu_pd(reinterpret_cast<const double*>(last + (n - i))), hi = _mm256_loadu_pd(reinterpret_cast<const double*>(last + (n - i) + 4));
			add({ _mm256_and_pd(x.lo, lo), _mm256_and_pd(x.hi, hi) }, b + n - 8u);
		}
		const __m256d four = _mm256_add_pd(s0, s1);
		const __m128d two = _mm_add_pd(_mm256_castpd256_pd128(four), _mm256_extractf128_pd(four, 1));
		alignas(32) double s[2], m[4];
		_mm_store_pd(s, two);
		const double total = s[0] + s[1];
		if constexpr (!errors) return posit_sums::settled<nbits, es>(total, 0.0, result);
		_mm256_store_pd(m, _mm256_add_pd(_mm256_add_pd(m0, m1), _mm256_andnot_pd(sign, four)));
		return posit_sums::settled<nbits, es>(total, (m[0] + m[1]) + (m[2] + m[3]) + std::fabs(s[0]) + std::fabs(s[1]) + std::fabs(total), result);
	}

#endif // POSIT_BATCH_AVX2

	/// Vector code for sums of so many terms that are neighbors in memory. The scalar code of scalar_sums.hpp has less to prepare, and
	/// reads posits of 8 bits from a small table as fast as they are gathered from it
	template<unsigned nbits, unsigned es> inline constexpr std::size_t vector_products = nbits == 8u ? std::numeric_limits<std::size_t>::max() : 16u;
	template<unsigned nbits, unsigned es> inline constexpr std::size_t vector_sums = nbits == 8u && es <= 1u ? std::numeric_limits<std::size_t>::max() : 32u;

	/// result = the sum of a[i inca] b[i incb] over i < n, rounded once. False when only a quire can tell: a sum closer to a tie
	/// than two doubles resolve
	template<unsigned nbits, unsigned es, typename bt>
	inline bool dot(std::size_t n, const posit<nbits, es, bt>* a, std::size_t inca, const posit<nbits, es, bt>* b, std::size_t incb, posit<nbits, es, bt>& result) noexcept {
		static_assert(posit_sums::supported<nbits, es>, "dot: this posit configuration has no arithmetic with doubles");
		const auto x = posit_sums::line_of<nbits, es>([=](std::size_t i) { return a[i * inca].code(); });
		const auto y = posit_sums::line_of<nbits, es>([=](std::size_t i) { return b[i * incb].code(); });
		posit_sums::code e = 0;
		bool done = false;
#if POSIT_BATCH_AVX2
		if constexpr (vectorizable<nbits, es, bt>) {
			if (n >= vector_products<nbits, es> && inca == 1u && incb == 1u && available()) {
				done = sum_neighbors<true, true>(n, a, b, e) || posit_sums::sum_carefully<nbits, es>(n, x, y, e);
				result.setbits(e);
				return done;
			}
		}
#endif
		done = posit_sums::sum_of_products<nbits, es>(n, x, y, e);
		result.setbits(e);
		return done;
	}

	/// result = the sum of a[i inca] over i < n, rounded once. False when only a quire can tell
	template<unsigned nbits, unsigned es, typename bt>
	inline bool sum(std::size_t n, const posit<nbits, es, bt>* a, std::size_t inca, posit<nbits, es, bt>& result) noexcept {
		static_assert(posit_sums::supported<nbits, es>, "sum: this posit configuration has no arithmetic with doubles");
		const auto x = posit_sums::line_of<nbits, es>([=](std::size_t i) { return a[i * inca].code(); });
		posit_sums::code e = 0;
		bool done = false;
#if POSIT_BATCH_AVX2
		if constexpr (vectorizable<nbits, es, bt>) {
			if (n >= vector_sums<nbits, es> && inca == 1u && available()) {
				// most sums of 8 and 16 bits are exact, and to prove it takes a fraction of the time of the sum
				const extent range = extent_of(a, n);
				done = (exact<double>(range.largest * double(n), range.unit) ? sum_neighbors<false, false>(n, a, a, e) : sum_neighbors<false, true>(n, a, a, e))
				    || posit_sums::sum_carefully<nbits, es>(n, x, posit_sums::ones{}, e);
				result.setbits(e);
				return done;
			}
		}
#endif
		done = posit_sums::sum_of_products<nbits, es>(n, x, posit_sums::ones{}, e);
		result.setbits(e);
		return done;
	}

	/// the sum of a[i inca] b[i incb] over i < n, rounded once: fdp for posits in memory
	template<unsigned nbits, unsigned es, typename bt>
	inline posit<nbits, es, bt> fdp(std::size_t n, const posit<nbits, es, bt>* a, std::size_t inca, const posit<nbits, es, bt>* b, std::size_t incb) {
		if constexpr (posit_sums::supported<nbits, es>) {
			posit<nbits, es, bt> result;
			if (dot(n, a, inca, b, incb, result)) return result;
		}
		quire<posit<nbits, es, bt>> q;
		for (std::size_t i = 0; i < n; ++i) q += quire_mul(a[i * inca], b[i * incb]);
		return quire_resolve(q);
	}
	template<unsigned nbits, unsigned es, typename bt>
	inline posit<nbits, es, bt> fdp(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b) { return fdp(n, a, 1u, b, 1u); }

	/// the sum of a[i inca] over i < n, rounded once
	template<unsigned nbits, unsigned es, typename bt>
	inline posit<nbits, es, bt> fused_sum(std::size_t n, const posit<nbits, es, bt>* a, std::size_t inca = 1u) {
		if constexpr (posit_sums::supported<nbits, es>) {
			posit<nbits, es, bt> result;
			if (sum(n, a, inca, result)) return result;
		}
		quire<posit<nbits, es, bt>> q;
		for (std::size_t i = 0; i < n; ++i) q += a[i * inca];
		return quire_resolve(q);
	}

}}} // namespace sw::universal::posit_batch
