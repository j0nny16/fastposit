#pragma once
// dot.hpp: one fused dot product or sum of posit arrays, vectorized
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

	// stage 1 of a sum of n terms: s, and m the sum of their magnitudes, in lanes
	template<unsigned nbits, unsigned es, typename bt>
	POSIT_AVX2_INLINE bool settle_native(std::size_t n, __m256d sum, __m256d magnitude, posit<nbits, es, bt>& result) noexcept {
		using Posit = posit<nbits, es, bt>;
		alignas(32) double s[4], m[4];
		_mm256_store_pd(s, sum);
		_mm256_store_pd(m, magnitude);
		const double total = (s[0] + s[1]) + (s[2] + s[3]);
		// at most n + 4 roundings on the way of any term; the factor covers those of the bound itself
		const double bound = (double(n) + 8.0) * double_lanes::unit * 1.00001 * ((m[0] + m[1]) + (m[2] + m[3]));
		if (!(bound < 1.0e290)) return false;
		result = Posit(total - bound);
		return result == Posit(total + bound);
	}

	/// result = the sum of a[i inca] b[i incb] over i < n, rounded once. False when only a quire can tell:
	/// a NaR among the operands, or a sum closer to a tie than two doubles resolve
	template<unsigned nbits, unsigned es, typename bt>
	POSIT_AVX2 inline bool dot(std::size_t n, const posit<nbits, es, bt>* a, std::size_t inca, const posit<nbits, es, bt>* b, std::size_t incb, posit<nbits, es, bt>& result) noexcept {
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
		if (settle_native(n, _mm256_add_pd(s0, s1), _mm256_add_pd(m0, m1), result)) return true;
		exact_sum<nbits, es, bt> careful;
		careful.add(n, a, inca, b, incb);
		return careful.round(result);
	}

	/// result = the sum of a[i inca] over i < n, rounded once. False when only a quire can tell
	template<unsigned nbits, unsigned es, typename bt>
	POSIT_AVX2 inline bool sum(std::size_t n, const posit<nbits, es, bt>* a, std::size_t inca, posit<nbits, es, bt>& result) noexcept {
		static_assert(vectorizable<nbits, es, bt>, "sum: this posit configuration has no vector code");
		if (inca == 1u && n >= 32u) {
			// most sums of 8 and 16 bits are exact, and to prove it takes a fraction of the time of the sum
			const extent range = extent_of(a, n);
			if (exact<double>(range.largest * double(n), range.unit)) {
				__m256d s[4] = { _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd() };
				std::size_t i = 0;
				for (; i + 16u <= n; i += 16u) {
					const eight_doubles x = decode_pd<nbits, es>(load_encodings<nbits>(a + i)), y = decode_pd<nbits, es>(load_encodings<nbits>(a + i + 8u));
					s[0] = _mm256_add_pd(x.lo, s[0]); s[1] = _mm256_add_pd(x.hi, s[1]);
					s[2] = _mm256_add_pd(y.lo, s[2]); s[3] = _mm256_add_pd(y.hi, s[3]);
				}
				for (; i < n; i += 8u) {
					const eight_doubles x = load_strided(a, 1u, i, n - i);
					s[0] = _mm256_add_pd(x.lo, s[0]); s[1] = _mm256_add_pd(x.hi, s[1]);
				}
				alignas(32) double t[4];
				_mm256_store_pd(t, _mm256_add_pd(_mm256_add_pd(s[0], s[1]), _mm256_add_pd(s[2], s[3])));
				result = posit<nbits, es, bt>((t[0] + t[1]) + (t[2] + t[3]));
				return true;
			}
		}
		const __m256d sign = _mm256_set1_pd(-0.0);
		__m256d s0 = _mm256_setzero_pd(), s1 = s0, m0 = s0, m1 = s0;
		for (std::size_t i = 0; i < n; i += 8u) {
			const eight_doubles x = load_strided(a, inca, i, n - i);
			s0 = _mm256_add_pd(x.lo, s0);
			s1 = _mm256_add_pd(x.hi, s1);
			m0 = _mm256_add_pd(_mm256_andnot_pd(sign, x.lo), m0);
			m1 = _mm256_add_pd(_mm256_andnot_pd(sign, x.hi), m1);
		}
		if (settle_native(n, _mm256_add_pd(s0, s1), _mm256_add_pd(m0, m1), result)) return true;
		exact_sum<nbits, es, bt> careful;
		careful.add(n, a, inca, nullptr, 0u);
		return careful.round(result);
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

	/// the sum of a[i inca] over i < n, rounded once
	template<unsigned nbits, unsigned es, typename bt>
	inline posit<nbits, es, bt> fused_sum(std::size_t n, const posit<nbits, es, bt>* a, std::size_t inca = 1u) {
#if POSIT_BATCH_AVX2
		if constexpr (vectorizable<nbits, es, bt>) {
			posit<nbits, es, bt> result;
			if (n >= 4u && available() && sum(n, a, inca, result)) return result;
		}
#endif
		quire<posit<nbits, es, bt>> q;
		for (std::size_t i = 0; i < n; ++i) q += a[i * inca];
		return quire_resolve(q);
	}

}}} // namespace sw::universal::posit_batch
