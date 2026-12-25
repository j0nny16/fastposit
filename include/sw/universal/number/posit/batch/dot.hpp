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
// that are no neighbors, go through the scalar code of scalar_sums.hpp, which does the same. Many posits of 8 bits
// are first added as the 16-bit integers of integer_products.hpp, whose sum is exact.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <universal/number/posit/batch/integer_products.hpp>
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

	/// 32 posits of 8 bits
	template<unsigned es, typename bt>
	POSIT_AVX2_INLINE __m256i load_bytes(const posit<8, es, bt>* p) noexcept { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }

	/// The sum of the integers of a times those of b for n >= 32 posits that are neighbors, or the sum of those of a, and how many of the
	/// values are no multiples of their step. There is no NaR; for groups and first_upper see integer_table
	struct integer_sum { std::int64_t sum; std::size_t rests; };
	template<bool products, bool rests, int first_upper, int groups, unsigned es, typename bt>
	POSIT_AVX2 inline integer_sum add_integers(std::size_t n, const posit<8, es, bt>* a, const integer_table<es>& table_a, const posit<8, es, bt>* b, const integer_table<es>& table_b) noexcept {
		// Before they overflow: 32 products of integers of 13 bits fit 32 bits, and 8 vectors of terms add 4 to each sum. Without
		// products 128 lower bytes fit 16 bits, and 64 vectors add 2
		constexpr std::size_t step = 32, block = (products ? 8u : 64u) * step;
		constexpr bool bytes = es == 0u && groups <= 6;                    // integers of 7 bits
		const __m256i zero = _mm256_setzero_si256(), ones = _mm256_set1_epi16(1);
		__m256i total = zero, sum = zero, upper = zero, complete = zero, all_complete = zero;
		const auto add = [&](__m256i u, __m256i v) POSIT_AVX2_STEP {
			__m256i x, x_high;
			table_a.magnitudes(groups, first_upper, _mm256_abs_epi8(u), x, x_high);
			if constexpr (rests) complete = _mm256_sub_epi8(complete, table_a.without_rests(u));
			if constexpr (products) {
				__m256i y, y_high;
				table_b.magnitudes(groups, first_upper, _mm256_abs_epi8(v), y, y_high);
				if constexpr (rests) complete = _mm256_sub_epi8(complete, table_b.without_rests(v));
				const __m256i sign = _mm256_or_si256(_mm256_xor_si256(u, v), _mm256_set1_epi8(1));        // of the product, and no zero
				if constexpr (bytes) sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_sign_epi8(y, sign)), ones));
				else {
					const __m256i y0 = _mm256_sign_epi16(_mm256_unpacklo_epi8(y, y_high), _mm256_unpacklo_epi8(sign, sign));
					const __m256i y1 = _mm256_sign_epi16(_mm256_unpackhi_epi8(y, y_high), _mm256_unpackhi_epi8(sign, sign));
					sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_unpacklo_epi8(x, x_high), y0));
					sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_unpackhi_epi8(x, x_high), y1));
				}
			}
			else {
				const __m256i sign = _mm256_sign_epi8(_mm256_set1_epi8(1), u);
				sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(x, sign));
				if constexpr (groups > first_upper) upper = _mm256_add_epi16(upper, _mm256_maddubs_epi16(x_high, sign));
			}
		};
		const auto widen = [&]() POSIT_AVX2_STEP {
			if constexpr (!products) sum = _mm256_add_epi32(_mm256_madd_epi16(sum, ones), _mm256_madd_epi16(upper, _mm256_set1_epi16(256)));
			total = _mm256_add_epi64(total, _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum)), _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum, 1))));
			if constexpr (rests) all_complete = _mm256_add_epi64(all_complete, _mm256_sad_epu8(complete, zero));
			sum = upper = complete = zero;
		};
		const std::size_t whole = n / step * step;
		for (std::size_t i = 0; i < whole;) {
			const std::size_t end = std::min(whole, i + block);
			for (; i < end; i += step) add(load_bytes(a + i), load_bytes(b + i));
			widen();
		}
		if (whole < n) {
			// the last 32, with zeros for those that are added already
			alignas(32) static constexpr std::int8_t last[64] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
				-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
			const __m256i mask = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(last + (n - whole)));
			add(_mm256_and_si256(load_bytes(a + n - step), mask), _mm256_and_si256(load_bytes(b + n - step), mask));
			widen();
		}
		const auto add_lanes = [](__m256i x) POSIT_AVX2_STEP {
			const __m128i two = _mm_add_epi64(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
			return std::int64_t(_mm_cvtsi128_si64(two)) + std::int64_t(_mm_extract_epi64(two, 1));
		};
		return { add_lanes(total), rests ? (n + step - 1u) / step * step * (products ? 2u : 1u) - std::size_t(add_lanes(all_complete)) : 0u };
	}

	/// The sum of a[i] b[i] over i < n, n >= 32, or of a[i] without products, for neighbors of 8 bits, with the integers of
	/// integer_products.hpp: x = a / step_a and y = b / step_b, rounded where a value is no multiple of the step. False when
	/// what that may add up to leaves two posits, or for a NaR
	template<bool products, unsigned es, typename bt>
	POSIT_AVX2 inline bool sum_integers(std::size_t n, const posit<8, es, bt>* a, const posit<8, es, bt>* b, posit_sums::code& result) noexcept {
		// the largest magnitudes give the steps
		constexpr std::size_t step = 32;
		__m256i top_a = _mm256_abs_epi8(load_bytes(a + n - step)), top_b = _mm256_abs_epi8(load_bytes(b + n - step));
		for (std::size_t i = 0; i + step < n; i += step) {
			top_a = _mm256_max_epu8(top_a, _mm256_abs_epi8(load_bytes(a + i)));
			if constexpr (products) top_b = _mm256_max_epu8(top_b, _mm256_abs_epi8(load_bytes(b + i)));
		}
		const auto largest = [](__m256i top) POSIT_AVX2_STEP {
			const __m128i less = _mm_xor_si128(_mm_max_epu8(_mm256_castsi256_si128(top), _mm256_extracti128_si256(top, 1)), _mm_set1_epi8(-1));
			return 255u - (unsigned(_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_min_epu8(less, _mm_srli_epi16(less, 8))))) & 0xFFu);
		};
		const unsigned largest_a = largest(top_a), largest_b = products ? largest(top_b) : largest_a, most = std::max(largest_a, largest_b);
		if (most > 127u) return false;                                     // a NaR, that a zero may make up for
		const integer_table<es>& table_a = integer_tables<es>::up_to(largest_a);
		const integer_table<es>& table_b = products ? integer_tables<es>::up_to(largest_b) : table_a;

		// a sample tells arrays with many values far below the largest one, where the bound would leave too much
		const bool rests = es != 0u && (table_a.leaves_rests() || table_b.leaves_rests());
		if (rests) {
			const auto sample = [](const integer_table<es>& table, const posit<8, es, bt>* p) POSIT_AVX2_STEP { return std::popcount(table.with_rests(load_bytes(p))); };
			if (sample(table_a, a) + (products ? sample(table_b, b) : 0) > 1) return false;
		}

		using function = integer_sum (*)(std::size_t, const posit<8, es, bt>*, const integer_table<es>&, const posit<8, es, bt>*, const integer_table<es>&) noexcept;
		// Two versions of the kernel. es = 0 has no rests, and es = 1 seldom any. es = 2 nearly always has some, but if both of the
		// largest values are 1 or more, the integers of the first 32 encodings have 8 bits
		constexpr int least = es == 0u ? 6 : 4, any = integer_table<es>::first_high, other = es == 2u ? 2 : any;
		static constexpr function functions[2][5] = {
			{ &add_integers<products, es == 2u, any, least, es, bt>, &add_integers<products, es == 2u, any, std::max(least, 5), es, bt>, &add_integers<products, es == 2u, any, 6, es, bt>,
			  &add_integers<products, es == 2u, any, 7, es, bt>, &add_integers<products, es == 2u, any, 8, es, bt> },
			{ &add_integers<products, es != 0u, other, least, es, bt>, &add_integers<products, es != 0u, other, std::max(least, 5), es, bt>, &add_integers<products, es != 0u, other, 6, es, bt>,
			  &add_integers<products, es != 0u, other, 7, es, bt>, &add_integers<products, es != 0u, other, 8, es, bt> } };
		const integer_sum s = functions[es == 2u ? std::min(largest_a, largest_b) >= 64u : rests][std::max(most / 16u, 3u) - 3u](n, a, table_a, b, table_b);
		// a b - a' b' = (a - a') b + a' (b - b'), where the integers' values a' and b' are off by at most half a step, and no larger
		// than the largest value
		double unit = table_a.step(), most_lost = unit;
		if constexpr (products) {
			unit *= table_b.step();
			most_lost = std::max(table_a.step() * double(float_table<es>.value[128u + largest_b]), table_b.step() * double(float_table<es>.value[128u + largest_a]));
		}
		return posit_sums::settled<8u, es>(double(s.sum) * unit, double(std::int64_t(s.rests)) * most_lost * 0x1p52, result);
	}

#endif // POSIT_BATCH_AVX2

	/// Vector code for sums of so many terms that are neighbors in memory. The scalar code of scalar_sums.hpp has less to prepare, and
	/// reads posits of 8 bits from a small table as fast as they are gathered from it: many of them are integers, see suit_integers()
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

	/// The sum of a[i inca] b[i incb] over i < n, or of a[i inca] without products, in a quire
	template<bool products, unsigned nbits, unsigned es, typename bt>
	inline posit<nbits, es, bt> sum_in_quire(std::size_t n, const posit<nbits, es, bt>* a, std::size_t inca, const posit<nbits, es, bt>* b, std::size_t incb) {
		quire<posit<nbits, es, bt>> q;
		for (std::size_t i = 0; i < n; ++i) {
			if constexpr (products) q += quire_mul(a[i * inca], b[i * incb]);
			else q += a[i * inca];
		}
		return quire_resolve(q);
	}

#if POSIT_BATCH_AVX2
	/// Whether to try integers first for n posits that are neighbors in memory: from the length on where they are faster, and as long
	/// as the sum of n products of 26 bits is a double
	template<bool products, unsigned nbits, unsigned es, typename bt>
	constexpr bool suit_integers([[maybe_unused]] std::size_t n) noexcept {
		if constexpr (nbits == 8u && es <= 2u && vectorizable<nbits, es, bt>) {
			constexpr std::size_t least = products ? (es == 0u ? 48u : 128u) : (es == 0u ? 64u : es == 1u ? 128u : 96u), most = std::size_t(1) << 27;
			return n - least <= most - least;
		}
		else return false;
	}
	/// The sum of a[i] b[i] over i < n, or of a[i], rounded once: with integers, and else with doubles, for processors with AVX2. A
	/// function of its own, and nothing is left to do after its call: a sum of a few terms takes as long as if this were not there
	template<bool products, unsigned nbits, unsigned es, typename bt>
	__attribute__((noinline)) inline posit<nbits, es, bt> sum_with_integers(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b) {
		posit<nbits, es, bt> result;
		posit_sums::code e = 0;
		const auto with_doubles = [&] {
			bool exactly = n <= posit_sums::exact_terms<nbits, es, std::conditional_t<products, void, posit_sums::ones>>();
			if constexpr (!products) {
				if (!exactly) { const extent range = extent_of(a, n); exactly = exact<double>(range.largest * double(n), range.unit); }     // see sum()
			}
			if (exactly ? sum_neighbors<products, false>(n, a, b, e) : sum_neighbors<products, true>(n, a, b, e)) return true;
			const auto x = posit_sums::line_of<nbits, es>([=](std::size_t i) { return a[i].code(); });
			[[maybe_unused]] const auto y = posit_sums::line_of<nbits, es>([=](std::size_t i) { return b[i].code(); });
			if constexpr (products) return posit_sums::sum_carefully<nbits, es>(n, x, y, e);
			else return posit_sums::sum_carefully<nbits, es>(n, x, posit_sums::ones{}, e);
		};
		if (!sum_integers<products>(n, a, b, e) && !with_doubles()) return sum_in_quire<products>(n, a, 1u, b, 1u);
		result.setbits(e);
		return result;
	}
#endif

	/// the sum of a[i inca] b[i incb] over i < n, rounded once: fdp for posits in memory
	template<unsigned nbits, unsigned es, typename bt>
	inline posit<nbits, es, bt> fdp(std::size_t n, const posit<nbits, es, bt>* a, std::size_t inca, const posit<nbits, es, bt>* b, std::size_t incb) {
#if POSIT_BATCH_AVX2
		if constexpr (nbits == 8u && es <= 2u) { if (suit_integers<true, nbits, es, bt>(n) && inca == 1u && incb == 1u && available()) return sum_with_integers<true>(n, a, b); }
#endif
		if constexpr (posit_sums::supported<nbits, es>) {
			posit<nbits, es, bt> result;
			if (dot(n, a, inca, b, incb, result)) return result;
		}
		return sum_in_quire<true>(n, a, inca, b, incb);
	}
	template<unsigned nbits, unsigned es, typename bt>
	inline posit<nbits, es, bt> fdp(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b) { return fdp(n, a, 1u, b, 1u); }

	/// the sum of a[i inca] over i < n, rounded once
	template<unsigned nbits, unsigned es, typename bt>
	inline posit<nbits, es, bt> fused_sum(std::size_t n, const posit<nbits, es, bt>* a, std::size_t inca = 1u) {
#if POSIT_BATCH_AVX2
		if constexpr (nbits == 8u && es <= 2u) { if (suit_integers<false, nbits, es, bt>(n) && inca == 1u && available()) return sum_with_integers<false>(n, a, a); }
#endif
		if constexpr (posit_sums::supported<nbits, es>) {
			posit<nbits, es, bt> result;
			if (sum(n, a, inca, result)) return result;
		}
		return sum_in_quire<false>(n, a, inca, a, inca);
	}

}}} // namespace sw::universal::posit_batch
