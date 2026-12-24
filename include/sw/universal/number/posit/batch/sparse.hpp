#pragma once
// sparse.hpp: sums of products where many factors are zero
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// Behind a rectifier or a maximum pooling, most elements of a gradient are zero. nonzeros() collects the
// other ones, and patch_kernel() sums the patches of an image, or of a filter, that they are multiplied
// with. A zero adds nothing to an exact sum, so the results are those of all terms.
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <universal/number/posit/batch/vector_codec.hpp>

namespace sw { namespace universal { namespace posit_batch {

#if POSIT_BATCH_AVX2

	// f(0) ... f(N - 1), with the index as a constant
	template<std::size_t N, typename F>
	constexpr void unroll_scalar(F&& f) noexcept {
		[&]<std::size_t... i>(std::index_sequence<i...>) { (f(std::integral_constant<std::size_t, i>{}), ...); }(std::make_index_sequence<N>{});
	}
	template<std::size_t N, typename F>
	POSIT_AVX2_INLINE void unroll(F&& f) noexcept {
		[&]<std::size_t... i>(std::index_sequence<i...>) __attribute__((target("avx2,fma"), always_inline)) { (f(std::integral_constant<std::size_t, i>{}), ...); }(std::make_index_sequence<N>{});
	}
	// for lambdas that are part of vector code
#define POSIT_AVX2_STEP __attribute__((target("avx2,fma"), always_inline))

	/// for each of the 256 sets of bits, the positions of its bits in order, one per byte
	struct positions_of_bits {
		std::uint64_t of[256];
		constexpr positions_of_bits() noexcept : of{} {
			for (unsigned set = 0; set < 256u; ++set) {
				unsigned count = 0;
				for (unsigned bit = 0; bit < 8u; ++bit) if ((set >> bit) & 1u) of[set] |= std::uint64_t(bit) << (8u * count++);
			}
		}
	};
	inline constexpr positions_of_bits bit_positions{};

	/// Copies the posits x[i] that are not zero to values, one after the other, and base + place[i] to places, for
	/// i < n. Returns their number. Writes up to 7 elements more, and reads at least 8 elements of place
	template<unsigned nbits, unsigned es, typename bt>
	POSIT_AVX2 inline std::size_t nonzeros(const posit<nbits, es, bt>* x, std::size_t n, const std::int32_t* place, std::int32_t base,
	                                       posit<nbits, es, bt>* values, std::int32_t* places) noexcept {
		static_assert(vectorizable<nbits, es, bt>, "nonzeros: this posit configuration has no vector code");
		const __m256i first = _mm256_set1_epi32(base);
		std::size_t found = 0;
		const auto eight = [&](const void* from, const std::int32_t* at, unsigned which) POSIT_AVX2_STEP {
			unsigned set;
			void* const to = values + found;
			if constexpr (nbits == 8u) {
				const __m128i u = _mm_loadl_epi64(static_cast<const __m128i*>(from));
				set = ~unsigned(_mm_movemask_epi8(_mm_cmpeq_epi8(u, _mm_setzero_si128()))) & which;
				_mm_storel_epi64(static_cast<__m128i*>(to), _mm_shuffle_epi8(u, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&bit_positions.of[set]))));
			}
			else if constexpr (nbits == 16u) {
				const __m128i u = _mm_loadu_si128(static_cast<const __m128i*>(from));
				set = ~unsigned(_mm_movemask_epi8(_mm_packs_epi16(_mm_cmpeq_epi16(u, _mm_setzero_si128()), _mm_setzero_si128()))) & which;
				const __m128i p = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&bit_positions.of[set])), twice = _mm_unpacklo_epi8(p, p);
				_mm_storeu_si128(static_cast<__m128i*>(to), _mm_shuffle_epi8(u, _mm_add_epi8(_mm_add_epi8(twice, twice), _mm_set1_epi16(0x0100))));
			}
			else {
				const __m256i u = _mm256_loadu_si256(static_cast<const __m256i*>(from));
				set = ~unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(u, _mm256_setzero_si256())))) & which;
				_mm256_storeu_si256(static_cast<__m256i*>(to), _mm256_permutevar8x32_epi32(u, _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&bit_positions.of[set])))));
			}
			const __m256i order = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&bit_positions.of[set])));
			const __m256i here = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(at)), order);
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(places + found), _mm256_add_epi32(here, first));
			found += std::size_t(std::popcount(set));
		};
		if (n < 8) {
			alignas(32) unsigned char part[nbits] = {};
			std::memcpy(part, x, n * sizeof(*x));
			eight(part, place, 0xFFu);
			return found;
		}
		std::size_t i = 0;
		for (; i + 8 <= n; i += 8) eight(x + i, place + i, 0xFFu);
		if (i < n) eight(x + n - 8, place + n - 8, (0xFFu << (8 - (n - i))) & 0xFFu);     // the last eight without those that were counted
		return found;
	}

	/// how many of n posits are not zero
	template<unsigned nbits, unsigned es, typename bt>
	POSIT_AVX2 inline std::size_t count_nonzeros(const posit<nbits, es, bt>* x, std::size_t n) noexcept {
		constexpr std::size_t step = 256u / nbits;
		std::size_t zeros = 0, i = 0;
		for (; i + step <= n; i += step) {
			const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i)), z = _mm256_setzero_si256();
			const __m256i equal = nbits == 8u ? _mm256_cmpeq_epi8(u, z) : nbits == 16u ? _mm256_cmpeq_epi16(u, z) : _mm256_cmpeq_epi32(u, z);
			zeros += std::size_t(std::popcount(unsigned(_mm256_movemask_epi8(equal)))) / (nbits / 8u);
		}
		for (; i < n; ++i) zeros += x[i].iszero();
		return n - zeros;
	}

	/// how many lines the kernel takes at once for lines of so many vectors: the sums stay in registers
	constexpr std::size_t patch_lines(std::size_t vectors) noexcept { return 14u / vectors; }
	inline constexpr std::size_t patch_vectors = 3;                      // at most, for one line of a patch

	/// s[to[r] + v] += the sum over k < K of a[k] * x[place[k] + line[r] + v], for R lines and C vectors of neighbours v
	template<typename L, std::size_t R, std::size_t C>
	POSIT_AVX2 inline void patch_kernel(std::size_t K, const typename L::Real* a, const std::int32_t* place, const typename L::Real* x,
	                                    const std::ptrdiff_t* line, typename L::Real* s, const std::ptrdiff_t* to) noexcept {
		using V = typename L::V;
		V sum[R][C];
		unroll<R>([&](auto r) POSIT_AVX2_STEP { unroll<C>([&](auto c) POSIT_AVX2_STEP { sum[r][c] = L::zero(); }); });
		for (std::size_t k = 0; k < K; ++k) {
			const V w = L::all(a + k);
			const typename L::Real* const patch = x + place[k];
			unroll<R>([&](auto r) POSIT_AVX2_STEP {
				const typename L::Real* const from = patch + line[r];
				unroll<C>([&](auto c) POSIT_AVX2_STEP { sum[r][c] = L::fma(w, L::load(from + c * L::W), sum[r][c]); });
			});
		}
		unroll<R>([&](auto r) POSIT_AVX2_STEP {
			unroll<C>([&](auto c) POSIT_AVX2_STEP { typename L::Real* const p = s + to[r] + c * L::W; L::store(p, L::add(L::load(p), sum[r][c])); });
		});
	}
	template<typename L>
	using patch_function = void (*)(std::size_t, const typename L::Real*, const std::int32_t*, const typename L::Real*, const std::ptrdiff_t*, typename L::Real*, const std::ptrdiff_t*) noexcept;
	/// the kernel for a number of lines, at most patch_lines(vectors), and of vectors, at most patch_vectors
	template<typename L>
	inline patch_function<L> patch_kernel_for(std::size_t lines, std::size_t vectors) noexcept {
		patch_function<L> found = nullptr;
		unroll_scalar<patch_vectors>([&](auto c) {
			constexpr std::size_t C = decltype(c)::value + 1;
			unroll_scalar<patch_lines(C)>([&](auto r) {
				constexpr std::size_t R = decltype(r)::value + 1;
				if (R == lines && C == vectors) found = &patch_kernel<L, R, C>;
			});
		});
		return found;
	}

#endif // POSIT_BATCH_AVX2

}}} // namespace sw::universal::posit_batch
