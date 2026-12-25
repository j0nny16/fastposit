#pragma once
// integer_products.hpp: products of matrices of 8-bit posits with 16-bit integers
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// A posit of 8 bits has at most 6 significant bits, and few values of a matrix are much smaller than the largest one.
// So nearly all of them are multiples of a step, a power of two, by an integer of 13 bits. A processor multiplies
// and adds 16 pairs of 16-bit integers with one instruction, twice as many as floats, and no sum of integers is ever
// rounded:
//
//   a = step_a x + r,  b = step_b y + t:   sum a b = step_a step_b sum x y  +  sum r b  +  sum step_a x t
//
//   0. For the most part all rests r and t are 0. Then the integer sum, rounded once, is the result.
//   1. Else the last two sums are at most  sum |r| max |b| + max |a| sum |t|.  When the integer sum less this bound
//      and with it round to the same posit, that is the result. Two numbers per row and per column give the bound.
//   2. The rests of a row and of a column are few, and listed with their places. For an entry that is still open
//      the two sums are formed from the lists and added exactly.
//   3. What is open after that is computed from the posits again, as in products.hpp.
//
// The integer sum of a block of terms has to fit 32 bits. What it adds up to on the way does not matter, as integers
// wrap. By the inequality of Cauchy and Schwarz it is at most the root of  sum x^2  sum y^2, so the largest sums
// of squares over all rows and columns tell how long a block may be: 256 terms for normally distributed values,
// and 32 at the least. The sums of the blocks are added in two halves of 16 bits, unless 32 bits hold them, too.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>
#include <universal/number/posit/batch/operands.hpp>
#if POSIT_BATCH_AVX2
#include <cpuid.h>
#endif

// POSIT_BATCH_VNNI: 1 compiles the code for processors that multiply and add 16-bit integers in one instruction
// (AVX-VNNI). They are recognized at run time, the other ones use two instructions
#if !defined(POSIT_BATCH_VNNI)
#if POSIT_BATCH_AVX2 && ((defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && __GNUC__ >= 11))
#define POSIT_BATCH_VNNI 1
#else
#define POSIT_BATCH_VNNI 0
#endif
#endif

namespace sw { namespace universal { namespace posit_batch {

#if POSIT_BATCH_AVX2

	/// whether this processor has AVX-VNNI
	inline bool has_vnni() noexcept {
#if POSIT_BATCH_VNNI
		static const bool yes = [] {
			unsigned a = 0, b = 0, c = 0, d = 0;
			return available() && __get_cpuid_count(7u, 1u, &a, &b, &c, &d) != 0 && ((a >> 4) & 1u) != 0u;
		}();
		return yes;
#else
		return false;
#endif
	}

	///////////////////////////////////////////////////////////////////
	///   posits to integers

	/// bits of the largest integer: 32 products of two such integers fit 32 bits
	inline constexpr int integer_bits = 13;

	/// the logarithm of the step for values of a range that holds more than zeros and no NaR
	template<unsigned es>
	inline int step_of(const extent& range) noexcept {
		if constexpr (es == 0u) return -6;                          // minpos: maxpos is 2^12 times as large
		else return std::max(std::ilogb(range.unit), std::ilogb(range.largest) + 1 - integer_bits);
	}

	/// The 8-bit posits as integers, multiples of 2^exponent, those that are none rounded to the nearest one. The
	/// table is one of 128 magnitudes in groups of 16, which a byte shuffle looks up 32 at a time. Every group
	/// holds the difference (xor) to the one before: a magnitude finds its entry in all groups up to its own. For es = 0 the
	/// encodings up to 1 are their own integers, so the table holds the differences to those, and only of larger ones
	template<unsigned es>
	class integer_table {
		static constexpr int first_group = es == 0u ? 4 : 0;
	public:
		POSIT_AVX2 integer_table(const extent& range, int exponent) noexcept
			: exponent_(exponent), step_(power_of_two(exponent)), inverse_(power_of_two(-exponent)), exact_(0) {
			const float* const value = float_table<es>.value + 128;
			int groups = first_group;
			while (groups < 8 && double(value[16 * groups]) <= range.largest) ++groups;
			groups_ = groups;
			const __m256 scale = _mm256_set1_ps(float(inverse_));
			__m128i low = _mm_setzero_si128(), high = low;
			for (int g = first_group; g < groups; ++g) {
				const __m256 f0 = _mm256_mul_ps(_mm256_loadu_ps(value + 16 * g), scale), f1 = _mm256_mul_ps(_mm256_loadu_ps(value + 16 * g + 8), scale);
				const __m256i i0 = _mm256_cvtps_epi32(f0), i1 = _mm256_cvtps_epi32(f1);
				const unsigned rounded = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_cvtepi32_ps(i0), f0, _CMP_NEQ_UQ)))
				                       | unsigned(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_cvtepi32_ps(i1), f1, _CMP_NEQ_UQ))) << 8;
				if (rounded != 0u) exact_ = 16 * g + int(std::bit_width(rounded));
				const __m256i x = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
				const __m256i l = _mm256_and_si256(x, _mm256_set1_epi16(0xFF)), h = _mm256_srli_epi16(x, 8);
				__m128i l8 = _mm_packus_epi16(_mm256_castsi256_si128(l), _mm256_extracti128_si256(l, 1));
				if constexpr (es == 0u) l8 = _mm_xor_si128(l8, _mm_add_epi8(_mm_set1_epi8(char(16 * g)), _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)));
				const __m128i h8 = _mm_packus_epi16(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
				_mm_store_si128(reinterpret_cast<__m128i*>(low_[g]), _mm_xor_si128(l8, low));
				_mm_store_si128(reinterpret_cast<__m128i*>(high_[g]), _mm_xor_si128(h8, high));
				low = l8; high = h8;
			}
		}

		/// 32 encodings of magnitudes up to the largest one of the range: those of the bytes 0-7 and 16-23, and the others
		POSIT_AVX2_INLINE void integers(__m256i codes, __m256i& first, __m256i& second) const noexcept {
			__m256i low, high;
			magnitudes(groups_, first_high, _mm256_abs_epi8(codes), low, high);
			first  = _mm256_sign_epi16(_mm256_unpacklo_epi8(low, high), _mm256_unpacklo_epi8(codes, codes));
			second = _mm256_sign_epi16(_mm256_unpackhi_epi8(low, high), _mm256_unpackhi_epi8(codes, codes));
		}
		/// The lower and the upper bytes of the integers of magnitudes m. All are in the first groups of 16 encodings, and those
		/// below the group first_upper have no more than 8 bits
		POSIT_AVX2_INLINE void magnitudes(int groups, int first_upper, __m256i m, __m256i& low, __m256i& high) const noexcept {
			if constexpr (es == 0u) {
				low = m; high = _mm256_setzero_si256();
				m = _mm256_sub_epi8(m, _mm256_set1_epi8(16 * (first_group - 1)));
			}
			else {
				low = _mm256_shuffle_epi8(group(low_[0]), m);
				high = first_upper == 0 ? _mm256_shuffle_epi8(group(high_[0]), m) : _mm256_setzero_si256();
			}
			// in this order, with the tables from memory: compilers would like to keep more of them than there are registers
			const auto in_order = [](auto& x) POSIT_AVX2_STEP {
				if constexpr (es == 0u) (void)x;                    // four at most
				else if constexpr (sizeof(x) == 32u) __asm__("" : "+x"(x));
				else __asm__("" : "+r"(x));
			};
			const std::uint8_t (*low_table)[16] = low_, (*high_table)[16] = high_;
			in_order(low_table);
			in_order(high_table);
			for (int g = es == 0u ? first_group : 1; g < groups; ++g) {
				m = _mm256_sub_epi8(m, _mm256_set1_epi8(16));       // negative, which finds a zero, if the group is above
				in_order(m);
				low = _mm256_xor_si256(low, _mm256_shuffle_epi8(group(low_table[g]), m));
				in_order(low);
				if (g < first_upper) continue;
				high = _mm256_xor_si256(high, _mm256_shuffle_epi8(group(high_table[g]), m));
				in_order(high);
			}
		}
		/// first_upper for any step
		static constexpr int first_high = es == 0u ? 7 : es == 1u ? 1 : 0;

		/// whether there are values that are no multiples of the step, and which of 32 encodings may be such
		bool leaves_rests() const noexcept { return exact_ > 0; }
		POSIT_AVX2_INLINE unsigned with_rests(__m256i codes) const noexcept { return ~unsigned(_mm256_movemask_epi8(without_rests(codes))); }
		POSIT_AVX2_INLINE __m256i without_rests(__m256i codes) const noexcept {
			const __m256i below = _mm256_sub_epi8(_mm256_abs_epi8(codes), _mm256_set1_epi8(1));     // a zero is the largest number
			return _mm256_cmpeq_epi8(_mm256_max_epu8(below, _mm256_set1_epi8(char(std::max(exact_, 1) - 1))), below);
		}
		/// what the integer lacks, exactly
		double rest_of(double value) const noexcept { return value - step_ * double(_mm_cvtsd_si32(_mm_set_sd(value * inverse_))); }

		int exponent() const noexcept { return exponent_; }
		double step() const noexcept { return step_; }
		double inverse() const noexcept { return inverse_; }

	private:
		POSIT_AVX2_INLINE static __m256i group(const std::uint8_t* sixteen) noexcept { return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(sixteen))); }
		alignas(16) std::uint8_t low_[8][16], high_[8][16];
		int exponent_;
		double step_, inverse_;
		int groups_;       // of 16 magnitudes that may occur
		int exact_;        // all magnitudes from this one on are multiples of the step; 0 if all are
	};

	/// The table for values up to that of an encoding, whatever the smallest one is: one of a few, which are made at the first use
	template<unsigned es>
	class integer_tables {
		static constexpr int first = -(6 << es), count = es == 0u ? 1 : (6 << es) + 1 - integer_bits - first + 1;      // exponents
	public:
		static const integer_table<es>& up_to(unsigned largest) noexcept {
			static const integer_tables all{ std::make_index_sequence<std::size_t(count)>() };
			if constexpr (es == 0u) return all.tables_[0];           // whose place does not wait for the largest value
			else return *all.by_largest_[largest];
		}
	private:
		// every table is one for the largest value that has this step
		template<std::size_t... i>
		explicit integer_tables(std::index_sequence<i...>) noexcept
			: tables_{ integer_table<es>({ power_of_two(first + int(i) + integer_bits) * 0.999, power_of_two(first) }, first + int(i))... } {
			for (unsigned m = 0; m < 128u; ++m) by_largest_[m] = &tables_[m == 0u ? 0u : std::size_t(step_of<es>({ double(float_table<es>.value[128u + m]), power_of_two(first) }) - first)];
		}
		std::array<integer_table<es>, std::size_t(count)> tables_;
		const integer_table<es>* by_largest_[128];
	};

	/// a term whose value is no multiple of the step, and what the integer lacks
	struct rest_of_term { std::size_t k; double rest; };

	/// so many rests in a row or column take less time to add than the kernel takes for all terms
	constexpr std::size_t most_rests(std::size_t K) noexcept { return 4u + K / 32u; }

	/// The largest sum of the squares of a row or column of integers: over 64 terms, 256 terms, and all of them
	struct square_sums {
		double of_64 = 0.0, of_256 = 0.0, of_all = 0.0;
	};

	/// The operand a: every row as 16-bit integers, with a zero behind an odd number of them, and its rests
	template<unsigned es>
	class integer_rows {
	public:
		integer_rows(std::size_t rows, std::size_t K, const integer_table<es>& table, bool with_squares)
			: table_(&table), K_(K), stride_((K + 31u) / 32u * 32u), with_squares_(with_squares), x_(rows * stride_) {}

		/// rows of a(i, k) = a.data[a.row[i] + a.column[k]]. False if so many are no multiples of the step that other
		/// kernels are faster
		template<typename T>
		bool fill(const operand<T>& a, std::size_t rows) {
			using Line = std::conditional_t<std::is_same_v<T, double>, float, T>;      // a posit of 8 bits is a float
			const bool neighbors = are_neighbors(a.column, K_);
			const bool listed = table_->leaves_rests();
			buffer<Line, 512> lines(neighbors ? 0u : 8u * stride_);
			rests_.clear();
			first_.assign(listed ? rows + 1u : 0u, 0u);
			weight_.assign(listed ? rows : 0u, 0.0);
			squares_ = square_sums{};
			for (std::size_t i = 0, count = 1; i < rows; i += count) {
				if (!neighbors) count = collect_lines(a.data, a.row + i, rows - i, a.column, K_, lines.data(), stride_);
				for (std::size_t r = i; r < i + count; ++r) {
					if (neighbors) fill_row(a.data + a.row[r] + a.column[0], x_.data() + r * stride_);
					else fill_row(lines.data() + (r - i) * stride_, x_.data() + r * stride_);
					if (!listed) continue;
					for (std::size_t n = first_[r]; n < rests_.size(); ++n) weight_[r] += std::fabs(rests_[n].rest);
					if (rests_.size() > (r + 8u) * most_rests(K_)) return false;
					first_[r + 1u] = rests_.size();
				}
			}
			return true;
		}

		const std::int16_t* row(std::size_t i) const noexcept { return x_.data() + i * stride_; }
		const square_sums& squares() const noexcept { return squares_; }
		/// whether all values are multiples of the step; else the rests of a row and the sum of their magnitudes
		bool complete() const noexcept { return rests_.empty(); }
		const rest_of_term* begin(std::size_t i) const noexcept { return rests_.data() + first_[i]; }
		const rest_of_term* end(std::size_t i) const noexcept { return rests_.data() + first_[i + 1u]; }
		double weight(std::size_t i) const noexcept { return weight_[i]; }

	private:
		// 32 terms as integers, and a bit for every one that may have a rest
		template<typename bt>
		POSIT_AVX2_INLINE unsigned integers(const posit<8, es, bt>* from, __m256i& x0, __m256i& x1) const noexcept { return integers(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(from)), x0, x1); }
		POSIT_AVX2_INLINE unsigned integers(__m256i codes, __m256i& x0, __m256i& x1) const noexcept {
			table_->integers(_mm256_permute4x64_epi64(codes, 0xD8), x0, x1);
			return table_->leaves_rests() ? table_->with_rests(codes) : 0u;
		}
		POSIT_AVX2_INLINE unsigned integers(const float* from, __m256i& x0, __m256i& x1) const noexcept {
			const __m256 scale = _mm256_set1_ps(float(table_->inverse()));
			unsigned rounded = 0u;
			__m256i x[2];
			for (int half = 0; half < 2; ++half) {
				const __m256 f0 = _mm256_mul_ps(_mm256_loadu_ps(from + 16 * half), scale), f1 = _mm256_mul_ps(_mm256_loadu_ps(from + 16 * half + 8), scale);
				const __m256i i0 = _mm256_cvtps_epi32(f0), i1 = _mm256_cvtps_epi32(f1);
				const __m256 n0 = _mm256_cmp_ps(_mm256_cvtepi32_ps(i0), f0, _CMP_NEQ_UQ), n1 = _mm256_cmp_ps(_mm256_cvtepi32_ps(i1), f1, _CMP_NEQ_UQ);
				rounded |= unsigned(_mm256_movemask_ps(n0) | _mm256_movemask_ps(n1) << 8) << (16 * half);
				x[half] = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
			}
			x0 = x[0]; x1 = x[1];
			return rounded;
		}
		POSIT_AVX2_INLINE unsigned integers(const double* from, __m256i& x0, __m256i& x1) const noexcept {
			alignas(32) float narrow[32];
			for (int k = 0; k < 32; k += 4) _mm_store_ps(narrow + k, _mm256_cvtpd_ps(_mm256_loadu_pd(from + k)));
			return integers(narrow, x0, x1);
		}

		template<typename T>
		POSIT_AVX2 void fill_row(const T* from, std::int16_t* to) {
			__m256i sum = _mm256_setzero_si256();
			double of_256 = 0.0, of_all = 0.0;
			for (std::size_t k = 0; k < K_; k += 32u) {
				__m256i x0, x1;
				unsigned open;
				std::size_t at = k;                                      // of the first one
				if (K_ - k >= 32u) open = integers(from + k, x0, x1);
				else if (K_ >= 32u) {                                    // some once more
					at = K_ - 32u;
					open = integers(from + at, x0, x1) & (~0u << (k - at));
				}
				else if constexpr (sizeof(T) == 1u) open = integers(first_bytes(from, K_), x0, x1);
				else {
					alignas(32) T part[32] = {};
					std::memcpy(static_cast<void*>(part), from, K_ * sizeof(T));
					open = integers(part, x0, x1);
				}
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(to + at), x0);
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(to + at + 16), x1);
				if (open != 0u) list(from + at, at, open);
				if (!with_squares_) continue;
				// in units of 64, that 64 squares of 15 bits fit; what is cut off is less than one unit in 8 lanes of 4
				sum = _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_srli_epi32(_mm256_madd_epi16(x0, x0), 6), _mm256_srli_epi32(_mm256_madd_epi16(x1, x1), 6)));
				const bool last = k + 32u >= K_;
				if (k % 64u == 0u && !last) continue;
				const __m128i four = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
				const __m128i two = _mm_add_epi32(four, _mm_shuffle_epi32(four, 0x4E));
				const double of_64 = 64.0 * (double(_mm_cvtsi128_si32(_mm_add_epi32(two, _mm_shuffle_epi32(two, 0xB1)))) + 32.0);
				sum = _mm256_setzero_si256();
				squares_.of_64 = std::max(squares_.of_64, of_64);
				of_256 += of_64;
				if (k % 256u < 192u && !last) continue;
				squares_.of_256 = std::max(squares_.of_256, of_256);
				of_all += of_256;
				of_256 = 0.0;
			}
			if (K_ % 2u != 0u) to[K_] = 0;
			squares_.of_all = std::max(squares_.of_all, of_all);
		}

		template<typename T>
		void list(const T* from, std::size_t k, unsigned open) {
			for (; open != 0u; open &= open - 1u) {
				const std::size_t i = std::size_t(std::countr_zero(open));
				if (k + i >= K_) break;
				const double rest = table_->rest_of(native(from[i]));
				if (rest != 0.0) rests_.push_back({ k + i, rest });
			}
		}

		const integer_table<es>* table_;
		std::size_t K_, stride_;
		bool with_squares_;
		buffer<std::int16_t, 4096> x_;
		std::vector<rest_of_term> rests_;          // row by row
		std::vector<std::size_t> first_;           // the first one of a row
		std::vector<double> weight_;
		square_sums squares_;
	};

	/// 16 columns of the operand b, two terms of a column side by side. Every pair of terms takes two vectors, the
	/// first one with columns 0-3 and 8-11: when the sums are packed to 16 bits, they come into order
	template<unsigned es>
	class integer_panel {
	public:
		static constexpr std::size_t width = 16;
		/// the place of a column among the sums
		static constexpr std::size_t place(std::size_t j) noexcept { return j < 4u || j >= 12u ? j : j < 8u ? j + 4u : j - 4u; }

		/// memory: for size(K) integers, on a boundary of 64 bytes
		static constexpr std::size_t size(std::size_t K) noexcept { return (K + 1u) / 2u * 2u * width; }
		integer_panel(std::size_t K, const integer_table<es>& table, bool with_squares, std::int16_t* memory)
			: table_(&table), K_(K), with_squares_(with_squares), y_(memory) {}

		/// columns b(j, k) = b.data[b.row[j] + b.column[k]] for j < here, and zeros for the others. False if so many are
		/// no multiples of the step that other kernels are faster
		template<typename bt>
		POSIT_AVX2 bool fill(const operand<posit<8, es, bt>>& b, std::size_t here) {
			using Posit = posit<8, es, bt>;
			for (std::size_t j = 0; j < width; ++j) weight_[j] = 0.0;
			rests_.clear();
			squares_ = square_sums{};
			bool neighbors = true;
			for (std::size_t j = 1; j < here; ++j) neighbors = neighbors && b.row[j] == b.row[0] + std::ptrdiff_t(j);
			const bool whole = neighbors && here == width;
			static const Posit zeros[width] = {};
			alignas(32) Posit block[8 * width] = {};
			__m256i sum0 = _mm256_setzero_si256(), sum1 = sum0;
			__m256 most_64 = _mm256_setzero_ps(), most_256 = most_64, a256 = most_64, b256 = most_64, a_all = most_64, b_all = most_64;
			for (std::size_t k0 = 0; k0 < K_; k0 += 8u) {
				const std::size_t terms = std::min<std::size_t>(K_ - k0, 8u);
				const Posit* row[8];
				if (whole) for (std::size_t i = 0; i < 8u; ++i) row[i] = i < terms ? b.data + b.row[0] + b.column[k0 + i] : zeros;
				else {
					collect(b, here, k0, terms, neighbors, block);
					for (std::size_t i = 0; i < 8u; ++i) row[i] = i < terms ? block + i * width : zeros;
				}
				for (std::size_t i = 0; i < terms; i += 2u) {
					const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[i])), c1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[i + 1u]));
					const __m256i codes = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(c0, c1)), _mm_unpackhi_epi8(c0, c1), 1);
					__m256i y0, y1;
					table_->integers(codes, y0, y1);
					std::int16_t* const to = y_ + (k0 + i) * width;
					_mm256_store_si256(reinterpret_cast<__m256i*>(to), y0);
					_mm256_store_si256(reinterpret_cast<__m256i*>(to + 16), y1);
					if (table_->leaves_rests()) {
						const unsigned open = table_->with_rests(codes);
						if (open != 0u) list(row + i, k0 + i, open);
					}
					if (with_squares_) {
						sum0 = _mm256_add_epi32(sum0, _mm256_srli_epi32(_mm256_madd_epi16(y0, y0), 6));
						sum1 = _mm256_add_epi32(sum1, _mm256_srli_epi32(_mm256_madd_epi16(y1, y1), 6));
					}
				}
				if (rests_.size() > 2u * width * most_rests(K_)) return false;
				const bool last = k0 + 8u >= K_;
				if (!with_squares_ || (k0 % 64u != 56u && !last)) continue;
				const __m256 s0 = _mm256_add_ps(_mm256_cvtepi32_ps(sum0), _mm256_set1_ps(33.0f)), s1 = _mm256_add_ps(_mm256_cvtepi32_ps(sum1), _mm256_set1_ps(33.0f));
				sum0 = sum1 = _mm256_setzero_si256();
				most_64 = _mm256_max_ps(most_64, _mm256_max_ps(s0, s1));
				a256 = _mm256_add_ps(a256, s0); b256 = _mm256_add_ps(b256, s1);
				if (k0 % 256u != 248u && !last) continue;
				most_256 = _mm256_max_ps(most_256, _mm256_max_ps(a256, b256));
				a_all = _mm256_add_ps(a_all, a256); b_all = _mm256_add_ps(b_all, b256);
				a256 = b256 = _mm256_setzero_ps();
			}
			// the factor covers the rounding of the sums of floats
			squares_.of_64 = 64.001 * largest(most_64);
			squares_.of_256 = 64.001 * largest(most_256);
			squares_.of_all = 64.001 * (1.0 + 1.0e-7 * double(K_ / 256u)) * largest(_mm256_max_ps(a_all, b_all));
			if (!rests_.empty()) std::stable_sort(rests_.begin(), rests_.end(), [](const rest& a, const rest& b) { return a.j < b.j; });
			return true;
		}

		const std::int16_t* terms(std::size_t k) const noexcept { return y_ + k * width; }
		const square_sums& squares() const noexcept { return squares_; }
		/// whether all values are multiples of the step; else the rests, column by column, and the sum of their magnitudes
		struct rest { std::size_t j, k; double rest; };
		bool complete() const noexcept { return rests_.empty(); }
		const std::vector<rest>& rests() const noexcept { return rests_; }
		double weight(std::size_t j) const noexcept { return weight_[j]; }

	private:
		POSIT_AVX2_INLINE static double largest(__m256 v) noexcept {
			alignas(32) float lane[8];
			_mm256_store_ps(lane, v);
			return double(*std::max_element(lane, lane + 8));
		}
		// terms k0 .. k0 + terms - 1 of the first columns, one term after the other
		template<typename bt>
		POSIT_AVX2 static void collect(const operand<posit<8, es, bt>>& b, std::size_t here, std::size_t k0, std::size_t terms, bool neighbors, posit<8, es, bt>* block) noexcept {
			static const posit<8, es, bt> zeros[8] = {};
			if (neighbors) {
				for (std::size_t i = 0; i < terms; ++i) std::memcpy(static_cast<void*>(block + i * width), b.data + b.row[0] + b.column[k0 + i], here);
				return;
			}
			const std::ptrdiff_t at = b.column[k0];
			bool run = terms == 8u;
			for (std::size_t i = 1; run && i < 8u; ++i) run = b.column[k0 + i] == at + std::ptrdiff_t(i);
			if (!run) {
				for (std::size_t i = 0; i < terms; ++i) for (std::size_t j = 0; j < here; ++j) block[i * width + j] = b.data[b.row[j] + b.column[k0 + i]];
				return;
			}
			for (std::size_t part = 0; part < width; part += 8u) {
				const void* from[8];
				for (std::size_t j = 0; j < 8u; ++j) from[j] = part + j < here ? b.data + b.row[part + j] + at : zeros;
				transpose_eight<8>(from, block + part, std::ptrdiff_t(width));
			}
		}
		template<typename Posit>
		void list(const Posit* const* row, std::size_t k, unsigned open) {
			for (; open != 0u; open &= open - 1u) {
				const std::size_t i = std::size_t(std::countr_zero(open)), j = i / 2u;
				const double lacks = table_->rest_of(native(row[i % 2u][j]));
				if (lacks == 0.0) continue;
				rests_.push_back({ j, k + i % 2u, lacks });
				weight_[j] += std::fabs(lacks);
			}
		}

		const integer_table<es>* table_;
		std::size_t K_;
		bool with_squares_;
		std::int16_t* y_;
		std::vector<rest> rests_;
		double weight_[width];
		square_sums squares_;
	};

	///////////////////////////////////////////////////////////////////
	///   the kernel

	// s += the products of the integers of x and y, added in pairs
	template<bool vnni>
	POSIT_AVX2_INLINE void add_pairs(__m256i& s, __m256i x, __m256i y) noexcept {
#if POSIT_BATCH_VNNI
		// not the intrinsic: it takes a target attribute that the kernel would have to have, too
		if constexpr (vnni) { __asm__("%{vex%} vpdpwssd {%2, %1, %0|%0, %1, %2}" : "+x"(s) : "x"(x), "x"(y)); return; }
#endif
		s = _mm256_add_epi32(s, _mm256_madd_epi16(x, y));
	}

	/// What a kernel does with the sums of its block of terms: they are the first ones, or added to those before, or
	/// added in halves, the upper 16 bits to a second array
	enum class gather { first, add, halves };

	/// how many panels the kernel takes at once: enough for 8 sums or more, as a sum takes the next pair only after 5 cycles,
	/// and at most for the 12 sums that the registers hold
	constexpr std::size_t panels_at_once(std::size_t rows) noexcept { return rows == 1u ? 5u : rows == 2u ? 3u : rows == 3u ? 2u : 1u; }

	/// The sums over all pairs of terms p of a[r][2p] b(2p, j) + a[r][2p + 1] b(2p + 1, j), for R rows and P panels, next_b apart. The
	/// sums of row r and panel q are 16 numbers from s + 16 (r + q next) on, their upper halves are `upper` numbers behind
	template<bool vnni, gather how, std::size_t R, std::size_t P>
	POSIT_AVX2 inline void integer_kernel(std::size_t pairs, const std::int16_t* const* a, const std::int16_t* b, std::size_t next_b, std::int32_t* s, std::size_t next, std::size_t upper) noexcept {
		__m256i sum[R][2 * P];
		unroll<R>([&](auto r) POSIT_AVX2_STEP { unroll<2 * P>([&](auto v) POSIT_AVX2_STEP { sum[r][v] = _mm256_setzero_si256(); }); });
		const std::int16_t* row[R];
		unroll<R>([&](auto r) POSIT_AVX2_STEP { row[r] = a[r]; });
		for (std::size_t p = 0; p < pairs; ++p) {
			const auto pair = [&](std::size_t r) POSIT_AVX2_STEP { return _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(row[r] + 2 * p))); };
			const auto column = [&](std::size_t v) POSIT_AVX2_STEP { return _mm256_load_si256(reinterpret_cast<const __m256i*>(b + 32 * p + (v / 2) * next_b + (v % 2) * 16)); };
			if constexpr (P == 1u) {
				const __m256i b0 = column(0), b1 = column(1);
				unroll<R>([&](auto r) POSIT_AVX2_STEP {
					const __m256i x = pair(r);
					add_pairs<vnni>(sum[r][0], b0, x);
					add_pairs<vnni>(sum[r][1], b1, x);
				});
			}
			else {
				__m256i x[R];
				unroll<R>([&](auto r) POSIT_AVX2_STEP { x[r] = pair(r); });
				unroll<2 * P>([&](auto v) POSIT_AVX2_STEP {
					const __m256i y = column(v);
					unroll<R>([&](auto r) POSIT_AVX2_STEP { add_pairs<vnni>(sum[r][v], y, x[r]); });
				});
			}
		}
		unroll<R>([&](auto r) POSIT_AVX2_STEP {
			unroll<2 * P>([&](auto v) POSIT_AVX2_STEP {
				std::int32_t* const to = s + 16 * (r + (v / 2) * next) + (v % 2) * 8;
				__m256i* const at = reinterpret_cast<__m256i*>(to);
				if constexpr (how == gather::first) _mm256_store_si256(at, sum[r][v]);
				else if constexpr (how == gather::add) _mm256_store_si256(at, _mm256_add_epi32(_mm256_load_si256(at), sum[r][v]));
				else {
					__m256i* const above = reinterpret_cast<__m256i*>(to + upper);
					_mm256_store_si256(at, _mm256_add_epi32(_mm256_load_si256(at), _mm256_and_si256(sum[r][v], _mm256_set1_epi32(0xFFFF))));
					_mm256_store_si256(above, _mm256_add_epi32(_mm256_load_si256(above), _mm256_srai_epi32(sum[r][v], 16)));
				}
			});
		});
	}

	using integer_function = void (*)(std::size_t, const std::int16_t* const*, const std::int16_t*, std::size_t, std::int32_t*, std::size_t, std::size_t) noexcept;
	// for up to 6 rows of one panel, and for all panels at once of up to 3 rows
	template<bool vnni, gather how>
	inline constexpr integer_function integer_functions[2][7] = {
		{ nullptr, &integer_kernel<vnni, how, 1, 1>, &integer_kernel<vnni, how, 2, 1>, &integer_kernel<vnni, how, 3, 1>, &integer_kernel<vnni, how, 4, 1>, &integer_kernel<vnni, how, 5, 1>, &integer_kernel<vnni, how, 6, 1> },
		{ nullptr, &integer_kernel<vnni, how, 1, panels_at_once(1)>, &integer_kernel<vnni, how, 2, panels_at_once(2)>, &integer_kernel<vnni, how, 3, panels_at_once(3)>, nullptr, nullptr, nullptr } };
	template<bool vnni>
	inline const integer_function* integer_kernels(gather how, bool several) noexcept {
		return (how == gather::first ? integer_functions<vnni, gather::first> : how == gather::add ? integer_functions<vnni, gather::add> : integer_functions<vnni, gather::halves>)[several];
	}
	inline const integer_function* integer_kernels(gather how, bool several) noexcept {
#if POSIT_BATCH_VNNI
		if (has_vnni()) return integer_kernels<true>(how, several);
#endif
		return integer_kernels<false>(how, several);
	}

	///////////////////////////////////////////////////////////////////
	///   sums to posits

	/// Rounds 16 numbers at a time to posits of 8 bits. The numbers are floats in units of 2^exponent
	template<unsigned es>
	struct sixteen {
		static_assert(es <= 2u);
		// a rounding depends on 6 - es bits of the fraction, and on whether any other one is set
		static constexpr int fraction = 7 - int(es), lost = 23 - fraction;

		/// The upper halves of 16 floats: sign, exponent and fraction, whose last bit is set if there is any other bit
		/// behind it. The first 4 of a, the first 4 of b, the last 4 of a, the last 4 of b
		POSIT_AVX2_INLINE static __m256i shorten(__m256 a, __m256 b) noexcept {
			const __m256i tail = _mm256_set1_epi32((1 << lost) - 1);
			const auto half = [&](__m256 x) POSIT_AVX2_STEP {
				const __m256i bits = _mm256_castps_si256(x);
				return _mm256_srai_epi32(_mm256_or_si256(bits, _mm256_add_epi32(_mm256_and_si256(bits, tail), tail)), lost);
			};
			return _mm256_packs_epi32(half(a), half(b));
		}

		/// The encodings of such numbers in 16-bit lanes. unit: the exponent of the unit, repeated
		struct limits { __m256i lowest, highest, first; };
		POSIT_AVX2_INLINE static limits limits_for(int exponent) noexcept {
			constexpr int scale = 6 << es;
			const int low = (127 - scale - exponent) << fraction, high = (127 + scale - exponent) << fraction;
			return { _mm256_set1_epi16(short(low)), _mm256_set1_epi16(short(high)), _mm256_set1_epi16(short(low - 128)) };
		}
		POSIT_AVX2_INLINE static __m256i encode(__m256i w, const limits& at) noexcept {
			// exponent and fraction less those of minpos, inside minpos and maxpos: the upper bits count the regime from 1
			// on, the lower 7 bits are exponent and fraction behind the regime
			const __m256i size = _mm256_min_epi16(_mm256_max_epi16(_mm256_and_si256(w, _mm256_set1_epi16(short(0x7FFF >> es))), at.lowest), at.highest);
			const __m256i g = _mm256_sub_epi16(size, at.first), regime = _mm256_srli_epi16(g, 7);
			// the encoding of the regime with zeros behind it, and 2^(7 - s), where s of the 7 bits have no place
			const __m256i base  = _mm256_shuffle_epi8(_mm256_setr_epi8(0, 1, 2, 4, 8, 16, 32, 64, 96, 112, 120, 124, 126, 127, 0, 0, 0, 1, 2, 4, 8, 16, 32, 64, 96, 112, 120, 124, 126, 127, 0, 0), regime);
			const __m256i place = _mm256_shuffle_epi8(_mm256_setr_epi8(0, 1, 2, 4, 8, 16, 32, 32, 16, 8, 4, 2, 1, 1, 0, 0, 0, 1, 2, 4, 8, 16, 32, 32, 16, 8, 4, 2, 1, 1, 0, 0), regime);
			const __m256i low   = _mm256_slli_epi16(g, 9);
			__m256i code = _mm256_add_epi16(base, _mm256_mulhi_epu16(low, place));
			const __m256i rest = _mm256_mullo_epi16(low, place);
			// one more if the rest is above one half, or equal and the encoding odd: a carry of rest + 0x7FFF + odd
			const __m256i carry = _mm256_avg_epu16(rest, _mm256_or_si256(code, _mm256_set1_epi16(0x7FFE)));
			code = _mm256_add_epi16(code, _mm256_srli_epi16(carry, 15));
			return _mm256_sign_epi16(code, w);                          // zero for zero
		}
	};

	/// Rounds rows of 16 sums, numbers in units of 2^exponent with start(j) added, to 16 encodings each. exact: a float holds every
	/// sum that is not beyond maxpos. Else the sum of row i in column j is off by at most row_bound[i] + bound[j], and the bits
	/// 2 j and 2 j + 1 of open[i] are set where that leaves two posits
	template<unsigned es, bool halves, bool exact>
	POSIT_AVX2 inline void round_integers(const std::int32_t* sums, std::size_t upper, std::size_t rows, int exponent, const float* start,
	                                      const float* bound, const float* row_bound, void* encodings, std::uint32_t* open) noexcept {
		using S = sixteen<es>;
		const typename S::limits at = S::limits_for(exponent);
		const auto number = [&](const std::int32_t* from) POSIT_AVX2_STEP {
			const __m256 f = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(from)));
			if constexpr (!halves) return f;
			else return _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(from + upper))), _mm256_set1_ps(65536.0f), f);
		};
		for (std::size_t i = 0; i < rows; ++i) {
			const __m256 f0 = _mm256_add_ps(number(sums + 16 * i), _mm256_load_ps(start)), f1 = _mm256_add_ps(number(sums + 16 * i + 8), _mm256_load_ps(start + 8));
			__m256i w;
			if constexpr (exact) w = S::shorten(f0, f1);
			else {
				// 2^-21 |f| covers the roundings on the way to f, and those here
				const __m256 sign = _mm256_set1_ps(-0.0f), relative = _mm256_set1_ps(0x1p-21f), row = _mm256_broadcast_ss(row_bound + i);
				const __m256 e0 = _mm256_fmadd_ps(_mm256_andnot_ps(sign, f0), relative, _mm256_add_ps(row, _mm256_load_ps(bound)));
				const __m256 e1 = _mm256_fmadd_ps(_mm256_andnot_ps(sign, f1), relative, _mm256_add_ps(row, _mm256_load_ps(bound + 8)));
				w = S::shorten(_mm256_sub_ps(f0, e0), _mm256_sub_ps(f1, e1));
				const __m256i above = S::shorten(_mm256_add_ps(f0, e0), _mm256_add_ps(f1, e1));
				open[i] = ~std::uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi16(w, above)));
			}
			const __m256i code = S::encode(w, at);
			_mm_store_si128(reinterpret_cast<__m128i*>(static_cast<unsigned char*>(encodings) + 16 * i), _mm_packs_epi16(_mm256_castsi256_si128(code), _mm256_extracti128_si256(code, 1)));
		}
	}

	///////////////////////////////////////////////////////////////////
	///   many dot products

	/// The entries of some rows of a, as integers, and some panels of b: out(i, j) = c(j) + sum over k < K of a(i, k) b(j, k)
	template<unsigned es, typename bt, typename T>
	class integer_block {
	public:
		using Posit = posit<8, es, bt>;
		using Panel = integer_panel<es>;
		static constexpr std::size_t width = Panel::width, block_rows = 32 * kernel_rows;

		/// c may be null, otherwise range_c is that of all its elements
		integer_block(const operand<T>& a, const extent& range_a, const integer_table<es>& table_a, const integer_rows<es>& x, std::size_t rows,
		              const extent& range_b, const integer_table<es>& table_b, std::size_t K, const extent& range_c, statistics* count)
			: a_(a), x_(x), rows_(rows), K_(K), most_rows_(std::min(rows, block_rows)), upper_(most_rows_ * panels_at_once(most_rows_) * width), count_(count),
			  exponent_(table_a.exponent() + table_b.exponent()), unit_(power_of_two(exponent_)), per_unit_(power_of_two(-exponent_)), step_a_(table_a.step()),
			  largest_a_(range_a.largest), largest_sum_(largest_product(range_a, range_b, table_a, table_b) * double(K)), step_c_(std::min(1.0, range_c.unit * per_unit_)),
			  sums_(2u * upper_), row_bound_(rows) {
			for (std::size_t i = 0; i < rows; ++i) row_bound_[i] = x.complete() ? 0.0f : float(x.weight(i) * range_b.largest * per_unit_ * 1.000001);
		}
		/// of two integers, at most
		static double largest_product(const extent& range_a, const extent& range_b, const integer_table<es>& table_a, const integer_table<es>& table_b) noexcept {
			return (range_a.largest * table_a.inverse()) * (range_b.largest * table_b.inverse());
		}

		/// columns of b in panels, from out.data on
		void multiply(const operand<Posit>& b, const Panel* y, std::size_t columns, const Posit* c, const destination<Posit>& out) {
			const std::size_t panels = (columns + width - 1u) / width;
			for (std::size_t i0 = 0; i0 < rows_; i0 += block_rows) {
				const std::size_t rows = std::min(rows_ - i0, block_rows);
				const std::size_t most = panels_at_once(rows);
				for (std::size_t p = 0, count = 1; p < panels; p += count) {
					count = panels - p >= most ? most : 1u;
					const bool halves = add_up(y + p, count, i0, rows);
					for (std::size_t q = p; q < p + count; ++q) {
						const std::size_t j0 = q * width;
						round(operand<Posit>{ b.data, b.row + j0, b.column }, y[q], sums_.data() + (q - p) * rows * width, halves, std::min(columns - j0, width), c != nullptr ? c + j0 : nullptr, i0, rows,
							destination<Posit>{ out.data + std::ptrdiff_t(j0) * out.column, out.row + i0, out.column });
					}
				}
			}
		}

	private:
		// The integer sums of rows i0 .. i0 + rows - 1. Whether they are in halves
		bool add_up(const Panel* y, std::size_t panels, std::size_t i0, std::size_t rows) noexcept {
			// the largest sum of a block has to be below 2^31
			std::size_t block = block_terms;
			bool halves = false;
			reach_ = largest_sum_;
			if (!(largest_sum_ < 0x1p31)) {
				square_sums v;
				for (std::size_t p = 0; p < panels; ++p) {
					v.of_64 = std::max(v.of_64, y[p].squares().of_64);
					v.of_256 = std::max(v.of_256, y[p].squares().of_256);
					v.of_all = std::max(v.of_all, y[p].squares().of_all);
				}
				const square_sums& u = x_.squares();
				constexpr double limit = 0x1p62 * (1.0 - 1.0e-9);
				block = u.of_256 * v.of_256 < limit ? 256u : u.of_64 * v.of_64 < limit ? 64u : 32u;
				reach_ = std::min(reach_, std::sqrt(u.of_all * v.of_all) * 1.000001);
				halves = !(reach_ < 0x1p31);
			}
			if (halves) for (std::size_t half = 0; half < 2u; ++half) std::memset(sums_.data() + half * upper_, 0, panels * rows * width * sizeof(std::int32_t));
			const std::ptrdiff_t next_b = y[panels - 1u].terms(0) - y[0].terms(0);
			std::size_t parts = 0;                                     // of 16 bits in every lower half: a float holds the sum of 256
			for (std::size_t k0 = 0; k0 < K_; k0 += block) {
				if (halves && ++parts > 256u) { carry(panels * rows * width); parts = 2; }
				const integer_function* const kernel = integer_kernels(halves ? gather::halves : k0 == 0u ? gather::first : gather::add, panels > 1u);
				const std::size_t pairs = (std::min(K_ - k0, block) + 1u) / 2u;
				for (std::size_t i = 0, R = 0; i < rows; i += R) {
					R = next_rows(rows - i);
					const std::int16_t* at[kernel_rows];
					for (std::size_t r = 0; r < R; ++r) at[r] = x_.row(i0 + i + r) + k0;
					kernel[R](pairs, at, y[0].terms(k0), panels > 1u ? std::size_t(next_b) / (panels - 1u) : 0u, sums_.data() + i * width, rows, upper_);
				}
			}
			return halves;
		}

		// what n lower halves have above 16 bits goes to the upper ones
		POSIT_AVX2 void carry(std::size_t n) noexcept {
			for (std::size_t i = 0; i < n; i += 8u) {
				__m256i* const at = reinterpret_cast<__m256i*>(sums_.data() + i);
				__m256i* const above = reinterpret_cast<__m256i*>(sums_.data() + upper_ + i);
				const __m256i low = _mm256_load_si256(at);
				_mm256_store_si256(above, _mm256_add_epi32(_mm256_load_si256(above), _mm256_srli_epi32(low, 16)));
				_mm256_store_si256(at, _mm256_and_si256(low, _mm256_set1_epi32(0xFFFF)));
			}
		}

		// the sums of a panel to posits
		void round(const operand<Posit>& b, const Panel& y, const std::int32_t* sums, bool halves, std::size_t here, const Posit* c, std::size_t i0, std::size_t rows, const destination<Posit>& out) {
			// c and the bounds in units of the sums, and in their order
			alignas(32) float start[width] = {}, bound[width] = {};
			double top = 0.0;
			if (c != nullptr) {
				for (std::size_t j = 0; j < here; ++j) {
					const double cj = double(c[j]) * per_unit_;
					start[Panel::place(j)] = float(cj);
					bound[Panel::place(j)] = float(std::fabs(cj) * 0x1p-22);
					top = std::max(top, std::fabs(cj));
				}
			}
			if (!y.complete()) for (std::size_t j = 0; j < here; ++j) bound[Panel::place(j)] += float(largest_a_ * y.weight(j) * per_unit_ * 1.000001);
			alignas(32) Posit encodings[block_rows * width];
			// a float holds all sums, or those that are not rounded to maxpos anyway
			const double beyond = 2.0 * power_of_two(6 << es) * per_unit_;
			if (x_.complete() && y.complete() && std::min(reach_, beyond) + top <= 0x1p24 * step_c_) {
				if (halves) round_integers<es, true, true>(sums, upper_, rows, exponent_, start, nullptr, nullptr, encodings, nullptr);
				else round_integers<es, false, true>(sums, upper_, rows, exponent_, start, nullptr, nullptr, encodings, nullptr);
			}
			else {
				std::uint32_t open[block_rows];
				if (halves) round_integers<es, true, false>(sums, upper_, rows, exponent_, start, bound, row_bound_.data() + i0, encodings, open);
				else round_integers<es, false, false>(sums, upper_, rows, exponent_, start, bound, row_bound_.data() + i0, encodings, open);
				for (std::size_t i = 0; i < rows; ++i) {
					for (std::uint32_t bits = open[i] & 0x55555555u; bits != 0u; bits &= bits - 1u) {
						const std::size_t j = std::size_t(std::countr_zero(bits)) / 2u;
						if (j >= here) break;
						const std::int32_t* const at = sums + i * width + Panel::place(j);
						encodings[i * width + j] = settle_entry((halves ? double(at[upper_]) * 65536.0 : 0.0) + double(at[0]), i0 + i, b, y, j, c != nullptr ? c[j] : Posit(0));
						if (count_ != nullptr) ++count_->compensated;
					}
				}
			}
			if (count_ != nullptr) count_->entries += rows * here;
			write_block(encodings, width, rows, here, out);
		}

		// Stages 2 and 3: the integer sum and all terms that it lacks
		Posit settle_entry(double integers, std::size_t i, const operand<Posit>& b, const Panel& y, std::size_t j, Posit c) const {
			expansion sum{ integers * unit_, 0.0, 0.0 };
			const auto add = [&sum](double term) { sum.error += std::fabs(add_exactly(sum.lo, add_exactly(sum.hi, term))); };
			const Posit* const bj = b.data + b.row[j];
			add(double(c));
			if (!x_.complete()) for (const rest_of_term* r = x_.begin(i); r != x_.end(i); ++r) add(r->rest * double(bj[b.column[r->k]]));
			for (const auto& r : y.rests()) if (r.j == j) add(r.rest * (double(x_.row(i)[r.k]) * step_a_));
			Posit result;
			if (settle(sum, result)) return result;
			return settle_dot(a_.data + a_.row[i], a_.column, bj, b.column, K_, c);
		}

		operand<T> a_;
		const integer_rows<es>& x_;
		std::size_t rows_, K_, most_rows_, upper_;
		statistics* count_;
		int exponent_;
		double unit_, per_unit_, step_a_, largest_a_, largest_sum_, step_c_, reach_ = 0.0;
		buffer<std::int32_t, 2048> sums_;
		buffer<float, 64> row_bound_;
	};

	/// Whether integers may do for the products of two ranges: not with a NaR, nor with zeros alone. The upper half of a sum
	/// holds 2^20 products of 26 bits
	template<unsigned es>
	inline bool suit_integers(const extent& range_a, const extent& range_b, std::size_t K, const extent& range_c) noexcept {
		constexpr double infinity = std::numeric_limits<double>::infinity();
		return es <= 2u && K > 0u && K <= (std::size_t(1) << 20) && range_a.largest > 0.0 && range_b.largest > 0.0 && range_a.largest < infinity && range_b.largest < infinity && range_c.largest < infinity;
	}

	/// The entries out(i, j) = c(j) + sum over k < K of a(i, k) b(j, k), each rounded once, for i < rows and as many columns
	/// as suit this method. Returns their number: 0 with a NaR in a or b, and less than all when some have many values that are
	/// much smaller than the largest one. a holds posits or their values. c may be null
	template<unsigned es, typename bt, typename T>
	std::size_t integer_multiply(const operand<T>& a, const extent& range_a, std::size_t rows, const operand<posit<8, es, bt>>& b, const extent& range_b, std::size_t columns, std::size_t K,
	                             const posit<8, es, bt>* c, const destination<posit<8, es, bt>>& out, statistics* count = nullptr) {
		using Block = integer_block<es, bt, T>;
		using Panel = integer_panel<es>;
		constexpr std::size_t width = Panel::width, near = 256 * 1024;
		const extent range_c = c != nullptr ? extent_of(c, columns) : extent{};
		if (rows == 0u || !suit_integers<es>(range_a, range_b, K, range_c)) return 0;

		const integer_table<es> table_a(range_a, step_of<es>(range_a)), table_b(range_b, step_of<es>(range_b));
		const bool with_squares = !(Block::largest_product(range_a, range_b, table_a, table_b) * double(K) < 0x1p31);
		integer_rows<es> x(rows, K, table_a, with_squares);
		if (!x.fill(a, rows)) return 0;
		Block block(a, range_a, table_a, x, rows, range_b, table_b, K, range_c, count);

		// packed panels that stay in the second cache together with a block of rows
		const std::size_t panels = (columns + width - 1u) / width, size = Panel::size(K);
		const std::size_t together = std::clamp<std::size_t>(near / (size * sizeof(std::int16_t)), std::min(Block::block_rows, panels_at_once(rows)), panels);
		buffer<std::int16_t, 4096> packed(together * size);
		std::vector<Panel> y;
		y.reserve(together);
		for (std::size_t p = 0; p < together; ++p) y.emplace_back(K, table_b, with_squares, packed.data() + p * size);
		for (std::size_t p0 = 0; p0 < panels; p0 += together) {
			const std::size_t j0 = p0 * width, here = std::min(columns - j0, together * width);
			std::size_t ready = 0;
			while (ready * width < here && y[ready].fill(operand<posit<8, es, bt>>{ b.data, b.row + j0 + ready * width, b.column }, std::min(here - ready * width, width))) ++ready;
			const std::size_t done = std::min(here, ready * width);
			block.multiply({ b.data, b.row + j0, b.column }, y.data(), done, c != nullptr ? c + j0 : nullptr, { out.data + std::ptrdiff_t(j0) * out.column, out.row, out.column });
			if (done < here) return j0 + done;
		}
		return columns;
	}

	/// The same for one operand b and many a: it is packed once. b and c have to outlive this object
	template<unsigned es, typename bt>
	class integer_products {
	public:
		using Posit = posit<8, es, bt>;
		using Panel = integer_panel<es>;

		integer_products(const operand<Posit>& b, const extent& range, std::size_t columns, std::size_t K, const Posit* c)
			: b_(b), range_(range), columns_(columns), K_(K), c_(c), range_c_(c != nullptr ? extent_of(c, columns) : extent{}), suits_(suit_integers<es>(range, range, K, range_c_)),
			  table_(suits_ ? range : extent{ 1.0, 1.0 }, suits_ ? step_of<es>(range) : 0), packed_(suits_ ? (columns + Panel::width - 1u) / Panel::width * Panel::size(K) : 0u) {
			if (!suits_) return;
			y_.reserve((columns + Panel::width - 1u) / Panel::width);
			for (std::size_t j = 0; j < columns && suits_; j += Panel::width) {
				y_.emplace_back(K, table_, true, packed_.data() + j / Panel::width * Panel::size(K));
				suits_ = y_.back().fill(operand<Posit>{ b.data, b.row + j, b.column }, std::min(columns - j, Panel::width));
			}
		}
		/// whether nearly all values of b are multiples of its step
		bool suits() const noexcept { return suits_; }

		/// All columns of the first rows. False if a does not suit
		template<typename T>
		bool run(const operand<T>& a, const extent& range_a, std::size_t rows, const destination<Posit>& out, statistics* count) const {
			if (!suits_ || !suit_integers<es>(range_a, range_, K_, range_c_)) return false;
			const integer_table<es> table_a(range_a, step_of<es>(range_a));
			integer_rows<es> x(rows, K_, table_a, true);
			if (!x.fill(a, rows)) return false;
			integer_block<es, bt, T>(a, range_a, table_a, x, rows, range_, table_, K_, range_c_, count).multiply(b_, y_.data(), columns_, c_, out);
			return true;
		}

	private:
		operand<Posit> b_;
		extent range_;
		std::size_t columns_, K_;
		const Posit* c_;
		extent range_c_;
		bool suits_;
		integer_table<es> table_;
		buffer<std::int16_t> packed_;
		std::vector<Panel> y_;
	};

#endif // POSIT_BATCH_AVX2

}}} // namespace sw::universal::posit_batch
