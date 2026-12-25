#pragma once
// portable_products.hpp: many dot products of posits at once without vector instructions, each rounded once
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// For processors without AVX2, where products.hpp is not available. The method is the same: sums of doubles, whose
// rounding to a posit is the result when no operation rounded, or when the bound for the error leaves no other posit.
//
//   - Every value of an operand is a multiple of a power of two, its unit. When the largest possible sum and the unit of
//     the products are less than 53 bits apart, the sums are exact.
//   - Otherwise a sum is off by at most (K + 4) u (|c| + |a1 b1| + ... + |aK bK|), whatever the order of the additions, and by
//     the inequality of Cauchy and Schwarz the products are at most the length of a times the length of b.
//   - What that leaves open is summed again with the errors of all operations, or in a quire.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include <universal/number/posit/posit_native.hpp>
#include <universal/number/posit/batch/scalar_sums.hpp>

namespace sw { namespace universal { namespace posit_portable {

	/// Whether there are products for these posits
	template<unsigned nbits, unsigned es>
	inline constexpr bool supported = posit_sums::supported<nbits, es>;

	/// The values of an array of posits, with NaN for NaR, and their range
	struct values {
		std::vector<double> x;
		double largest = 0.0;                                      // the largest magnitude
		double unit = std::numeric_limits<double>::infinity();     // a power of two that every value is a multiple of
		bool nar = false;

		values() = default;
		/// n zeros, to be filled with put()
		explicit values(std::size_t n) : x(n) {}
		template<unsigned nbits, unsigned es, typename bt>
		values(const posit<nbits, es, bt>* from, std::size_t n) : x(n) { put(from, n, 0); }

		/// x[at + i] = from[i] for i < n
		template<unsigned nbits, unsigned es, typename bt>
		void put(const posit<nbits, es, bt>* from, std::size_t n, std::size_t at) {
			double top = largest, least = std::numeric_limits<double>::infinity();
			bool bad = false;
			for (std::size_t i = 0; i < n; ++i) {
				const double v = double(from[i]), m = std::fabs(v);
				x[at + i] = v;
				bad |= !(m == m);
				if (m > top) top = m;
				if (m > 0.0 && m < least) least = m;
			}
			largest = top;
			nar = nar || bad;
			unit = std::min(unit, unit_of<nbits, es>(least));
		}

	private:
		// the distance between posits at a magnitude: all larger ones are multiples of it as well
		template<unsigned nbits, unsigned es>
		static double unit_of(double m) noexcept {
			if (m == std::numeric_limits<double>::infinity()) return m;
			const int scale = std::ilogb(m), k = scale >> es;
			const int rest = int(nbits) - 1 - (k >= 0 ? k + 2 : 1 - k);     // bits after the regime: exponent, then fraction
			return std::ldexp(1.0, scale - (rest > int(es) ? rest - int(es) : 0));
		}
	};

	/// Number k of line i is x[row[i] + column[k]]
	struct operand {
		const values& v;
		const std::ptrdiff_t* row;
		const std::ptrdiff_t* column;
		double at(std::size_t i, std::size_t k) const noexcept { return v.x[std::size_t(row[i] + column[k])]; }
	};

	inline constexpr std::size_t kernel_rows = 4, panel_width = 4, block_terms = 256;

	/// s(r, j) += the sum over k < K of a(r, k) b(k, j) for a block of 4 x 4 sums. a and b are packed: a(r, k) = a[4 k + r]
	inline void kernel(std::size_t K, const double* a, const double* b, double (&s)[kernel_rows][panel_width]) noexcept {
#if defined(__GNUC__)
		typedef double two __attribute__((vector_size(16), aligned(8)));
		two t[kernel_rows][2];
		for (std::size_t r = 0; r < kernel_rows; ++r) t[r][0] = t[r][1] = two{ 0.0, 0.0 };
		for (std::size_t k = 0; k < K; ++k, a += kernel_rows, b += panel_width) {
			const two b0 = *reinterpret_cast<const two*>(b), b1 = *reinterpret_cast<const two*>(b + 2);
			const two a0{ a[0], a[0] }, a1{ a[1], a[1] }, a2{ a[2], a[2] }, a3{ a[3], a[3] };
			t[0][0] += a0 * b0; t[0][1] += a0 * b1;
			t[1][0] += a1 * b0; t[1][1] += a1 * b1;
			t[2][0] += a2 * b0; t[2][1] += a2 * b1;
			t[3][0] += a3 * b0; t[3][1] += a3 * b1;
		}
		for (std::size_t r = 0; r < kernel_rows; ++r) for (std::size_t j = 0; j < panel_width; ++j) s[r][j] += t[r][j / 2][j % 2];
#else
		for (std::size_t k = 0; k < K; ++k, a += kernel_rows, b += panel_width)
			for (std::size_t r = 0; r < kernel_rows; ++r) for (std::size_t j = 0; j < panel_width; ++j) s[r][j] += a[r] * b[j];
#endif
	}
	/// s[j] += the sum over n of x[n] b[index[n]][j], for one row whose other numbers are zero
	inline void sparse_kernel(std::size_t n, const double* x, const std::uint32_t* index, const double* b, double* s) noexcept {
#if defined(__GNUC__)
		typedef double two __attribute__((vector_size(16), aligned(8)));
		two t0{ 0.0, 0.0 }, t1 = t0;
		for (std::size_t i = 0; i < n; ++i) {
			const double* const p = b + std::size_t(index[i]) * panel_width;
			const two y{ x[i], x[i] };
			t0 += y * *reinterpret_cast<const two*>(p);
			t1 += y * *reinterpret_cast<const two*>(p + 2);
		}
		s[0] += t0[0]; s[1] += t0[1]; s[2] += t1[0]; s[3] += t1[1];
#else
		for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j < panel_width; ++j) s[j] += x[i] * b[std::size_t(index[i]) * panel_width + j];
#endif
	}

	/// The entries out(i, j) = c(j) + sum over k < K of a(i, k) b(j, k), each the exact sum rounded once, where line j of b
	/// has the terms b(j, .). out(i, j) goes to out[out_row[i] + j out_column]. b is packed when the object is made, unless
	/// it is large: then run() packs it block by block, which pays when it takes many rows at a time
	template<unsigned nbits, unsigned es, typename bt>
	class products {
		using Posit = posit<nbits, es, bt>;
		static_assert(supported<nbits, es>, "products: this posit configuration has no native arithmetic");
	public:
		products(const operand& b, std::size_t columns, std::size_t K, const Posit* c = nullptr)
			: b_(b), columns_(columns), K_(K), panels_((columns + panel_width - 1) / panel_width), c_(columns), length_(columns), whole_(panels_ * K <= (std::size_t(1) << 19)) {
			for (std::size_t j = 0; j < columns; ++j) {
				c_[j] = c != nullptr ? double(c[j]) : 0.0;
				largest_c_ = std::max(largest_c_, std::fabs(c_[j]));
				nar_c_ = nar_c_ || !(c_[j] == c_[j]);
			}
			// c is a multiple of minpos, and the products are multiples of its square
			unit_c_ = largest_c_ > 0.0 ? std::ldexp(1.0, -int(posit_word::max_scale<nbits, es>)) : std::numeric_limits<double>::infinity();
			if (whole_) {
				packed_.resize(panels_ * K * panel_width);
				for (std::size_t k0 = 0; k0 < K; k0 += block_terms) pack(k0, std::min(K - k0, block_terms), packed_.data() + k0 * panels_ * panel_width);
			}
			for (double& w : length_) w = std::sqrt(w) * (1.0 + 1.0e-9);
		}

		/// The entries of rows first <= i < last of a. Several threads may call it at a time
		void run(const operand& a, std::size_t first, std::size_t last, Posit* out, const std::ptrdiff_t* out_row, std::ptrdiff_t out_column) const {
			constexpr std::size_t most = 64;
			std::vector<double> sums(most * panels_ * panel_width), rows_packed(kernel_rows * block_terms), numbers(block_terms), later;
			std::vector<std::uint32_t> index(block_terms);
			std::vector<double> length_b;
			if (!whole_) length_b.assign(columns_, 0.0);
			const std::size_t stride = panels_ * panel_width;
			for (std::size_t i0 = first; i0 < last; i0 += most) {
				const std::size_t rows = std::min(last - i0, most);
				double length_a[most] = {};
				for (std::size_t i = 0; i < rows; ++i) {
					std::copy(c_.begin(), c_.end(), sums.begin() + std::ptrdiff_t(i * stride));
					std::fill(sums.begin() + std::ptrdiff_t(i * stride + columns_), sums.begin() + std::ptrdiff_t((i + 1) * stride), 0.0);
				}
				for (std::size_t k0 = 0; k0 < K_; k0 += block_terms) {
					const std::size_t K = std::min(K_ - k0, block_terms);
					const double* b = whole_ ? packed_.data() + k0 * stride : nullptr;
					if (!whole_) {
						later.resize(block_terms * stride);
						pack(k0, K, later.data(), i0 == first ? length_b.data() : nullptr);
						b = later.data();
					}
					for (std::size_t i = 0; i < rows; i += kernel_rows) add_rows(a, i0 + i, std::min(rows - i, kernel_rows), k0, K, b, sums.data() + i * stride, stride, length_a + i, rows_packed, numbers, index);
				}
				if (!whole_ && i0 == first) for (double& w : length_b) w = std::sqrt(w) * (1.0 + 1.0e-9);
				const double* const lengths = whole_ ? length_.data() : length_b.data();
				const bool exact = !a.v.nar && !b_.v.nar && !nar_c_
					&& (a.v.largest * b_.v.largest * double(K_) + largest_c_) * (1.0 + 1.0e-6) * 0x1p-53 <= std::min(a.v.unit * b_.v.unit, unit_c_);
				for (std::size_t i = 0; i < rows; ++i) {
					const double la = std::sqrt(length_a[i]) * (1.0 + 1.0e-9) * double(K_ + 5);
					Posit* const to = out + out_row[i0 + i];
					for (std::size_t j = 0; j < columns_; ++j) {
						const double s = sums[i * stride + j];
						posit_native::code r;
						if (!posit_native::settled<nbits, es>(s, exact ? 0.0 : la * lengths[j] + double(K_ + 5) * std::fabs(c_[j]), r)) [[unlikely]] r = settle(a, i0 + i, j);
						to[std::ptrdiff_t(j) * out_column].setbits(r);
					}
				}
			}
		}

	private:
		// the terms k0 .. k0 + K - 1 of all columns, panel by panel; adds to the squares of their lengths
		void pack(std::size_t k0, std::size_t K, double* to) { pack(k0, K, to, length_.data()); }
		void pack(std::size_t k0, std::size_t K, double* to, double* length) const {
			const double* const x = b_.v.x.data();
			for (std::size_t p = 0; p < panels_; ++p) {
				const std::size_t j0 = p * panel_width, here = std::min(columns_ - j0, panel_width);
				double sum[panel_width] = {};
				if (here == panel_width) {
					const double* const y[panel_width] = { x + b_.row[j0], x + b_.row[j0 + 1], x + b_.row[j0 + 2], x + b_.row[j0 + 3] };
					for (std::size_t k = 0; k < K; ++k, to += panel_width) {
						const std::ptrdiff_t at = b_.column[k0 + k];
						for (std::size_t j = 0; j < panel_width; ++j) { const double v = y[j][at]; to[j] = v; sum[j] += v * v; }
					}
				}
				else for (std::size_t k = 0; k < K; ++k, to += panel_width)
					for (std::size_t j = 0; j < panel_width; ++j) { const double v = j < here ? b_.at(j0 + j, k0 + k) : 0.0; to[j] = v; sum[j] += v * v; }
				if (length != nullptr) for (std::size_t j = 0; j < here; ++j) length[j0 + j] += sum[j];
			}
		}
		// adds a block of terms of up to kernel_rows rows. Rows of zeros are common behind a ReLU, and more so in gradients
		void add_rows(const operand& a, std::size_t i0, std::size_t rows, std::size_t k0, std::size_t K, const double* b, double* sums, std::size_t stride, double* length,
		              std::vector<double>& block, std::vector<double>& numbers, std::vector<std::uint32_t>& index) const {
			std::size_t present = 0;
			for (std::size_t r = 0; r < kernel_rows; ++r) {
				const double* const x = r < rows ? a.v.x.data() + a.row[i0 + r] : nullptr;
				double sum = 0.0;
				for (std::size_t k = 0; k < K; ++k) {
					const double v = x != nullptr ? x[a.column[k0 + k]] : 0.0;
					block[k * kernel_rows + r] = v;
					sum += v * v;
					present += v != 0.0;
				}
				if (r < rows) length[r] += sum;
			}
			if (rows == kernel_rows && 5 * present > 2 * kernel_rows * K) {
				for (std::size_t p = 0; p < panels_; ++p) {
					double s[kernel_rows][panel_width] = {};
					kernel(K, block.data(), b + p * K * panel_width, s);
					for (std::size_t r = 0; r < kernel_rows; ++r) for (std::size_t j = 0; j < panel_width; ++j) sums[r * stride + p * panel_width + j] += s[r][j];
				}
				return;
			}
			for (std::size_t r = 0; r < rows; ++r) {
				std::size_t n = 0;
				for (std::size_t k = 0; k < K; ++k) {
					const double v = block[k * kernel_rows + r];
					numbers[n] = v;
					index[n] = std::uint32_t(k);
					n += v != 0.0;
				}
				if (n != 0) for (std::size_t p = 0; p < panels_; ++p) sparse_kernel(n, numbers.data(), index.data(), b + p * K * panel_width, sums + r * stride + p * panel_width);
			}
		}
		// one entry, exactly
		posit_native::code settle(const operand& a, std::size_t i, std::size_t j) const {
			struct line {
				const operand& x; std::size_t i; double last; std::size_t K;
				double value(std::size_t k) const noexcept { return k < K ? x.at(i, k) : last; }
			};
			const line x{ a, i, c_[j], K_ }, y{ b_, j, 1.0, K_ };
			posit_native::code r;
			if (posit_sums::sum_carefully<nbits, es>(K_ + 1, x, y, r)) return r;
			quire<Posit> q;
			for (std::size_t k = 0; k <= K_; ++k) q += quire_mul(Posit(x.value(k)), Posit(y.value(k)));
			return posit_native::code(quire_resolve(q).bits());
		}

		operand b_;
		std::size_t columns_, K_, panels_;
		std::vector<double> c_, length_, packed_;
		double largest_c_ = 0.0, unit_c_;
		bool nar_c_ = false, whole_;
	};

}}} // namespace sw::universal::posit_portable
