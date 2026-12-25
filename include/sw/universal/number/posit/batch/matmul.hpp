#pragma once
// matmul.hpp: products of posit matrices, every entry rounded once
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
#include <cstddef>
#include <vector>
#include <universal/number/posit/batch/integer_products.hpp>
#include <universal/number/posit/batch/portable_products.hpp>
#include <universal/number/posit/batch/products.hpp>

namespace sw { namespace universal { namespace posit_batch {

	/// A posit matrix in memory: x(i, j) = data[i * row_step + j * column_step]. Swapping the steps transposes
	template<typename Posit>
	struct matrix_view {
		const Posit* data;
		std::ptrdiff_t row_step, column_step;
		const Posit& operator()(std::size_t i, std::size_t j) const noexcept { return data[std::ptrdiff_t(i) * row_step + std::ptrdiff_t(j) * column_step]; }
	};

	/// out(i, j) = c[j] + sum over k < K of a(i, k) b(k, j) for i < rows, j < columns, each entry the exact
	/// sum rounded once, as a quire gives it. out is stored row by row, out_step apart; c may be null
	template<unsigned nbits, unsigned es, typename bt>
	void matmul(std::size_t rows, std::size_t columns, std::size_t K, const matrix_view<posit<nbits, es, bt>>& a, const matrix_view<posit<nbits, es, bt>>& b,
	            const posit<nbits, es, bt>* c, posit<nbits, es, bt>* out, std::size_t out_step) {
		using Posit = posit<nbits, es, bt>;
		if (rows == 0u || columns == 0u) return;
#if POSIT_BATCH_AVX2
		if constexpr (vectorizable<nbits, es, bt>) {
			if (available()) {
				// the range of a matrix, line by line along the direction in which it is stored
				const auto range_of = [](const matrix_view<Posit>& m, std::size_t height, std::size_t width) {
					const bool by_rows = m.column_step == 1 || m.row_step != 1;
					const std::size_t outer = by_rows ? height : width, inner = by_rows ? width : height;
					const std::ptrdiff_t next = by_rows ? m.row_step : m.column_step, step = by_rows ? m.column_step : m.row_step;
					extent_finder<nbits, es, bt> found;
					if (step == 1 && next == std::ptrdiff_t(inner)) found.add(m.data, outer * inner);
					else {
						std::vector<Posit> line(step == 1 ? 0u : inner);
						for (std::size_t i = 0; i < outer; ++i) {
							const Posit* from = m.data + std::ptrdiff_t(i) * next;
							if (step != 1) { for (std::size_t k = 0; k < inner; ++k) line[k] = from[std::ptrdiff_t(k) * step]; from = line.data(); }
							found.add(from, inner);
						}
					}
					return found.range();
				};
				const extent range_a = range_of(a, rows, K), range_b = range_of(b, K, columns);
				buffer<std::ptrdiff_t, 64> a_row(rows), a_column(K), b_row(columns), b_column(K), out_row(rows);
				const auto offsets = [](std::ptrdiff_t* to, std::size_t n, std::ptrdiff_t step) { for (std::size_t i = 0; i < n; ++i) to[i] = std::ptrdiff_t(i) * step; };
				offsets(b_row.data(), columns, b.column_step);
				offsets(b_column.data(), K, b.row_step);
				offsets(out_row.data(), rows, std::ptrdiff_t(out_step));
				std::size_t done = 0;                                  // columns
				offsets(a_row.data(), rows, a.row_step);
				offsets(a_column.data(), K, a.column_step);
				if constexpr (nbits == 8u && es <= 2u) {
					done = integer_multiply<es, bt, Posit>({ a.data, a_row.data(), a_column.data() }, range_a, rows, { b.data, b_row.data(), b_column.data() }, range_b, columns, K,
						c, { out, out_row.data(), 1 });
					if (done == columns) return;
				}
				const operand<Posit> A{ a.data, a_row.data(), a_column.data() }, B{ b.data, b_row.data() + done, b_column.data() };
				const Posit* const rest_of_c = c != nullptr ? c + done : nullptr;
				const destination<Posit> to{ out + done, out_row.data(), 1 };
				const auto run = [&](auto real) {
					using Real = decltype(real);
					if (rows <= 256u) multiply_native<Real>(A, range_a, rows, B, range_b, columns - done, K, rest_of_c, to);
					else products<nbits, es, bt, Real>(B, range_b, columns - done, K, rest_of_c).run(A, range_a, 0, rows, to);
				};
				if constexpr (nbits == 8u) {
					// twice as many sums at a time, if floats hold them exactly
					if (exact<float>(range_a, range_b, K, c != nullptr ? extent_of(c, columns) : extent{})) { run(float()); return; }
				}
				run(double());
				return;
			}
		}
#endif
		if constexpr (posit_portable::supported<nbits, es>) {
			// all numbers of both operands without gaps, line by line
			const auto numbers = [](const matrix_view<Posit>& m, std::size_t height, std::size_t width) {
				posit_portable::values v(height * width);
				std::vector<Posit> line(width);
				for (std::size_t i = 0; i < height; ++i) {
					for (std::size_t k = 0; k < width; ++k) line[k] = m(i, k);
					v.put(line.data(), width, i * width);
				}
				return v;
			};
			const auto offsets = [](std::size_t n, std::size_t step) {
				std::vector<std::ptrdiff_t> to(n);
				for (std::size_t i = 0; i < n; ++i) to[i] = std::ptrdiff_t(i * step);
				return to;
			};
			const posit_portable::values x = numbers(a, rows, K), y = numbers(b, K, columns);
			const std::vector<std::ptrdiff_t> a_row = offsets(rows, K), a_column = offsets(K, 1), b_row = offsets(columns, 1), b_column = offsets(K, columns), out_row = offsets(rows, out_step);
			const posit_portable::products<nbits, es, bt> p({ y, b_row.data(), b_column.data() }, columns, K, c);
			p.run({ x, a_row.data(), a_column.data() }, 0, rows, out, out_row.data(), 1);
			return;
		}
		for (std::size_t i = 0; i < rows; ++i) {
			for (std::size_t j = 0; j < columns; ++j) {
				quire<Posit> q;
				if (c != nullptr) q = c[j];
				for (std::size_t k = 0; k < K; ++k) q += quire_mul(a(i, k), b(k, j));
				out[i * out_step + j] = quire_resolve(q);
			}
		}
	}

	/// out = a b for matrices stored row by row without gaps
	template<unsigned nbits, unsigned es, typename bt>
	void matmul(std::size_t rows, std::size_t columns, std::size_t K, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b, posit<nbits, es, bt>* out) {
		using View = matrix_view<posit<nbits, es, bt>>;
		matmul(rows, columns, K, View{ a, std::ptrdiff_t(K), 1 }, View{ b, std::ptrdiff_t(columns), 1 }, static_cast<const posit<nbits, es, bt>*>(nullptr), out, columns);
	}

}}} // namespace sw::universal::posit_batch
