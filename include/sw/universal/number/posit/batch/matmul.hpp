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
					std::vector<Posit> line(step == 1 ? 0u : inner);
					extent range;
					for (std::size_t i = 0; i < outer; ++i) {
						const Posit* from = m.data + std::ptrdiff_t(i) * next;
						if (step != 1) { for (std::size_t k = 0; k < inner; ++k) line[k] = from[std::ptrdiff_t(k) * step]; from = line.data(); }
						range = join(range, extent_of(from, inner));
					}
					return range;
				};
				const extent range_a = range_of(a, rows, K), range_b = range_of(b, K, columns);
				std::vector<std::ptrdiff_t> a_row(rows), a_column(K), b_row(columns), b_column(K), out_row(rows);
				for (std::size_t i = 0; i < rows; ++i) { a_row[i] = std::ptrdiff_t(i * K); out_row[i] = std::ptrdiff_t(i * out_step); }
				for (std::size_t k = 0; k < K; ++k) { a_column[k] = std::ptrdiff_t(k); b_column[k] = std::ptrdiff_t(k) * b.row_step; }
				for (std::size_t j = 0; j < columns; ++j) b_row[j] = std::ptrdiff_t(j) * b.column_step;
				if constexpr (nbits == 8u) {
					std::vector<std::ptrdiff_t> row(rows), column(K);
					for (std::size_t i = 0; i < rows; ++i) row[i] = std::ptrdiff_t(i) * a.row_step;
					for (std::size_t k = 0; k < K; ++k) column[k] = std::ptrdiff_t(k) * a.column_step;
					const std::size_t done = integer_multiply<es, bt, Posit>({ a.data, row.data(), column.data() }, range_a, rows, { b.data, b_row.data(), b_column.data() }, range_b, columns, K,
						c, destination<Posit>{ out, out_row.data(), 1 });
					if (done == columns) return;
				}
				const auto run = [&](auto real) {
					using Real = decltype(real);
					buffer<Real> x(rows * K);
					std::vector<Posit> line(a.column_step == 1 ? 0u : K);
					for (std::size_t i = 0; i < rows; ++i) {
						const Posit* from = a.data + std::ptrdiff_t(i) * a.row_step;
						if (a.column_step != 1) { for (std::size_t k = 0; k < K; ++k) line[k] = from[std::ptrdiff_t(k) * a.column_step]; from = line.data(); }
						decode(from, K, x.data() + i * K);
					}
					const operand<Real> A{ x.data(), a_row.data(), a_column.data() };
					const operand<Posit> B{ b.data, b_row.data(), b_column.data() };
					if (rows <= 256u) multiply(A, range_a, rows, B, range_b, columns, K, c, destination<Posit>{ out, out_row.data(), 1 });
					else products<nbits, es, bt, Real>(B, range_b, columns, K, c).run(A, range_a, 0, rows, { out, out_row.data(), 1 });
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
