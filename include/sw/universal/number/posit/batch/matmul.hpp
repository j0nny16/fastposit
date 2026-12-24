#pragma once
// matmul.hpp: products of posit matrices, every entry rounded once
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
#include <cstddef>
#include <vector>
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
				buffer<double> x(rows * K), y(columns * K), addend(columns);
				const auto decode_all = [K](const matrix_view<Posit>& m, bool transposed, std::size_t n, double* to) {
					const std::ptrdiff_t outer = transposed ? m.column_step : m.row_step, inner = transposed ? m.row_step : m.column_step;
					std::vector<Posit> line(inner == 1 ? 0u : K);
					double largest = 0.0;
					for (std::size_t i = 0; i < n; ++i) {
						const Posit* from = m.data + std::ptrdiff_t(i) * outer;
						if (inner != 1) {
							for (std::size_t k = 0; k < K; ++k) line[k] = from[std::ptrdiff_t(k) * inner];
							from = line.data();
						}
						const double top = decode(from, K, to + i * K);
						if (top > largest) largest = top;
					}
					return largest;
				};
				const double largest = decode_all(a, false, rows, x.data());
				decode_all(b, true, columns, y.data());
				if (c != nullptr) decode(c, columns, addend.data());
				std::vector<std::ptrdiff_t> line(rows > columns ? rows : columns), column(K), out_row(rows);
				for (std::size_t i = 0; i < line.size(); ++i) line[i] = std::ptrdiff_t(i * K);
				for (std::size_t k = 0; k < K; ++k) column[k] = std::ptrdiff_t(k);
				for (std::size_t i = 0; i < rows; ++i) out_row[i] = std::ptrdiff_t(i * out_step);
				const products<nbits, es, bt, double> p({ y.data(), line.data(), column.data() }, columns, K, c != nullptr ? addend.data() : nullptr);
				p.run({ x.data(), line.data(), column.data() }, largest, 0, rows, out, out_row.data(), 1);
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
