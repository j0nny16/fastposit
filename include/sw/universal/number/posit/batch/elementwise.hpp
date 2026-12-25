#pragma once
// elementwise.hpp: the same operation on every element of posit arrays, each result rounded once
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// 16 and 32 bits compute in blocks of floats or doubles (see blocks.hpp): the native result plus a number that depends
// on its exponent has the encoding in its lowest bits. That is a second rounding, which must not differ from a single one:
//   - Sums: it never does. For that, the native sum would have to be a tie between two posits that the exact one just misses.
//     Then the smaller operand reaches from half a posit's last digit down below the last bit of the native number, and
//     a posit so far from the larger one has fewer digits.
//   - Products are rounded once, by fma(a, b, addend).
//   - Quotients and roots know what they lack, and are rounded to odd first.
//   - So are fused sums, but to know what they lack takes long. Before that, both ends of the interval that holds the exact sum
//     are rounded to posits. Only where these differ, next to a tie, is the rest needed.
// 8 bits have the results of all pairs in tables (posit_native.hpp). The results are those of the scalar operators, bit for bit,
// NaR included.
//
// Without AVX2, and for configurations without vector code, the functions loop over the scalar operators.
// Arrays may overlap only when they are the same.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <universal/number/posit/batch/blocks.hpp>

namespace sw { namespace universal { namespace posit_batch {

#if POSIT_BATCH_AVX2

	///////////////////////////////////////////////////////////////////
	///   the operations on blocks

	/// a native result s of an operation whose exact result is s + rest, up to the sign and whether it is 0
	template<typename L>
	struct native_result { typename L::V s, rest; };
	/// a sum with an addend, and ones in the lanes where it may be off
	template<typename L>
	struct checked_sum { typename L::V t; __m256i doubt; };

	// Every operation has
	//   how      how it reads its operands
	//   native   one vector of each operand to a native result, whose exponent decides what to add to it
	//   rounded  that sum, rounded as if the native result were exact
	//   bad      negative lanes where the result is NaR, by the encodings of the operands
	// and a quick one also has
	//   nearly   a native number close to the result
	//   checked  the sum of that and its addend. Without doubt it is the one of above
	template<unsigned nbits, unsigned es>
	struct operations {
		using Block = block<nbits, es>;
		using L = typename Block::L;
		using V = typename Block::V;
		using Real = typename L::Real;
		using Native = native_result<L>;
		using Checked = checked_sum<L>;
		using operation = posit_native::operation;

		// whether every product of two values is a native number, and whether quotients and roots are so far from a tie
		// that their rounding error does not matter
		static constexpr int  bits = std::numeric_limits<Real>::digits;
		static constexpr bool exact_products = 2 * posit_native::digits<nbits, es> <= bits;
		static constexpr bool narrow         = 2 * posit_native::digits<nbits, es> + 2 <= bits;

		// The exact result differs from s by at most halves * 2^-bits * |s|; half a unit in the last place of s is no more than
		// 2^-bits * |s|. So it lies between the two products here (1 + 2^-bits is no native number, hence the 1 more). Rounding
		// keeps the order: if the sums with both ends are the same, so is the sum with everything between them
		template<int halves>
		POSIT_AVX2_INLINE static Checked between(V s, V addend) noexcept {
			static constexpr Real half = std::numeric_limits<Real>::epsilon() / 2, less = 1 - halves * half, more = 1 + (halves + 1) * half;
			const V t = L::fma(s, L::all(&less), addend);
			return { t, L::differ(t, L::fma(s, L::all(&more), addend)) };
		}
		template<typename... X>
		POSIT_AVX2_INLINE static __m256i any_nar(const X&... x) noexcept { return (Block::size(x) | ...); }

		template<operation op, reading operands = (op == operation::add || op == operation::sub) ? reading::value : reading::positive>
		struct arithmetic {
			static constexpr bool sum = op == operation::add || op == operation::sub, quick = false;
			static constexpr reading how = operands;
			POSIT_AVX2_INLINE static Native native(V a, V b) noexcept {
				if constexpr (op == operation::add) return { L::add(a, b), a };
				else if constexpr (op == operation::sub) return { L::sub(a, b), a };
				else if constexpr (op == operation::mul) return { L::mul(a, b), a };
				else {
					const V q = L::div(a, b), rest = L::fnma(q, b, a);                 // the remainder is exact
					return { q, how == reading::value ? toward(rest, a) : rest };
				}
			}
			POSIT_AVX2_INLINE static V rounded(const Native& x, V addend, V a, V b) noexcept {
				if constexpr (op == operation::mul) return L::fma(a, b, addend);
				else if constexpr (sum || narrow) return L::add(x.s, addend);
				else return L::add(to_odd(x.s, x.rest), addend);
			}
			POSIT_AVX2_INLINE static __m256i bad(__m256i a, __m256i b) noexcept { return op == operation::div ? any_nar(a, b) | Block::zeros(b) : any_nar(a, b); }
		};
		struct sqrt {
			static constexpr bool quick = false;
			static constexpr reading how = reading::positive;
			POSIT_AVX2_INLINE static Native native(V a) noexcept { const V q = L::sqrt(a); return { q, L::fnma(q, q, a) }; }
			POSIT_AVX2_INLINE static V rounded(const Native& x, V addend, V) noexcept { return L::add(narrow ? x.s : to_odd(x.s, x.rest), addend); }
			POSIT_AVX2_INLINE static __m256i bad(__m256i a) noexcept { return a; }
		};
		// sums of 8 bits are ties so often that a check does not pay
		static constexpr bool fused_quickly = nbits > 8u;
		/// a b + c
		struct fma {
			static constexpr bool quick = fused_quickly;
			static constexpr reading how = reading::value;
			POSIT_AVX2_INLINE static V nearly(V a, V b, V c) noexcept { return L::fma(a, b, c); }
			POSIT_AVX2_INLINE static Checked checked(V s, V addend) noexcept { return between<1>(s, addend); }
			POSIT_AVX2_INLINE static Native native(V a, V b, V c) noexcept {
				V s = L::mul(a, b);
				if constexpr (exact_products) { const V e = add_exactly<L>(s, c); return { s, e }; }
				else {
					const V lost = L::fms(a, b, s);
					const V e = L::add(add_exactly<L>(s, c), lost), t = L::add(s, e);
					return { t, L::sub(e, L::sub(t, s)) };
				}
			}
			POSIT_AVX2_INLINE static V rounded(const Native& x, V addend, V, V, V) noexcept { return L::add(to_odd(x.s, toward(x.rest, x.s)), addend); }
			POSIT_AVX2_INLINE static __m256i bad(__m256i a, __m256i b, __m256i c) noexcept { return any_nar(a, b, c); }
		};
		/// a b + c d
		struct fmma {
			static constexpr bool quick = fused_quickly;
			static constexpr reading how = reading::value;
			// c d is rounded to p, a b + p to s, and then what p lacks is added. The last addition is off by half a unit, and s
			// by another half if it is not exact. In that case a b + p has more digits than a native number, but none far below
			// the last one of p, so |s| > 2^-8 |p|. What p lacks is then less than 2^-16 |s|: the result is almost s, and both
			// halves together are less than 3 * 2^-bits times the result. Its sign is right, and it is 0 only for 0
			POSIT_AVX2_INLINE static V nearly(V a, V b, V c, V d) noexcept {
				const V p = L::mul(c, d), s = L::fma(a, b, p);
				return exact_products ? s : L::add(s, L::fms(c, d, p));
			}
			POSIT_AVX2_INLINE static Checked checked(V s, V addend) noexcept { return between<exact_products ? 1 : 3>(s, addend); }
			POSIT_AVX2_INLINE static Native native(V a, V b, V c, V d) noexcept {
				V s = L::mul(a, b);
				const V p = L::mul(c, d);
				if constexpr (exact_products) { const V e = add_exactly<L>(s, p); return { s, e }; }
				else {
					// s + p, their error and those of the two products: the smallest are added first
					V low = L::fms(a, b, s);
					const V last = add_exactly<L>(low, L::fms(c, d, p));
					V e = add_exactly<L>(s, p);
					const V more = add_exactly<L>(e, low), t = L::add(s, e);
					return { t, L::add(L::sub(e, L::sub(t, s)), L::add(more, last)) };
				}
			}
			POSIT_AVX2_INLINE static V rounded(const Native& x, V addend, V, V, V, V) noexcept { return L::add(to_odd(x.s, toward(x.rest, x.s)), addend); }
			POSIT_AVX2_INLINE static __m256i bad(__m256i a, __m256i b, __m256i c, __m256i d) noexcept { return any_nar(a, b, c, d); }
		};
	};

	///////////////////////////////////////////////////////////////////
	///   loops

	// what a loop reads: an array, or one value for all elements in the form that the operation takes
	template<typename Posit>
	struct elements {
		const Posit* p;
		POSIT_AVX2_INLINE __m256i from(std::size_t i) const noexcept { return load_register(p + i); }
		POSIT_AVX2_INLINE __m256i few(std::size_t n) const noexcept { return load_few(p, n * sizeof(Posit)); }
	};
	struct repeated {
		__m256i x;
		POSIT_AVX2_INLINE __m256i from(std::size_t) const noexcept { return x; }
		POSIT_AVX2_INLINE __m256i few(std::size_t) const noexcept { return x; }
	};

	/// r[i] = f(x[i]...) for n > 0 elements, a register at a time
	template<typename F, typename Posit, typename... X>
	POSIT_AVX2_INLINE void each(std::size_t n, const F f, Posit* r, const X... x) noexcept {
		constexpr std::size_t size = 32u / sizeof(Posit);
		if (n < size) { store_few(r, n * sizeof(Posit), f(x.few(n)...)); return; }
		// the last register overlaps the one before. r may be an operand, so it is computed before and stored after them
		const __m256i last = f(x.from(n - size)...);
		for (std::size_t i = 0; i + size < n; i += size) store_register(r + i, f(x.from(i)...));
		store_register(r + n - size, last);
	}

	template<typename Posit>
	POSIT_AVX2_INLINE __m256i broadcast(const Posit& v) noexcept {
		if constexpr (sizeof(Posit) == 1u) { std::uint8_t u; std::memcpy(&u, &v, 1u); return _mm256_set1_epi8(static_cast<char>(u)); }
		else if constexpr (sizeof(Posit) == 2u) { std::uint16_t u; std::memcpy(&u, &v, 2u); return _mm256_set1_epi16(static_cast<short>(u)); }
		else { std::uint32_t u; std::memcpy(&u, &v, 4u); return _mm256_set1_epi32(static_cast<int>(u)); }
	}

	// Functions of registers of encodings say what they make of an operand
	struct on_encodings {
		template<typename Posit> POSIT_AVX2_INLINE static elements<Posit> operand(const Posit* p) noexcept { return { p }; }
		template<typename Posit> POSIT_AVX2_INLINE static repeated operand(const Posit& v) noexcept { return { broadcast(v) }; }
	};
	/// r[i] = f(x[i]...); an x is a pointer, or a value for all elements
	template<typename F, typename Posit, typename... X>
	POSIT_AVX2 inline void compute_each(std::size_t n, const F f, Posit* r, const X&... x) noexcept { each(n, f, r, F::operand(x)...); }

	/// an operation on blocks as a function of registers of encodings
	template<typename Block, typename Op>
	struct in_blocks {
		struct known {                                                               // an operand and what is read from it
			__m256i x;
			Block block;
			POSIT_AVX2_INLINE const known& from(std::size_t) const noexcept { return *this; }
			POSIT_AVX2_INLINE const known& few(std::size_t) const noexcept { return *this; }
		};
		POSIT_AVX2_INLINE static known read(__m256i x) noexcept { return { x, Block::template read<Op::how>(x) }; }
		POSIT_AVX2_INLINE static const known& read(const known& k) noexcept { return k; }

		template<typename... X>
		POSIT_AVX2_INLINE __m256i operator()(const X&... x) const noexcept { return compute(std::make_index_sequence<Block::parts>{}, read(x)...); }

		template<typename Posit> POSIT_AVX2_INLINE static elements<Posit> operand(const Posit* p) noexcept { return { p }; }
		template<typename Posit> POSIT_AVX2_INLINE static known operand(const Posit& v) noexcept { return read(broadcast(v)); }

	private:
		using V = typename Block::V;
		// vector i of a block of sums with addends
		template<std::size_t i, typename... Known>
		POSIT_AVX2_INLINE static V sums(const Known&... k) noexcept {
			const auto x = Op::native(k.block.v[i]...);
			return Op::rounded(x, Block::addend(x.s), k.block.v[i]...);
		}
		struct quick_sums { V t, addend; __m256i doubt; };
		template<std::size_t i, typename... Known>
		POSIT_AVX2_INLINE static quick_sums quickly(const Known&... k) noexcept {
			const V s = Op::nearly(k.block.v[i]...), addend = Block::addend(s);
			const auto x = Op::checked(s, addend);
			return { x.t, addend, x.doubt };
		}
		// The exact result is so close to nearly() that the same addend is good for it, even on the other side of a power of two
		template<std::size_t i, typename... Known>
		POSIT_AVX2_INLINE static V again(const quick_sums& x, const Known&... k) noexcept { return Op::rounded(Op::native(k.block.v[i]...), x.addend, k.block.v[i]...); }

		template<std::size_t... i, typename... Known>
		POSIT_AVX2_INLINE static __m256i compute(std::index_sequence<i...>, const Known&... k) noexcept {
			const __m256i bad = Op::bad(k.x...);
			if constexpr (Op::quick) {
				const quick_sums x[] = { quickly<i>(k...)... };
				const __m256i r = Block::write({ x[i].t... }), doubt = (x[i].doubt | ...);
				if (!Block::any(bad | doubt)) [[likely]] return r;
				return Block::nar_if(Block::any(doubt) ? Block::write({ again<i>(x[i], k...)... }) : r, bad);
			}
			else {
				__m256i r = Block::write({ sums<i>(k...)... });
				if constexpr (Op::how == reading::positive) ((r = Block::sign(r, k.x)), ...);        // the signs of the operands, and 0
				return Block::nar_if(r, bad);
			}
		}
	};

	// Eight bytes from a table, each in the lowest byte of 32 bits
	POSIT_AVX2_INLINE __m256i look_up_bytes(const std::uint8_t* table, __m256i index) noexcept {
		return _mm256_mask_i32gather_epi32(_mm256_setzero_si256(), reinterpret_cast<const int*>(table), index, complete_mask(), 1);
	}
	/// The results of all pairs of 8-bit encodings. A difference is a sum with -b, whose encoding is that of b, negated
	template<bool difference>
	struct from_pairs : on_encodings {
		const std::uint8_t* table;
		POSIT_AVX2_INLINE __m256i operator()(__m256i a, __m256i b) const noexcept {
			if constexpr (difference) b = _mm256_sub_epi8(_mm256_setzero_si256(), b);
			const __m256i low = _mm256_set1_epi16(255), index = _mm256_set1_epi32(0xFFFF);
			const __m256i even = _mm256_or_si256(_mm256_slli_epi16(a, 8), _mm256_and_si256(b, low));
			const __m256i odd  = _mm256_or_si256(_mm256_andnot_si256(low, a), _mm256_srli_epi16(b, 8));
			return join_bytes(look_up_bytes(table, _mm256_and_si256(even, index)), look_up_bytes(table, _mm256_and_si256(odd, index)),
			                  look_up_bytes(table, _mm256_srli_epi32(even, 16)), look_up_bytes(table, _mm256_srli_epi32(odd, 16)));
		}
	};
	/// the results of all 8-bit encodings, for one operand, or with one value for all elements
	struct from_bytes : on_encodings {
		const std::uint8_t* table;
		POSIT_AVX2_INLINE __m256i operator()(__m256i a) const noexcept {
			const __m256i low = _mm256_set1_epi32(255);
			return join_bytes(look_up_bytes(table, _mm256_and_si256(a, low)), look_up_bytes(table, _mm256_and_si256(_mm256_srli_epi32(a, 8), low)),
			                  look_up_bytes(table, _mm256_and_si256(_mm256_srli_epi32(a, 16), low)), look_up_bytes(table, _mm256_srli_epi32(a, 24)));
		}
	};
	// A gather reads four bytes, so three more than the table has must be there. If the table of posit_native.hpp has
	// none, this is a copy that has
	template<posit_native::operation op, unsigned es>
	POSIT_NATIVE_CONSTANT const std::uint8_t* pair_table() noexcept {
		using table = posit_native::operation_table<op, 8u, es>;
		constexpr std::size_t pairs = 65536u;
		if constexpr (sizeof(table) >= pairs + 3u) return posit_native::results<op, 8u, es>();
		else {
			struct padded {
				alignas(64) std::uint8_t result[pairs + 3u];
				padded() noexcept : result{} { std::memcpy(result, posit_native::results<op, 8u, es>(), pairs); }
			};
			static const padded copy;
			return posit_native::hidden(copy.result);
		}
	}
	template<unsigned es>
	POSIT_NATIVE_CONSTANT const std::uint8_t* root_table() noexcept {
		struct roots {
			std::uint8_t result[256u + 3u];
			roots() noexcept : result{} { for (posit_native::code c = 0; c < 256u; ++c) result[c] = static_cast<std::uint8_t>(posit_native::sqrt<8u, es>(c)); }
		};
		static const roots table;
		return posit_native::hidden(table.result);
	}
	/// r[i] = a[i] op b[i]; an operand may be one value for all elements, but not both
	template<posit_native::operation op, unsigned es, typename Posit, typename A, typename B>
	inline void look_up_arithmetic(std::size_t n, Posit* r, const A& a, const B& b) noexcept {
		using operation = posit_native::operation;
		constexpr bool difference = op == operation::sub;
		const std::uint8_t* const table = pair_table<difference ? operation::add : op, es>();
		// one value selects a row of the table, if that is symmetric. a - b = a + -b
		if constexpr (!std::is_pointer_v<B> && op != operation::div) compute_each(n, from_bytes{ {}, table + 256u * std::uint8_t((difference ? -b : b).code()) }, r, a);
		else if constexpr (!std::is_pointer_v<A> && (op == operation::add || op == operation::mul)) look_up_arithmetic<op, es>(n, r, b, a);
		else compute_each(n, from_pairs<difference>{ {}, table }, r, a, b);
	}

	///////////////////////////////////////////////////////////////////
	///   the choice of a loop

	template<unsigned nbits, unsigned es, typename bt>
	inline bool use_vectors(std::size_t n) noexcept {
		if constexpr (vectorizable<nbits, es, bt>) return n >= 4u && available();
		else return false;
	}

	/// r[i] = a[i] op b[i], or a[i] op b for one value b, if there is vector code for that
	template<posit_native::operation op, unsigned nbits, unsigned es, typename bt, typename Second>
	inline bool vector_arithmetic(std::size_t n, posit<nbits, es, bt>* r, const posit<nbits, es, bt>* a, const Second& b) noexcept {
		if constexpr (vectorizable<nbits, es, bt>) {
			if (!use_vectors<nbits, es, bt>(n)) return false;
			if constexpr (posit_native::tabulated<nbits>) look_up_arithmetic<op, es>(n, r, a, b);
			else compute_each(n, in_blocks<block<nbits, es>, typename operations<nbits, es>::template arithmetic<op>>{}, r, a, b);
			return true;
		}
		else return false;
	}

	// calls the loop over blocks where there is vector code for the configuration
	#define POSIT_BATCH_IN_BLOCKS(op, ...)                                                             \
		if constexpr (vectorizable<nbits, es, bt>) {                                                   \
			if (use_vectors<nbits, es, bt>(n)) {                                                       \
				compute_each(n, in_blocks<block<nbits, es>, typename operations<nbits, es>::op>{}, r, __VA_ARGS__); \
				return;                                                                                \
			}                                                                                          \
		}
	#define POSIT_BATCH_ARITHMETIC(op, a, b) if (vector_arithmetic<posit_native::operation::op>(n, r, a, b)) return;
#else
	#define POSIT_BATCH_IN_BLOCKS(op, ...)
	#define POSIT_BATCH_ARITHMETIC(op, a, b)
#endif // POSIT_BATCH_AVX2

	///////////////////////////////////////////////////////////////////
	///   the operations on arrays

	#define POSIT_BATCH_BINARY(op, expression_array, expression_value)                                 \
	template<unsigned nbits, unsigned es, typename bt>                                                 \
	inline void op(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b, posit<nbits, es, bt>* r) { \
		using P = posit<nbits, es, bt>;                                                                \
		POSIT_BATCH_ARITHMETIC(op, a, b)                                                               \
		for (std::size_t i = 0; i < n; ++i) r[i] = P(expression_array);                                \
	}                                                                                                  \
	template<unsigned nbits, unsigned es, typename bt>                                                 \
	inline void op(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>& value, posit<nbits, es, bt>* r) { \
		using P = posit<nbits, es, bt>;                                                                \
		const P b = value;   /* which may be an element of r */                                        \
		POSIT_BATCH_ARITHMETIC(op, a, b)                                                               \
		for (std::size_t i = 0; i < n; ++i) r[i] = P(expression_value);                                \
	}

	/// r[i] = a[i] + b[i], or a[i] + b for one value b; the same for sub, mul and div
	POSIT_BATCH_BINARY(add, a[i] + b[i], a[i] + b)
	POSIT_BATCH_BINARY(sub, a[i] - b[i], a[i] - b)
	POSIT_BATCH_BINARY(mul, a[i] * b[i], a[i] * b)
	POSIT_BATCH_BINARY(div, a[i] / b[i], a[i] / b)
	#undef POSIT_BATCH_BINARY
	#undef POSIT_BATCH_ARITHMETIC

	/// r[i] = sqrt(a[i])
	template<unsigned nbits, unsigned es, typename bt>
	inline void sqrt(std::size_t n, const posit<nbits, es, bt>* a, posit<nbits, es, bt>* r) {
#if POSIT_BATCH_AVX2
		if constexpr (vectorizable<nbits, es, bt> && posit_native::tabulated<nbits>) {
			if (use_vectors<nbits, es, bt>(n)) { compute_each(n, from_bytes{ {}, root_table<es>() }, r, a); return; }
		}
		else
#endif
		{ POSIT_BATCH_IN_BLOCKS(sqrt, a) }
		for (std::size_t i = 0; i < n; ++i) r[i] = sw::universal::sqrt(a[i]);
	}

	/// r[i] = a[i] b[i] + c[i], rounded once
	template<unsigned nbits, unsigned es, typename bt>
	inline void fma(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b, const posit<nbits, es, bt>* c, posit<nbits, es, bt>* r) {
		POSIT_BATCH_IN_BLOCKS(fma, a, b, c)
		for (std::size_t i = 0; i < n; ++i) r[i] = sw::universal::fma(a[i], b[i], c[i]);
	}
	/// r[i] = a[i] scale + c[i], rounded once: an axpy
	template<unsigned nbits, unsigned es, typename bt>
	inline void fma(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>& scale, const posit<nbits, es, bt>* c, posit<nbits, es, bt>* r) {
		const posit<nbits, es, bt> b = scale;
		POSIT_BATCH_IN_BLOCKS(fma, a, b, c)
		for (std::size_t i = 0; i < n; ++i) r[i] = sw::universal::fma(a[i], b, c[i]);
	}
	/// r[i] = a[i] scale + c for one value c, rounded once
	template<unsigned nbits, unsigned es, typename bt>
	inline void fma(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>& scale, const posit<nbits, es, bt>& c, posit<nbits, es, bt>* r) {
		const posit<nbits, es, bt> b = scale, d = c;
		POSIT_BATCH_IN_BLOCKS(fma, a, b, d)
		for (std::size_t i = 0; i < n; ++i) r[i] = sw::universal::fma(a[i], b, d);
	}
	/// r[i] = a[i] alpha + b[i] beta, rounded once
	template<unsigned nbits, unsigned es, typename bt>
	inline void fmma(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>& alpha, const posit<nbits, es, bt>* b, const posit<nbits, es, bt>& beta, posit<nbits, es, bt>* r) {
		const posit<nbits, es, bt> s = alpha, t = beta;
		POSIT_BATCH_IN_BLOCKS(fmma, a, s, b, t)
		for (std::size_t i = 0; i < n; ++i) r[i] = sw::universal::fmma(a[i], s, b[i], t);
	}
	#undef POSIT_BATCH_IN_BLOCKS

	///////////////////////////////////////////////////////////////////
	///   conversions of arrays

#if POSIT_BATCH_AVX2
	namespace converting {
		// Eight elements go from one type to the other as floats, or as doubles. Every value is a double
		template<typename T>
		struct element {
			static constexpr bool vectors = false;
		};
		template<typename T> requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
		struct element<T> {
			static constexpr bool vectors = true;
			static constexpr bool float_values = std::is_same_v<T, float>, from_floats = std::is_same_v<T, float>;
			template<bool floats>
			POSIT_AVX2_INLINE static auto load(const T* p) noexcept {
				if constexpr (floats) return _mm256_loadu_ps(p);
				else if constexpr (float_values) return eight_doubles{ _mm256_cvtps_pd(_mm_loadu_ps(p)), _mm256_cvtps_pd(_mm_loadu_ps(p + 4)) };
				else return eight_doubles{ _mm256_loadu_pd(p), _mm256_loadu_pd(p + 4) };
			}
			POSIT_AVX2_INLINE static void store(T* p, __m256 f) noexcept { _mm256_storeu_ps(p, f); }
			POSIT_AVX2_INLINE static void store(T* p, const eight_doubles& d) noexcept {
				if constexpr (float_values) { _mm_storeu_ps(p, _mm256_cvtpd_ps(d.lo)); _mm_storeu_ps(p + 4, _mm256_cvtpd_ps(d.hi)); }
				else { _mm256_storeu_pd(p, d.lo); _mm256_storeu_pd(p + 4, d.hi); }
			}
		};
		template<unsigned nbits, unsigned es, typename bt>
		struct element<posit<nbits, es, bt>> {
			using Posit = posit<nbits, es, bt>;
			static constexpr bool vectors = vectorizable<nbits, es, bt>;
			static constexpr bool float_values = fits_float<nbits, es>, from_floats = nbits <= 16u;
			template<bool floats>
			POSIT_AVX2_INLINE static auto load(const Posit* p) noexcept {
				if constexpr (floats) return decode_ps<nbits, es>(load_encodings<nbits>(p));
				else return decode_pd<nbits, es>(load_encodings<nbits>(p));
			}
			POSIT_AVX2_INLINE static void store(Posit* p, __m256 f) noexcept { store_encodings<nbits>(p, encode_ps<nbits, es>(f)); }
			POSIT_AVX2_INLINE static void store(Posit* p, const eight_doubles& d) noexcept { store_encodings<nbits>(p, encode_pd<nbits, es>(d.lo, d.hi)); }
		};
		template<typename From, typename To>
		POSIT_AVX2 inline void loop(std::size_t n, const From* a, To* r) noexcept {
			constexpr bool floats = element<From>::float_values && element<To>::from_floats;
			if (n == 0u) return;                                             // the pointers may be null, which memcpy does not take
			if (n < 8u) {
				alignas(32) unsigned char from[8u * sizeof(From)] = {}, to[8u * sizeof(To)];
				std::memcpy(from, static_cast<const void*>(a), n * sizeof(From));
				element<To>::store(reinterpret_cast<To*>(to), element<From>::template load<floats>(reinterpret_cast<const From*>(from)));
				std::memcpy(static_cast<void*>(r), to, n * sizeof(To));
				return;
			}
			const auto last = element<From>::template load<floats>(a + n - 8u);       // overlaps the eight before
			for (std::size_t i = 0; i + 8u < n; i += 8u) element<To>::store(r + i, element<From>::template load<floats>(a + i));
			element<To>::store(r + n - 8u, last);
		}
	}
#endif

	/// r[i] = To(a[i]) between posits of any two configurations, or a posit and float or double
	template<typename From, typename To>
	inline void convert(std::size_t n, const From* a, To* r) {
#if POSIT_BATCH_AVX2
		if constexpr (converting::element<From>::vectors && converting::element<To>::vectors) {
			if (n >= 4u && available()) { converting::loop(n, a, r); return; }
		}
#endif
		for (std::size_t i = 0; i < n; ++i) r[i] = To(a[i]);
	}

}}} // namespace sw::universal::posit_batch
