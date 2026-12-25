#pragma once
// transform.hpp: chains of operations on arrays of posits, encoded only at the end
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// A chain of the array operations of elementwise.hpp encodes every result and reads it again. transform() leaves
// that out: it calls a function with strips, the values of some hundred elements as native numbers, and encodes what
// the function returns. Every operation on strips still rounds to a posit, so the results are those of a loop that
// calls the function with single posits, bit for bit, NaR included.
//
//     // y[i] = (x[i] - mean) * scale + shift
//     posit_batch::transform(n, [=](auto x) { return (x - mean) * scale + shift; }, y, x);
//
//     // two results
//     posit_batch::transform(n, [=](auto w, auto m, auto g) {
//         m = fmma(m, decay, g, rate);
//         return std::make_tuple(w - m, m);
//     }, std::make_tuple(w, m), w, m, g);
//
// The function is generic: where there is no vector code, it is called with single posits. It must treat all elements
// alike, so it cannot branch on their values, and must depend on nothing else that changes. Strips have + - * / and
// their assignments, unary -, sqrt, fma, fmma, abs, min and max; the operands are strips, or posits of the same type.
//
// How a result is rounded without an encoding: posits with an exponent e and f fraction bits are 2^(e - f) apart. A native
// number m of the exponent e - f + p, where p is the number of its fraction bits, has its last bit there. If m has the sign
// of the result and a last bit of 0, adding it rounds the result to a multiple of 2^(e - f), ties to even, and subtracting it
// leaves the value of the posit. The exponent of m follows from e by integer arithmetic. Results that have no fraction
// bit, as they are close to minpos or maxpos, take a longer way through an encoding.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>
#include <universal/number/posit/batch/elementwise.hpp>

namespace sw { namespace universal { namespace posit_batch {

#if POSIT_BATCH_AVX2

	///////////////////////////////////////////////////////////////////
	///   rounding to the value of a posit

	/// For two registers of native numbers the m of above, and as signs the lanes that have no such m. Zero passes, and
	/// so may infinities and NaN
	template<unsigned nbits, unsigned es, typename L>
	struct spacing {
		using V = typename L::V;
		V m[2];
		__m256i outside;

		// the exponent field in the upper half of a native number
		static constexpr bool floats   = std::is_same_v<typename L::Real, float>;
		static constexpr int  position = floats ? 7 : 20, unit = 1 << position, ones = floats ? 255 : 2047, bias = ones / 2;
		static constexpr int  precision     = floats ? 23 : 52;
		static constexpr int  fraction_bits = int(nbits) - 3 - int(es);                // of the posits close to 1

		// lanes of the size of that half
		POSIT_AVX2_INLINE static __m256i all(int x) noexcept { if constexpr (floats) return _mm256_set1_epi16(static_cast<short>(x)); else return _mm256_set1_epi32(x); }
		POSIT_AVX2_INLINE static __m256i add(__m256i a, __m256i b) noexcept { if constexpr (floats) return _mm256_add_epi16(a, b); else return _mm256_add_epi32(a, b); }
		POSIT_AVX2_INLINE static __m256i sub(__m256i a, __m256i b) noexcept { if constexpr (floats) return _mm256_sub_epi16(a, b); else return _mm256_sub_epi32(a, b); }
		POSIT_AVX2_INLINE static __m256i abs(__m256i a) noexcept { if constexpr (floats) return _mm256_abs_epi16(a); else return _mm256_abs_epi32(a); }
		POSIT_AVX2_INLINE static __m256i sign(__m256i a, __m256i b) noexcept { if constexpr (floats) return _mm256_sign_epi16(a, b); else return _mm256_sign_epi32(a, b); }
		POSIT_AVX2_INLINE static __m256i greater(__m256i a, __m256i b) noexcept { if constexpr (floats) return _mm256_cmpgt_epi16(a, b); else return _mm256_cmpgt_epi32(a, b); }
		// a / 2^shift + b
		template<int shift, int b>
		POSIT_AVX2_INLINE static __m256i scaled(__m256i a) noexcept {
			if constexpr (floats && shift == 1) return _mm256_avg_epu16(a, all(2 * b - 1));
			else if constexpr (floats) return add(_mm256_srli_epi16(a, shift), all(b));
			else return add(_mm256_srli_epi32(a, shift), all(b));
		}
		POSIT_AVX2_INLINE static __m256i upper_halves(V s0, V s1) noexcept {
			if constexpr (floats) return _mm256_blend_epi16(_mm256_srli_epi32(_mm256_castps_si256(s0), 16), _mm256_castps_si256(s1), 0xAA);
			else return _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castpd_ps(s0), _mm256_castpd_ps(s1), 0xDD));
		}

		POSIT_AVX2_INLINE static spacing of(V s0, V s1) noexcept {
			const __m256i x = upper_halves(s0, s1), zero = _mm256_setzero_si256();
			// With k = floor(e / 2^es), a posit has |k + 1/2| - 1/2 fraction bits less than one close to 1. Clearing the
			// lowest es bits of the exponent field gives 2^es k and a constant. For es = 0 that is doubled, to make room for the half
			constexpr int shift = es == 0u ? 1 : int(es), center = es == 0u ? 2 * bias - 1 : bias + 1 - (1 << (shift - 1));
			constexpr int more  = (precision - fraction_bits) * unit - unit / 2;             // from |k + 1/2| to the difference of the exponents
			const __m256i exponent = _mm256_and_si256(es == 0u ? x : add(x, all(unit)), all((ones & -(1 << es)) * unit));
			const __m256i regime   = es == 0u ? add(exponent, exponent) : exponent;
			const __m256i higher   = sign(scaled<shift, more>(abs(sub(regime, all(center * unit)))), exponent);       // 0 for zero
			const __m256i m = add(x, higher), outside = greater(higher, all((fraction_bits - 1) * unit + unit / 2 + more));
			if constexpr (floats) return { { _mm256_castsi256_ps(_mm256_slli_epi32(m, 16)), _mm256_castsi256_ps(_mm256_blend_epi16(zero, m, 0xAA)) }, outside };
			else return { { _mm256_castsi256_pd(_mm256_unpacklo_epi32(zero, m)), _mm256_castsi256_pd(_mm256_unpackhi_epi32(zero, m)) }, outside };
		}
	};

	// what sums with the addends of the encodings stand for
	template<unsigned nbits, unsigned es, typename L>
	POSIT_AVX2_INLINE void read_sums(typename L::V (&t)[2]) noexcept {
		if constexpr (std::is_same_v<L, single_lanes>) {
			const two_floats f = read_floats<es, reading::value>(block<16u, es, true>::write(t));
			t[0] = f.even; t[1] = f.odd;
		}
		else {      // zeros behind an encoding do not change its value
			const auto d = block<32u, es, false>::template read<reading::value>(_mm256_slli_epi32(block<32u, es, false>::write(t), 32 - int(nbits)));
			t[0] = d.v[0]; t[1] = d.v[1];
		}
	}

	///////////////////////////////////////////////////////////////////
	///   what a strip holds: 16 and 32 bits have values

	POSIT_AVX2_INLINE __m256 magnitude(__m256 a) noexcept { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a); }
	POSIT_AVX2_INLINE __m256d magnitude(__m256d a) noexcept { return _mm256_andnot_pd(_mm256_set1_pd(-0.0), a); }
	// NaN if one of the two is
	POSIT_AVX2_INLINE __m256 smaller(__m256 a, __m256 b) noexcept { return _mm256_or_ps(_mm256_min_ps(a, b), _mm256_cmp_ps(a, a, _CMP_UNORD_Q)); }
	POSIT_AVX2_INLINE __m256d smaller(__m256d a, __m256d b) noexcept { return _mm256_or_pd(_mm256_min_pd(a, b), _mm256_cmp_pd(a, a, _CMP_UNORD_Q)); }
	POSIT_AVX2_INLINE __m256 larger(__m256 a, __m256 b) noexcept { return _mm256_or_ps(_mm256_max_ps(a, b), _mm256_cmp_ps(a, a, _CMP_UNORD_Q)); }
	POSIT_AVX2_INLINE __m256d larger(__m256d a, __m256d b) noexcept { return _mm256_or_pd(_mm256_max_pd(a, b), _mm256_cmp_pd(a, a, _CMP_UNORD_Q)); }
	POSIT_AVX2_INLINE __m256i any_nan(__m256 a, __m256 b) noexcept { return _mm256_castps_si256(_mm256_cmp_ps(a, b, _CMP_UNORD_Q)); }
	POSIT_AVX2_INLINE __m256i any_nan(__m256d a, __m256d b) noexcept { return _mm256_castpd_si256(_mm256_cmp_pd(a, b, _CMP_UNORD_Q)); }

	template<unsigned nbits, unsigned es, typename bt>
	struct strip_of_values {
		using Posit = posit<nbits, es, bt>;
		using Block = block<nbits, es>;
		using L = typename Block::L;
		using V = typename Block::V;
		using Element = typename L::Real;
		// elements in two registers, in a block and in a strip
		static constexpr std::size_t W = L::W, pair = 2u * W, whole = Block::parts * W, size = 1024u / sizeof(Element);

		using Operations = operations<nbits, es>;
		using add  = typename Operations::template arithmetic<posit_native::operation::add>;
		using sub  = typename Operations::template arithmetic<posit_native::operation::sub>;
		using mul  = typename Operations::template arithmetic<posit_native::operation::mul>;
		using div  = typename Operations::template arithmetic<posit_native::operation::div, reading::value>;
		using sqrt = typename Operations::sqrt;
		using fma  = typename Operations::fma;
		using fmma = typename Operations::fmma;
		// results that need no rounding
		struct negate { POSIT_AVX2_INLINE static V exact(V a) noexcept { return L::sub(L::zero(), a); } };      // there is no -0
		struct abs    { POSIT_AVX2_INLINE static V exact(V a) noexcept { return magnitude(a); } };
		struct min    { POSIT_AVX2_INLINE static V exact(V a, V b) noexcept { return smaller(a, b); } };
		struct max    { POSIT_AVX2_INLINE static V exact(V a, V b) noexcept { return larger(a, b); } };

		static constexpr std::size_t filled(std::size_t n) noexcept { return (n + whole - 1u) / whole * whole; }
		static Element constant(const Posit& p) noexcept { return static_cast<Element>(double(p)); }

		POSIT_AVX2 static void read(std::size_t n, Element* r, const Posit* p) noexcept {
			std::size_t i = 0;
			for (; i + whole <= n; i += whole) read_block(r + i, load_register(p + i));
			if (i < n) read_block(r + i, load_few(p + i, (n - i) * sizeof(Posit)));
		}
		POSIT_AVX2 static void write(std::size_t n, Posit* r, const Element* a) noexcept {
			std::size_t i = 0;
			for (; i + whole <= n; i += whole) store_register(r + i, write_block(a + i));
			if (i < n) store_few(r + i, (n - i) * sizeof(Posit), write_block(a + i));
		}
		/// r[i] = Op(x[i]...); an x is a pointer, or a value for all elements. n is a number of whole blocks, and r may be an x
		template<typename Op, typename... X>
		POSIT_AVX2 static void compute(std::size_t n, Element* r, const X... x) noexcept {
			for (std::size_t i = 0; i < n; i += pair) {
				const two t = result<Op>(at(x, i)...);
				L::store(r + i, t.v[0]); L::store(r + i + W, t.v[1]);
			}
		}

	private:
		struct two { V v[2]; };
		POSIT_AVX2_INLINE static two at(const Element* p, std::size_t i) noexcept { return { { L::load(p + i), L::load(p + i + W) } }; }
		POSIT_AVX2_INLINE static two at(const Element& a, std::size_t) noexcept { return { { L::all(&a), L::all(&a) } }; }

		POSIT_AVX2_INLINE static void read_block(Element* r, __m256i x) noexcept {
			const Block b = Block::template read<reading::or_nan>(x);
			for (std::size_t part = 0; part < Block::parts; ++part) L::store(r + part * W, b.v[part]);
		}
		POSIT_AVX2_INLINE static __m256i write_block(const Element* a) noexcept {
			V t[Block::parts];
			for (std::size_t part = 0; part < Block::parts; ++part) { const V v = L::load(a + part * W); t[part] = add_to_addend(Block::addend(v), v); }
			return Block::write(t);
		}

		template<typename Op, typename... X>
		POSIT_AVX2_INLINE static two result(const X&... x) noexcept {
			if constexpr (requires { Op::exact(x.v[0]...); }) return { { Op::exact(x.v[0]...), Op::exact(x.v[1]...) } };
			else {
				const auto s0 = Op::native(x.v[0]...), s1 = Op::native(x.v[1]...);
				const auto by = spacing<nbits, es, L>::of(s0.s, s1.s);
				two t = { { L::sub(Op::rounded(s0, by.m[0], x.v[0]...), by.m[0]), L::sub(Op::rounded(s1, by.m[1], x.v[1]...), by.m[1]) } };
				__m256i outside = by.outside;
				if constexpr (std::is_same_v<Op, div>) outside = _mm256_or_si256(outside, any_nan(s0.rest, s1.rest));    // where the divisor is 0
				if (_mm256_movemask_epi8(outside) != 0) [[unlikely]] {
					t.v[0] = Op::rounded(s0, Block::addend(s0.s), x.v[0]...);
					t.v[1] = Op::rounded(s1, Block::addend(s1.s), x.v[1]...);
					read_sums<nbits, es, L>(t.v);
					t.v[0] = L::add(t.v[0], L::sub(s0.s, s0.s)); t.v[1] = L::add(t.v[1], L::sub(s1.s, s1.s));     // NaN for infinities and NaN
				}
				return t;
			}
		}
	};

	///////////////////////////////////////////////////////////////////
	///   and 8 bits have encodings, as an operation is a look-up

	template<unsigned es, typename bt>
	struct strip_of_encodings {
		using Posit = posit<8u, es, bt>;
		using Block = block<8u, es>;
		using Element = Posit;
		static constexpr std::size_t size = 512u;

		// an operation is a function of registers of encodings, and says what an operand is
		struct on_encodings {
			POSIT_AVX2_INLINE static elements<Posit> operand(const Posit* p) noexcept { return { p }; }
			POSIT_AVX2_INLINE static repeated operand(const Posit& v) noexcept { return { broadcast(v) }; }
		};
		using operation = posit_native::operation;
		struct add  : on_encodings { static from_pairs<false> function() noexcept { return { pair_table<operation::add, es>() }; } };
		struct sub  : on_encodings { static from_pairs<true> function() noexcept { return { pair_table<operation::add, es>() }; } };
		struct mul  : on_encodings { static from_pairs<false> function() noexcept { return { pair_table<operation::mul, es>() }; } };
		struct div  : on_encodings { static from_pairs<false> function() noexcept { return { pair_table<operation::div, es>() }; } };
		struct sqrt : on_encodings { static from_bytes function() noexcept { return { root_table<es>() }; } };
		struct fma  : in_blocks<Block, typename operations<8u, es>::fma> { static fma function() noexcept { return {}; } };
		struct fmma : in_blocks<Block, typename operations<8u, es>::fmma> { static fmma function() noexcept { return {}; } };
		// encodings have the order of the values, and NaR is the smallest
		struct negate : on_encodings {
			static negate function() noexcept { return {}; }
			POSIT_AVX2_INLINE __m256i operator()(__m256i a) const noexcept { return _mm256_sub_epi8(_mm256_setzero_si256(), a); }
		};
		struct abs : on_encodings {
			static abs function() noexcept { return {}; }
			POSIT_AVX2_INLINE __m256i operator()(__m256i a) const noexcept { return _mm256_abs_epi8(a); }
		};
		struct min : on_encodings {
			static min function() noexcept { return {}; }
			POSIT_AVX2_INLINE __m256i operator()(__m256i a, __m256i b) const noexcept { return _mm256_min_epi8(a, b); }
		};
		struct max : on_encodings {
			static max function() noexcept { return {}; }
			POSIT_AVX2_INLINE __m256i operator()(__m256i a, __m256i b) const noexcept {
				return Block::nar_if(_mm256_max_epi8(a, b), _mm256_or_si256(Block::size(a), Block::size(b)));
			}
		};

		static constexpr std::size_t filled(std::size_t n) noexcept { return n; }
		static const Posit& constant(const Posit& p) noexcept { return p; }
		static void read(std::size_t n, Posit* r, const Posit* p) noexcept { std::copy(p, p + n, r); }
		static void write(std::size_t n, Posit* r, const Posit* a) noexcept { std::copy(a, a + n, r); }
		template<typename Op, typename... X>
		POSIT_AVX2 static void compute(std::size_t n, Posit* r, const X&... x) noexcept { each(n, Op::function(), r, Op::operand(x)...); }
	};

	///////////////////////////////////////////////////////////////////
	///   strips

	template<typename Posit> class strip;

	template<unsigned nbits, unsigned es, typename bt>
	class strip<posit<nbits, es, bt>> {
		using Posit   = posit<nbits, es, bt>;
		using Form    = typename std::conditional_t<nbits == 8u, std::type_identity<strip_of_encodings<es, bt>>, std::type_identity<strip_of_values<nbits, es, bt>>>::type;
		using Element = typename Form::Element;

		alignas(32) Element x_[Form::size];
		std::size_t n_;                                        // elements in use

		static const Element* operand(const strip& x) noexcept { return x.x_; }
		static Element operand(const Posit& x) noexcept { return Form::constant(x); }

		template<typename Op, typename... X>
		strip(Op, std::size_t n, const X&... x) noexcept : n_(n) { Form::template compute<Op>(n, x_, operand(x)...); }
		template<typename Op, typename X>
		strip& change(Op, const X& x) noexcept { Form::template compute<Op>(n_, x_, operand(*this), operand(x)); return *this; }

	public:
		static constexpr std::size_t size = Form::size;       // elements at most

		/// from and to n encodings
		strip(std::size_t n, const Posit* p) noexcept : n_(Form::filled(n)) { Form::read(n, x_, p); }
		void to(std::size_t n, Posit* p) const noexcept { Form::write(n, p, x_); }

		strip(const strip& x) noexcept : n_(x.n_) { std::copy(x.x_, x.x_ + n_, x_); }
		strip& operator=(const strip& x) noexcept { n_ = x.n_; if (this != &x) std::copy(x.x_, x.x_ + n_, x_); return *this; }

		#define POSIT_STRIP_OPERATOR(symbol, op)                                                                                \
		friend strip operator symbol(const strip& a, const strip& b) noexcept { return strip(typename Form::op{}, a.n_, a, b); } \
		friend strip operator symbol(const strip& a, const Posit& b) noexcept { return strip(typename Form::op{}, a.n_, a, b); } \
		friend strip operator symbol(const Posit& a, const strip& b) noexcept { return strip(typename Form::op{}, b.n_, a, b); } \
		strip& operator symbol##=(const strip& b) noexcept { return change(typename Form::op{}, b); }                           \
		strip& operator symbol##=(const Posit& b) noexcept { return change(typename Form::op{}, b); }
		POSIT_STRIP_OPERATOR(+, add)
		POSIT_STRIP_OPERATOR(-, sub)
		POSIT_STRIP_OPERATOR(*, mul)
		POSIT_STRIP_OPERATOR(/, div)
		#undef POSIT_STRIP_OPERATOR

		friend strip operator-(const strip& a) noexcept { return strip(typename Form::negate{}, a.n_, a); }
		friend strip abs(const strip& a) noexcept { return strip(typename Form::abs{}, a.n_, a); }
		friend strip sqrt(const strip& a) noexcept { return strip(typename Form::sqrt{}, a.n_, a); }
		#define POSIT_STRIP_MINMAX(op)                                                                                          \
		friend strip op(const strip& a, const strip& b) noexcept { return strip(typename Form::op{}, a.n_, a, b); }              \
		friend strip op(const strip& a, const Posit& b) noexcept { return strip(typename Form::op{}, a.n_, a, b); }              \
		friend strip op(const Posit& a, const strip& b) noexcept { return strip(typename Form::op{}, b.n_, a, b); }
		POSIT_STRIP_MINMAX(min)
		POSIT_STRIP_MINMAX(max)
		#undef POSIT_STRIP_MINMAX

		/// a b + c and a b + c d, rounded once. The operands are strips and posits, but not posits alone
		template<typename A, typename B, typename C>
		static strip fused(const A& a, const B& b, const C& c) noexcept { return strip(typename Form::fma{}, elements_in(a, b, c), a, b, c); }
		template<typename A, typename B, typename C, typename D>
		static strip fused(const A& a, const B& b, const C& c, const D& d) noexcept { return strip(typename Form::fmma{}, elements_in(a, b, c, d), a, b, c, d); }

	private:
		static std::size_t elements_in(const strip& x) noexcept { return x.n_; }
		static std::size_t elements_in(const Posit&) noexcept { return 0u; }
		template<typename... X>
		static std::size_t elements_in(const X&... x) noexcept { return std::max({ elements_in(x)... }); }
	};

	// the type of a strip among other operands
	template<typename... X> struct strip_among {};
	template<typename Posit, typename... X> struct strip_among<strip<Posit>, X...> { using type = strip<Posit>; };
	template<unsigned nbits, unsigned es, typename bt, typename... X> struct strip_among<posit<nbits, es, bt>, X...> : strip_among<X...> {};

	template<typename A, typename B, typename C, typename Strip = typename strip_among<A, B, C>::type>
	inline Strip fma(const A& a, const B& b, const C& c) noexcept { return Strip::fused(a, b, c); }
	template<typename A, typename B, typename C, typename D, typename Strip = typename strip_among<A, B, C, D>::type>
	inline Strip fmma(const A& a, const B& b, const C& c, const D& d) noexcept { return Strip::fused(a, b, c, d); }

	///////////////////////////////////////////////////////////////////
	///   arrays through strips

	namespace transforming {
		// one result, or a tuple of them
		template<typename Posit>
		inline void write(std::size_t n, Posit* r, std::size_t at, const strip<Posit>& x) noexcept { x.to(n, r + at); }
		template<typename... Posit>
		inline void write(std::size_t n, const std::tuple<Posit*...>& r, std::size_t at, const std::tuple<strip<Posit>...>& x) noexcept {
			[&]<std::size_t... i>(std::index_sequence<i...>) { (std::get<i>(x).to(n, std::get<i>(r) + at), ...); }(std::index_sequence_for<Posit...>{});
		}
	}
#endif

	namespace transforming {
		template<typename Posit>
		inline void assign(Posit* r, std::size_t at, const Posit& x) noexcept { r[at] = x; }
		template<typename... Posit>
		inline void assign(const std::tuple<Posit*...>& r, std::size_t at, const std::tuple<Posit...>& x) noexcept {
			[&]<std::size_t... i>(std::index_sequence<i...>) { ((std::get<i>(r)[at] = std::get<i>(x)), ...); }(std::index_sequence_for<Posit...>{});
		}
	}

	/// r[i] = f(x[i]...) for i < n, where f is a function of strips and of single posits, as described above. r is a pointer,
	/// or a tuple of pointers for a function that returns a tuple. A result may be stored where an operand was
	template<typename F, typename Results, unsigned nbits, unsigned es, typename bt, typename... More>
	inline void transform(std::size_t n, F f, const Results& r, const posit<nbits, es, bt>* x, const More*... more) {
		using Posit = posit<nbits, es, bt>;
		static_assert((std::is_same_v<More, Posit> && ...), "transform: all operands are of one type");
#if POSIT_BATCH_AVX2
		if constexpr (vectorizable<nbits, es, bt>) {
			if (use_vectors<nbits, es, bt>(n)) {
				using Strip = strip<Posit>;
				for (std::size_t i = 0; i < n; i += Strip::size) {
					const std::size_t m = std::min(Strip::size, n - i);
					transforming::write(m, r, i, f(Strip(m, x + i), Strip(m, more + i)...));
				}
				return;
			}
		}
#endif
		for (std::size_t i = 0; i < n; ++i) transforming::assign(r, i, f(x[i], more[i]...));
	}

}}} // namespace sw::universal::posit_batch
