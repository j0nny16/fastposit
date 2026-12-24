#pragma once
// elementwise.hpp: the same operation on every element of posit arrays, each result rounded once
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The operands are floats (8-bit posits) or doubles, and the native result is t with an error e that is
// known exactly. Where e could matter, t moves to its odd neighbor on the side of e: no posit and no
// tie between two posits is odd, so rounding that to a posit rounds the exact result. The results are
// those of the scalar operators, bit for bit, NaR included.
//
// Without AVX2, and for configurations without vector code, the functions loop over the scalar operators.
// Arrays may overlap only when they are the same.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <universal/number/posit/batch/vector_codec.hpp>

namespace sw { namespace universal { namespace posit_batch {

#if POSIT_BATCH_AVX2

	// 8-bit posits compute in floats: 24 bits are more than twice their 6, and their products are floats
	template<unsigned nbits>
	using element_lanes = std::conditional_t<(nbits == 8u), single_lanes, double_lanes>;

	// The operations. Sums need no correction: a posit far from 1 has fewer bits, so when a sum has too many
	// for the native type, the smaller operand is less than half of what would take the sum from the larger
	// one to a tie. That holds for es <= 3 and all scales of the operands. For at most 16 bits, products,
	// quotients and roots that are not exact are further from a tie than a rounding error as well
	template<unsigned nbits, typename L>
	struct operations {
		using V = typename L::V;
		static constexpr bool narrow = nbits <= 16u;

		struct add { POSIT_AVX2_INLINE static V apply(V a, V b) noexcept { return L::add(a, b); } };
		struct sub { POSIT_AVX2_INLINE static V apply(V a, V b) noexcept { return L::sub(a, b); } };
		struct mul {
			POSIT_AVX2_INLINE static V apply(V a, V b) noexcept {
				const V t = L::mul(a, b);
				if constexpr (narrow) return t;
				else return L::to_odd(t, L::fms(a, b, t));
			}
		};
		struct div {
			POSIT_AVX2_INLINE static V apply(V a, V b) noexcept {
				const V t = L::div(a, b);
				if constexpr (narrow) return t;
				else return L::to_odd(t, L::flip(L::fnma(t, b, a), b));      // the remainder is exact
			}
		};
		struct sqrt {
			POSIT_AVX2_INLINE static V apply(V a) noexcept {
				const V t = L::sqrt(a);
				if constexpr (narrow) return t;
				else return L::to_odd(t, L::fnma(t, t, a));
			}
		};
		/// a b + c
		struct fma {
			POSIT_AVX2_INLINE static V apply(V a, V b, V c) noexcept {
				V t = L::mul(a, b);
				if constexpr (narrow) { const V e = add_exactly<L>(t, c); return L::to_odd(t, e); }
				else return sum(c, t, L::fms(a, b, t));
			}
		};
		/// a b + c d
		struct fmma {
			POSIT_AVX2_INLINE static V apply(V a, V b, V c, V d) noexcept {
				V t = L::mul(a, b);
				const V s = L::mul(c, d);
				if constexpr (narrow) { const V e = add_exactly<L>(t, s); return L::to_odd(t, e); }
				else {
					// t + s + two errors: the errors, much smaller, are added first
					V low = L::fms(a, b, t);
					const V last = add_exactly<L>(low, L::fms(c, d, s));
					const V e = add_exactly<L>(t, s);
					return sum4(t, e, low, last);
				}
			}
		};

	private:
		// x + t + e, with e an error of t
		POSIT_AVX2_INLINE static V sum(V x, V t, V e) noexcept {
			V low = add_exactly<L>(x, t);
			const V last = add_exactly<L>(low, e);
			const V rest = add_exactly<L>(x, low);
			return L::to_odd(x, L::add(rest, last));
		}
		// t + e + low + last, e an error of t, last one of low
		POSIT_AVX2_INLINE static V sum4(V t, V e, V low, V last) noexcept {
			const V e1 = add_exactly<L>(low, e);
			V r = add_exactly<L>(t, low);
			const V e2 = add_exactly<L>(last, e1);
			const V e3 = add_exactly<L>(r, last);
			const V e4 = add_exactly<L>(t, r);
			return L::to_odd(t, L::add(e4, L::add(e3, e2)));
		}
	};

	// what an operation reads: an array, or one value for all elements, decoded once
	template<unsigned nbits, unsigned es, typename bt>
	struct operands {
		using Posit = posit<nbits, es, bt>;
		using E = eight<nbits, es, element_lanes<nbits>>;
		static_assert(sizeof(Posit) * 8u == nbits);
		struct array {
			const Posit* p;
			POSIT_AVX2_INLINE E get(std::size_t i) const noexcept { return E::load(p + i); }
			POSIT_AVX2_INLINE E get(std::size_t i, std::size_t count) const noexcept {
				alignas(32) unsigned char part[8u * sizeof(Posit)] = {};
				std::memcpy(part, p + i, count * sizeof(Posit));
				return E::load(part);
			}
		};
		struct value {
			E e;
			POSIT_AVX2_INLINE const E& get(std::size_t) const noexcept { return e; }
			POSIT_AVX2_INLINE const E& get(std::size_t, std::size_t) const noexcept { return e; }
		};
		POSIT_AVX2_INLINE static array prepare(const Posit* p) noexcept { return { p }; }
		POSIT_AVX2_INLINE static value prepare(const Posit& v) noexcept {
			alignas(32) unsigned char all[8u * sizeof(Posit)];
			for (unsigned k = 0; k < 8u; ++k) std::memcpy(all + k * sizeof(Posit), &v, sizeof(Posit));
			return { E::load(all) };
		}
		template<typename Op, typename... Loaded>
		POSIT_AVX2_INLINE static E apply(const Loaded&... a) noexcept {
			E y;
			for (std::size_t part = 0; part < E::parts; ++part) y.v[part] = Op::apply(a.v[part]...);
			return y;
		}
		template<typename Op, typename... Prepared>
		POSIT_AVX2_INLINE static void loop(std::size_t n, Posit* r, const Prepared&... x) noexcept {
			std::size_t i = 0;
			for (; i + 8u <= n; i += 8u) apply<Op>(x.get(i)...).store(r + i);
			if (i < n) {
				alignas(32) unsigned char part[8u * sizeof(Posit)];
				apply<Op>(x.get(i, n - i)...).store(part);
				std::memcpy(static_cast<void*>(r + i), part, (n - i) * sizeof(Posit));
			}
		}
	};

	/// r[i] = Op(x[i]...) for n elements; an x is a pointer, or a value for all elements
	template<typename Op, unsigned nbits, unsigned es, typename bt, typename... Operands>
	POSIT_AVX2 inline void transform(std::size_t n, posit<nbits, es, bt>* r, const Operands&... x) noexcept {
		using O = operands<nbits, es, bt>;
		O::template loop<Op>(n, r, O::prepare(x)...);
	}

	template<unsigned nbits, unsigned es, typename bt>
	inline bool use_vectors(std::size_t n) noexcept {
		if constexpr (vectorizable<nbits, es, bt>) return n >= 4u && available();
		else return false;
	}

	// calls transform where there is vector code for the configuration
	#define POSIT_BATCH_TRANSFORM(op, ...)                                                             \
		if constexpr (vectorizable<nbits, es, bt>) {                                                   \
			if (use_vectors<nbits, es, bt>(n)) {                                                       \
				using Ops = operations<nbits, element_lanes<nbits>>;                                   \
				transform<typename Ops::op>(n, r, __VA_ARGS__);                                        \
				return;                                                                                \
			}                                                                                          \
		}
#else
	#define POSIT_BATCH_TRANSFORM(op, ...)
#endif // POSIT_BATCH_AVX2

	///////////////////////////////////////////////////////////////////
	///   the operations on arrays

	#define POSIT_BATCH_BINARY(op, expression_array, expression_value)                                 \
	template<unsigned nbits, unsigned es, typename bt>                                                 \
	inline void op(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b, posit<nbits, es, bt>* r) { \
		using P = posit<nbits, es, bt>;                                                                \
		POSIT_BATCH_TRANSFORM(op, a, b)                                                                \
		for (std::size_t i = 0; i < n; ++i) r[i] = P(expression_array);                                \
	}                                                                                                  \
	template<unsigned nbits, unsigned es, typename bt>                                                 \
	inline void op(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>& value, posit<nbits, es, bt>* r) { \
		using P = posit<nbits, es, bt>;                                                                \
		const P b = value;   /* which may be an element of r */                                        \
		POSIT_BATCH_TRANSFORM(op, a, b)                                                                \
		for (std::size_t i = 0; i < n; ++i) r[i] = P(expression_value);                                \
	}

	/// r[i] = a[i] + b[i], or a[i] + b for one value b; the same for sub, mul and div
	POSIT_BATCH_BINARY(add, a[i] + b[i], a[i] + b)
	POSIT_BATCH_BINARY(sub, a[i] - b[i], a[i] - b)
	POSIT_BATCH_BINARY(mul, a[i] * b[i], a[i] * b)
	POSIT_BATCH_BINARY(div, a[i] / b[i], a[i] / b)
	#undef POSIT_BATCH_BINARY

	/// r[i] = sqrt(a[i])
	template<unsigned nbits, unsigned es, typename bt>
	inline void sqrt(std::size_t n, const posit<nbits, es, bt>* a, posit<nbits, es, bt>* r) {
		POSIT_BATCH_TRANSFORM(sqrt, a)
		for (std::size_t i = 0; i < n; ++i) r[i] = sw::universal::sqrt(a[i]);
	}

	/// r[i] = a[i] b[i] + c[i], rounded once
	template<unsigned nbits, unsigned es, typename bt>
	inline void fma(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b, const posit<nbits, es, bt>* c, posit<nbits, es, bt>* r) {
		POSIT_BATCH_TRANSFORM(fma, a, b, c)
		for (std::size_t i = 0; i < n; ++i) r[i] = sw::universal::fma(a[i], b[i], c[i]);
	}
	/// r[i] = a[i] scale + c[i], rounded once: an axpy
	template<unsigned nbits, unsigned es, typename bt>
	inline void fma(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>& scale, const posit<nbits, es, bt>* c, posit<nbits, es, bt>* r) {
		const posit<nbits, es, bt> b = scale;
		POSIT_BATCH_TRANSFORM(fma, a, b, c)
		for (std::size_t i = 0; i < n; ++i) r[i] = sw::universal::fma(a[i], b, c[i]);
	}
	/// r[i] = a[i] scale + c for one value c, rounded once
	template<unsigned nbits, unsigned es, typename bt>
	inline void fma(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>& scale, const posit<nbits, es, bt>& c, posit<nbits, es, bt>* r) {
		const posit<nbits, es, bt> b = scale, d = c;
		POSIT_BATCH_TRANSFORM(fma, a, b, d)
		for (std::size_t i = 0; i < n; ++i) r[i] = sw::universal::fma(a[i], b, d);
	}
	/// r[i] = a[i] alpha + b[i] beta, rounded once
	template<unsigned nbits, unsigned es, typename bt>
	inline void fmma(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>& alpha, const posit<nbits, es, bt>* b, const posit<nbits, es, bt>& beta, posit<nbits, es, bt>* r) {
		const posit<nbits, es, bt> s = alpha, t = beta;
		POSIT_BATCH_TRANSFORM(fmma, a, s, b, t)
		for (std::size_t i = 0; i < n; ++i) r[i] = sw::universal::fmma(a[i], s, b[i], t);
	}
	#undef POSIT_BATCH_TRANSFORM

	///////////////////////////////////////////////////////////////////
	///   conversions of arrays

#if POSIT_BATCH_AVX2
	namespace converting {
		template<typename T> struct is_vector_posit : std::false_type {};
		template<unsigned nbits, unsigned es, typename bt> struct is_vector_posit<posit<nbits, es, bt>> : std::bool_constant<vectorizable<nbits, es, bt>> {};
		template<typename T> inline constexpr bool native = std::is_same_v<T, float> || std::is_same_v<T, double>;

		// eight elements in doubles. Every value is a double
		template<typename T>
		struct element {
			POSIT_AVX2_INLINE static eight_doubles load(const T* p) noexcept {
				if constexpr (std::is_same_v<T, float>) return { _mm256_cvtps_pd(_mm_loadu_ps(p)), _mm256_cvtps_pd(_mm_loadu_ps(p + 4)) };
				else return { _mm256_loadu_pd(p), _mm256_loadu_pd(p + 4) };
			}
			POSIT_AVX2_INLINE static void store(T* p, const eight_doubles& d) noexcept {
				if constexpr (std::is_same_v<T, float>) { _mm_storeu_ps(p, _mm256_cvtpd_ps(d.lo)); _mm_storeu_ps(p + 4, _mm256_cvtpd_ps(d.hi)); }
				else { _mm256_storeu_pd(p, d.lo); _mm256_storeu_pd(p + 4, d.hi); }
			}
		};
		template<unsigned nbits, unsigned es, typename bt>
		struct element<posit<nbits, es, bt>> {
			using Posit = posit<nbits, es, bt>;
			POSIT_AVX2_INLINE static eight_doubles load(const Posit* p) noexcept { return decode_pd<nbits, es>(load_encodings<nbits>(p)); }
			POSIT_AVX2_INLINE static void store(Posit* p, const eight_doubles& d) noexcept { store_encodings<nbits>(p, encode_pd<nbits, es>(d.lo, d.hi)); }
		};
		template<typename From, typename To>
		POSIT_AVX2 inline void loop(std::size_t n, const From* a, To* r) noexcept {
			std::size_t i = 0;
			for (; i + 8u <= n; i += 8u) element<To>::store(r + i, element<From>::load(a + i));
			if (i < n) {
				alignas(32) unsigned char from[8u * sizeof(From)] = {}, to[8u * sizeof(To)];
				std::memcpy(from, static_cast<const void*>(a + i), (n - i) * sizeof(From));
				element<To>::store(reinterpret_cast<To*>(to), element<From>::load(reinterpret_cast<const From*>(from)));
				std::memcpy(static_cast<void*>(r + i), to, (n - i) * sizeof(To));
			}
		}
	}
#endif

	/// r[i] = To(a[i]) between posits of any two configurations, or a posit and float or double
	template<typename From, typename To>
	inline void convert(std::size_t n, const From* a, To* r) {
#if POSIT_BATCH_AVX2
		using namespace converting;
		if constexpr ((is_vector_posit<From>::value && (is_vector_posit<To>::value || native<To>)) || (native<From> && is_vector_posit<To>::value)) {
			if (n >= 4u && available()) { loop(n, a, r); return; }
		}
#endif
		for (std::size_t i = 0; i < n; ++i) r[i] = To(a[i]);
	}

}}} // namespace sw::universal::posit_batch
