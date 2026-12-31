#!/usr/bin/env python3
"""Do the checks notice a wrong library? Each entry below plants one bug in a copy of the headers, builds the
program that should notice it, and expects that program to fail.

usage: mutation_check.py [word|native|unpacked|vectors|functions|quire ...] [first=0] [last=...] [only=3,17] [jobs=4] [copy=<working copy>]
   word       the integer arithmetic in posit_word.hpp, through verify compiled with POSIT_NATIVE_ARITHMETIC=0
   native     the arithmetic with doubles in posit_native.hpp
   unpacked   the unpacked type in unpacked.hpp
   vectors    the array code below batch/
   quire      sums and products in the quire, and the table of roots
   functions  the mathematical functions below math/
Without a name all of them run. Those that go through verify need the finished build of all.sh g++.
"""
import concurrent.futures, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OPTIONS = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
COPY = os.path.abspath(OPTIONS.get("copy", ROOT))
BUILD = os.path.join(HERE, "build", "g++", "CMakeFiles")
POSIT = "universal/number/posit/"
WORD, NATIVE, UNPACKED = POSIT + "posit_word.hpp", POSIT + "posit_native.hpp", POSIT + "unpacked.hpp"

# An entry: file, who should notice, original text, planted bug. Who should notice is a group of verify with its
# configurations, or a program with flags for the compiler and arguments: "name flags : arguments". Several in a list are
# tried in turn.
P8, P16, P32 = ("p8", "8,0,8,1,8,2"), ("p16", "16,1,16,2"), ("p32", "32,2")
M16 = ("m16", "16,1")                          # the functions, through verify_math
WORD_BUGS = [
    (WORD, P16, "word(rest + (r & 1u) > (word(1) << 63))", "word(rest > (word(1) << 63))"),              # ties go down
    (WORD, P32, "word(rest + (r & 1u) > (word(1) << 63))", "word(rest >= (word(1) << 63))"),             # ties go up
    (WORD, P32, "v = (v >> es) | (v & low) |", "v = (v >> es) |"),                                       # bits pushed out by the exponent are lost
    (WORD, P32, "return (v >> d) | sword((word(v) & ((word(1) << d) - 1u)) != 0u);", "return v >> d;"),  # fma without a sticky bit
    (WORD, P32, "| word(n - q * d != 0u)", ""),                                                          # quotient without a sticky bit
    (WORD, P32, "(d < 60) ? d : 60", "(d < 24) ? d : 24"),                                               # a small operand counted too large
    (WORD, P16, "(zeros ? word(1) : maxpos<nbits>)", "(zeros ? word(1) : maxpos<nbits> - 1u)"),          # saturates one below maxpos
    (WORD, P16, "(zeros ? word(1) : maxpos<nbits>)", "(zeros ? word(0) : maxpos<nbits>)"),               # underflows to zero
    (WORD, P32, "(r << 1) | word(r * r != n)", "(r << 1)"),                                              # root without a sticky bit
    (WORD, P32, "if (r * r > n) --r;", "if (false) --r;"),                                               # root not corrected
    (WORD, P32, "(fraction >> 2) | (fraction & 3u)", "(fraction >> 2)"),                                 # double's last two bits lost
    (WORD, P8, "word(1023) << 52", "word(1022) << 52"),                                                  # to_double off by a factor of two
    (WORD, P8, "if (isnar<nbits>(a) || isnar<nbits>(b)) return nar<nbits>;\n\t\t\treturn (a | b)", "return (a | b)"),   # NaR + x = NaR | x
]
def sized(program, size, arguments=""):
    """a program of this folder, built for one size of posits"""
    return f"{program} -DSIZE={size} : {arguments or size}"
def regression(path, flags=""):
    """a regression test of the library itself, by its path below static/tapered/posit"""
    return f"static/tapered/posit/{path} {flags}".strip() + " : "
CODEC8, CODEC16, CODEC32 = sized("codec", 8), sized("codec", 16), sized("codec", 32, "32 parts=256")
EACH8, EACH16, EACH32 = (sized("elementwise", n) for n in (8, 16, 32))
DOTS = sized("elementwise", 0, "dot")
CHAIN8, CHAIN16, CHAIN32 = (sized("programs", n, "3000") for n in (8, 16, 32))
SUMS8, SUMS16, SUMS32 = (sized("batch", n, "2") for n in (8, 16, 32))
LONG = [regression("arithmetic/batch_sums.cpp", "-march=native -DREGRESSION_LEVEL_OVERRIDE -DREGRESSION_LEVEL_1=1"), SUMS8]
VECTOR_BUGS = [(POSIT + "batch/" + name, *entry) for name, entries in {
    "vector_codec.hpp": (
        (CODEC16, "return _mm256_andnot_ps(_mm256_cmp_ps(f, _mm256_setzero_ps(), _CMP_EQ_OQ), t);", "return t;"),   # zero becomes minpos
        (CODEC32, "return _mm256_andnot_pd(_mm256_cmp_pd(d, _mm256_setzero_pd(), _CMP_EQ_OQ), t);", "return t;"),
        (CODEC32, "_mm256_add_pd(addend, _mm256_min_pd(x, _mm256_set1_pd(std::numeric_limits<double>::infinity())))", "[&]() POSIT_AVX2 { __m256d t; __asm__(\"vaddpd {%2, %1, %0|%0, %1, %2}\" : \"=x\"(t) : \"x\"(x), \"x\"(addend)); return t; }()"),   # which of two NaN remains
        # reading
        (CODEC32, "z = _mm256_andnot_si256(_mm256_srli_epi32(z, 1), z);", ""),                                # the count of leading zeros rounds up
        (CODEC32, "if constexpr (zero_apart) upper = _mm256_sign_epi32(upper, m);", ""),                      # zero
        (CODEC16, "_mm256_sign_epi32(bits, z), _mm256_and_si256(x, sign)", "bits, _mm256_and_si256(x, sign)"),
        (CODEC16, "_mm256_or_si256(bits, _mm256_cmpeq_epi32(x, sign))", "bits"),                              # NaR
    ),
    "blocks.hpp": (
        (EACH16, "_mm256_srai_epi32(r, 31)), _mm256_min_epu32", "_mm256_setzero_si256()), _mm256_min_epu32"),   # to odd: only away from zero
        (EACH16, "_mm256_min_epu32(r, _mm256_set1_epi32(1))", "_mm256_setzero_si256()"),                      # not to odd
        (EACH32, "_mm256_srli_epi64(r, 63)), _mm256_srli_epi64(r, 61)", "_mm256_setzero_si256()), _mm256_srli_epi64(r, 61)"),
        (EACH32, "_mm256_srli_epi64(r, 63)), _mm256_srli_epi64(r, 61)", "_mm256_srli_epi64(r, 63)), _mm256_setzero_si256()"),
        (EACH16, "_mm256_sign_epi32(_mm256_castps_si256(rest), _mm256_castps_si256(s))", "_mm256_castps_si256(rest)"),   # the rest of a negative sum
        (EACH32, "_mm256_sign_epi32(_mm256_castpd_si256(rest), _mm256_castpd_si256(s))", "_mm256_castpd_si256(rest)"),
        (EACH16, "_mm256_or_si256(_mm256_andnot_si256(all, r), _mm256_slli_epi16(all, 15))", "_mm256_andnot_si256(all, r)"),   # NaR
        (CHAIN32, "[[unlikely]] d.upper = _mm256_or_si256(d.upper, _mm256_srai_epi32(m, 31));", ";"),
        (CHAIN16, "if ((unsigned(_mm256_movemask_epi8(m)) & 0xAAAAAAAAu) != 0u) [[unlikely]]", "if (false)"),
        (EACH8, "std::memcpy(&a, first, 4u); std::memcpy(&b, first + bytes - 4u, 4u);\n\t\t\treturn", "std::memcpy(&a, first, 4u); b = a;\n\t\t\treturn"),   # short arrays
    ),
    "elementwise.hpp": (
        (EACH16, "if constexpr (op == operation::mul) return L::fma(a, b, addend);", "if constexpr (op == operation::mul) return L::add(x.s, addend);"),   # a product rounded twice
        (EACH32, "if constexpr (op == operation::mul) return L::fma(a, b, addend);", "if constexpr (op == operation::mul) return L::add(x.s, addend);"),
        (EACH32, "else if constexpr (sum || narrow) return", "else if constexpr (true) return"),              # a quotient
        (EACH32, "narrow ? x.s : to_odd(x.s, x.rest)", "x.s"),                                                # a root
        (EACH16, "return op == operation::div ? any_nar(a, b) | Block::zeros(b) : any_nar(a, b);", "return any_nar(a, b);"),   # x / 0
        (EACH16, "((r = Block::sign(r, k.x)), ...);", "{ const __m256i x[] = { k.x... }; r = Block::sign(r, x[0]); }"),   # one of two signs
        (CHAIN32, "how == reading::value ? toward(rest, a) : rest", "rest"),                                  # the sign of a quotient's rest
        ([EACH8, EACH16], "const V e = add_exactly<L>(s, c); return { s, e };", "s = L::add(s, c); return { s, L::zero() };"),   # a b + c: a tie and a tiny addend
        (EACH32, "const V e = L::add(add_exactly<L>(s, c), lost), t", "const V e = add_exactly<L>(s, c), t"),     # the error of the product
        (EACH32, "return { t, L::sub(e, L::sub(t, s)) };", "return { t, L::zero() };"),
        ([EACH8, EACH16], "const V e = add_exactly<L>(s, p); return { s, e };", "s = L::add(s, p); return { s, L::zero() };"),   # a b + c d
        (EACH32, "L::add(L::sub(e, L::sub(t, s)), L::add(more, last))", "L::zero()"),
        ([EACH16, CHAIN16], "return between<1>(s, addend);", "return between<0>(s, addend);"),                # a b + c rounded twice
        ([EACH32, CHAIN32], "return between<1>(s, addend);", "return between<0>(s, addend);"),
        ([EACH32, CHAIN32], "between<exact_products ? 1 : 3>", "between<0>"),                                 # and a b + c d
        (EACH32, "return exact_products ? s : L::add(s, L::fms(c, d, p));", "return s;"),                     # without the error of c d
        (EACH16, "Block::write({ again<i>(x[i], k...)... }) : r, bad)", "r : r, bad)"),                       # doubts without consequence
        (EACH16, "if (!Block::any(bad | doubt)) [[likely]] return r;", "if (!Block::any(doubt)) [[likely]] return r;"),   # NaR
        (EACH16, "store_register(r + n - size, last);", "store_register(r + n - size, f(x.from(n - size)...));"),   # results over operands
        (EACH8, "if constexpr (difference) b = _mm256_sub_epi8(_mm256_setzero_si256(), b);", ""),
        (EACH8, "(difference ? -b : b).code()", "b.code()"),
        (EACH8, "_mm256_or_si256(_mm256_andnot_si256(low, a), _mm256_srli_epi16(b, 8))", "_mm256_or_si256(_mm256_andnot_si256(low, b), _mm256_srli_epi16(a, 8))"),   # b / a
    ),
    "transform.hpp": (
        (CHAIN16, "all((fraction_bits - 1) * unit + unit / 2 + more)", "all(fraction_bits * unit + unit / 2 + more)"),   # one binade too far out
        (CHAIN32, "all((fraction_bits - 1) * unit + unit / 2 + more)", "all(fraction_bits * unit + unit / 2 + more)"),
        (CHAIN16, "t.v[0] = L::add(t.v[0], L::sub(s0.s, s0.s));", ""),                                        # NaR
        (CHAIN16, "_mm256_or_ps(_mm256_min_ps(a, b), _mm256_cmp_ps(a, a, _CMP_UNORD_Q))", "_mm256_min_ps(a, b)"),
        (CHAIN32, "_mm256_or_pd(_mm256_max_pd(a, b), _mm256_cmp_pd(a, a, _CMP_UNORD_Q))", "_mm256_max_pd(a, b)"),
        (CHAIN8, "Block::nar_if(_mm256_max_epi8(a, b), _mm256_or_si256(Block::size(a), Block::size(b)))", "_mm256_max_epi8(a, b)"),
        (CHAIN16, "return L::sub(L::zero(), a);", "return L::flip(a, L::sub(L::zero(), a));"),
        ([CHAIN16, CHAIN32], "by.outside | t0.doubt | t1.doubt", "by.outside"),                               # a b + c rounded twice
        (CHAIN32, "by.outside | t0.doubt | t1.doubt", "t0.doubt | t1.doubt"),                                 # sums too large for one unit
    ),
    "operands.hpp": (
        # what the ranges of the operands prove
        (SUMS8, "(rest > int(es) ? rest - int(es) : 0)", "(rest > int(es) ? rest - int(es) - 1 : 0)"),        # the unit
        (SUMS16, "(rest > int(es) ? rest - int(es) : 0)", "(rest > int(es) ? rest - int(es) - 1 : 0)"),
        (SUMS16, "if (n >= step) take(x + n - step);", "if (n >= step) take(x);"),                            # the last elements
        (SUMS16, "return reach < std::numeric_limits<double>::infinity() && reach * (1.0 + 1.0e-6) *", "return reach < std::numeric_limits<double>::infinity() && reach * 0.01 *"),
        # stage 1
        (SUMS32, "_mm256_cmp_pd(_mm256_add_pd(off, r), half, _CMP_LT_OQ)", "_mm256_cmp_pd(off, half, _CMP_LT_OQ)"),   # no error bound
        (SUMS16, "_mm256_cmp_pd(_mm256_add_pd(off, r), half, _CMP_LT_OQ)", "_mm256_cmp_pd(off, half, _CMP_LT_OQ)"),
        ([SUMS32, SUMS16], "_mm256_mul_pd(r, _mm256_set1_pd(8.0))", "r"),                             # below a power of two
        (SUMS8, "wider = _mm256_set1_ps(0x1p-22f)", "wider = _mm256_set1_ps(0.0f)"),
        (SUMS8, "std::uint8_t(~(same & finite))", "std::uint8_t(~same)"),
        # stages 2 and 3
        (SUMS32, "if (x.error == 0.0) return true;", "return true;"),                                         # what two doubles do not hold is ignored
        (SUMS32, "const __m256d e = add_exactly<L>(lo[v], L::fms(p, q, product));", "const __m256d e = _mm256_setzero_pd();"),   # the error of a product
        (SUMS16, "if (e != 0.0 && (bits & 1u) == 0u)", "if (false)"),                                         # the pair rounds twice
        (SUMS16, "if ((x[i] != x[i] && y[i] != 0.0) || (y[i] != y[i] && x[i] != 0.0))", "if (x[i] != x[i] || y[i] != y[i])"),   # 0 times NaR
    ),
    "integer_products.hpp": (
        (SUMS8, "char(std::max(exact_, 1) - 1)", "char(std::max(exact_, 2) - 2)"),                            # one encoding that has a rest
        (SUMS8, "weight_[r] += std::fabs(rests_[n].rest);", ";"),                                             # rests that the bound does not know
        (SUMS8, "weight_[j] += std::fabs(lacks);", ""),
        (SUMS8, "block = u.of_256 * v.of_256 < limit ? 256u : u.of_64 * v.of_64 < limit ? 64u : 32u;", "block = 256u;"),   # sums past 32 bits
        (SUMS8, "halves = !(reach_ < 0x1p31);", "halves = false;"),
        (SUMS8, "_mm256_or_si256(bits, _mm256_add_epi32(_mm256_and_si256(bits, tail), tail))", "bits"),       # what a float has more than 16 bits
        (SUMS8, "_mm256_or_si256(code, _mm256_set1_epi16(0x7FFE))", "_mm256_set1_epi16(0x7FFF)"),             # ties go up
        (SUMS8, "_mm256_or_si256(code, _mm256_set1_epi16(0x7FFE))", "_mm256_set1_epi16(0x7FFE)"),             # and down
        (SUMS8, "relative = _mm256_set1_ps(0x1p-21f)", "relative = _mm256_set1_ps(0.0f)"),
        (SUMS8, "<= 0x1p24 * step_c_)", "<= 0x1p30 * step_c_)"),                                              # more than a float holds
        (SUMS8, "add(double(c));", ""),
        (SUMS8, "for (const auto& r : y.rests()) if (r.j == j) add(r.rest * (double(x_.row(i)[r.k]) * step_a_));", ""),
    ),
    "products.hpp": (
        (SUMS16, "const double unit = double(L::unit) * bound_margin<Real>(K_)", "const double unit = 0.0"),   # no error bound
        (SUMS16, "const double unit = double(L::unit) * bound_margin<Real>(K_)", "const double unit = 0.01 * double(L::unit) * bound_margin<Real>(K_)"),   # one that is too small
        (SUMS32, "const double unit = double(L::unit) * bound_margin<Real>(K_)", "const double unit = 0.01 * double(L::unit) * bound_margin<Real>(K_)"),
        (SUMS8, "const double unit = double(L::unit) * bound_margin<Real>(K_)", "const double unit = 0.01 * double(L::unit) * bound_margin<Real>(K_)"),
        (SUMS16, "if (c != nullptr && j < here && least_ > 0.0) e +=", "if (false) e +="),                    # a large addend
        (SUMS8, "const double units = error_units(K_) * double(L::unit);", "const double units = 0.0;"),      # lines
        (SUMS16, "bound[j] = error_units(double(block_terms), blocks_[j]) * L::unit * weight_[j];", "bound[j] = 0.0;"),   # sums in portions
    ),
    "dot.hpp": (
        (DOTS, "if constexpr (errors) { m0 = _mm256_add_pd(m0, _mm256_andnot_pd(sign, s0));", "if constexpr (errors) { m0 = s0;"),   # a part of the error bound
        (DOTS, "(exact<double>(range.largest * double(n), range.unit) ?", "(range.largest < 1.0e300 ?"),
        (DOTS, "last + (n - i) + 4));", "last + (n - i) + 3));"),                                             # a term too many or too few
        # long sums of integers
        (LONG, "if (most > 127u) return false;", ""),                                                         # NaR
        (LONG, "top_a = _mm256_abs_epi8(load_bytes(a + n - step))", "top_a = _mm256_abs_epi8(load_bytes(a))"),   # the largest value is among the last
        (LONG, "block = (products ? 8u : 64u) * step", "block = (products ? 16u : 64u) * step"),              # sums past 32 bits
        (LONG, "block = (products ? 8u : 64u) * step", "block = (products ? 8u : 80u) * step"),              # and past 16
        (LONG, "last + (n - whole)));", "last + (n - whole) + 1));"),                                         # a term twice
        (LONG, "_mm256_or_si256(_mm256_xor_si256(u, v), _mm256_set1_epi8(1))", "_mm256_xor_si256(u, v)"),     # squares are lost
        (LONG, "std::min(largest_a, largest_b) >= 64u", "std::max(largest_a, largest_b) >= 64u"),             # upper bytes are lost
        (LONG, "double(std::int64_t(s.rests)) * most_lost * 0x1p52", "0.0"),                                  # no error bound
        (LONG, "double(std::int64_t(s.rests)) * most_lost * 0x1p52", "double(std::int64_t(s.rests)) * most_lost * 0x1p51"),   # one that is too small
        (LONG, "(n + step - 1u) / step * step * (products", "n * (products"),                                 # rests hidden by the zeros at the end
        (LONG, "complete = _mm256_sub_epi8(complete, table_b.without_rests(v));", "complete = _mm256_sub_epi8(complete, table_a.without_rests(v));"),
        (LONG, "most_lost = std::max(table_a.step() * double(float_table<es>.value[128u + largest_b]), table_b", "most_lost = std::min(table_a.step() * double(float_table<es>.value[128u + largest_b]), table_b"),
    ),
    "scalar_sums.hpp": (
        (SUMS32, "if constexpr (!exact) m += std::fabs(s);\n\t\t}\n\t\tPOSIT_NATIVE_INLINE void add(const native_sum& other)", "}\n\t\tPOSIT_NATIVE_INLINE void add(const native_sum& other)"),
        (SUMS16, "if (x == 0.0 || y == 0.0) continue;", ""),                                                  # 0 times NaR
        (SUMS32, "if (x.error == 0.0) return true;", "return true;"),
        (SUMS32, "add(sum, std::fma(x, y, -p));", ""),                                                        # the error of a product
        (SUMS8, "constexpr int bits = 53 -", "constexpr int bits = 63 -"),                                    # how many terms are exact in any case
    ),
    "functions.hpp": ((regression("math/batch_functions.cpp", "-fsanitize=address"), "? k : 0u)]", "? k : k)]"),) +   # behind the end of an array
        tuple((regression("math/batch_functions.cpp"), *entry) for entry in (
        ("sums = _mm256_fmadd_ps(y, _mm256_set1_ps(1.0f + tolerance), addend);", "sums = _mm256_fmadd_ps(y, _mm256_set1_ps(1.0f - tolerance), addend);"),   # nothing stays open
        ("sums = _mm256_fmadd_pd(y, _mm256_set1_pd(1.0 + tolerance), addend);", "sums = _mm256_fmadd_pd(y, _mm256_set1_pd(1.0 - tolerance), addend);"),
        ("read_floats<es, reading::or_nan>(load_register(a + 16u * g))", "read_floats<es, reading::value>(load_register(a + 16u * g))"),   # NaR
        ("open &= ~(((1u << bits) - 1u) << (bits * k));", "open = 0u;"),                                      # only the first open element
        ("low  = _mm256_subs_epi8(low, step);", "low  = _mm256_sub_epi8(low, step);"),                        # a look-up in a table of bytes
    )),
}.items() for entry in entries]
# The kernels of the functions: one for single numbers and arrays, whose results have to agree with evaluate.hpp
KERNELS, FUNCTIONS = regression("math/native_functions.cpp"), regression("math/batch_functions.cpp")
FUNCTION_BUGS = [(POSIT + "math/kernels.hpp", *entry) for entry in (
    ([KERNELS, FUNCTIONS], "0x1.0000002d9374p-1, 0x1.555555a65d4cdp-3", "0x1.0000002d9374p-1, 0x1.555585a65d4cdp-3"),   # a coefficient, in the sixth digit
    ([KERNELS, FUNCTIONS], "0x1.ffff09f62f81dp-2 }", "0x1.f0ff09f62f81dp-2 }"),      # smaller changes stay within the bound
    ([KERNELS, FUNCTIONS], "0x1.0000000006d88p-1, 0x1.555571d82c291p-3", "0x1.0000400006d88p-1, 0x1.555571d82c291p-3"),
    ([KERNELS, FUNCTIONS], "return positive(x, times_ln2(logarithm<true>(x, x)));", "return times_ln2(logarithm<true>(x, x));"),
    ([KERNELS, FUNCTIONS], "return L::copysign(angle(L::abs(x), L::set(1.0)), x);", "return angle(L::abs(x), L::set(1.0));"),
    ([KERNELS, FUNCTIONS], "static constexpr double limit = (level <= precision::coarse) ? 512.0 : 8192.0;", "static constexpr double limit = 1.0e12;"),   # sines of large numbers
)] + [(POSIT + "math/native_functions.hpp", *entry) for entry in (
    (KERNELS, "const double above  = one_double::fma(y, 1.0 + tolerance<bits>, addend);", "const double above  = one_double::fma(y, 1.0 - tolerance<bits>, addend);"),
    (KERNELS, "return (a < b) ? y : nan;", "return y;"),                                                      # log of a negative number
    (KERNELS, "if (!decided<correct_bits<level>, nbits, es>(s, c)) [[unlikely]]", "decided<correct_bits<level>, nbits, es>(s, c); if (s != s) [[unlikely]]"),   # pow
    ([KERNELS, M16], "sign = one_double::bits(x) & (word(y & 1) << 63);", "sign = 0;"),
    ([KERNELS, M16], "const bool odd = (std::int64_t(n) & 1) != 0;", "const bool odd = false;"),             # a tie goes to the even integer
    ([KERNELS, M16], "(twice > b || (twice == b && odd)) ? b : 0.0;", "(twice >= b) ? b : 0.0;"),                    # a tie between two integers
    (KERNELS, "else return t + double(std::int64_t((x - t) * 2.0));", "else return double(std::int64_t(x + 0.5));"),
)]

# native.cpp with a few configurations: "native <flags for the compiler> : <arguments>"
def native(configs, arguments="scale=0.01", flags="-march=native"):
    return f"native {flags} -DCONFIGS(X)={''.join(f'X({c})' for c in configs.split())} : {arguments}"
N = native("32,2 32,1 26,2 16,2 8,2")
WIDE, REACH = native("32,2 32,0"), native("16,2 16,3", "scale=0.1")
PLAIN = native("32,2 32,0", flags="")          # without FMA
NATIVE_BUGS = [(NATIVE, *entry) for entry in (
    # the rounding table
    ([P16, N], "unit  = e - f;", "unit  = e - f + 1;"),                                                  # the spacing
    ([P16, N], "const int  f  = int(nbits) - 3 - int(es) - (k ^ (k >> 31));", "const int  f  = int(nbits) - 3 - int(es) - (k < 0 ? -k : k);"),   # the regimes below 1
    ([P32, N], "first = at - (word(1) << f);", "first = at - (word(1) << f) + 1u;"),                     # the first encoding
    ([P16, N], "? start - first :", "? start + first :"),                                                # negative numbers
    (CODEC16, ": start + ((word(0) - first) & posit_word::mask<nbits>)", ": start + first"),              # and those of a NaN
    ([P16, N], "if (e >= limit) first = posit_word::maxpos<nbits>;", "if (e >= limit) first = posit_word::maxpos<nbits> - 1u;"),   # above maxpos
    ([P8, P16, P32, N], "else if (e < -limit) first", "else if (e <= -limit) first"),                    # the binade of minpos
    ([P16, N], "first = (exponent == 0 && !tiny) ? 0u : 1u;", "first = 1u;"),                            # zero becomes minpos
    ([CODEC16, CODEC32], "first = (exponent == 0 && !tiny) ? 0u : 1u;", "first = (exponent == 0) ? 0u : 1u;"),   # numbers below the normal ones become 0
    (CODEC16, "first = posit_word::nar<nbits>;", "first = 0u;"),                                         # infinities and NaN
    ([P16, P8, P32, N], "int  unit  = e + 2;", "int  unit  = e + 1;"),                                   # saturated binades
    ([P8, P32, P16, N], "if (above != below) unit = e + 1;", "if (false) unit = e + 1;"),                # posits further apart than powers of two
    ([P32, N], "unit + mantissa <= bias;", "unit + mantissa <= bias / 10;"),                        # large numbers
    # the reading table
    ([P32, N], "base[block] = from - next * first;", "base[block] = from - next * (first - 1u);"),
    ([P32, N], "step[block] = next;", "step[block] = next + 1u;"),
    ([P32, P16, N], "block = (x + ((word(1) << table.low) - 1u)) >> table.low;", "block = x >> table.low;"),   # the block of an encoding
    ([P32, P16, N], "block = (x + ((word(1) << table.low) - 1u)) >> table.low;", "block = (x + ((word(1) << table.low) - 2u)) >> table.low;"),
    ([P32, P16, N], "block <= (word(1) << index_bits); ++block", "block < (word(1) << index_bits); ++block"),  # the last block
    ([P32, P16, N], "if (posit_word::double_bits<nbits, es>(last) - from != next * (length - 1u)) continue;", ""),   # no test for linearity
    ([P8, N], "c <= posit_word::mask<nbits>; ++c", "c < posit_word::mask<nbits>; ++c"),                  # the last value of a small table
    ([P16, P32, N], "return (c == 0u) ? 0.0 : std::bit_cast<double>(quiet_nan);", "return 0.0;"),        # NaR read as zero
    # double rounding
    (WIDE, "if constexpr (narrow<nbits, es> || op == operation::add || op == operation::sub) {\n\t\t\tstatic_assert", "if constexpr (true) {\n\t\t\t//"),   # * and / without a check
    (WIDE, "t = std::fma(x, y, addend);", ";"),                                                          # a product rounded twice
    (PLAIN, "if (!(std::fabs(s - (t - addend)) < half_step(addend))) [[unlikely]] return complete<op, nbits, es>(a, b);", "if (!(std::fabs(s - (t - addend)) <= half_step(addend))) [[unlikely]] return complete<op, nbits, es>(a, b);"),
    (WIDE, "else if (!(std::fabs(s - (t - addend)) < half_step(addend))) [[unlikely]] return complete_sqrt", "else if (!(std::fabs(s - (t - addend)) <= half_step(addend))) [[unlikely]] return complete_sqrt"),
    (WIDE, "* 0x1p-53;\n#else", "* 0x1p-52;\n#else"),                                                     # half a step too wide
    (WIDE, "return jammed(s, (y < 0.0) ? -rest : rest);", "return jammed(s, rest);"),                    # the sign of a quotient's remainder
    (WIDE, "return jammed(s, (y < 0.0) ? -rest : rest);", "return s;"),
    (WIDE, "return jammed(s, std::fma(-s, s, x));", "return s;"),                                        # the remainder of a root
    # fused operations
    (REACH, "good = (s != p) | (q == 0.0);", "good = true;"),                                            # a product halfway between two posits
    (REACH, "if constexpr (factors == 1u && only_absorbed", "if constexpr (only_absorbed"),              # and the second of two
    (native("8,2 10,1", "scale=0.1"), "= 4 * posit_word::max_scale<nbits, es> + 1 <=", "= 2 * posit_word::max_scale<nbits, es> + 1 <="),   # sums taken for exact
    (native("26,2 24,1", "scale=0.05"), "else good = std::fabs(s - (t - addend)) < half_step(addend);", "else good = true;"),
    (WIDE, "if (!(std::fabs(s - (t - addend)) < half_step(addend))) [[unlikely]] return complete_fma<nbits, es>(a, b, c);", "if (t != t) [[unlikely]] return complete_fma<nbits, es>(a, b, c);"),
    (SUMS32, "std::fabs(s - (t - addend)) + e < half", "std::fabs(s - (t - addend)) < half"),            # sums with a bound: none
    ([SUMS32, SUMS16], "8.0 * e < half", "e < half"),                                                    # below a power of two
    (WIDE, "std::fabs(s) + std::fabs(q), r)", "std::fabs(s), r)"),                                       # two products: the rounding of the second
    (N, "if (error == 0.0 || (bits & 1u) != 0u) return s;", "if (error == 0.0) return s;"),              # jammed: odd numbers move
    (N, "((error > 0.0) == (s > 0.0))", "(error > 0.0)"),                                                # jammed: negative s
    (N, "return (a - (s - z)) + (b - z);", "return b - z;"),                                             # sum_error: only for |a| >= |b|
    ([P16, P32, N], "(op == operation::sub) ? -value<nbits, es>(b) : value<nbits, es>(b);", "value<nbits, es>(b);"),
    # conversions
    ([P32, P16, N], "if (t != t || subnormal)", "if (t != t)"),                                          # subnormal numbers
    ([P32, P16, P8, N], "< (word(1) << 53) - 1u;", "< (word(1) << 52) - 1u;"),                           # half of them
    ([P16, N], "if (x != x || std::fabs(x) > DBL_MAX) return nar<nbits>;", "if (x != x) return nar<nbits>;"),   # infinity
    ([P32, P16, N], "(std::fabs(x) < 1.0) ? code(1)", "(std::fabs(x) < 1.0) ? code(0)"),                 # tiny numbers
    ([P16, P32, N], "if (t != t) [[unlikely]] return complete_convert<nbits, es, from_nbits, from_es>(a);", ""),
    ([P16, P32, N], "return (t != t) ? nar<nbits> : encoding_in<nbits>(t);", "return encoding_in<nbits>(t);"),
    ([P32, P16], "return word(n) + (word(1) << 53) <= (word(1) << 54);", "return true;"),                 # integers that are no doubles
    ([P32, P16], "else return n <= (word(1) << 53);", "else return true;"),
    # the tables of whole operations
    ([P8, N], "return results<op, nbits, es>()[(std::size_t(a) << nbits) | b];", "return results<op, nbits, es>()[(std::size_t(b) << nbits) | a];"),
    ([P8, N], "i < (code(1) << (2u * nbits)); ++i", "i < (code(1) << (2u * nbits)) - 1u; ++i"),
    ([P8, N], "(a, (0u - b) & mask<nbits>);", "(a, b);"),                                                # subtraction without the negation
)]

def unpacked(config, arguments, flags="-march=native"):
    return f"unpacked {flags} -DONLY={config} : {arguments}"
U16, U32, U8 = unpacked("16,1", "samples scale=0.05"), unpacked("32,2", "samples scale=0.2"), unpacked("8,2", "small")
VALUES8 = unpacked("8,2", "small", "-march=native -DPOSIT_OPERATION_TABLES=0")      # posits of 8 bits held as doubles
UNPACKED_BUGS = [(UNPACKED, *entry) for entry in (
    ([VALUES8, U16], "- int(es) >= (k ^ (k >> 31));", "- int(es) >= (k ^ (k >> 31)) - 1;"),              # posits further apart than powers of two
    (U32, "const double r = std::fma(x, y, m) - m;", "const double r = (s + m) - m;"),                   # a product rounded twice
    (U32, "else if (!(std::fabs(s - r) < posit_native::half_step(m))) [[unlikely]] return nearest_result<posit_native::operation::div", "else if (!(std::fabs(s - r) <= posit_native::half_step(m))) [[unlikely]] return nearest_result<posit_native::operation::div"),
    (U32, "else if (!(std::fabs(s - r) < posit_native::half_step(m))) [[unlikely]] return nearest_root", "else if (!(std::fabs(s - r) <= posit_native::half_step(m))) [[unlikely]] return nearest_root"),
    (U32, "if (!(std::fabs(s - r) < posit_native::half_step(m))) [[unlikely]] return nearest_fma", "if (r != r) [[unlikely]] return nearest_fma"),
    (U32, "(std::fabs(s) + std::fabs(q)) * (0x1p-53 * 1.0001)", "std::fabs(s) * (0x1p-53 * 1.0001)"),    # two products
    (U16, "if (!((std::fabs(s - r) + e < half) & (8.0 * e < half)))", "if (r != r)"),
    (U32, "opIsAdd ? d.x : A::neg(d.x)", "d.x"),
    (unpacked("16,2", "samples scale=2"), "if ((r != r) | ((s == p) & (z != 0.0)))", "if (r != r)"),     # a product halfway between two posits
    ([VALUES8, U16], "return (x == y) | ((x != x) & (y != y));", "return x == y;"),                      # NaR == NaR
    ([VALUES8, U16], "return (y == y) & !(x >= y);", "return x < y;"),                                   # NaR < x
    ([VALUES8, U16], "return (y == y) & !(x >= y);", "return !(x >= y);"),
    ([VALUES8, U16], "return x + 0.0; }", "return x; }"),                                                # -0
    (U8, "return (0u - x) & posit_native::mask<nbits>;", "return 0u - x;"),
    (U8, "return x == posit_native::nar<nbits>;", "return x == 0u;"),
    (U8, "return extended(x) < extended(y);", "return x < y;"),
)]
IMPL = POSIT + "posit_impl.hpp"
NATIVE_BUGS += [
    (IMPL, [P32, P16], "&& x < limit) [[likely]]", "&& x <= limit) [[likely]]"),                         # the first number beyond an integer
    (IMPL, [P32, P16], "x > (std::is_signed_v<Integer> ? -limit : -1.0)", "x > -limit"),                 # negative numbers as unsigned ones
    (POSIT + "math/minmax.hpp", M16, "std::int32_t((p.code() - 1u) <<", "std::int32_t(p.code() <<"),     # the larger one of NaR and a number
]
QUIRE, BLOCKS = "universal/number/quire/quire_impl.hpp", "universal/internal/blockbinary/blockbinary.hpp"
QUIRE_BUGS = [
    (QUIRE, [P8, P16], "if (at < 0 || at + static_cast<int>(bits) > static_cast<int>(qbits))", "if (at < 0)"),   # an operand past the quire
    (QUIRE, P8, "_sign = (next != 0u) && (_sign != larger);", "_sign = (_sign != larger);"),             # a negative zero
    (QUIRE, P8, "(next < sum || (next >> (qbits - 1u) >> 1u) != 0u)", "(next < sum)"),                   # an overflow below 64 bits
    (QUIRE, P8, "next = (next ^ back) + std::uint64_t(larger);", "next = next ^ back;"),                 # the complement without its one
    (BLOCKS, P16, "(value_bits - 1u + bitsInBlock - 1u) / bitsInBlock", "(value_bits - 1u) / bitsInBlock"),   # a block too few
    (WORD, P8, "std::uint8_t(x.negative) };", "std::uint8_t(0) };"),
    (POSIT + "fdp.hpp", P8, "if (m != 0u) [[likely]] {", "if (true) {"),                                 # NaR as zero
    (POSIT + "fdp.hpp", P16, "eu - 1u < 0x7FEu && ev - 1u < 0x7FEu", "eu - 1u < 0x7FEu"),                # zero, NaR and the largest posits
    (POSIT + "fdp.hpp", P16, "static_cast<int>(eu + ev) - 2046", "static_cast<int>(eu + ev) - 2045"),
    (NATIVE, P8, "std::uint8_t(posit_word::sqrt<nbits, es>(c))", "std::uint8_t(posit_word::sqrt<nbits, es>(c & (nar<nbits> - 1u)))"),   # roots of negative numbers
]
BUGS = {"word": WORD_BUGS, "quire": QUIRE_BUGS, "native": NATIVE_BUGS, "unpacked": UNPACKED_BUGS, "vectors": VECTOR_BUGS, "functions": FUNCTION_BUGS}


def build(command):
    subprocess.run(command, check=True, stderr=subprocess.DEVNULL)


def check(headers, tmp, subject, defines):
    """builds and runs one subject: whether it failed, and the line that says so"""
    if isinstance(subject, str):
        program, _, arguments = subject.partition(" : ")
        program, *flags = program.split(" ") if " : " in subject else [subject.split()[0]]
        arguments = arguments.split() if " : " in subject else subject.split()[1:]
        # a macro with a list of configurations is one argument
        joined, flags = " ".join(flags), []
        if "-DCONFIGS(X)=" in joined:
            joined, _, configs = joined.partition("-DCONFIGS(X)=")
            flags = ["-DCONFIGS(X)=" + configs]
        flags = joined.split() + flags
        exe = os.path.join(tmp, "check")
        library = program.startswith("static/")                       # a test of the library takes no arguments
        source = os.path.join(COPY, program) if library else os.path.join(HERE, program + ".cpp")
        build(["g++", "-std=c++20", "-O1", "-w", *flags, "-I" + headers, "-I" + HERE, source, "-o", exe, "-pthread"])
        done = subprocess.run([exe] if library else [exe, *arguments, "threads=4"], capture_output=True, text=True, timeout=900)
    else:
        group, configs = subject
        libs = os.path.join(tmp, "libs.cpp")
        open(libs, "w").write(f'''#include "side.hpp"
void reference_group_{group}(Library&); void candidate_group_{group}(Library&);
const Library& reference() {{ static const Library l = [] {{ Library x; reference_group_{group}(x); return x; }}(); return l; }}
const Library& candidate() {{ static const Library l = [] {{ Library x; candidate_group_{group}(x); return x; }}(); return l; }}
''')
        exe = os.path.join(tmp, "verify_" + group)
        functions = group.startswith("m")
        cxx = ["g++", "-std=c++20", "-O1", "-w", "-march=native", "-I" + HERE, *defines, *(["-DMATH_FUNCTIONS"] if functions else [])]
        build(cxx + ["-isystem", headers, "-DSIDE=candidate", "-DGROUP=" + group, "-DCONFIGS=" + configs, "-c", os.path.join(HERE, "side.cpp"), "-o", exe + ".o"])
        build(cxx + [os.path.join(HERE, "verify.cpp"), libs, os.path.join(BUILD, f"side_reference_{group}.dir", "side.cpp.o"), exe + ".o", "-o", exe, "-pthread"])
        done = subprocess.run([exe, "math" if functions else "small", "threads=4"], capture_output=True, text=True, timeout=900)
    # tests of the library write to stderr
    out = (done.stdout + done.stderr).strip().splitlines() or [f"no output, exit {done.returncode}"]
    line = next((line for line in out if "FAIL " in line), None)
    if line is None and done.returncode < 0:
        return True, f"died with signal {-done.returncode}"
    return line is not None or done.returncode != 0, line or out[-1]


def name_of(subject):
    return subject.replace("-march=native ", "") if isinstance(subject, str) else "verify " + subject[0]


def run(bug):
    name, subjects, old, new = bug
    with tempfile.TemporaryDirectory(prefix="mutation-", dir=os.environ.get("TMPDIR")) as tmp:
        headers = os.path.join(tmp, "sw")
        shutil.copytree(os.path.join(COPY, "include", "sw"), headers)
        path = os.path.join(headers, name)
        text = open(path).read()
        if text.count(old) < 1:
            return None, "-", "the original text is not in " + name
        open(path, "w").write(text.replace(old, new, 1))
        for subject in subjects if isinstance(subjects, list) else [subjects]:
            try:
                found, line = check(headers, tmp, subject, ["-DPOSIT_NATIVE_ARITHMETIC=0"] if name == WORD else [])
            except subprocess.CalledProcessError:
                return None, name_of(subject), "does not compile"
            if found:
                break
        return found, name_of(subject), line


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a in BUGS] or list(BUGS)
    bugs = [bug for name in names for bug in BUGS[name]]
    first, last = int(OPTIONS.get("first", 0)), min(int(OPTIONS.get("last", len(bugs))), len(bugs))
    chosen = [int(i) for i in OPTIONS["only"].split(",")] if "only" in OPTIONS else list(range(first, last))
    missed = 0
    with concurrent.futures.ThreadPoolExecutor(int(OPTIONS.get("jobs", 4))) as pool:
        for index, (found, by, line) in zip(chosen, pool.map(run, [bugs[i] for i in chosen])):
            missed += not found
            print(f"{'found ' if found else 'MISSED' if found is False else 'UNUSED'} {index:3d} {by[:40]:40s} {bugs[index][2][:60]!r} -> {bugs[index][3][:60]!r}\n           {line}", flush=True)
    print(f"{len(chosen) - missed} of {len(chosen)} planted bugs found")
    sys.exit(1 if missed else 0)
