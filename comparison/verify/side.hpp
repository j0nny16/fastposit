#pragma once
// side.hpp: the operations of one library as plain functions on arrays of raw encodings
//
// side.cpp is compiled against upstream, with the namespace sw renamed to sw_ref, and against the
// fork. The renaming keeps the linker from merging the two libraries' inline functions. It is also
// compiled once per group of configurations, so the groups build in parallel.
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

using u32 = std::uint32_t;
using u64 = std::uint64_t;

// r[i] = op(a[i], b[i], c[i], d[i]); operands and results are raw bits: an encoding, or a double's or float's bits
using Fn = void (*)(const u64* a, const u64* b, const u64* c, const u64* d, u64* r, std::size_t n);
using DotFn = u64 (*)(const u64* a, const u64* b, std::size_t n);

struct Side {
	std::map<std::string, Fn> ops;
	std::map<std::string, DotFn> dots;
};
struct Config { unsigned nbits, es; };
using Library = std::map<std::string, Side>;   // "16,1" -> its operations

const Library& reference();   // upstream
const Library& candidate();   // the fork
