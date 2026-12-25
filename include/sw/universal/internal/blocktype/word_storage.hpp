#pragma once
// word_storage.hpp: an array of blocks of at most 8 bytes, read and written as one integer
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// A loop over blocks costs a shift and a memory access per block, and it hides from the compiler that
// the blocks are one number. On a little-endian machine block 0 comes first in memory, so the array is
// moved in at most three native pieces instead (7 bytes are 4 + 2 + 1), each of which the compiler can
// keep in a register.
#include <bit>
#include <cstdint>
#include <cstring>       // std::memcpy
#include <type_traits>   // std::is_constant_evaluated

namespace sw { namespace universal {

/// whether n blocks of type bt can be moved as native integers
template<typename bt, unsigned n>
inline constexpr bool blocks_fit_word = (std::endian::native == std::endian::little) && (sizeof(bt) * n <= 8u);

/// the blocks as one integer, block 0 lowest. Requires blocks_fit_word<bt, n>
template<typename bt, unsigned n>
[[gnu::always_inline]] constexpr std::uint64_t load_blocks(const bt (&block)[n]) noexcept {
	static_assert(blocks_fit_word<bt, n>, "load_blocks: the blocks do not fit in a native integer");
	constexpr unsigned bytes = static_cast<unsigned>(sizeof(bt)) * n;
	std::uint64_t value{ 0 };
	if (std::is_constant_evaluated()) {
		for (unsigned i = 0; i < n; ++i) value |= static_cast<std::uint64_t>(block[i]) << (i * sizeof(bt) * 8u);
		return value;
	}
	const unsigned char* at = reinterpret_cast<const unsigned char*>(&block[0]);
	if constexpr ((bytes & 8u) != 0u) {
		std::memcpy(&value, at, 8u);
	}
	else {
		if constexpr ((bytes & 4u) != 0u) { std::uint32_t piece; std::memcpy(&piece, at, 4u); value = piece; }
		if constexpr ((bytes & 2u) != 0u) { std::uint16_t piece; std::memcpy(&piece, at + (bytes & 4u), 2u); value |= static_cast<std::uint64_t>(piece) << (8u * (bytes & 4u)); }
		if constexpr ((bytes & 1u) != 0u) { value |= static_cast<std::uint64_t>(at[bytes - 1u]) << (8u * (bytes - 1u)); }
	}
	return value;
}

/// set the blocks to the low bits of value, block 0 lowest. Requires blocks_fit_word<bt, n>
template<typename bt, unsigned n>
[[gnu::always_inline]] constexpr void store_blocks(bt (&block)[n], std::uint64_t value) noexcept {
	static_assert(blocks_fit_word<bt, n>, "store_blocks: the blocks do not fit in a native integer");
	constexpr unsigned bytes = static_cast<unsigned>(sizeof(bt)) * n;
	if (std::is_constant_evaluated()) {
		for (unsigned i = 0; i < n; ++i) block[i] = static_cast<bt>(value >> (i * sizeof(bt) * 8u));
		return;
	}
	unsigned char* at = reinterpret_cast<unsigned char*>(&block[0]);
	if constexpr ((bytes & 8u) != 0u) {
		std::memcpy(at, &value, 8u);
	}
	else {
		if constexpr ((bytes & 4u) != 0u) { const std::uint32_t piece = static_cast<std::uint32_t>(value); std::memcpy(at, &piece, 4u); }
		if constexpr ((bytes & 2u) != 0u) { const std::uint16_t piece = static_cast<std::uint16_t>(value >> (8u * (bytes & 4u))); std::memcpy(at + (bytes & 4u), &piece, 2u); }
		if constexpr ((bytes & 1u) != 0u) { at[bytes - 1u] = static_cast<unsigned char>(value >> (8u * (bytes - 1u))); }
	}
}

}} // namespace sw::universal
