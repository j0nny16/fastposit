#!/usr/bin/env bash
# originals.sh: fetches the libraries that fastposit is compared with into the folder originals, at the commits that were
# used so far:
#   universal       Stillwater's Universal, the reference for every bit
#   universal-old   the version of 2020 that PositNN uses, only for the benchmarks
#   softposit       SoftPosit, a C library, only for the benchmarks
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
mkdir -p originals
# original <folder> <address> <commit>
original() {
	[ -e "originals/$1/include" ] && return
	echo "== $1"
	rm -rf "originals/$1"
	git clone -q --filter=blob:none --no-checkout "$2" "originals/$1"
	git -C "originals/$1" sparse-checkout set --no-cone /include/ /LICENSE
	git -C "originals/$1" checkout -q --detach "$3"
}
original universal     https://github.com/stillwater-sc/universal.git 8c48888aa835068fe084218581f9e7c1e5fd3e7d
original universal-old https://github.com/gonced8/universal.git       47c4f9ba123c40d5a6cb52a067790e183847f31d

if [ ! -e originals/softposit/source ]; then
	echo "== softposit"
	rm -rf originals/softposit
	git clone -q --no-checkout https://gitlab.com/cerlane/SoftPosit.git originals/softposit
	git -C originals/softposit checkout -q --detach 17d5628185b31828b10c1f910c9bf65737e83640
fi
# This commit compiles neither as C (values inside a union) nor as C++ (five lines). These changes make it C++ and leave
# the computation as it is
sed -i 's/= div (frac32A,fracB)/= div (int(frac32A), int(fracB))/' originals/softposit/source/p16_div.c
sed -i 's/q32Clr(uZ2.q)/q32Clr()/' originals/softposit/source/quire32_fdp_add.c originals/softposit/source/quire32_fdp_sub.c
sed -i 's/^const uint_fast16_t softposit_approx/extern &/' originals/softposit/source/s_approxRecipSqrt_1Ks.c
