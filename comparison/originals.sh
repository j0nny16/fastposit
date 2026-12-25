#!/usr/bin/env bash
# originals.sh: fetches the libraries that fastposit is compared with into the folder originals, at the commits that were
# used so far:
#   universal       Stillwater's Universal, the reference for every bit
#   universal-old   the version of 2020 that PositNN uses, only for the benchmarks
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
