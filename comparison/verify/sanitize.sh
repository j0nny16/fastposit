#!/bin/bash
# sanitize.sh [name ...]: the checks built with g++'s address and undefined behaviour sanitizers, which stop at the first
# report. They are 5 to 20 times slower, so there are fewer samples than in all.sh: what counts is that every path runs.
# CANDIDATE=<folder> checks another copy of the library than this one, JOBS=<number> run at a time (3).
here=$(cd "$(dirname "$0")" && pwd)
fork=$(readlink -f "${CANDIDATE:-$here/../..}"); build=$here/build/sanitize; jobs=${JOBS:-3}
mkdir -p "$build"
flags="-std=c++20 -O1 -g1 -march=native -w -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=undefined,float-cast-overflow -I$fork/include/sw -I$fork -I$here -pthread"
posit=$fork/static/tapered/posit
# name of the program, source, definitions : arguments
checks=(
	"codec_8 $here/codec.cpp -DSIZE=8 : 8 every=101"
	"codec_16 $here/codec.cpp -DSIZE=16 : 16 every=101"
	"codec_32 $here/codec.cpp -DSIZE=32 : 32 parts=256 every=101"
	"elementwise_8 $here/elementwise.cpp -DSIZE=8 : 8 every=37"
	"elementwise_16 $here/elementwise.cpp -DSIZE=16 : 16 every=37"
	"elementwise_32 $here/elementwise.cpp -DSIZE=32 : 32 every=11"
	"elementwise_dot $here/elementwise.cpp -DSIZE=0 : dot"
	"programs_8 $here/programs.cpp -DSIZE=8 : 300"
	"programs_16 $here/programs.cpp -DSIZE=16 : 300"
	"programs_32 $here/programs.cpp -DSIZE=32 : 300"
	"batch_8 $here/batch.cpp -DSIZE=8 : 1 8"
	"batch_16 $here/batch.cpp -DSIZE=16 : 1 16"
	"batch_32 $here/batch.cpp -DSIZE=32 : 1 32"
	"native $here/native.cpp -DCONFIGS(X)=X(8,1)X(16,2)X(26,2)X(32,2) : scale=0.002"
	"unpacked $here/unpacked.cpp -DONLY=32,2 : samples scale=0.005"
	"functions $posit/math/native_functions.cpp :"
	"array_functions $posit/math/batch_functions.cpp :"
	"formulas $posit/arithmetic/batch_transform.cpp :"
	"approximate $posit/arithmetic/batch_approximate.cpp :"
	"sums $posit/arithmetic/batch_sums.cpp :"
	"matrices $posit/arithmetic/batch.cpp :"
	"fused $posit/arithmetic/fused_ops.cpp :"
	"integers $posit/conversion/integer_edges.cpp :"
)
one() {
	local program=${1%% :*} arguments=${1#*:}; set -- $program
	local name=$1 source=$2; shift 2
	[[ $source == $here/* ]] && arguments="$arguments threads=4"
	local start=$SECONDS out=$build/$name.txt verdict=ok
	nice g++ $flags "$@" "$source" -o "$build/$name" > "$out" 2>&1 || { echo "FAILED  $name does not build: $(grep -m 1 error "$out" | cut -c1-160)"; return; }
	nice "$build/$name" $arguments > "$out" 2>&1 && ! grep -qE "FAIL|runtime error|ERROR: AddressSanitizer" "$out" || verdict=FAILED
	printf '%-7s %-16s %4d s  %s\n' $verdict "$name" $((SECONDS - start)) "$(grep -m 1 -E "FAIL|runtime error|ERROR: AddressSanitizer" "$out" || tail -n 1 "$out")" | cut -c1-200
}
for check in "${checks[@]}"; do
	[ $# -gt 0 ] && [[ " $* " != *" ${check%% *} "* ]] && continue
	while [ "$(jobs -rp | wc -l)" -ge "$jobs" ]; do wait -n; done
	# a compiler takes up to 1.5 GB here
	while [ "$(awk '/MemAvailable/ { print int($2 / 1024) }' /proc/meminfo)" -lt 4000 ]; do sleep 2; done
	one "$check" &
done | tee "$build/summary.log"
wait
if grep -q "^FAILED" "$build/summary.log"; then echo "SOMETHING FAILED"; exit 1; fi
echo "NO REPORT, ALL IDENTICAL"
