#!/bin/bash
# lto.sh [compiler = clang++] [jobs = 4]: the checks of the scalar operations, the functions and the arrays, built with
# optimization across files. clang then sees more than it does otherwise: it once found out the address of the tables
# with the results of 8 bits, used that without the call that fills them, and every result was 0.
# CANDIDATE=<folder> checks another copy of the library than this one.
set -e
candidate=$(readlink -f "${CANDIDATE:-$(dirname "$0")/../..}")
compiler=${1:-clang++}; jobs=${2:-4}
here=$(cd "$(dirname "$0")" && pwd)
build=$here/build/lto-$compiler
cmake -G Ninja -S "$here" -B "$build" -DCMAKE_CXX_COMPILER="$compiler" -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON -DCANDIDATE="$candidate" > /dev/null
cmake --build "$build" -j "$jobs" --target verify verify_math elementwise codec > "$build/build.log" 2>&1 || { tail -n 20 "$build/build.log"; exit 1; }
status=0
run() { "$build/$1" "${@:2}" threads=5 > "$build/$1.txt" 2>&1 || { status=1; grep FAIL "$build/$1.txt" | head -n 5; }; echo "$*: $(tail -n 1 "$build/$1.txt")"; }
run verify small 200000 &
run verify_math math 100000 &
wait
run elementwise 8 &
run codec 8 &
wait
grep -L "identical" "$build"/{verify,verify_math,elementwise,codec}.txt | sed 's/^/failed: /'
[ -z "$(grep -L identical "$build"/{verify,verify_math,elementwise,codec}.txt)" ]
