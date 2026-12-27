#!/bin/bash
# all.sh [g++|clang++|plain ...]: builds the programs of this folder and runs every short check: upstream against the fork,
# integers against doubles, the unpacked type, conversions, arrays, formulas, matrix products.
#   plain    g++ without -march=native: products and sums cannot be fused then, and vector code is chosen at run time
# Without a name: all three. About 6 minutes to build each and 4 to run, on 20 threads. The long checks are in exhaustive.sh.
# CANDIDATE=<folder> checks another copy of the library than this one.
candidate=$(readlink -f "${CANDIDATE:-$(dirname "$0")/../..}")
cd "$(dirname "$0")" || exit 2
status=0
for kind in "${@:-g++ clang++ plain}"; do for name in $kind; do
	compiler=$name; native=ON
	[ "$name" = plain ] && { compiler=g++; native=OFF; }
	build=build/$name
	mkdir -p "$build/results"
	cmake -G Ninja -S . -B "$build" -DCMAKE_CXX_COMPILER="$compiler" -DNATIVE=$native -DCANDIDATE="$candidate" > /dev/null || exit 1
	nice cmake --build "$build" -j "${JOBS:-6}" > "$build/build.log" 2>&1 || { echo "$name: does not build"; grep -E "error|FAILED" "$build/build.log" | head -n 10; status=1; continue; }
	warnings=$(grep -c "warning:" "$build/build.log")
	echo "== $name, $warnings warnings"
	# two at a time, half of the threads each
	while read -r program arguments; do
		while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
		(
			out=$build/results/$program-${arguments// /_}.txt
			start=$SECONDS
			if nice "$build/$program" $arguments threads=10 > "$out" 2>&1; then verdict=ok; else verdict=FAILED; fi
			printf '%-7s %-13s %-24s %4d s  %s\n' "$verdict" "$program" "$arguments" $((SECONDS - start)) "$(tail -n 1 "$out" | cut -c1-120)"
		) &
	done <<-'END'
		verify small
		verify_more small
		verify_math math
		native
		unpacked small
		unpacked samples
		unpacked functions
		codec 8
		codec 16
		codec 32
		elementwise 8
		elementwise 16
		elementwise 32
		elementwise float
		elementwise dot
		programs 4000
		batch 3
	END
	wait
	grep -lE "FAIL|DIFFER" "$build"/results/*.txt && status=1
done; done
[ $status = 0 ] && echo "ALL IDENTICAL" || echo "SOMETHING DIFFERS"
exit $status
