#!/bin/bash
# run.sh <label> [old upstream fork old_fast softposit softposit_lto rust]: runs Lorenz, Robertson and the single operations one after the other on one
# processor core and stores the results in the folder results/<label>. Nothing else should be running. The old library
# takes most of the time. Build first, see README.md; rust needs its program in RUST (see rust/src/main.rs) and has no
# single operations. Without a choice: old, upstream and fork.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=${BUILD:-$here/build}
[ $# -ge 1 ] || { sed -n '2,5s/^# //p' "$0"; exit 2; }
out=$here/results/$1; shift
[ $# -gt 0 ] || set -- old upstream fork
mkdir -p "$out"
{
	date -Is
	lscpu | grep "Model name"
	g++ --version | head -n 1
	echo "governor $(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_governor 2> /dev/null || echo unknown), load $(cut -d' ' -f1 /proc/loadavg)"
	echo "fastposit $(git -C "$here" rev-parse --short HEAD 2> /dev/null || echo unknown)"
} > "$out/environment.txt"
for lib in "$@"; do
	if [ "$lib" = rust ]; then
		for b in lorenz robertson; do taskset -c 4 "${RUST:-$here/rust/target/release/bench-rust}" $b 5 > "$out/${b}_rust.jsonl"; done
		continue
	fi
	for b in lorenz robertson; do
		reps=5; [[ $lib = old* ]] && reps=2
		"$build/${b}_$lib" all=1 reps=$reps > "$out/${b}_$lib.jsonl"
	done
	"$build/micro_$lib" > "$out/micro_$lib.jsonl"
done
echo "results in $out"
