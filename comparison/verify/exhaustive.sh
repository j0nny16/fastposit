#!/bin/sh
# exhaustive.sh [build folder]: the long comparisons, nothing left out for posits of 8 and 16 bits. About 10 minutes on
# 20 threads. all.sh builds the programs.
#   verify    upstream against the fork: every pair of the 16-bit formats, every operand of the 32-bit unary operations,
#             every triple of 8 bits
#   unpacked  the unpacked type against the posit: every pair of the 16-bit formats, samples of all others
#   elementwise  the operations on arrays against the scalar ones: every pair of the 16-bit formats
#   native    the arithmetic with doubles against the one with integers: samples of 16 formats, a quarter of them next to
#             ties, 1e9 of each kind for posit<32,2>
cd "$(dirname "$0")" || exit 2
build=${1:-build/g++}
verify=$build/verify
status=0
for config in 16,1 16,2; do
	for op in add sub mul div less; do $verify pairs $config $op threads=20 || status=1; done
	$build/unpacked pairs $config threads=20 || status=1
done
for op in neg abs sqrt reciprocal to_double to_float to_long_double to_int to_int64 to_uint to_uint64 flags scale next previous \
          to_p8e0 to_p8e2 to_p16e1 to_p16e2 from_float from_int from_uint; do
	$verify values 32,2 $op threads=20 || status=1
done
for config in 8,0 8,1 8,2; do
	for op in fma fam fmma; do $verify triples $config $op threads=20 || status=1; done
done
for config in 16,1 16,2; do $verify values $config from_float threads=20 || status=1; done
for config in 8,0 8,1 8,2; do $verify values $config from_float threads=20 || status=1; done
for part in small functions samples; do $build/unpacked $part threads=20 || status=1; done
$build/elementwise 16 scale=16 threads=20 || status=1
native=$($build/native threads=20) || status=1
echo "$native" | tail -1
[ $status = 0 ] && echo "ALL IDENTICAL" || echo "SOME DIFFER"
exit $status
