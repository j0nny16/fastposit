# fastposit

Fast posit arithmetic in software: a fork of Stillwater's [Universal](https://github.com/stillwater-sc/universal),
reduced to the posits and the quire, with a new arithmetic core.

- **Same results.** Every operation returns the bits of the original library, tested exhaustively up to 16 bits.
- **Same interface.** `#include <universal/number/posit/posit.hpp>` and `sw::universal::posit<nbits, es>` as before.
- **Array operations.** `posit_batch` computes elementwise operations, exact dot products and matrix products with
  AVX2, and with portable code on other processors.

The full library with the same core is on the branch `fast-posit`, based on upstream's `main`.

## Use

Headers only, C++20:

```cpp
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch.hpp>

using Posit = sw::universal::posit<16, 2>;

Posit x = 1.5, y = x * x + Posit(2);                         // as in Universal

namespace batch = sw::universal::posit_batch;
batch::add(n, a, b, out);                                    // a, b, out: Posit*, n elements
batch::matmul(rows, columns, K, a, b, out);                  // every entry an exact sum, rounded once
```

Compile with `-O3 -march=native`. Without it the results are the same, but slower. Projects that link the CMake target
`universal::universal` from this folder get `-march=native` on their own; `-DUNIVERSAL_NATIVE=OFF` leaves it out, for
programs that other computers can run.

`sw::universal::unpacked<Posit>` (`universal/number/posit/unpacked.hpp`) keeps intermediate values decoded: same
results, two to three times as fast in long scalar computations with 16 and 32 bits.

`posit_batch::approximate` (`universal/number/posit/batch/approximate.hpp`) rounds less often. Its results differ from
posit arithmetic, so it has to be asked for by name.

## Tests

```bash
cmake -B build && cmake --build build -j 6 && ctest --test-dir build -j 8
```

They are built for the processor at hand; `-DUNIVERSAL_NATIVE=OFF` builds them for any.

## Comparison with the original

`comparison/` holds the programs behind the two claims at the top. The first command fetches Stillwater's Universal and the version of
2020 that PositNN uses:

```bash
comparison/originals.sh
```

```bash
comparison/verify/all.sh g++
```

compares every kind of operation bit by bit, in about 10 minutes. `exhaustive.sh` leaves nothing out for 8 and 16 bits, `sanitize.sh` uses the
sanitizers of g++, and `mutation_check.py` plants bugs to see whether the checks notice them. The benchmarks are two small numerical
programs (Lorenz, Robertson), single operations and matrix products:

```bash
cmake -G Ninja -S comparison/bench -B comparison/bench/build && cmake --build comparison/bench/build -j 4
```

```bash
comparison/bench/run.sh first && python3 comparison/bench/compare.py comparison/bench/results/first
```

The same programs also run with other libraries, whose names go behind the label: `old_fast` (the version of 2020 with its hand-written
posits; its posit<8,1> computes like posit<8,0>), `softposit` and `softposit_lto` ([SoftPosit](https://gitlab.com/cerlane/SoftPosit) as its Makefile builds
it, and with all that the compiler can do), and `rust` (the crate `fast-posit`, which has nothing to do with this repository). `originals.sh` fetches SoftPosit;
the program in Rust is built with `RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path comparison/bench/rust/Cargo.toml`. Compare cycles, not
times, if the clock of the processor varies. `comparison/bench/build/approximate_fork` measures the functions of `batch/approximate.hpp`: how much faster they
are, and how far from the exact result.

## License

MIT, as Universal. See [LICENSE](LICENSE).
