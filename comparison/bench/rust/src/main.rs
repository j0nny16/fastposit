//! The Lorenz and Robertson benchmarks (../lorenz/lorenz.hpp, ../robertson/robertson.hpp) with the Rust crate fast-posit.
//! Same formulas, same number of steps, same digest of all bits, one JSON line for each number type. Pin it with taskset.
//! Build: RUSTFLAGS="-C target-cpu=native" cargo build --release
use fast_posit::{Posit, RoundFrom};
use std::hint::black_box;
use std::ops::{Add, Div, Mul, Sub};
use std::time::Instant;

trait Number: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> {
    const NAME: &'static str;
    fn of(x: f64) -> Self;
    fn bits(self) -> u64;
}
impl Number for f64 {
    const NAME: &'static str = "float64";
    fn of(x: f64) -> Self { x }
    fn bits(self) -> u64 { self.to_bits() }
}
macro_rules! posits { ($($n:literal $es:literal $int:ty, $unsigned:ty, $name:literal;)*) => { $(
    impl Number for Posit<$n, $es, $int> {
        const NAME: &'static str = $name;
        #[inline] fn of(x: f64) -> Self { Self::round_from(x) }
        #[inline] fn bits(self) -> u64 { self.to_bits() as $unsigned as u64 }
    }
)* } }
posits! {
    8 0 i8, u8, "posit8es0"; 8 1 i8, u8, "posit8es1"; 8 2 i8, u8, "posit8es2";
    16 1 i16, u16, "posit16es1"; 16 2 i16, u16, "posit16es2"; 32 2 i32, u32, "posit32es2";
}

struct Digest(u64);
impl Digest {
    fn new() -> Self { Digest(1469598103934665603) }
    fn add(&mut self, v: u64) {
        for i in 0..8 { self.0 ^= (v >> (8 * i)) & 0xff; self.0 = self.0.wrapping_mul(1099511628211); }
    }
}

unsafe extern "C" {
    fn syscall(number: i64, ...) -> i64;
    fn read(fd: i32, buffer: *mut u64, bytes: usize) -> isize;
}
/// core cycles of this thread in user mode, as harness.hpp counts them; 0 where they cannot be read
struct Cycles(i32);
impl Cycles {
    fn new() -> Self {
        // on a hybrid processor the performance cores are a device of their own
        let kind = std::fs::read_to_string("/sys/bus/event_source/devices/cpu_core/type").ok().and_then(|t| t.trim().parse::<u64>().ok()).unwrap_or(0);
        let mut attr = [0u64; 16];                      // perf_event_attr: type and size, config, ..., flags
        attr[0] = 128 << 32;                            // PERF_TYPE_HARDWARE
        attr[1] = kind << 32;                           // PERF_COUNT_HW_CPU_CYCLES
        attr[5] = 1 << 5 | 1 << 6;                      // exclude_kernel, exclude_hv
        Cycles(unsafe { syscall(298, attr.as_ptr(), 0i32, -1i32, -1i32, 0u64) } as i32)
    }
    fn now(&self) -> u64 {
        let mut v = 0u64;
        if self.0 >= 0 && unsafe { read(self.0, &mut v, 8) } != 8 { v = 0; }
        v
    }
}

/// the shortest of reps runs, in ns and in cycles per step
fn time(reps: usize, steps: f64, mut run: impl FnMut()) -> (f64, f64) {
    let counter = Cycles::new();
    (0..reps).fold((f64::INFINITY, f64::INFINITY), |best, _| {
        let (t, c) = (Instant::now(), counter.now());
        run();
        let (ns, cycles) = (t.elapsed().as_secs_f64() * 1e9, (counter.now() - c) as f64);
        (best.0.min(ns / steps), best.1.min(cycles / steps))
    })
}

struct Lorenz<R> { a: R, b: R, c: R, one: R, two: R, h: R, h2: R, h6: R }
impl<R: Number> Lorenz<R> {
    fn new() -> Self {
        let (rho, dtau) = (28.0, 0.01 * 28.0);
        Lorenz { a: R::of(10.0 / rho), b: R::of(1.0 / rho), c: R::of(8.0 / 3.0 / rho), one: R::of(1.0), two: R::of(2.0),
            h: R::of(dtau), h2: R::of(dtau / 2.0), h6: R::of(dtau / 6.0) }
    }
    #[inline(always)]
    fn rhs(&self, s: [R; 3]) -> [R; 3] {
        let [x, y, z] = s;
        [self.a * (y - x), x * (self.one - z) - self.b * y, x * y - self.c * z]
    }
    #[inline(always)]
    fn step(&self, s: [R; 3]) -> [R; 3] {
        let advance = |w: R, k: [R; 3]| [s[0] + w * k[0], s[1] + w * k[1], s[2] + w * k[2]];
        let k1 = self.rhs(s);
        let k2 = self.rhs(advance(self.h2, k1));
        let k3 = self.rhs(advance(self.h2, k2));
        let k4 = self.rhs(advance(self.h, k3));
        let end = |i: usize| s[i] + self.h6 * ((k1[i] + k4[i]) + self.two * (k2[i] + k3[i]));
        [end(0), end(1), end(2)]
    }
}
fn lorenz<R: Number>(reps: usize) {
    const STEPS: usize = 20000;
    let m = Lorenz::<R>::new();
    let first = || [R::of(-0.1754), R::of(-0.1279), R::of(0.8911)];
    let (ns, cycles) = time(reps, STEPS as f64, || { let mut s = first(); for _ in 0..STEPS { s = m.step(s); } black_box(s); });
    let (mut s, mut d) = (first(), Digest::new());
    for _ in 0..STEPS { s = m.step(s); for v in s { d.add(v.bits()); } }
    println!("{{\"project\":\"lorenz\",\"lib\":\"rust\",\"type\":\"{}\",\"ns_step\":{:.6},\"cycles_step\":{:.6},\"digest\":\"{:016x}\"}}", R::NAME, ns, cycles, d.0);
}

fn robertson<R: Number>(reps: usize) {
    const STEPS: usize = 500;
    const SOLVES: usize = 40;
    let (t0, t1) = (1e-5f64, 1e10f64);
    let q = (t1 / t0).powf(1.0 / (STEPS as f64 - 1.0));
    let (mut now, mut next, mut h) = (0.0, t0, Vec::new());
    for _ in 0..STEPS { h.push(R::of(next - now)); now = next; next *= q; }
    let (k1, k2, k3, one) = (R::of(0.04), R::of(3e7), R::of(1e4), R::of(1.0));
    let step = |s: [R; 3], h: R| {
        let a = h * k1;
        let b = (h * k3) * s[2];
        let c = (h * k2) * s[1];
        let pa = one + a;
        let pbc = (one + b) + c;
        let d = pbc + a * (one + c);
        let u2 = (s[1] * pa + a * s[0]) / d;
        let u1 = (s[0] * pbc + b * s[1]) / d;
        [u1, u2, s[2] + c * u2]
    };
    let first = || [R::of(1.0), R::of(0.0), R::of(0.0)];
    let (ns, cycles) = time(reps, (STEPS * SOLVES) as f64, || for _ in 0..SOLVES { let mut s = first(); for &x in &h { s = step(s, x); } black_box(s); });
    let (mut s, mut d) = (first(), Digest::new());
    for &x in &h { s = step(s, x); for v in s { d.add(v.bits()); } }
    println!("{{\"project\":\"robertson\",\"lib\":\"rust\",\"type\":\"{}\",\"ns_step\":{:.6},\"cycles_step\":{:.6},\"digest\":\"{:016x}\"}}", R::NAME, ns, cycles, d.0);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (start, mut x) = (Instant::now(), 0u64);   // until the clock of the processor has settled
    while start.elapsed().as_secs_f64() < 0.7 { x = black_box(x + 1); }
    let reps = args.get(2).and_then(|r| r.parse().ok()).unwrap_or(5);
    macro_rules! all { ($f:ident) => { {
        $f::<f64>(reps);
        $f::<Posit<8, 0, i8>>(reps); $f::<Posit<8, 1, i8>>(reps); $f::<Posit<8, 2, i8>>(reps);
        $f::<Posit<16, 1, i16>>(reps); $f::<Posit<16, 2, i16>>(reps); $f::<Posit<32, 2, i32>>(reps);
    } } }
    match args.get(1).map(String::as_str) {
        Some("lorenz") => all!(lorenz),
        Some("robertson") => all!(robertson),
        _ => { eprintln!("usage: bench-rust lorenz|robertson [repetitions]"); std::process::exit(2) }
    }
}
