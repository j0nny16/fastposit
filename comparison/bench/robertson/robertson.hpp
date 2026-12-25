#pragma once
// robertson.hpp: Project 2, values spread over many magnitudes, where a larger es is needed
//
// Robertson's stiff chemical kinetics (1966), the classic test problem for stiff solvers:
//   y1' = -k1 y1 + k3 y2 y3
//   y2' =  k1 y1 - k3 y2 y3 - k2 y2^2        k1 = 0.04, k2 = 3e7, k3 = 1e4
//   y3' =                     k2 y2^2
// from y = (1, 0, 0) to t = 1e10. y2 falls to 1e-12 while the solver's coefficients grow to 1e14:
// about 2^-40 to 2^47 in one computation, far outside the range of a small es.
//
// Integrated with the modified Patankar-Euler scheme (Burchard, Deleersnijder, Meister 2003): each
// reaction is weighted by the new value of the species it consumes, which makes the scheme linearly
// implicit, conservative and unconditionally positive. With
//   a = h k1,  b = h k3 y3,  c = h k2 y2,  D = 1 + a + b + c + a c
// a step is
//   u2 = (y2 (1 + a) + a y1) / D,   u1 = (y1 (1 + b + c) + b y2) / D,   u3 = y3 + c u2
// Every term is positive, so nothing cancels: the error against float64 shows the precision the
// number type has at each magnitude, not the conditioning of the algorithm.
// Every step runs the same 21 operations, division included.
#include <cmath>
#include <cstddef>
#include <vector>

namespace robertson {

constexpr int ops_per_step = 21;   // 8 add, 11 mul, 2 div (checked by tests/op_count.cpp)

template<class R> struct Grid {   // the step sizes and the constants, rounded once into R
	std::vector<R> h;
	std::vector<double> t;
	R k1, k2, k3, one;
	explicit Grid(int steps, double t0 = 1e-5, double t1 = 1e10) {
		const double q = std::pow(t1 / t0, 1.0 / (steps - 1));
		h.reserve(static_cast<std::size_t>(steps));
		double now = 0.0, next = t0;
		for (int i = 0; i < steps; ++i) { h.push_back(R(next - now)); t.push_back(next); now = next; next *= q; }
		k1 = R(0.04); k2 = R(3e7); k3 = R(1e4); one = R(1.0);
	}
};

template<class R> struct State { R y1, y2, y3; };
template<class R> inline State<R> initial() { return State<R>{ R(1.0), R(0.0), R(0.0) }; }

template<class R>
inline State<R> step(const State<R>& s, const R& h, const Grid<R>& g) {
	const R a   = h * g.k1;
	const R b   = (h * g.k3) * s.y3;
	const R c   = (h * g.k2) * s.y2;
	const R pA  = g.one + a;
	const R pBC = (g.one + b) + c;
	const R D   = pBC + a * (g.one + c);
	const R u2  = (s.y2 * pA + a * s.y1) / D;
	const R u1  = (s.y1 * pBC + b * s.y2) / D;
	return State<R>{ u1, u2, s.y3 + c * u2 };
}

} // namespace robertson
