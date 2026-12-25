#pragma once
// lorenz.hpp: Project 1, values close to 1, where posits are most accurate and a small es is enough
//
// The Lorenz-63 system (sigma = 10, rho = 28, beta = 8/3) in the variables
//   x = rho X, y = rho Y, z = rho Z, t = tau / rho
// becomes
//   X' = a (Y - X),   Y' = X (1 - Z) - b Y,   Z' = X Y - c Z
//   a = sigma / rho = 0.357,  b = 1 / rho = 0.0357,  c = beta / rho = 0.0952
// so every state, constant and intermediate stays between about 2^-6 and 2: the golden zone.
// Integrated with classical RK4 at a fixed step: 37 add/sub and 35 mul per step, no branches, so
// the time per step is the time of a fixed operation count.
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace lorenz {

constexpr int ops_per_step = 72;   // 37 add/sub, 35 mul (checked by tests/op_count.cpp)

template<class R> struct State { R x, y, z; };

template<class R> struct Model {
	R a, b, c, one, two, h, h2, h6;
	explicit Model(double dt = 0.01) {
		const double rho = 28.0, dtau = dt * rho;
		a = R(10.0 / rho); b = R(1.0 / rho); c = R(8.0 / 3.0 / rho);
		one = R(1.0); two = R(2.0);
		h = R(dtau); h2 = R(dtau / 2.0); h6 = R(dtau / 6.0);
	}
};

template<class R>
inline State<R> rhs(const State<R>& s, const Model<R>& m) {
	return State<R>{ m.a * (s.y - s.x),
	                 s.x * (m.one - s.z) - m.b * s.y,
	                 s.x * s.y - m.c * s.z };
}

template<class R>
inline State<R> advance(const State<R>& s, const R& w, const State<R>& k) {
	return State<R>{ s.x + w * k.x, s.y + w * k.y, s.z + w * k.z };
}

template<class R>
inline State<R> rk4_step(const State<R>& s, const Model<R>& m) {
	const State<R> k1 = rhs(s, m);
	const State<R> k2 = rhs(advance(s, m.h2, k1), m);
	const State<R> k3 = rhs(advance(s, m.h2, k2), m);
	const State<R> k4 = rhs(advance(s, m.h, k3), m);
	return State<R>{ s.x + m.h6 * ((k1.x + k4.x) + m.two * (k2.x + k3.x)),
	                 s.y + m.h6 * ((k1.y + k4.y) + m.two * (k2.y + k3.y)),
	                 s.z + m.h6 * ((k1.z + k4.z) + m.two * (k2.z + k3.z)) };
}

// a point on the attractor (the float64 run at t = 10), so that low precision starts in motion
template<class R> inline State<R> initial() { return State<R>{ R(-0.1754), R(-0.1279), R(0.8911) }; }

template<class To, class From>
inline State<To> cast(const State<From>& s) { return State<To>{ To(double(s.x)), To(double(s.y)), To(double(s.z)) }; }

template<class R>
inline double distance(const State<R>& a, const State<double>& b) {
	const double dx = double(a.x) - b.x, dy = double(a.y) - b.y, dz = double(a.z) - b.z;
	return std::sqrt(dx * dx + dy * dy + dz * dz);
}
inline double norm(const State<double>& b) { return std::sqrt(b.x * b.x + b.y * b.y + b.z * b.z); }

} // namespace lorenz
