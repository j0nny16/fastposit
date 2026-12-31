// Project 1: Lorenz-63 in normalized variables. Prints one JSON line per number type.
//
// Accuracy against the float64 run of the same algorithm:
//   step_err   RMS relative error of single RK4 steps, each started from the float64 trajectory.
//              Chaos cannot amplify it, so it measures the arithmetic alone.
//   err_t1     relative error of the free-running trajectory at t = 1
//   valid_t    time until the free-running trajectory is off by more than 40 percent of the
//              attractor size (valid prediction time)
//   mean_z     long-time mean of Z, a statistic that stays meaningful after the trajectories part
// Speed: ns per RK4 step on one pinned core, over a fixed number of steps.
#include "../common/posit_lib.hpp"
#include "../common/harness.hpp"
#include "lorenz.hpp"

using namespace harness;

static int    g_steps = 20000;
static int    g_reps  = 5;
static double g_dt    = 0.01;

static std::vector<lorenz::State<double>> reference(int steps) {
	std::vector<lorenz::State<double>> ref;
	ref.reserve(static_cast<std::size_t>(steps) + 1);
	const lorenz::Model<double> m(g_dt);
	auto s = lorenz::initial<double>();
	ref.push_back(s);
	for (int i = 0; i < steps; ++i) { s = lorenz::rk4_step(s, m); ref.push_back(s); }
	return ref;
}

template<class R>
void run(const std::vector<lorenz::State<double>>& ref) {
	const lorenz::Model<R> m(g_dt);
	const lorenz::Model<double> md(g_dt);

	// speed
	lorenz::State<R> end{};
	const Timing t = time_it([&] {
		auto s = lorenz::initial<R>();
		for (int i = 0; i < g_steps; ++i) s = lorenz::rk4_step(s, m);
		end = s;
		do_not_optimize(end);
	}, g_reps, g_steps);

	// free-running accuracy, long-time mean and the digest of every bit of the trajectory
	Digest d;
	auto s = lorenz::initial<R>();
	double err_t1 = NAN, valid = g_steps * g_dt, sum_z = 0.0;
	bool diverged = false;
	const int at_t1 = int(std::lround(1.0 / g_dt));
	const double attractor = 1.0;   // the attractor is about one unit wide in these variables
	for (int i = 1; i <= g_steps; ++i) {
		s = lorenz::rk4_step(s, m);
		d.add(raw_bits(s.x)); d.add(raw_bits(s.y)); d.add(raw_bits(s.z));
		const auto& r = ref[static_cast<std::size_t>(i)];
		const double e = lorenz::distance(s, r);
		if (i == at_t1) err_t1 = e / lorenz::norm(r);
		if (!diverged && !(e <= 0.4 * attractor)) { diverged = true; valid = i * g_dt; }
		sum_z += double(s.z);
	}

	// single-step accuracy along the reference trajectory
	double sum = 0.0;
	int count = 0;
	for (int i = 0; i < g_steps; i += 7) {
		const auto from = lorenz::cast<R>(ref[static_cast<std::size_t>(i)]);
		const auto to   = lorenz::rk4_step(from, m);
		const auto want = lorenz::rk4_step(ref[static_cast<std::size_t>(i)], md);
		const double e = lorenz::distance(to, want) / lorenz::norm(want);
		sum += e * e;
		++count;
	}

	Json().s("project", "lorenz").s("lib", lib_name()).s("type", type_name_of<R>())
	      .n("steps", g_steps).n("ns_step", t.min_ns).n("ns_step_median", t.median_ns).n("cycles_step", t.cycles).n("instr_step", t.instructions).n("misses_step", t.branch_misses)
	      .n("ns_op", t.min_ns / lorenz::ops_per_step)
	      .n("step_err", std::sqrt(sum / count)).n("err_t1", err_t1).n("valid_t", valid)
	      .n("mean_z", sum_z / g_steps).hex("digest", d.h).print();
}

template<unsigned nbits, unsigned es, class Reference>
void run_posit(const Reference& ref) { if constexpr (has_format<nbits, es>) run<pt<nbits, es>>(ref); }

int main(int argc, char** argv) {
	pin_to(int(arg(argc, argv, "cpu", 4)));
	g_steps = int(arg(argc, argv, "steps", g_steps));
	g_reps  = int(arg(argc, argv, "reps", g_reps));
	const auto ref = reference(g_steps);

	run<double>(ref);
	run<float>(ref);
#if defined(__FLT16_MANT_DIG__)
	run<_Float16>(ref);
#endif
	run_posit<8, 0>(ref);  run_posit<8, 1>(ref);  run_posit<8, 2>(ref);
	run_posit<16, 1>(ref); run_posit<16, 2>(ref);
	run_posit<32, 2>(ref);
#if defined(HAS_UNPACKED)
	run<upt<8, 0>>(ref);  run<upt<8, 1>>(ref);  run<upt<8, 2>>(ref);
	run<upt<16, 1>>(ref); run<upt<16, 2>>(ref);
	run<upt<32, 2>>(ref);
#endif
	if (arg(argc, argv, "all", 0) != 0) {   // the es sweep
		run_posit<16, 0>(ref); run_posit<16, 3>(ref);
		run_posit<32, 0>(ref); run_posit<32, 1>(ref); run_posit<32, 3>(ref);
#if defined(HAS_UNPACKED)
		run<upt<16, 0>>(ref); run<upt<16, 3>>(ref);
		run<upt<32, 0>>(ref); run<upt<32, 1>>(ref); run<upt<32, 3>>(ref);
#endif
	}
	return 0;
}
