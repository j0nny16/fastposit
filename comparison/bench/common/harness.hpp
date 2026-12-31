#pragma once
// harness.hpp: timing, digests and JSON-lines output shared by all benchmarks
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__)
#include <linux/perf_event.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace harness {

// pin the calling thread, so a hybrid CPU does not move the measurement between core types
inline void pin_to(int cpu) {
#if defined(__linux__)
	cpu_set_t set;
	CPU_ZERO(&set);
	CPU_SET(cpu, &set);
	if (sched_setaffinity(0, sizeof(set), &set) != 0) std::perror("sched_setaffinity");
#else
	(void)cpu;
#endif
}

using clock = std::chrono::steady_clock;
inline double seconds_since(clock::time_point t0) {
	return std::chrono::duration<double>(clock::now() - t0).count();
}

template<class T> inline void do_not_optimize(T const& value) { asm volatile("" : : "r,m"(value) : "memory"); }

// FNV-1a over 64-bit words: two runs with the same digest produced the same bits
struct Digest {
	std::uint64_t h = 1469598103934665603ull;
	void add(std::uint64_t v) {
		for (int i = 0; i < 8; ++i) { h ^= (v >> (8 * i)) & 0xffu; h *= 1099511628211ull; }
	}
};

// core cycles, instructions and mispredicted branches of this thread, in user mode. Unlike seconds they do not
// depend on the clock, which on a laptop follows battery and temperature. All zero where they cannot be read
class Counters {
public:
	struct Values { double cycles = 0, instructions = 0, branch_misses = 0; };
	Counters() {
#if defined(__linux__)
		// on a hybrid processor the performance cores are a device of their own
		std::uint64_t type = 0;
		if (std::FILE* f = std::fopen("/sys/bus/event_source/devices/cpu_core/type", "r")) {
			unsigned long long v = 0;
			if (std::fscanf(f, "%llu", &v) == 1) type = v;
			std::fclose(f);
		}
		const std::uint64_t events[3] = { PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_INSTRUCTIONS, PERF_COUNT_HW_BRANCH_MISSES };
		for (int i = 0; i < 3; ++i) {
			perf_event_attr attr{};
			attr.size = sizeof attr;
			attr.type = PERF_TYPE_HARDWARE;
			attr.config = events[i] | (type << 32);
			attr.read_format = PERF_FORMAT_GROUP;
			attr.exclude_kernel = attr.exclude_hv = 1;
			fd[i] = int(syscall(SYS_perf_event_open, &attr, 0, -1, i ? fd[0] : -1, 0));
			if (fd[i] < 0) { ok = false; break; }
		}
#else
		ok = false;
#endif
	}
	Values read() const {
		Values v;
#if defined(__linux__)
		std::uint64_t b[4];
		if (ok && ::read(fd[0], b, sizeof b) == ssize_t(sizeof b)) v = { double(b[1]), double(b[2]), double(b[3]) };
#endif
		return v;
	}
private:
	int  fd[3] = { -1, -1, -1 };
	bool ok = true;
};

// one group for the whole program: several would take turns on the hardware counters
inline const Counters& thread_counters() {
	static const Counters counters;
	return counters;
}

struct Timing { double min_ns, median_ns, cycles, instructions, branch_misses; };

// a processor that was idle starts slowly: work until its clock has settled, once per program
inline void warm_up() {
	static const bool done = [] {
		volatile std::uint64_t x = 0;
		for (const auto t0 = clock::now(); seconds_since(t0) < 0.7;) for (int i = 0; i < 1000; ++i) x = x + 1u;
		return true;
	}();
	(void)done;
}

// run fn() reps times and report the time, and what the counters saw, per unit of work
template<class F>
Timing time_it(F&& fn, int reps, double units) {
	warm_up();
	const Counters& counters = thread_counters();
	std::vector<double> t;
	t.reserve(static_cast<std::size_t>(reps));
	Counters::Values best;
	for (int r = 0; r < reps; ++r) {
		const auto c0 = counters.read();
		const auto t0 = clock::now();
		fn();
		t.push_back(seconds_since(t0) * 1e9 / units);
		const auto c1 = counters.read();
		const double cycles = (c1.cycles - c0.cycles) / units;
		if (r == 0 || cycles < best.cycles) best = { cycles, (c1.instructions - c0.instructions) / units, (c1.branch_misses - c0.branch_misses) / units };
	}
	std::sort(t.begin(), t.end());
	return { t.front(), t[t.size() / 2], best.cycles, best.instructions, best.branch_misses };
}

// one flat JSON object per line
class Json {
public:
	Json& s(const char* k, const std::string& v) { key(k); out += '"' + v + '"'; return *this; }
	Json& n(const char* k, double v) {
		key(k);
		if (std::isfinite(v)) { char b[40]; std::snprintf(b, sizeof b, "%.10g", v); out += b; }
		else out += "null";
		return *this;
	}
	Json& hex(const char* k, std::uint64_t v) { key(k); char b[32]; std::snprintf(b, sizeof b, "\"%016llx\"", (unsigned long long)v); out += b; return *this; }
	void print() { std::printf("{%s}\n", out.c_str()); std::fflush(stdout); }
private:
	std::string out;
	void key(const char* k) { if (!out.empty()) out += ','; out += '"'; out += k; out += "\":"; }
};

inline double arg(int argc, char** argv, const char* name, double fallback) {
	const std::size_t len = std::strlen(name);
	for (int i = 1; i < argc; ++i) {
		if (std::strncmp(argv[i], name, len) == 0 && argv[i][len] == '=') return std::atof(argv[i] + len + 1);
	}
	return fallback;
}

inline std::string arg_text(int argc, char** argv, const char* name) {
	const std::size_t len = std::strlen(name);
	for (int i = 1; i < argc; ++i) {
		if (std::strncmp(argv[i], name, len) == 0 && argv[i][len] == '=') return argv[i] + len + 1;
	}
	return {};
}

} // namespace harness
