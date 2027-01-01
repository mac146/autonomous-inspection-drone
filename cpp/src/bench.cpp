// How long one call takes, without Python in the way. Also proves that no call allocates.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>
#include <vector>

#include "flight_safety.hpp"

static std::size_t allocations = 0;

// Every `new` in this program lands here, so a hidden allocation cannot go unnoticed.
void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace flight;
using Clock = std::chrono::steady_clock;

constexpr int kCalls = 200'000;

// The same numbers as simulation/cockpit; only for timing.
constexpr Config kConfig{3.0, 3.5, -0.5, 14.5, 6.0, 1.2, 0.35, 30.0, -15.0, 173.0, -65.0, 65.0};

template <class Call>
void measure(const char* name, std::vector<double>& times, Call call) {
    const std::size_t before = allocations;
    for (int i = 0; i < kCalls; ++i) {
        const auto start = Clock::now();
        call(i);
        times[i] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    const std::size_t allocated = allocations - before;
    std::sort(times.begin(), times.end());
    std::printf("%-34s median %7.3f  p99 %7.3f  worst %8.1f us   allocations %zu\n", name,
                times[kCalls / 2], times[kCalls * 99 / 100], times.back(), allocated);
}

int main() {
    std::vector<Turbine> farm;
    for (int col = 0; col < 4; ++col)
        for (int row = -1; row <= 1; ++row) farm.push_back({18.0 + 45.0 * col, 45.0 * row});
    const Turbines all{farm.data(), farm.size()};

    std::mt19937 rng(1);
    std::uniform_real_distribution<double> ux(-15, 173), uy(-65, 65), uz(0.35, 30), uv(-5, 5);
    std::vector<Vec3> from(kCalls), to(kCalls), speed(kCalls);
    for (int i = 0; i < kCalls; ++i) {
        from[i] = {ux(rng), uy(rng), uz(rng)};
        to[i] = {ux(rng), uy(rng), uz(rng)};
        speed[i] = {uv(rng), uv(rng), uv(rng)};
    }
    std::vector<double> times(kCalls);
    volatile double sink = 0.0;  // stops the compiler from removing unused work

    std::printf("Pure C++, 12 turbines, %d calls each\n", kCalls);
    measure("timer alone", times, [&](int) {});
    measure("limit_velocity", times,
            [&](int i) { sink = limit_velocity(kConfig, from[i], speed[i], all).velocity.x; });
    measure("route_around, random trips", times,
            [&](int i) { sink = route_around(kConfig, from[i], to[i], all).x; });
    const Vec3 front{11.0, 0.0, 22.0}, behind{173.0, 0.0, 22.0};
    measure("route_around, turbine in the way", times,
            [&](int) { sink = route_around(kConfig, front, behind, all).x; });
}
