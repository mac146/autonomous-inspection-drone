// The door into the library. C functions have plain names and plain data, so any language can
// call them; C++ names, classes and exceptions never cross it.
#include <cmath>
#include <type_traits>

#include "flight_safety.hpp"

#define API extern "C" __attribute__((visibility("default")))

using namespace flight;

// Python describes these structs again in flight_safety.py, so they must be plain C layout.
static_assert(std::is_standard_layout_v<Config> && std::is_trivially_copyable_v<Config>);
static_assert(sizeof(Vec3) == 24 && sizeof(Turbine) == 16 && sizeof(Config) == 96);

namespace {

constexpr int kOk = 0, kBadInput = 1;
constexpr double kFarthest = 10'000.0;  // metres; bounds how long a route search can take

bool sane(double v) noexcept { return std::isfinite(v) && std::abs(v) <= kFarthest; }
bool sane(const Vec3& v) noexcept { return sane(v.x) && sane(v.y) && sane(v.z); }
bool sane(const Turbine* t, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i)
        if (!sane(t[i].x) || !sane(t[i].y)) return false;
    return true;
}

}  // namespace

// On bad input: returns 1 and a velocity of zero, never a guess.
API int fs_limit_velocity(const Config* config, const Vec3* pos, const Vec3* vel,
                          const Turbine* turbines, std::size_t count, Vec3* out,
                          std::int32_t* warning) noexcept {
    *out = {0.0, 0.0, 0.0};
    *warning = 0;
    if (!sane(*pos) || !sane(*vel) || !sane(turbines, count)) return kBadInput;
    const Limited result = limit_velocity(*config, *pos, *vel, {turbines, count});
    *out = result.velocity;
    *warning = static_cast<std::int32_t>(result.warning);
    return kOk;
}

// On bad input: returns 1 and the current position, which means stay where you are.
API int fs_route_around(const Config* config, const Vec3* pos, const Vec3* target,
                        const Turbine* turbines, std::size_t count, Vec3* out) noexcept {
    *out = *pos;
    if (!sane(*pos) || !sane(*target) || !sane(turbines, count)) return kBadInput;
    *out = route_around(*config, *pos, *target, {turbines, count});
    return kOk;
}
