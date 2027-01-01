// The last check between any command and the motors: speed limits near turbines and fences,
// and the way round a turbine. A port of limit_velocity (simulation/cockpit/control.py) and
// route_around (simulation/cockpit/geometry.py). Units are metres and seconds.
#pragma once

#include <cstddef>
#include <cstdint>

namespace flight {

struct Vec3 {
    double x, y, z;
};

struct Turbine {
    double x, y;
};

// A borrowed view of the caller's array: a pointer and a length, never a copy.
struct Turbines {
    const Turbine* data;
    std::size_t count;
    const Turbine* begin() const noexcept { return data; }
    const Turbine* end() const noexcept { return data + count; }
};

// Filled in by the caller, so Python stays the only place where these numbers are written.
struct Config {
    double tower_keepout, rotor_keepout, rotor_centre, rotor_z, blade_length, corner;
    double floor_z, ceiling_z;
    double fence_x_min, fence_x_max, fence_y_min, fence_y_max;
};

enum class Warning : std::int32_t { none, blades_above, too_close, edge, maximum_height };

struct Limited {
    Vec3 velocity;
    Warning warning;
};

struct Clearance {
    double gap;     // metres outside the no-fly area, negative inside
    double ux, uy;  // unit vector pointing away from it
};

Clearance clearance(const Config& c, double x, double y, Turbine t, double z) noexcept;
Limited limit_velocity(const Config& c, Vec3 pos, Vec3 vel, Turbines turbines) noexcept;
Vec3 route_around(const Config& c, Vec3 pos, Vec3 target, Turbines turbines) noexcept;

}  // namespace flight
