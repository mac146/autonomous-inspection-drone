#include "flight_safety.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace flight {
namespace {

struct Point {
    double x, y;
};

struct Capsule {
    double cx, cy, half, radius;
};

double distance(Point a, Point b) noexcept { return std::hypot(a.x - b.x, a.y - b.y); }

double clamp(double v, double lo, double hi) noexcept { return std::max(lo, std::min(hi, v)); }

// Near the ground a turbine is a tower. At rotor height it is a capsule along y.
Capsule shape(const Config& c, Turbine t, double z) noexcept {
    if (z > c.rotor_z) return {t.x + c.rotor_centre, t.y, c.blade_length, c.rotor_keepout};
    return {t.x, t.y, 0.0, c.tower_keepout};
}

// Is the straight line a-b at least `limit` metres outside the no-fly area?
bool is_open(const Config& c, Point a, Point b, Turbine t, double z, double limit) noexcept {
    const int steps = std::max(1, static_cast<int>(distance(a, b) / 0.4));
    for (int i = 0; i <= steps; ++i) {
        const double x = a.x + (b.x - a.x) * i / steps;
        const double y = a.y + (b.y - a.y) * i / steps;
        if (clearance(c, x, y, t, z).gap < limit) return false;
    }
    return true;
}

// Quick test: the line a-b passes nowhere near this turbine.
bool is_far(const Config& c, Point a, Point b, Turbine t) noexcept {
    const double dx = b.x - a.x, dy = b.y - a.y;
    const double k =
        clamp(((t.x - a.x) * dx + (t.y - a.y) * dy) / (dx * dx + dy * dy), 0.0, 1.0);
    return distance({a.x + k * dx, a.y + k * dy}, {t.x, t.y}) >
           c.blade_length + c.rotor_keepout + std::abs(c.rotor_centre) + 0.5;
}

// The shortest open path seen so far, remembered by its first corner only.
struct Best {
    bool found = false;
    double length = 0.0;
    Point first{};
};

// Start, up to three corners, end. The size is known, so it lives on the stack.
struct Path {
    std::array<Point, 5> points;
    int count;
};

void consider(const Config& c, const Path& path, Turbine t, double z, double limit,
              Best& best) noexcept {
    double length = 0.0;
    for (int i = 0; i + 1 < path.count; ++i) length += distance(path.points[i], path.points[i + 1]);
    if (best.found && length >= best.length) return;
    for (int i = 0; i + 1 < path.count; ++i)
        if (!is_open(c, path.points[i], path.points[i + 1], t, z, limit)) return;
    best = {true, length, path.points[1]};
}

double limit_to_fence(double p, double v, double lo, double hi, Warning& warning) noexcept {
    const double safe = clamp(v, 1.5 * (lo - p), 1.5 * (hi - p));
    if (std::abs(safe - v) > 0.3) warning = Warning::edge;
    return safe;
}

}  // namespace

Clearance clearance(const Config& c, double x, double y, Turbine t, double z) noexcept {
    const Capsule s = shape(c, t, z);
    const double dx = x - s.cx, dy = y - clamp(y, s.cy - s.half, s.cy + s.half);
    const double r = std::hypot(dx, dy);
    if (r > 1e-6) return {r - s.radius, dx / r, dy / r};
    return {-s.radius, -1.0, 0.0};
}

Limited limit_velocity(const Config& c, Vec3 pos, Vec3 vel, Turbines turbines) noexcept {
    Warning warning = Warning::none;
    for (const Turbine t : turbines) {
        // Blades overhead: do not climb into them.
        if (pos.z <= c.rotor_z && vel.z > 0 &&
            clearance(c, pos.x, pos.y, t, c.rotor_z + 1).gap < 0) {
            const double allowed = std::max(0.0, c.rotor_z - 0.2 - pos.z);
            if (vel.z > allowed) {
                vel.z = allowed;
                warning = Warning::blades_above;
            }
        }
        const Clearance near = clearance(c, pos.x, pos.y, t, pos.z);
        const double inward = -(vel.x * near.ux + vel.y * near.uy);
        // Outside: slow down smoothly and stop at the limit. Inside: back out.
        const double allowed =
            near.gap < 0 ? -std::min(1.0, -near.gap + 0.2) : std::max(0.0, near.gap);
        if (inward > allowed && near.gap < 4.0) {
            vel.x += (inward - allowed) * near.ux;
            vel.y += (inward - allowed) * near.uy;
            warning = Warning::too_close;
        }
    }
    // Fences last, so nothing above can push the drone through them.
    vel.x = limit_to_fence(pos.x, vel.x, c.fence_x_min, c.fence_x_max, warning);
    vel.y = limit_to_fence(pos.y, vel.y, c.fence_y_min, c.fence_y_max, warning);
    const double top = clamp(vel.z, 1.5 * (c.floor_z - pos.z), 1.5 * (c.ceiling_z - pos.z));
    if (vel.z > 0 && vel.z - top > 0.3) warning = Warning::maximum_height;
    return {{vel.x, vel.y, top}, warning};
}

Vec3 route_around(const Config& c, Vec3 pos, Vec3 target, Turbines turbines) noexcept {
    const Point a{pos.x, pos.y}, b{target.x, target.y};
    const double z = std::max(pos.z, target.z);
    if (distance(a, b) < 1e-6) return target;

    // The nearest turbine in the way, if any.
    const Turbine* blocking = nullptr;
    double nearest = 0.0, limit = 0.0;
    for (const Turbine& t : turbines) {
        if (is_far(c, a, b, t)) continue;
        const double near =
            std::min(clearance(c, a.x, a.y, t, z).gap, clearance(c, b.x, b.y, t, z).gap);
        const double room = std::min(0.3, near - 0.05);  // gusts may have pushed it closer
        if (is_open(c, a, b, t, z, room)) continue;
        const double d = distance(a, {t.x, t.y});
        if (!blocking || d < nearest) {
            blocking = &t;
            nearest = d;
            limit = room;
        }
    }
    if (!blocking) return target;

    const Turbine t = *blocking;
    const Capsule s = shape(c, t, z);
    const double off = s.radius + c.corner;
    const std::array<Point, 4> corners{{{s.cx - off, s.cy - (s.half + off)},
                                        {s.cx - off, s.cy + (s.half + off)},
                                        {s.cx + off, s.cy - (s.half + off)},
                                        {s.cx + off, s.cy + (s.half + off)}}};
    Best best;
    for (const Point p : corners) consider(c, {{a, p, b}, 3}, t, z, limit, best);
    if (!best.found)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                if (i != j) consider(c, {{a, corners[i], corners[j], b}, 4}, t, z, limit, best);
    if (!best.found)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 4; ++k)
                    if (i != j && j != k && i != k)
                        consider(c, {{a, corners[i], corners[j], corners[k], b}, 5}, t, z, limit,
                                 best);
    return best.found ? Vec3{best.first.x, best.first.y, target.z} : target;
}

}  // namespace flight
