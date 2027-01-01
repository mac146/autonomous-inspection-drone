#include "imu.hpp"

#include <algorithm>

namespace odometry {
namespace {
bool later(double time, const ImuSample& s) { return time < s.time; }
}  // namespace

bool ImuBuffer::add(const ImuSample& s) {
    if (!s.finite() || (!samples_.empty() && s.time <= samples_.back().time)) return false;
    samples_.push_back(s);
    return true;
}

ImuSample ImuBuffer::at(double time) const {
    const auto b = std::upper_bound(samples_.begin(), samples_.end(), time, later);
    if (b == samples_.begin()) return {time, b->accel, b->gyro};
    const auto a = b - 1;
    if (b == samples_.end()) return {time, a->accel, a->gyro};
    const double w = (time - a->time) / (b->time - a->time);
    return {time, (1 - w) * a->accel + w * b->accel, (1 - w) * a->gyro + w * b->gyro};
}

double ImuBuffer::next_time(double time, double limit) const {
    const auto b = std::upper_bound(samples_.begin(), samples_.end(), time, later);
    return b == samples_.end() ? limit : std::min(b->time, limit);
}

double ImuBuffer::gap_at(double time) const {
    const auto b = std::upper_bound(samples_.begin(), samples_.end(), time, later);
    if (b == samples_.begin()) return b->time - time;
    return (b == samples_.end() ? time : b->time) - (b - 1)->time;
}

ImuSummary ImuBuffer::summary(double from, double to) const {
    ImuSummary out;
    double squares = 0;
    for (const auto& s : samples_) {
        if (s.time < from || s.time > to) continue;
        ++out.count;
        out.accel += s.accel;
        out.gyro += s.gyro;
        squares += s.accel.squaredNorm();
    }
    if (out.count == 0) return out;
    out.accel /= out.count;
    out.gyro /= out.count;
    out.accel_spread = std::sqrt(std::max(0.0, squares / out.count - out.accel.squaredNorm()));
    return out;
}

void ImuBuffer::forget_before(double time) {
    while (samples_.size() > 2 && samples_[1].time < time) samples_.pop_front();
}

}  // namespace odometry
