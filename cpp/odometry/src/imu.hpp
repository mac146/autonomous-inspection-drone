// The motion sensors: a short memory of readings, and questions about them.
#pragma once
#include <deque>

#include "rotation.hpp"

namespace odometry {

struct ImuSample {
    double time;
    Vec3 accel;  // m/s^2, with gravity: a phone lying still reads 9.8 upwards
    Vec3 gyro;   // rad/s
    bool finite() const { return std::isfinite(time) && accel.allFinite() && gyro.allFinite(); }
};

struct ImuSummary {
    int count = 0;
    Vec3 accel = Vec3::Zero(), gyro = Vec3::Zero();  // averages
    double accel_spread = 0;                         // standard deviation, all axes together
    bool calm() const { return count >= 10 && accel_spread < 0.35 && gyro.norm() < 0.10; }
};

class ImuBuffer {
public:
    bool add(const ImuSample& s);  // false if the reading is unusable or out of order
    bool empty() const { return samples_.empty(); }
    double first_time() const { return samples_.front().time; }
    double last_time() const { return samples_.back().time; }

    // The reading at any moment, on the straight line between its neighbours.
    ImuSample at(double time) const;
    // First reading time strictly after `time`, or `limit` if that comes sooner.
    double next_time(double time, double limit) const;
    // Distance in time between the two readings around `time`.
    double gap_at(double time) const;
    ImuSummary summary(double from, double to) const;
    void forget_before(double time);

private:
    std::deque<ImuSample> samples_;
};

}  // namespace odometry
