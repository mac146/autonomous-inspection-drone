// The door into the estimator: plain C functions, so that Python (or anything) can call it.
// See cpp/README.md for why. No exception may cross it, so every function catches everything.
#include <algorithm>
#include <exception>
#include <type_traits>

#include "filter.hpp"

#define API extern "C" __attribute__((visibility("default")))

using namespace odometry;

// Python describes these two again in bindings.py: same fields, same order.
struct State {
    double time;
    double position[3], velocity[3], rotation[9];  // rotation: phone axes to world, row by row
    double gyro_bias[3], accel_bias[3];
    double time_offset, gyro_lag, focal, speed_sd;
    double covariance[36];                         // rotation (rad, world axes), then position
    double used, rejected, started_still;
};
static_assert(std::is_trivially_copyable_v<Config> && std::is_standard_layout_v<Config>);
static_assert(sizeof(Config) == 36 * 8 && sizeof(State) == 65 * 8);

API Filter* od_create(const Config* config) noexcept {
    const auto* numbers = reinterpret_cast<const double*>(config);
    if (!std::all_of(numbers, numbers + sizeof(Config) / 8, [](double v) { return std::isfinite(v); }) ||
        config->focal <= 0 || config->pixel_noise <= 0 || config->window < 5 || config->window > 60)
        return nullptr;
    try { return new Filter(*config); } catch (const std::exception&) { return nullptr; }
}

API void od_destroy(Filter* filter) noexcept { delete filter; }

// rows: count times (seconds, ax, ay, az, gx, gy, gz). Returns how many were usable.
API int od_add_imu(Filter* filter, const double* rows, int count) noexcept {
    int kept = 0;
    try {
        for (int i = 0; i < count; ++i, rows += 7)
            kept += filter->add_imu({rows[0], {rows[1], rows[2], rows[3]}, {rows[4], rows[5], rows[6]}});
    } catch (const std::exception&) {}
    return kept;
}

// Returns a Status. `out` is filled in only while tracking or standing.
API int od_add_picture(Filter* filter, double time, const std::int64_t* ids, const double* pixels,
                       int count, State* out) noexcept {
    try {
        std::vector<Filter::Point> points(count);
        for (int i = 0; i < count; ++i) points[i] = {ids[i], {pixels[2 * i], pixels[2 * i + 1]}};
        const Status status = filter->add_picture(time, points);
        if (status != Status::tracking && status != Status::standing) return static_cast<int>(status);

        const auto& nav = filter->nav();
        using RowMajor3 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
        out->time = nav.time;
        Eigen::Map<Vec3>(out->position) = nav.position;
        Eigen::Map<Vec3>(out->velocity) = nav.velocity;
        Eigen::Map<RowMajor3>(out->rotation) = nav.rotation;
        Eigen::Map<Vec3>(out->gyro_bias) = nav.gyro_bias;
        Eigen::Map<Vec3>(out->accel_bias) = nav.accel_bias;
        out->time_offset = filter->time_offset();
        out->gyro_lag = filter->gyro_lag();
        out->focal = filter->camera().focal;
        out->speed_sd = filter->speed_sd();
        Eigen::Map<Eigen::Matrix<double, 6, 6>>(out->covariance) = filter->pose_covariance();
        out->used = filter->points_used();
        out->rejected = filter->points_rejected();
        out->started_still = filter->started_still();
        return static_cast<int>(status);
    } catch (const std::exception&) {
        return static_cast<int>(Status::lost);
    }
}
