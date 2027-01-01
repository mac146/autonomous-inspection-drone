// Visual-inertial odometry: where has the phone gone, from its camera and motion sensors alone?
//
// An error-state Kalman filter with a sliding window of past poses (an "MSCKF"). Read the README
// next to this folder first; the section names there match the function names here.
#pragma once
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "imu.hpp"
#include "landmark.hpp"

namespace odometry {

// Plain numbers only: Python fills this in, see Config in bindings.py (same order!).
struct Config {
    double focal, centre_x, centre_y;   // pixels
    double height;                      // pixels
    double distortion;                  // lens, see Camera
    double readout;                     // rolling shutter: seconds from top row to bottom row
    double mount[9];                    // camera axes to phone axes, row by row
    double lever[3];                    // camera position on the phone, metres
    double time_offset;                 // motion-sensor clock minus picture clock, seconds
    double gyro_lag;                    // how old a turn rate is compared with its acceleration

    // How sure we are of the settings above (standard deviations). 0 means "trust it exactly".
    double focal_sd, centre_sd, distortion_sd, readout_sd, mount_sd, time_offset_sd, gyro_lag_sd;
    // Sensor noise: per square root of second, and how fast the slow errors (biases) wander.
    double gyro_noise, accel_noise, gyro_drift, accel_drift;
    double gyro_bias_sd, accel_bias_sd;  // the constant part of the sensor errors at the start
    double pixel_noise;                  // how well a point is followed, pixels

    double window;                       // how many past poses are kept
    double use_standstill;               // 1: when nothing moves, tell the filter so
};

enum class Status : int { waiting = 0, tracking = 1, standing = 2, lost = 3 };

class Filter {
public:
    explicit Filter(const Config& config);

    bool add_imu(const ImuSample& sample) { return imu_.add(sample); }

    struct Point { std::int64_t id; Vec2 pixel; };
    // One picture: the points followed into it. Motion readings up to its time must come first.
    Status add_picture(double time, const std::vector<Point>& points);

    struct Nav {  // the state of the phone itself
        double time = 0;
        Mat3 rotation = Mat3::Identity();
        Vec3 position = Vec3::Zero(), velocity = Vec3::Zero();
        Vec3 gyro_bias = Vec3::Zero(), accel_bias = Vec3::Zero();
    };
    const Nav& nav() const { return nav_; }
    const Camera& camera() const { return camera_; }
    double time_offset() const { return time_offset_; }
    double gyro_lag() const { return gyro_lag_; }
    // Uncertainty of (rotation, position) in plain terms, 6x6.
    Eigen::Matrix<double, 6, 6> pose_covariance() const;
    double speed_sd() const;
    bool started_still() const { return started_still_; }
    int points_used() const { return used_; }
    int points_rejected() const { return rejected_; }

private:
    // Where each unknown sits in the error vector.
    enum : int { kRotation = 0, kPosition = 3, kVelocity = 6, kGyroBias = 9, kAccelBias = 12,
                 kGyroLag = 15, kTimeOffset = 16, kCamera = 17, kPoses = kCamera + cCount };
    static constexpr int kNavSize = 16;  // the part that changes as time passes

    struct Track {
        std::vector<std::int64_t> poses;  // serial numbers of the poses it was seen from
        std::vector<Vec2> pixels;
    };
    struct Equations { Matrix h; Vector error; };  // error = h * state error + noise

    Vec3 turn_rate(double time) const { return imu_.at(time + gyro_lag_).gyro - nav_.gyro_bias; }
    bool try_to_start(double time);
    void start(double time, const ImuSummary& rest, bool still);
    void propagate(double until);
    bool standing_still(double time, const std::vector<Point>& points);
    void remember_pose();
    void forget_oldest_pose();
    void update_from_tracks(const std::vector<std::int64_t>& ids);
    std::optional<Equations> equations_for(const Track& track) const;
    void kalman_update(Matrix h, Vector error, double noise_sd);
    void apply_correction(const Vector& dx);
    bool healthy();                       // notices numbers gone mad, and stops

    Config config_;
    ImuBuffer imu_;
    Camera camera_;
    double time_offset_, gyro_lag_;
    Nav nav_;
    Matrix p_;                            // covariance of the whole error vector
    std::vector<Pose> poses_;             // the window, oldest first
    std::int64_t first_serial_ = 0;       // serial number of poses_[0]
    std::unordered_map<std::int64_t, Track> tracks_;

    struct Seen { double time; std::unordered_map<std::int64_t, Vec2> pixels; };
    std::deque<Seen> recent_;             // the last half second of pictures, for standing_still

    bool running_ = false, lost_ = false, started_still_ = false;
    double first_picture_ = -1, calm_since_ = -1;
    int used_ = 0, rejected_ = 0;
};

}  // namespace odometry
