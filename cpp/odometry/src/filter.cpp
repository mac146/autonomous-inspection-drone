#include "filter.hpp"

#include <algorithm>

namespace odometry {
namespace {

const Vec3 kGravity(0, 0, -9.81);

// Within these limits the phone counts as standing still.
constexpr double kStillTime = 0.5;      // seconds looked at
constexpr double kStillPixels = 8.0;    // hand tremor moves the picture a little even so
constexpr double kStillSpeedSd = 0.08;  // m/s, what "speed is zero" is worth with a trembling hand

constexpr double kShortestRest = 1.0, kLongestWait = 5.0;  // seconds, for the start

// A point must agree with the filter at least as well as 95 of 100 honest points would.
// Wilson-Hilferty's approximation of the chi-square table; good to 1% from 2 rows upward.
double largest_honest_distance(int rows) {
    const double k = 2.0 / (9.0 * rows);
    return rows * std::pow(1 - k + 1.645 * std::sqrt(k), 3);
}

}  // namespace

Filter::Filter(const Config& config)
    : config_(config), time_offset_(config.time_offset), gyro_lag_(config.gyro_lag) {
    camera_.focal = config.focal;
    camera_.centre = {config.centre_x, config.centre_y};
    camera_.height = config.height;
    camera_.distortion = config.distortion;
    camera_.readout = config.readout;
    camera_.mount = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(config.mount);
    camera_.lever = Eigen::Map<const Vec3>(config.lever);
}

// ---------------------------------------------------------------- one picture, step by step

Status Filter::add_picture(double time, const std::vector<Point>& points) {
    if (lost_) return Status::lost;
    if (!std::isfinite(time) || imu_.empty()) return Status::waiting;
    const double now = time + time_offset_;  // the same moment on the motion sensors' clock
    if (!running_ && !try_to_start(now)) return Status::waiting;
    if (now <= nav_.time) return Status::waiting;  // repeated or out of order

    propagate(now);

    if (standing_still(now, points)) {
        // New pictures from the same place say nothing new about distance. What we do know is
        // that the speed is zero, and that alone stops the sensor errors from piling up.
        Matrix h = Matrix::Zero(3, p_.cols());
        h.block<3, 3>(0, kVelocity).setIdentity();
        h.block<3, 3>(0, kRotation) = -skew(nav_.velocity);
        kalman_update(h, -nav_.velocity, kStillSpeedSd);
        return healthy() ? Status::standing : Status::lost;
    }

    remember_pose();
    const std::int64_t newest = first_serial_ + static_cast<std::int64_t>(poses_.size()) - 1;
    const bool full = poses_.size() >= static_cast<std::size_t>(config_.window);

    for (const auto& point : points) {
        if (!point.pixel.allFinite()) continue;
        Track& track = tracks_[point.id];
        if (!track.poses.empty() && track.poses.back() == newest) continue;  // id given twice
        track.poses.push_back(newest);
        track.pixels.push_back(point.pixel);
    }
    // A track is used once: when it ends, or when it spans the whole window. Using a sighting
    // twice would make the filter count the same evidence twice and become overconfident.
    std::vector<std::int64_t> finished;
    for (const auto& [id, track] : tracks_)
        if (track.poses.back() != newest || (full && track.poses.front() == first_serial_))
            finished.push_back(id);
    std::sort(finished.begin(), finished.end());  // a hash map's order is not repeatable
    update_from_tracks(finished);
    for (const auto id : finished) tracks_.erase(id);
    if (full) forget_oldest_pose();
    return healthy() ? Status::tracking : Status::lost;
}

// ---------------------------------------------------------------- starting

// Wait for the phone to be held still, and start at the moment it first moves. If that never
// happens, start anyway with much larger uncertainty.
bool Filter::try_to_start(double time) {
    if (first_picture_ < 0) first_picture_ = calm_since_ = std::max(time, imu_.first_time());
    const double window_start = std::max(calm_since_, time - kStillTime);
    const ImuSummary latest = imu_.summary(window_start, time);
    if (latest.calm() || latest.count < 10) return false;

    const double rest_end = time - kStillTime;
    if (rest_end - calm_since_ >= kShortestRest) {
        start(rest_end, imu_.summary(calm_since_, rest_end), true);
        return true;
    }
    calm_since_ = time;  // that rest was too short: look for another
    if (time - first_picture_ < kLongestWait) return false;
    start(time, imu_.summary(time - 1.0, time), false);
    return true;
}

void Filter::start(double time, const ImuSummary& rest, bool still) {
    nav_.time = time;
    started_still_ = still;

    // At rest the accelerometer feels only the push against gravity, so its average points up.
    // Heading cannot be known: we call "the way the camera first looked" the x direction.
    const Vec3 up = rest.accel.normalized();
    Vec3 forward = camera_.mount.col(2);
    forward -= up * up.dot(forward);
    if (forward.norm() < 0.1) {  // camera pointing at the floor or sky: use the picture's top
        forward = -camera_.mount.col(1);
        forward -= up * up.dot(forward);
    }
    forward.normalize();
    nav_.rotation.row(0) = forward;
    nav_.rotation.row(1) = up.cross(forward);
    nav_.rotation.row(2) = up;

    // Standing still, whatever the gyroscope reads is its own error. For the accelerometer only
    // the part along gravity can be seen (its length should be exactly 9.81).
    nav_.gyro_bias = still ? rest.gyro : Vec3::Zero();
    nav_.accel_bias = still ? Vec3(rest.accel + nav_.rotation.transpose() * kGravity) : Vec3::Zero();

    p_ = Matrix::Zero(kPoses, kPoses);
    const auto set = [this](int at, double sd) {
        p_.block<3, 3>(at, at) = Mat3::Identity() * sd * sd;
    };
    set(kVelocity, still ? 0.05 : 1.0);
    set(kGyroBias, still ? 0.004 : config_.gyro_bias_sd);
    set(kAccelBias, config_.accel_bias_sd);
    // A sideways accelerometer error looks exactly like a tilt: 0.1 m/s^2 is 0.6 degrees. The two
    // errors are tied together, and saying so lets the filter fix both once either becomes clear.
    const Mat3 tilt_by_bias = -skew(kGravity) * nav_.rotation / kGravity.squaredNorm();
    p_.block<3, 3>(kRotation, kAccelBias) = tilt_by_bias * p_.block<3, 3>(kAccelBias, kAccelBias);
    p_.block<3, 3>(kAccelBias, kRotation) = p_.block<3, 3>(kRotation, kAccelBias).transpose();
    const double tilt_sd = still ? 0.005 : 0.15;
    p_.block<3, 3>(kRotation, kRotation) =
        p_.block<3, 3>(kRotation, kAccelBias) * tilt_by_bias.transpose();
    p_.block<2, 2>(kRotation, kRotation).diagonal().array() += tilt_sd * tilt_sd;
    p_(kGyroLag, kGyroLag) = std::pow(config_.gyro_lag_sd, 2);
    p_(kTimeOffset, kTimeOffset) = std::pow(config_.time_offset_sd, 2);
    p_(kCamera + cFocal, kCamera + cFocal) = std::pow(config_.focal_sd, 2);
    p_(kCamera + cCentre, kCamera + cCentre) = std::pow(config_.centre_sd, 2);
    p_(kCamera + cCentre + 1, kCamera + cCentre + 1) = std::pow(config_.centre_sd, 2);
    p_(kCamera + cDistortion, kCamera + cDistortion) = std::pow(config_.distortion_sd, 2);
    p_(kCamera + cReadout, kCamera + cReadout) = std::pow(config_.readout_sd, 2);
    set(kCamera + cMount, config_.mount_sd);
    running_ = true;
}

// ---------------------------------------------------------------- moving forward in time

// Add up the motion readings until the given time, and let the uncertainty grow with them.
void Filter::propagate(double until) {
    Eigen::Matrix<double, kNavSize, kNavSize> total, step, noise;
    total.setIdentity();
    noise.setZero();
    while (nav_.time < until - 1e-9) {
        const double next = imu_.next_time(nav_.time, until), dt = next - nav_.time;
        // In a hole in the data we only guess what happened, so the noise is far larger there.
        // (A reading or two skipped now and then is normal for a phone.)
        const bool hole = imu_.gap_at(0.5 * (nav_.time + next)) > 0.09;
        const double gyro_sd = hole ? 0.3 : config_.gyro_noise;
        const double accel_sd = hole ? 1.0 : config_.accel_noise;

        const ImuSample a = imu_.at(nav_.time), b = imu_.at(next);
        const Vec3 rate_now = turn_rate(nav_.time), rate_next = turn_rate(next);
        const Vec3 turn = 0.5 * (rate_now + rate_next);
        const Mat3 middle = nav_.rotation * to_rotation(0.5 * turn * dt);
        const Mat3 end = nav_.rotation * to_rotation(turn * dt);
        const Vec3 accel = 0.5 * (nav_.rotation * (a.accel - nav_.accel_bias) +
                                  end * (b.accel - nav_.accel_bias)) + kGravity;

        // How an error now becomes an error a moment later. With errors measured in world axes,
        // gravity is the only thing that links rotation to speed, and nothing in the first three
        // columns depends on our (possibly wrong) estimate. See "Which error?" in the README.
        Eigen::Matrix<double, kNavSize, kNavSize> f;
        f.setZero();
        f.block<3, 3>(kVelocity, kRotation) = skew(kGravity);
        f.block<3, 3>(kPosition, kVelocity).setIdentity();
        f.block<3, 3>(kRotation, kGyroBias) = -middle;
        f.block<3, 3>(kVelocity, kGyroBias) = -skew(nav_.velocity) * middle;
        f.block<3, 3>(kPosition, kGyroBias) = -skew(nav_.position) * middle;
        f.block<3, 3>(kVelocity, kAccelBias) = -middle;
        // Reading the turn rate a moment too early is wrong by (how fast it changes) x (moment).
        f.block<9, 1>(0, kGyroLag) = -f.block<9, 3>(0, kGyroBias) * (rate_next - rate_now) / dt;
        step = f * dt + 0.5 * f * f * dt * dt;
        step.diagonal().array() += 1;

        // Sensor noise enters exactly where the matching bias does.
        const Eigen::Matrix<double, kNavSize, 3> by_gyro = f.middleCols<3>(kGyroBias);
        const Eigen::Matrix<double, kNavSize, 3> by_accel = f.middleCols<3>(kAccelBias);
        noise = (step * noise * step.transpose()).eval();
        noise += (by_gyro * by_gyro.transpose() * gyro_sd * gyro_sd +
                  by_accel * by_accel.transpose() * accel_sd * accel_sd) * dt;
        noise.block<3, 3>(kGyroBias, kGyroBias).diagonal().array() +=
            config_.gyro_drift * config_.gyro_drift * dt;
        noise.block<3, 3>(kAccelBias, kAccelBias).diagonal().array() +=
            config_.accel_drift * config_.accel_drift * dt;
        total = (step * total).eval();

        nav_.position += nav_.velocity * dt + 0.5 * accel * dt * dt;
        nav_.velocity += accel * dt;
        nav_.rotation = end;
        nav_.time = next;
    }
    nav_.time = until;
    nav_.rotation = repaired(nav_.rotation);

    const int rest = static_cast<int>(p_.cols()) - kNavSize;
    p_.topLeftCorner<kNavSize, kNavSize>() =
        (total * p_.topLeftCorner<kNavSize, kNavSize>() * total.transpose() + noise).eval();
    p_.topRightCorner(kNavSize, rest) = (total * p_.topRightCorner(kNavSize, rest)).eval();
    p_.bottomLeftCorner(rest, kNavSize) = p_.topRightCorner(kNavSize, rest).transpose();
    imu_.forget_before(until - 2.0);
}

// Calm sensors alone are not enough: a drone in smooth flight feels nothing either. So the
// picture must also have stayed in place for half a second.
bool Filter::standing_still(double time, const std::vector<Point>& points) {
    Seen now{time, {}};
    for (const auto& p : points) now.pixels.emplace(p.id, p.pixel);
    std::vector<double> moved;
    bool long_enough = false;
    while (recent_.size() > 1 && recent_[1].time <= time - kStillTime) recent_.pop_front();
    if (!recent_.empty() && recent_.front().time <= time - kStillTime) {
        long_enough = true;
        for (const auto& [id, pixel] : recent_.front().pixels) {
            const auto it = now.pixels.find(id);
            if (it != now.pixels.end()) moved.push_back((it->second - pixel).norm());
        }
    }
    recent_.push_back(std::move(now));
    if (config_.use_standstill == 0 || !long_enough || moved.size() < 10) return false;
    std::nth_element(moved.begin(), moved.begin() + moved.size() / 2, moved.end());
    return moved[moved.size() / 2] < kStillPixels && imu_.summary(time - kStillTime, time).calm();
}

// ---------------------------------------------------------------- the window of past poses

// Copy the present pose into the window. The copy has the same error as the original, plus one
// more: if the clocks are out by a moment, the picture was really taken a little further along.
void Filter::remember_pose() {
    Pose pose;
    pose.rotation = nav_.rotation;
    pose.position = nav_.position;
    pose.velocity = nav_.velocity;
    pose.turn_rate = turn_rate(nav_.time);
    poses_.push_back(pose);

    const int n = static_cast<int>(p_.cols());
    Matrix copy = Matrix::Zero(6, n);
    copy.block<3, 3>(0, kRotation).setIdentity();
    copy.block<3, 3>(3, kPosition).setIdentity();
    const Vec3 world_turn = pose.rotation * pose.turn_rate;
    copy.block<3, 1>(0, kTimeOffset) = world_turn;
    copy.block<3, 1>(3, kTimeOffset) = pose.velocity - world_turn.cross(pose.position);

    Matrix bigger(n + 6, n + 6);
    bigger.topLeftCorner(n, n) = p_;
    bigger.bottomLeftCorner(6, n) = copy * p_;
    bigger.topRightCorner(n, 6) = bigger.bottomLeftCorner(6, n).transpose();
    bigger.bottomRightCorner(6, 6) = bigger.bottomLeftCorner(6, n) * copy.transpose();
    p_ = std::move(bigger);
}

void Filter::forget_oldest_pose() {
    const int after = static_cast<int>(p_.cols()) - kPoses - 6;
    Matrix smaller(kPoses + after, kPoses + after);
    smaller.topLeftCorner(kPoses, kPoses) = p_.topLeftCorner(kPoses, kPoses);
    smaller.topRightCorner(kPoses, after) = p_.topRightCorner(kPoses, after);
    smaller.bottomLeftCorner(after, kPoses) = p_.bottomLeftCorner(after, kPoses);
    smaller.bottomRightCorner(after, after) = p_.bottomRightCorner(after, after);
    p_ = std::move(smaller);
    poses_.erase(poses_.begin());
    ++first_serial_;
}

// ---------------------------------------------------------------- learning from the pictures

// What one followed point says about the poses it was seen from.
std::optional<Filter::Equations> Filter::equations_for(const Track& track) const {
    std::vector<Sighting> seen;
    for (std::size_t i = 0; i < track.poses.size(); ++i)
        seen.push_back({static_cast<int>(track.poses[i] - first_serial_), track.pixels[i]});
    const auto point = triangulate(seen, poses_, camera_);
    if (!point) return std::nullopt;
    const auto line = linearise(*point, seen, poses_, camera_);
    if (!line) return std::nullopt;

    const int rows = static_cast<int>(line->error.size());
    Matrix h = Matrix::Zero(rows, p_.cols());
    h.middleCols<cCount>(kCamera) = line->by_camera;
    h.rightCols(line->by_pose.cols()) = line->by_pose;

    // We do not know exactly where the point is, and do not want to. Turning the equations with
    // an orthogonal matrix puts everything about the point in the first 3 rows; the others are
    // free of it and only speak about the phone. Turning does not change the noise.
    const Eigen::HouseholderQR<Matrix> qr(line->by_point);
    h.applyOnTheLeft(qr.householderQ().transpose());
    const Vector error = qr.householderQ().transpose() * line->error;
    return Equations{h.bottomRows(rows - 3), error.tail(rows - 3)};
}

void Filter::update_from_tracks(const std::vector<std::int64_t>& ids) {
    std::vector<Equations> good;
    int rows = 0;
    const double noise = config_.pixel_noise * config_.pixel_noise;
    for (const auto id : ids) {
        const Track& track = tracks_.at(id);
        if (track.poses.size() < 4) continue;  // too short to check against anything
        auto eq = equations_for(track);
        if (!eq) { ++rejected_; continue; }
        // Is the disagreement believable, given how unsure the filter is of itself?
        Matrix s = eq->h * p_ * eq->h.transpose();
        s.diagonal().array() += noise;
        const double distance = eq->error.dot(s.ldlt().solve(eq->error));
        if (!(distance < largest_honest_distance(static_cast<int>(eq->error.size())))) {
            ++rejected_;
            continue;
        }
        ++used_;
        rows += static_cast<int>(eq->error.size());
        good.push_back(std::move(*eq));
    }
    if (good.empty()) return;
    Matrix h(rows, p_.cols());
    Vector error(rows);
    int at = 0;
    for (const auto& eq : good) {
        h.middleRows(at, eq.h.rows()) = eq.h;
        error.segment(at, eq.error.size()) = eq.error;
        at += static_cast<int>(eq.error.size());
    }
    kalman_update(std::move(h), std::move(error), config_.pixel_noise);
}

void Filter::kalman_update(Matrix h, Vector error, double noise_sd) {
    const Eigen::Index n = p_.cols();
    if (h.rows() > n) {
        // More equations than unknowns: the same turning trick squeezes them into n equations
        // that say exactly as much.
        const Eigen::HouseholderQR<Matrix> qr(h);
        error = (qr.householderQ().transpose() * error).head(n).eval();
        h = Matrix(qr.matrixQR().topRows(n).triangularView<Eigen::Upper>());
    }
    const Matrix ph = p_ * h.transpose();
    Matrix s = h * ph;
    s.diagonal().array() += noise_sd * noise_sd;
    const Eigen::LLT<Matrix> solver(s);
    if (solver.info() != Eigen::Success) return;
    // K = P H' S^-1, and then P - K S K'. With S = L L' both come from one triangular solve.
    const Matrix half = solver.matrixL().solve(ph.transpose());
    const Vector dx = half.transpose() * solver.matrixL().solve(error);
    p_.noalias() -= half.transpose() * half;
    p_ = (0.5 * (p_ + p_.transpose())).eval();
    apply_correction(dx);
}

// Rotation errors turn the whole world about its origin, so they carry position and speed along.
void Filter::apply_correction(const Vector& dx) {
    const Mat3 turn = to_rotation(dx.segment<3>(kRotation));
    nav_.rotation = repaired(turn * nav_.rotation);
    nav_.position = turn * nav_.position + dx.segment<3>(kPosition);
    nav_.velocity = turn * nav_.velocity + dx.segment<3>(kVelocity);
    nav_.gyro_bias += dx.segment<3>(kGyroBias);
    nav_.accel_bias += dx.segment<3>(kAccelBias);
    gyro_lag_ += dx(kGyroLag);
    time_offset_ += dx(kTimeOffset);
    camera_.focal += dx(kCamera + cFocal);
    camera_.centre += dx.segment<2>(kCamera + cCentre);
    camera_.distortion += dx(kCamera + cDistortion);
    camera_.readout += dx(kCamera + cReadout);
    camera_.mount = repaired(to_rotation(dx.segment<3>(kCamera + cMount)) * camera_.mount);
    for (std::size_t i = 0; i < poses_.size(); ++i) {
        const auto d = dx.segment<6>(kPoses + 6 * static_cast<int>(i));
        const Mat3 r = to_rotation(d.head<3>());
        poses_[i].rotation = repaired(r * poses_[i].rotation);
        poses_[i].position = r * poses_[i].position + d.tail<3>();
        poses_[i].velocity = r * poses_[i].velocity;
    }
}

// ---------------------------------------------------------------- reporting

bool Filter::healthy() {
    lost_ = !(nav_.rotation.allFinite() && nav_.position.allFinite() &&
                 nav_.velocity.allFinite() && p_.allFinite() &&
                 nav_.velocity.norm() < 30 && camera_.focal > 0);
    return !lost_;
}

Eigen::Matrix<double, 6, 6> Filter::pose_covariance() const {
    Eigen::Matrix<double, 6, 6> out = Eigen::Matrix<double, 6, 6>::Zero();
    if (!running_) return out;
    Eigen::Matrix<double, 6, 6> plain = Eigen::Matrix<double, 6, 6>::Identity();
    plain.block<3, 3>(3, 0) = -skew(nav_.position);
    return plain * p_.topLeftCorner<6, 6>() * plain.transpose();
}

double Filter::speed_sd() const {
    if (!running_) return 0;
    Eigen::Matrix<double, 3, 6> plain;
    plain << -skew(nav_.velocity), Mat3::Identity();
    Eigen::Matrix<double, 6, 6> p;
    p << p_.block<3, 3>(kRotation, kRotation), p_.block<3, 3>(kRotation, kVelocity),
        p_.block<3, 3>(kVelocity, kRotation), p_.block<3, 3>(kVelocity, kVelocity);
    return std::sqrt(std::max(0.0, (plain * p * plain.transpose()).trace()));
}

}  // namespace odometry
