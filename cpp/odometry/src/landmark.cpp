#include "landmark.hpp"

namespace odometry {
namespace {

constexpr double kNearest = 0.15, kFarthest = 100.0;  // metres from the camera

using Mat23 = Eigen::Matrix<double, 2, 3>;

// Point in camera axes: x right, y down, z forward.
Vec3 in_camera(const Vec3& point, const Pose& pose, const Camera& camera) {
    const Vec3 in_phone = pose.rotation.transpose() * (point - pose.position);
    return camera.mount.transpose() * (in_phone - camera.lever);
}

// How the flat picture of a point (x/z, y/z) moves when the point moves in camera axes.
Mat23 flat_by_point(const Vec3& c) {
    Mat23 j;
    j << 1, 0, -c.x() / c.z(), 0, 1, -c.y() / c.z();
    return j / c.z();
}

// A real lens is not perfect: away from the middle, things land a little further out (or in).
Vec2 bend(const Vec2& flat, double distortion) {
    return flat * (1 + distortion * flat.squaredNorm());
}

// The reverse. For the weak bending of a phone's corrected picture one term is enough.
Vec2 unbend(const Vec2& bent, double distortion) {
    return bent * (1 - distortion * bent.squaredNorm());
}

double row_fraction(double row, const Camera& camera) { return row / camera.height - 0.5; }

}  // namespace

Pose pose_at_row(const Pose& pose, const Camera& camera, double row) {
    const double late = row_fraction(row, camera) * camera.readout;
    Pose out = pose;
    out.rotation = pose.rotation * to_rotation(pose.turn_rate * late);
    out.position += pose.velocity * late;
    return out;
}

std::optional<Vec2> project(const Vec3& point, const Pose& pose, const Camera& camera, double row) {
    const Vec3 c = in_camera(point, pose_at_row(pose, camera, row), camera);
    if (c.z() < 1e-3) return std::nullopt;
    return Vec2(camera.focal * bend(c.head<2>() / c.z(), camera.distortion) + camera.centre);
}

// The unknowns are (a, b, w): the point lies along direction (a, b, 1) from the first camera at
// distance 1/w. Using 1/distance keeps the problem well behaved for points very far away, where
// the distance itself could be 50 m or 500 m with hardly a pixel of difference.
std::optional<Vec3> triangulate(const std::vector<Sighting>& seen, const std::vector<Pose>& poses,
                                const Camera& camera) {
    struct View { Mat3 turn; Vec3 shift; Vec2 ray; };
    std::vector<View> views;
    Mat3 first_rotation = Mat3::Identity();
    Vec3 first_centre = Vec3::Zero();
    for (const auto& s : seen) {
        const Pose pose = pose_at_row(poses[s.pose], camera, s.pixel.y());
        const Mat3 rotation = pose.rotation * camera.mount;
        const Vec3 centre = pose.position + pose.rotation * camera.lever;
        if (views.empty()) first_rotation = rotation, first_centre = centre;
        views.push_back({rotation.transpose() * first_rotation,
                         rotation.transpose() * (first_centre - centre),
                         unbend((s.pixel - camera.centre) / camera.focal, camera.distortion)});
    }
    Vec3 x(views[0].ray.x(), views[0].ray.y(), 0.3);  // start 3 m away
    // Gauss-Newton: pretend the error is a straight line in x, jump to its minimum, repeat.
    for (int step = 0; step < 10; ++step) {
        Mat3 a = Mat3::Zero();
        Vec3 b = Vec3::Zero();
        for (const auto& v : views) {
            const Vec3 c = v.turn * Vec3(x.x(), x.y(), 1) + x.z() * v.shift;
            if (c.z() < 1e-2) return std::nullopt;
            Mat3 c_by_x;
            c_by_x << v.turn.col(0), v.turn.col(1), v.shift;
            const Mat23 j = flat_by_point(c) * c_by_x;
            a += j.transpose() * j;
            b += j.transpose() * (v.ray - c.head<2>() / c.z());
        }
        a.diagonal().array() += 1e-9;  // keeps the solve defined when nothing fixes the distance
        const Vec3 move = a.ldlt().solve(b);
        x += move;
        if (!x.allFinite()) return std::nullopt;
        if (move.norm() < 1e-7) break;
    }
    if (x.z() < 1 / kFarthest || x.z() > 1 / kNearest) return std::nullopt;
    return Vec3(first_rotation * Vec3(x.x(), x.y(), 1) / x.z() + first_centre);
}

std::optional<Linearised> linearise(const Vec3& point, const std::vector<Sighting>& seen,
                                    const std::vector<Pose>& poses, const Camera& camera) {
    const int rows = 2 * static_cast<int>(seen.size());
    Linearised out{Vector::Zero(rows), Matrix::Zero(rows, 6 * poses.size()),
                   Matrix::Zero(rows, cCount), Matrix::Zero(rows, 3)};
    for (std::size_t i = 0; i < seen.size(); ++i) {
        const Pose pose = pose_at_row(poses[seen[i].pose], camera, seen[i].pixel.y());
        const Vec3 c = in_camera(point, pose, camera);
        if (c.z() < 1e-2) return std::nullopt;
        const int row = 2 * static_cast<int>(i), column = 6 * seen[i].pose;
        const Vec2 flat = c.head<2>() / c.z(), bent = bend(flat, camera.distortion);
        const Eigen::Matrix2d stretch =
            (1 + camera.distortion * flat.squaredNorm()) * Eigen::Matrix2d::Identity() +
            2 * camera.distortion * flat * flat.transpose();
        const Mat23 j = camera.focal * stretch * flat_by_point(c);
        const Mat3 to_camera = camera.mount.transpose() * pose.rotation.transpose();

        out.error.segment<2>(row) = seen[i].pixel - camera.centre - camera.focal * bent;
        // Errors are measured in world axes (see "Which error?" in the README), which is why the
        // rotation column holds the point itself and not the point as the phone sees it.
        out.by_pose.block<2, 3>(row, column) = j * to_camera * skew(point);
        out.by_pose.block<2, 3>(row, column + 3) = -j * to_camera;
        out.by_point.block<2, 3>(row, 0) = j * to_camera;

        out.by_camera.block<2, 1>(row, cFocal) = bent;
        out.by_camera.block<2, 2>(row, cCentre).setIdentity();
        out.by_camera.block<2, 1>(row, cDistortion) = camera.focal * flat * flat.squaredNorm();
        // A slower readout means this row was seen later, when the phone had moved on.
        const Vec3 turning = pose.rotation * pose.turn_rate;
        out.by_camera.block<2, 1>(row, cReadout) = row_fraction(seen[i].pixel.y(), camera) *
            (out.by_pose.block<2, 3>(row, column) * turning +
             out.by_pose.block<2, 3>(row, column + 3) * (pose.velocity - turning.cross(pose.position)));
        out.by_camera.block<2, 3>(row, cMount) = j * camera.mount.transpose() * skew(camera.mount * c);
    }
    return out;
}

}  // namespace odometry
