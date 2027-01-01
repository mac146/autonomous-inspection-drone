// Small rotation helpers. A rotation is a 3x3 matrix; a small rotation is a 3-vector whose
// direction is the axis and whose length is the angle in radians.
#pragma once
#include <Eigen/Dense>
#include <cmath>

namespace odometry {

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

// skew(a) * b is the cross product a x b. Writing it as a matrix lets us take derivatives.
inline Mat3 skew(const Vec3& a) {
    Mat3 m;
    m << 0, -a.z(), a.y(), a.z(), 0, -a.x(), -a.y(), a.x(), 0;
    return m;
}

// From a small rotation vector to a rotation matrix.
inline Mat3 to_rotation(const Vec3& turn) {
    const double angle = turn.norm();
    if (angle < 1e-12) return Mat3::Identity() + skew(turn);
    return Eigen::AngleAxisd(angle, turn / angle).toRotationMatrix();
}

// Thousands of multiplications slowly make a matrix stop being a rotation. This repairs it.
inline Mat3 repaired(const Mat3& r) { return Eigen::Quaterniond(r).normalized().toRotationMatrix(); }

}  // namespace odometry
