// Checks of the maths itself, run by ctest. The behaviour of the whole is in tests/test_odometry.py.
#include <cstdio>
#include <limits>
#include <random>

#include "filter.hpp"

using namespace odometry;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

Camera phone_camera() {
    Camera camera;
    camera.focal = 850;
    camera.centre = {320, 569};
    camera.mount = Vec3(1, -1, -1).asDiagonal();
    camera.lever = {0.01, 0.05, 0};
    camera.height = 1138;
    camera.readout = 0.02;
    camera.distortion = 0.02;
    return camera;
}

// Five poses on a sideways walk, looking along world -z.
std::vector<Pose> walk() {
    std::vector<Pose> poses;
    for (int i = 0; i < 5; ++i) {
        Pose p;
        p.rotation = to_rotation({0.02 * i, -0.03 * i, 0.01 * i});
        p.position = {1 + 0.2 * i, 2 + 0.05 * i, 0.03 * i};
        p.turn_rate = {0.1, -0.2, 0.05};
        p.velocity = {0.8, 0.2, 0.1};
        poses.push_back(p);
    }
    return poses;
}

std::vector<Sighting> look(const Vec3& point, const std::vector<Pose>& poses, const Camera& camera) {
    std::vector<Sighting> seen;
    for (int i = 0; i < static_cast<int>(poses.size()); ++i) {
        double row = camera.centre.y();  // the row depends on the pixel and the pixel on the row
        for (int k = 0; k < 5; ++k) row = project(point, poses[i], camera, row)->y();
        seen.push_back({i, *project(point, poses[i], camera, row)});
    }
    return seen;
}

void triangulation_finds_the_point() {
    const Vec3 point(1.5, 2.5, -4);
    const auto poses = walk();
    const auto found = triangulate(look(point, poses, phone_camera()), poses, phone_camera());
    check(found && (*found - point).norm() < 1e-2, "triangulation finds the point");
}

// The classic bug in a filter is a wrong derivative: it still works, only worse. So compare
// every derivative with what happens when each unknown is really moved a little.
void derivatives_match_small_moves() {
    const Vec3 point(1.5, 2.5, -4);
    const auto poses = walk();
    const Camera camera = phone_camera();
    const auto seen = look(point, poses, camera);
    const auto exact = *linearise(point, seen, poses, camera);
    const double eps = 1e-6;
    double worst = 0;
    const auto compare = [&](const Vec3& pt, const std::vector<Pose>& ps, const Camera& c,
                             const Vector& want) {
        // error = measured - predicted, so a growing prediction is a shrinking error
        const Vector got = -(linearise(pt, seen, ps, c)->error - exact.error) / eps;
        worst = std::max(worst, (got - want).cwiseAbs().maxCoeff());
    };
    for (int axis = 0; axis < 3; ++axis) {
        const Vec3 d = eps * Vec3::Unit(axis);
        compare(point + d, poses, camera, exact.by_point.col(axis));
        for (int i = 0; i < 5; ++i) {
            auto moved = poses;
            moved[i].rotation = to_rotation(d) * poses[i].rotation;
            moved[i].position = to_rotation(d) * poses[i].position;
            moved[i].velocity = to_rotation(d) * poses[i].velocity;
            compare(point, moved, camera, exact.by_pose.col(6 * i + axis));
            moved = poses;
            moved[i].position += d;
            compare(point, moved, camera, exact.by_pose.col(6 * i + 3 + axis));
        }
        Camera turned = camera;
        turned.mount = to_rotation(d) * camera.mount;
        compare(point, poses, turned, exact.by_camera.col(cMount + axis));
    }
    double Camera::*const numbers[] = {&Camera::focal, &Camera::distortion, &Camera::readout};
    const int columns[] = {cFocal, cDistortion, cReadout};
    for (int i = 0; i < 3; ++i) {
        Camera changed = camera;
        changed.*numbers[i] += eps;
        compare(point, poses, changed, exact.by_camera.col(columns[i]));
    }
    Camera shifted = camera;
    shifted.centre.x() += eps;
    compare(point, poses, shifted, exact.by_camera.col(cCentre));
    check(worst < 0.01, "derivatives match small moves");  // pixels per unit, out of ~200
}

void turning_the_world_changes_nothing() {
    // Cameras cannot feel where they are or which way north is. The derivatives must say so, or
    // the filter slowly becomes sure of a heading nobody ever told it.
    const auto poses = walk();
    const Vec3 point(1.5, 2.5, -4), up(0, 0, 1);
    const auto e = *linearise(point, look(point, poses, phone_camera()), poses, phone_camera());
    Vector turn = Vector::Zero(30), shift = Vector::Zero(30);
    for (int i = 0; i < 5; ++i) turn.segment<3>(6 * i) = up, shift.segment<3>(6 * i + 3) = up;
    check((e.by_pose * turn + e.by_point * up.cross(point)).norm() < 1e-9 &&
          (e.by_pose * shift + e.by_point * up).norm() < 1e-9, "turning the world changes nothing");
}

void bad_numbers_are_refused() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    ImuBuffer imu;
    check(imu.add({1, Vec3(0, 9.8, 0), Vec3::Zero()}) && !imu.add({2, Vec3(0, nan, 0), Vec3::Zero()}) &&
          !imu.add({0.5, Vec3(0, 9.8, 0), Vec3::Zero()}) && !imu.add({nan, Vec3(0, 9.8, 0), Vec3::Zero()}),
          "bad and out-of-order readings are refused");
}

void readings_are_joined_by_straight_lines() {
    ImuBuffer imu;
    imu.add({1, Vec3(0, 0, 0), Vec3::Zero()});
    imu.add({2, Vec3(4, 0, 0), Vec3::Zero()});
    check(std::abs(imu.at(1.25).accel.x() - 1) < 1e-12 && imu.at(9).accel.x() == 4 &&
          imu.gap_at(1.5) == 1, "readings are joined by straight lines");
}
}  // namespace

int main() {
    triangulation_finds_the_point();
    derivatives_match_small_moves();
    turning_the_world_changes_nothing();
    bad_numbers_are_refused();
    readings_are_joined_by_straight_lines();
    return failures ? 1 : 0;
}
