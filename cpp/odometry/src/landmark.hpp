// One point in the world, seen from several places: where is it, and what does it say about
// the places it was seen from?
#pragma once
#include <optional>
#include <vector>

#include "rotation.hpp"

namespace odometry {

// What turns a direction into a pixel, and where the camera sits on the phone.
struct Camera {
    double focal = 0;                      // pixels
    Vec2 centre = Vec2::Zero();            // pixels; where the lens looks straight ahead
    double distortion = 0;                 // how much the lens stretches towards the corners
    double readout = 0;                    // seconds from the top picture row to the bottom one
    double height = 1;                     // picture rows
    Mat3 mount = Mat3::Identity();         // turns camera axes into phone axes
    Vec3 lever = Vec3::Zero();             // camera position on the phone, metres
};

// Where the phone was for one picture. The filter keeps the last second or so of these.
struct Pose {
    Mat3 rotation = Mat3::Identity();      // turns phone axes into world axes
    Vec3 position = Vec3::Zero();
    Vec3 turn_rate = Vec3::Zero();         // rad/s in phone axes
    Vec3 velocity = Vec3::Zero();
};

struct Sighting {
    int pose;                              // index in the list of poses
    Vec2 pixel;
};

// The phone's pose at the moment the sensor read this picture row (see "rolling shutter").
Pose pose_at_row(const Pose& pose, const Camera& camera, double row);

// The pixel where a world point appears; nothing if it is behind the camera.
std::optional<Vec2> project(const Vec3& point, const Pose& pose, const Camera& camera, double row);

// The world point that best explains the sightings; nothing if they do not fix one.
std::optional<Vec3> triangulate(const std::vector<Sighting>& seen, const std::vector<Pose>& poses,
                                const Camera& camera);

// How far each pixel was from its prediction, and how that changes with every unknown.
enum CameraColumn : int { cFocal = 0, cCentre = 1, cDistortion = 3, cReadout = 4, cMount = 5, cCount = 8 };
struct Linearised {
    Vector error;      // measured minus predicted, 2 numbers per sighting
    Matrix by_pose;    // 6 columns per pose: rotation, position
    Matrix by_camera;  // 8 columns, in the order of CameraColumn
    Matrix by_point;   // 3 columns
};
std::optional<Linearised> linearise(const Vec3& point, const std::vector<Sighting>& seen,
                                    const std::vector<Pose>& poses, const Camera& camera);

}  // namespace odometry
