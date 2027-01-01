// Follow points from picture to picture.
//
// Corners are found in the first picture (places that look different in every direction, so they
// can be recognised), then each is searched for in the next picture near where it was: optical
// flow. Points that get lost are replaced, so there is always a full set spread over the picture.
#include <cstdint>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#define API extern "C" __attribute__((visibility("default")))

namespace {

constexpr int kWanted = 180;        // points followed at a time
constexpr int kBorder = 8;          // pixels; a point near the edge is about to leave
constexpr double kReturnError = 1.0;  // pixels, forward-backward check
constexpr double kEpipolarError = 2.0;

class Tracker {
public:
    // Returns false if the file is not a picture. Points are then kept for the next one.
    bool add(const char* file) {
        const cv::Mat grey = cv::imread(file, cv::IMREAD_GRAYSCALE);
        if (grey.empty()) return false;
        brightness_ = cv::mean(grey)[0];
        // Even out light and shadow, so that the camera changing its exposure matters less.
        cv::Mat even;
        cv::createCLAHE(3.0, {8, 8})->apply(grey, even);
        std::vector<cv::Mat> pyramid;
        cv::buildOpticalFlowPyramid(even, pyramid, kWindow, kLevels);
        if (!points_.empty() && even.size() == size_) follow(pyramid);
        else ids_.clear(), points_.clear();
        refill(even);
        pyramid_ = std::move(pyramid);
        size_ = even.size();
        return true;
    }

    const std::vector<std::int64_t>& ids() const { return ids_; }
    const std::vector<cv::Point2f>& points() const { return points_; }
    double brightness() const { return brightness_; }
    cv::Size size() const { return size_; }

private:
    void follow(const std::vector<cv::Mat>& next) {
        std::vector<cv::Point2f> there, back;
        std::vector<uchar> found, found_back;
        std::vector<float> ignored;
        // Each level of the pyramid halves the picture: a big jump is small at the top level.
        cv::calcOpticalFlowPyrLK(pyramid_, next, points_, there, found, ignored, kWindow, kLevels);
        // Follow it back again. An honest match returns to where it came from.
        back = points_;
        cv::calcOpticalFlowPyrLK(next, pyramid_, there, back, found_back, ignored, kWindow, 1,
                                 {cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01});
        keep(there, [&](std::size_t i) {
            return found[i] && found_back[i] && cv::norm(back[i] - points_[i]) < kReturnError &&
                   there[i].x > kBorder && there[i].x < size_.width - kBorder &&
                   there[i].y > kBorder && there[i].y < size_.height - kBorder;
        });
        // All points on things that stand still must fit one camera movement. Points that do
        // not fit are on a moving person, or jumped to a lookalike.
        if (points_.size() < 15) return;
        cv::setRNGSeed(1);  // same picture, same answer
        std::vector<uchar> fits;
        cv::findFundamentalMat(before_, points_, cv::FM_RANSAC, kEpipolarError, 0.99, fits);
        if (fits.size() == points_.size()) {
            const auto all = points_;
            keep(all, [&](std::size_t i) { return fits[i] != 0; });
        }
    }

    // Move to the new positions, dropping the points that fail the test.
    template <class Test>
    void keep(const std::vector<cv::Point2f>& now, Test good) {
        std::vector<std::int64_t> ids;
        std::vector<cv::Point2f> points, before;
        for (std::size_t i = 0; i < now.size(); ++i) {
            if (!good(i)) continue;
            ids.push_back(ids_[i]);
            points.push_back(now[i]);
            before.push_back(points_[i]);
        }
        ids_ = std::move(ids), points_ = std::move(points), before_ = std::move(before);
    }

    void refill(const cv::Mat& picture) {
        const int missing = kWanted - static_cast<int>(points_.size());
        if (missing < kWanted / 10) return;
        // The distance that spreads the wanted number of points evenly.
        const double apart = 0.7 * std::sqrt(double(picture.total()) / kWanted);
        cv::Mat free(picture.size(), CV_8U, cv::Scalar(0));
        free(cv::Rect(kBorder, kBorder, picture.cols - 2 * kBorder, picture.rows - 2 * kBorder)) = 255;
        for (const auto& p : points_) cv::circle(free, p, static_cast<int>(apart), 0, -1);
        std::vector<cv::Point2f> fresh;
        cv::goodFeaturesToTrack(picture, fresh, missing, 0.01, apart, free, 5);
        for (const auto& p : fresh) ids_.push_back(next_id_++), points_.push_back(p);
    }

    static constexpr int kLevels = 4;
    const cv::Size kWindow{21, 21};
    std::vector<cv::Mat> pyramid_;
    cv::Size size_;
    std::vector<std::int64_t> ids_;
    std::vector<cv::Point2f> points_, before_;
    std::int64_t next_id_ = 0;
    double brightness_ = 0;
};

}  // namespace

API Tracker* tr_create() noexcept {
    try { return new Tracker; } catch (...) { return nullptr; }
}
API void tr_destroy(Tracker* tracker) noexcept { delete tracker; }

// Returns the number of points, at most `room`, or -1 if the file is not a usable picture.
// about: average brightness (0 to 255), width, height.
API int tr_add(Tracker* tracker, const char* file, std::int64_t* ids, double* pixels, int room,
               double* about) noexcept {
    try {
        if (!tracker->add(file)) return -1;
        const int n = std::min(room, static_cast<int>(tracker->ids().size()));
        for (int i = 0; i < n; ++i) {
            ids[i] = tracker->ids()[i];
            pixels[2 * i] = tracker->points()[i].x;
            pixels[2 * i + 1] = tracker->points()[i].y;
        }
        about[0] = tracker->brightness();
        about[1] = tracker->size().width;
        about[2] = tracker->size().height;
        return n;
    } catch (...) { return -1; }
}
