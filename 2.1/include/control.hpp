#pragma once
#include <opencv2/aruco.hpp>
#include <opencv2/core/affine.hpp>
#include <nlohmann/json.hpp>
#include <fstream>
#include <optional>

using Json = nlohmann::json;
using Pose = cv::Affine3d;
using V = cv::Vec3d;
using UV = std::vector<cv::Point2d>;
using Angles = std::vector<double>;
struct Twist { V v{}, w{}; };
inline void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
inline Json load(const std::string& path) {
    std::ifstream f(path);
    require(f.good(), "Cannot open config. Run from 2.1/");
    return Json::parse(f);
}
Pose transform(const Json& xyz, const Json& rpy);

class Controller {
    Json cfg;
    Pose camera, offset, origin, end;
    std::optional<Pose> tag;
    Twist velocity;
    double start=0, last=-1, good=0, stable=0, begin=0;
    bool descend;
    cv::Ptr<cv::aruco::DetectorParameters> params;
    cv::Ptr<cv::aruco::Dictionary> dict;
    std::vector<cv::Point3d> points;
    cv::Mat K, dist;
    int id;
    bool observe(Pose ee, const UV& uv);
public:
    std::string state="ACQUIRE";
    cv::Size size;
    double dt=0;
    Controller(const Json& settings, bool allow);
    UV detect(const cv::Mat& image) const;
    Twist update(double t, Pose ee, const UV& uv);
};

class Arm {
    Json rows;
    Pose tcp;
    Angles goal, rate;
    cv::Mat jac;
public:
    explicit Arm(const Json& spec);
    Pose forward(const Angles& q);
    void reset();
    Angles integrate(const Angles& q, Twist cmd, double dt);
};
