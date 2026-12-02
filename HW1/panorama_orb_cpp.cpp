#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

cv::Mat moorePenrosePseudoInverse(const cv::Mat& a, double tolerance = 1e-10) {
    cv::Mat ad;
    a.convertTo(ad, CV_64F);
    cv::Mat w, u, vt;
    cv::SVD::compute(ad, w, u, vt, cv::SVD::FULL_UV);

    // For a (m x n) matrix with m >= n, use A+ = V Sigma+ U^T.
    cv::Mat sigmaPlus = cv::Mat::zeros(vt.rows, u.rows, CV_64F);
    for (int i = 0; i < w.rows; ++i) {
        const double singular = w.at<double>(i, 0);
        if (singular > tolerance) {
            sigmaPlus.at<double>(i, i) = 1.0 / singular;
        }
    }
    return vt.t() * sigmaPlus * u.t();
}

cv::Mat computeHomography(const std::vector<cv::Point2f>& src,
                          const std::vector<cv::Point2f>& dst) {
    if (src.size() != dst.size() || src.size() < 4) {
        throw std::runtime_error("At least four point correspondences are required.");
    }

    const int n = static_cast<int>(src.size());
    cv::Mat a = cv::Mat::zeros(2 * n, 8, CV_64F);
    cv::Mat b = cv::Mat::zeros(2 * n, 1, CV_64F);
    for (int i = 0; i < n; ++i) {
        const double x = src[i].x;
        const double y = src[i].y;
        const double u = dst[i].x;
        const double v = dst[i].y;
        a.at<double>(2 * i, 0) = x;
        a.at<double>(2 * i, 1) = y;
        a.at<double>(2 * i, 2) = 1.0;
        a.at<double>(2 * i, 6) = -u * x;
        a.at<double>(2 * i, 7) = -u * y;
        b.at<double>(2 * i, 0) = u;
        a.at<double>(2 * i + 1, 3) = x;
        a.at<double>(2 * i + 1, 4) = y;
        a.at<double>(2 * i + 1, 5) = 1.0;
        a.at<double>(2 * i + 1, 6) = -v * x;
        a.at<double>(2 * i + 1, 7) = -v * y;
        b.at<double>(2 * i + 1, 0) = v;
    }

    const cv::Mat h = moorePenrosePseudoInverse(a) * b;
    cv::Mat homography = (cv::Mat_<double>(3, 3) <<
        h.at<double>(0), h.at<double>(1), h.at<double>(2),
        h.at<double>(3), h.at<double>(4), h.at<double>(5),
        h.at<double>(6), h.at<double>(7), 1.0);
    return homography;
}

double reprojectionError(const cv::Mat& h, const cv::Point2f& src,
                         const cv::Point2f& dst) {
    const cv::Matx31d p(src.x, src.y, 1.0);
    const cv::Mat q = h * cv::Mat(p);
    const double z = q.at<double>(2, 0);
    if (std::abs(z) < 1e-12) {
        return std::numeric_limits<double>::infinity();
    }
    const double u = q.at<double>(0, 0) / z;
    const double v = q.at<double>(1, 0) / z;
    return std::hypot(u - dst.x, v - dst.y);
}

cv::Mat ransacHomography(const std::vector<cv::Point2f>& src,
                         const std::vector<cv::Point2f>& dst,
                         std::vector<int>& bestInliers,
                         int iterations = 1000,
                         double threshold = 5.0) {
    if (src.size() != dst.size() || src.size() < 4) {
        throw std::runtime_error("Not enough matches for homography estimation.");
    }
    std::mt19937 generator(7);
    std::vector<int> indices(src.size());
    std::iota(indices.begin(), indices.end(), 0);
    cv::Mat bestH;

    for (int iteration = 0; iteration < iterations; ++iteration) {
        std::shuffle(indices.begin(), indices.end(), generator);
        std::vector<cv::Point2f> sampleSrc, sampleDst;
        for (int k = 0; k < 4; ++k) {
            sampleSrc.push_back(src[indices[k]]);
            sampleDst.push_back(dst[indices[k]]);
        }
        cv::Mat h;
        try {
            h = computeHomography(sampleSrc, sampleDst);
        } catch (const cv::Exception&) {
            continue;
        }

        std::vector<int> inliers;
        for (int i = 0; i < static_cast<int>(src.size()); ++i) {
            if (reprojectionError(h, src[i], dst[i]) < threshold) {
                inliers.push_back(i);
            }
        }
        if (inliers.size() > bestInliers.size()) {
            bestInliers = inliers;
            bestH = h;
        }
    }

    if (bestInliers.size() < 4) {
        throw std::runtime_error("RANSAC did not find a valid homography.");
    }
    std::vector<cv::Point2f> inlierSrc, inlierDst;
    for (int index : bestInliers) {
        inlierSrc.push_back(src[index]);
        inlierDst.push_back(dst[index]);
    }
    return computeHomography(inlierSrc, inlierDst);
}

cv::Mat stitch(const cv::Mat& image1, const cv::Mat& image2, const cv::Mat& h) {
    std::vector<cv::Point2f> corners1 = {
        {0.0f, 0.0f}, {static_cast<float>(image1.cols), 0.0f},
        {static_cast<float>(image1.cols), static_cast<float>(image1.rows)},
        {0.0f, static_cast<float>(image1.rows)}};
    std::vector<cv::Point2f> corners2 = {
        {0.0f, 0.0f}, {static_cast<float>(image2.cols), 0.0f},
        {static_cast<float>(image2.cols), static_cast<float>(image2.rows)},
        {0.0f, static_cast<float>(image2.rows)}};
    std::vector<cv::Point2f> warpedCorners1;
    cv::perspectiveTransform(corners1, warpedCorners1, h);
    std::vector<cv::Point2f> allCorners = warpedCorners1;
    allCorners.insert(allCorners.end(), corners2.begin(), corners2.end());
    cv::Rect bounds = cv::boundingRect(allCorners);

    cv::Mat translation = (cv::Mat_<double>(3, 3) <<
        1.0, 0.0, -bounds.x, 0.0, 1.0, -bounds.y, 0.0, 0.0, 1.0);
    cv::Mat canvas;
    cv::warpPerspective(image1, canvas, translation * h, bounds.size());
    image2.copyTo(canvas(cv::Rect(-bounds.x, -bounds.y, image2.cols, image2.rows)));
    return canvas;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string image1Path = argc > 1 ? argv[1] : "image1.bmp";
    const std::string image2Path = argc > 2 ? argv[2] : "image2.bmp";
    const std::string outputPath = argc > 3 ? argv[3] : "panorama_result.png";

    const cv::Mat image1 = cv::imread(image1Path);
    const cv::Mat image2 = cv::imread(image2Path);
    if (image1.empty() || image2.empty()) {
        std::cerr << "Cannot read input images.\n";
        return 1;
    }

    auto orb = cv::ORB::create(2000);
    std::vector<cv::KeyPoint> keypoints1, keypoints2;
    cv::Mat descriptors1, descriptors2;
    orb->detectAndCompute(image1, cv::noArray(), keypoints1, descriptors1);
    orb->detectAndCompute(image2, cv::noArray(), keypoints2, descriptors2);
    if (descriptors1.empty() || descriptors2.empty()) {
        std::cerr << "ORB did not find descriptors.\n";
        return 1;
    }

    cv::BFMatcher matcher(cv::NORM_HAMMING, true);
    std::vector<cv::DMatch> matches;
    matcher.match(descriptors1, descriptors2, matches);
    std::sort(matches.begin(), matches.end(),
              [](const cv::DMatch& left, const cv::DMatch& right) {
                  return left.distance < right.distance;
              });

    std::vector<cv::Point2f> src, dst;
    for (const auto& match : matches) {
        src.push_back(keypoints1[match.queryIdx].pt);
        dst.push_back(keypoints2[match.trainIdx].pt);
    }

    std::vector<int> inliers;
    const cv::Mat h = ransacHomography(src, dst, inliers);
    const cv::Mat panorama = stitch(image1, image2, h);
    if (!cv::imwrite(outputPath, panorama)) {
        std::cerr << "Cannot write output image.\n";
        return 1;
    }
    std::cout << "ORB keypoints: " << keypoints1.size() << ", " << keypoints2.size() << "\n";
    std::cout << "matches: " << matches.size() << ", RANSAC inliers: " << inliers.size() << "\n";
    std::cout << "saved: " << outputPath << "\n";
    return 0;
}
