"""RANSAC fitting for the HW1 2-D point set."""

from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np


POINTS = np.array(
    [
        (-2, 0), (0, 0.9), (2, 2.0), (3, 6.5), (4, 2.9),
        (5, 8.8), (6, 3.95), (8, 5.03), (10, 5.97), (12, 7.1),
        (13, 1.2), (14, 8.2), (16, 8.5), (18, 10.1),
    ],
    dtype=float,
)


def line_from_two_points(p1, p2):
    """Return a,b,c for ax + by + c = 0."""
    x1, y1 = p1
    x2, y2 = p2
    a = y1 - y2
    b = x2 - x1
    c = x1 * y2 - x2 * y1
    return np.array([a, b, c], dtype=float)


def point_line_distances(points, line):
    a, b, c = line
    return np.abs(a * points[:, 0] + b * points[:, 1] + c) / np.hypot(a, b)


def fit_line_ransac(points, threshold=0.75, iterations=1000, seed=7):
    rng = random.Random(seed)
    best_inliers = np.array([], dtype=int)
    best_error = float("inf")

    for _ in range(iterations):
        i, j = rng.sample(range(len(points)), 2)
        line = line_from_two_points(points[i], points[j])
        distances = point_line_distances(points, line)
        inliers = np.flatnonzero(distances < threshold)
        error = float(np.sum(distances[inliers] ** 2))
        if (len(inliers), -error) > (len(best_inliers), -best_error):
            best_inliers = inliers
            best_error = error

    # Refit y = mx + c using all points in the best consensus set.
    x = points[best_inliers, 0]
    y = points[best_inliers, 1]
    m, c = np.linalg.lstsq(np.column_stack((x, np.ones_like(x))), y, rcond=None)[0]
    return m, c, best_inliers


def main():
    m, c, inliers = fit_line_ransac(POINTS)
    inlier_mask = np.zeros(len(POINTS), dtype=bool)
    inlier_mask[inliers] = True
    print(f"line: y = {m:.8f} x + {c:.8f}")
    print(f"inliers: {inliers.tolist()}")
    print(f"outliers: {np.flatnonzero(~inlier_mask).tolist()}")

    x_line = np.linspace(POINTS[:, 0].min() - 0.5, POINTS[:, 0].max() + 0.5, 300)
    output = Path(__file__).with_name("ransac_line_result.png")
    plt.figure(figsize=(8, 5))
    plt.scatter(POINTS[inlier_mask, 0], POINTS[inlier_mask, 1], label="inliers")
    plt.scatter(POINTS[~inlier_mask, 0], POINTS[~inlier_mask, 1], label="outliers")
    plt.plot(x_line, m * x_line + c, "k-", label=f"y={m:.3f}x+{c:.3f}")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("RANSAC 2-D line fitting")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
