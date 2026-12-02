"""Stitch image01.jpg, image02.jpg and image03.jpg from left to right."""

from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
INPUTS = [ROOT / "image01.jpg", ROOT / "image02.jpg", ROOT / "image03.jpg"]
OUTPUT = ROOT / "panorama_three_result.png"


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def stitch_pair(images):
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    # The adjacent photos have fewer feature matches than OpenCV's default cutoff.
    stitcher.setPanoConfidenceThresh(0.1)
    status, panorama = stitcher.stitch(images)
    if status != cv2.Stitcher_OK:
        raise RuntimeError(f"OpenCV stitching failed with status {status}")
    return panorama


def crop_black_border(image):
    valid = np.max(image, axis=2) > 8
    row_coverage = valid.mean(axis=1)
    column_coverage = valid.mean(axis=0)
    rows = np.flatnonzero(row_coverage > 0.85)
    columns = np.flatnonzero(column_coverage > 0.85)
    if len(rows) and len(columns):
        return image[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    return image


def main():
    image01, image02, image03 = [read_image(path) for path in INPUTS]

    # Build both adjacent panoramas, then align them through their shared image02 view.
    left_panorama = stitch_pair([image01, image02])
    right_panorama = stitch_pair([image02, image03])
    panorama = stitch_pair([left_panorama, right_panorama])
    panorama = crop_black_border(panorama)

    success, encoded = cv2.imencode(".png", panorama)
    if not success:
        raise RuntimeError("Could not encode the panorama")
    encoded.tofile(str(OUTPUT))
    print(f"stitched inputs: {', '.join(path.name for path in INPUTS)}")
    print(f"output size: {panorama.shape[1]} x {panorama.shape[0]}")
    print(f"saved: {OUTPUT}")


if __name__ == "__main__":
    main()
