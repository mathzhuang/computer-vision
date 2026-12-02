# Q3 experiment

Original images are preserved in `input/calibration/` and `input/wall.jpg`.
The 28 images at 8192 x 6144 were resized by 0.5 with OpenCV INTER_AREA.
The other two calibration images already had the target resolution of 4096 x 3072.
All 30 working copies are in `input/calibration_4096/`.

The measured square side is 18 mm; the board has 9 x 6 inner corners.
All 30 views were detected and used without selecting images based on their error.
The global calibration RMS is 1.416651 pixels; this is the measured fit error,
not a guarantee of accuracy elsewhere in the image. Mixed phone resolution modes
and continuous autofocus can introduce differences that resizing alone cannot remove.
The photographed paper may also deviate slightly from an ideal plane.

EXIF identifies HUAWEI Pura 70 Pro+, focal length 6.98 mm (27 mm equivalent),
f/2.0, ISO 400, exposure 1/30 s and digital zoom 1.0 for the inspected photos.

Run from HW2 after preparing the normalized copies:

```powershell
.\.venv\Scripts\python.exe q3_birdseye.py calibrate --images q3/input/calibration_4096 --pattern 9 6 --square-mm 18 --output q3/calibration
.\.venv\Scripts\python.exe q3_birdseye.py birdseye --image q3/input/wall.jpg --intrinsics q3/calibration/intrinsics.json --pattern 9 6 --square-mm 18 --bounds-mm -30 -30 310 205 --pixels-per-mm 4 --output q3/result
```

The final bird's-eye image is 1360 x 940 pixels at 4 pixels/mm.
The homography fit RMS is 1.007745 pixels. Valid samples cover 96.78% of the image;
black pixels at the lower right correspond to areas outside the original photograph.
The bounds include the complete chessboard and photographed name text.

Submit only these files in `submission/`:

- `camera_intrinsics.md`: intrinsics, distortion coefficients and acquisition information.
- `original_wall_with_name.jpg`: unchanged input photograph containing the name.
- `birdseye.png`: the generated bird's-eye view.

The input photograph and submission copy were checked for identical SHA-256 hashes.
The nine existing geometry/dataset tests passed.
