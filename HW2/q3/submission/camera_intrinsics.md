# Camera intrinsics

Camera: HUAWEI Pura 70 Pro+; physical focal length: 6.98 mm; 35 mm equivalent: 27 mm.
EXIF exposure: ISO 400, f/2.0, 1/30 s, exposure compensation 0 EV, automatic white balance, no digital zoom.

Image resolution: 4096 x 3072 pixels

Calibration: 30 views; 9 x 6 inner corners; measured square size 18 mm. The original 8192 x 6144 views were downscaled by 50% for calibration to match the 4096 x 3072 wall image; original photos are preserved.

K (pixels):

```text
[[3.305909380e+03 0.000000000e+00 2.041233943e+03]
 [0.000000000e+00 3.316025845e+03 1.587066086e+03]
 [0.000000000e+00 0.000000000e+00 1.000000000e+00]]
```

- k1: 0.346649448961
- k2: -2.342166653
- rho1: -0.00133402430042
- rho2: -4.73492363262e-05
- k3: 4.90321286879

Global RMS reprojection error: 1.416651 pixels.

Usable calibration views: 30.

OpenCV p1 = course rho1; OpenCV p2 = course rho2.
