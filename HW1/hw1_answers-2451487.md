# Assignment 1: Computer Vision

2451487 庄子懿

## 1. Euclidean transformations form a group

Let

\[
 M(R,t)=\begin{bmatrix}R&t\\0^T&1\end{bmatrix},
 \qquad R^TR=I_3,\quad \det R=1,\quad t\in\mathbb R^3.
\]

### Closure

For two elements,

\[
M_1M_2=
\begin{bmatrix}R_1R_2&R_1t_2+t_1\\0^T&1\end{bmatrix}.
\]

Because

\[
 (R_1R_2)^T(R_1R_2)=R_2^T(R_1^TR_1)R_2=I_3,
 \qquad \det(R_1R_2)=\det R_1\det R_2=1,
\]

the product has the same form. Thus the set is closed.

### Associativity

Matrix multiplication is associative:

\[
 (M_1M_2)M_3=M_1(M_2M_3).
\]


### Identity

\[
 I_4=M(I_3,0)=\begin{bmatrix}I_3&0\\0^T&1\end{bmatrix}
\]

belongs to the set and satisfies \(I_4M=MI_4=M\). Hence an identity exists.


### Inverse

Since \(R^TR=I_3\), \(R^{-1}=R^T\). Direct multiplication gives

\[
 M(R,t)^{-1}=M(R^T,-R^Tt)
 =\begin{bmatrix}R^T&-R^Tt\\0^T&1\end{bmatrix}.
\]

Moreover, \((R^T)^TR^T=I_3\) and \(\det R^T=\det R=1\), so the inverse is also in the set. Therefore every element has an inverse.

All four group axioms hold; therefore these matrices form a group, specifically the 3D special Euclidean group \(SE(3)\).

## 2. Harris matrix

For each pixel \(p_i=(x_i,y_i)\) in the window \(w\), define

\[
 g_i=\begin{bmatrix}I_x(p_i)\\I_y(p_i)\end{bmatrix}.
\]

Then the matrix in the assignment is

\[
 M=\sum_{p_i\in w}g_ig_i^T.
\]

### (a) Positive semidefinite

For any \(z\in\mathbb R^2\),

\[
 z^TMz=z^T\left(\sum_i g_ig_i^T\right)z
 =\sum_i z^Tg_ig_i^Tz
 =\sum_i(g_i^Tz)^2\ge 0.
\]

Also \(M=M^T\). Hence \(M\) is positive semidefinite.

### (b) The level set is an ellipse

If \(M\) is positive definite, its eigenvalues satisfy \(\lambda_1,\lambda_2>0\). Since \(M\) is real symmetric, there is an orthogonal matrix \(Q\) such that

\[
 M=Q\begin{bmatrix}\lambda_1&0\\0&\lambda_2\end{bmatrix}Q^T.
\]

Let \(u=Q^T[x\;y]^T\). The equation becomes

\[
 \lambda_1u_1^2+\lambda_2u_2^2=1
 \quad\Longleftrightarrow\quad
 \frac{u_1^2}{1/\lambda_1}+\frac{u_2^2}{1/\lambda_2}=1.
\]

This is the standard equation of an ellipse, rotated in the original Cartesian coordinate system by \(Q\). Therefore \([x,y]M[x,y]^T=1\) represents an ellipse.

### (c) Semi-major and semi-minor axes

Assume \(\lambda_1>\lambda_2>0\). From the standard form above, the semi-axis along the eigenvector of \(\lambda_1\) has length

\[
 a_1=\frac{1}{\sqrt{\lambda_1}},
\]

and the semi-axis along the eigenvector of \(\lambda_2\) has length

\[
 a_2=\frac{1}{\sqrt{\lambda_2}}.
\]

Because \(\lambda_1>\lambda_2\), \(a_2>a_1\). Therefore

\[
 \boxed{\text{semi-major axis}=1/\sqrt{\lambda_2}},\qquad
 \boxed{\text{semi-minor axis}=1/\sqrt{\lambda_1}}.
\]

This agrees with the formula printed in `HW1.pdf` and the eigenvalue-diagonalization slide in `Chapter 04 Interest point detection and matching.pdf`.

## 3. Nonsingularity of \(A^TA\)

Given \(A\in\mathbb R^{m\times n}\), \(m>n\), and \(\operatorname{rank}(A)=n\), suppose \(A^TAz=0\). Left-multiply by \(z^T\):

\[
 0=z^TA^TAz=(Az)^T(Az)=\|Az\|_2^2.
\]

Thus \(Az=0\). Since the columns of \(A\) are linearly independent, its null space contains only zero, so \(z=0\). Hence the null space of \(A^TA\) is \(\{0\}\), which means \(A^TA\) is nonsingular.

## 4. RANSAC line fitting

The implementation is in [`ransac_line.py`](./ransac_line.py). It follows the RANSAC procedure in `Chapter 06 Robust estimation of homography.pdf`: randomly choose the minimum sample (two points for a line), form a candidate model, count points whose point-to-line distance is below a threshold, and refit the best consensus set by least squares.

Using the supplied points, seed 7, 1000 iterations, and distance threshold \(t=0.75\), the result is

\[
 y=0.49963636x+0.97109091.
\]

The inliers are

\[
(-2,0),(0,0.9),(2,2.0),(4,2.9),(6,3.95),(8,5.03),
(10,5.97),(12,7.1),(14,8.2),(16,8.5),(18,10.1),
\]

and the detected outliers are \((3,6.5),(5,8.8),(13,1.2)\). The script produces [`ransac_line_result.png`](./ransac_line_result.png).

## 5. Campus panorama

The supplied files

`CVBook-main/chapter-06-homography estimation/02-PanoramaStitchingUsingORBRANSAC/image1.bmp` and `image2.bmp`

are two campus-building views. They have a large overlap and the main building facade is approximately the same physical plane, so they satisfy the assignment condition for a planar homography.

The C++/OpenCV implementation is in [`panorama_orb_cpp.cpp`](./panorama_orb_cpp.cpp). It explicitly contains all required parts:

1. `cv::ORB::create` detects ORB keypoints and computes binary descriptors.
2. `cv::BFMatcher(..., cv::NORM_HAMMING, true)` matches the descriptors.
3. A custom RANSAC loop estimates the homography from four correspondence pairs.
4. `moorePenrosePseudoInverse` computes \(A^+=V\Sigma^+U^T\) explicitly with SVD, and `computeHomography` solves \(h=A^+b\).
5. `warpPerspective` maps the first image and overlays the second image on the common canvas.

### Build and run

```text
g++ -std=c++17 panorama_orb_cpp.cpp -o panorama_orb_cpp `pkg-config --cflags --libs opencv4`
./panorama_orb_cpp image1.bmp image2.bmp panorama_result.png
```

On Windows with Visual Studio, create an OpenCV console project, add `panorama_orb_cpp.cpp`, configure the OpenCV include/library directories, and run:

```text
panorama_orb_cpp.exe image1.bmp image2.bmp panorama_result.png
```

The supplied Python example `CVBook-main/chapter-06-homography estimation/02-PanoramaStitchingUsingORBRANSAC/panorama.py` uses the same ORB + RANSAC + Moore–Penrose design. The generated reference panorama from the supplied campus images is [`panorama_result.png`](./panorama_result.png).

### Sources

- `HW1.pdf`: assignment statement.
- `CVBook-main/Chapter 04 Interest point detection and matching.pdf`: Harris matrix, eigenvalue ellipse result, and ORB.
- `CVBook-main/Chapter 05 Linear Least-squares.pdf`: rank condition, least squares, SVD, and Moore–Penrose inverse.
- `CVBook-main/Chapter 06 Robust estimation of homography.pdf`: RANSAC steps and panorama workflow.
- `CVBook-main/chapter-06-homography estimation/02-PanoramaStitchingUsingORBRANSAC/panorama.py`: supplied ORB/RANSAC/pseudoinverse implementation.
