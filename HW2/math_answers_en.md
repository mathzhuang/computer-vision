# HW2-1: Mathematical Answers

## 1. Infinity point of a line

The Euclidean line is

\[
x-3y+4=0.
\]

Using homogeneous point coordinates \(\mathbf X=(X,Y,W)^T\), the line is represented by

\[
\boldsymbol\ell=\begin{bmatrix}1\\-3\\4\end{bmatrix},
\qquad
\boldsymbol\ell^T\mathbf X=0.
\]

The line at infinity is \(W=0\), so it is represented by

\[
\boldsymbol\ell_\infty=\begin{bmatrix}0\\0\\1\end{bmatrix}.
\]

The infinity point of \(\boldsymbol\ell\) is the intersection of these two lines:

\[
\begin{aligned}
\mathbf X_\infty
  &=\boldsymbol\ell\times\boldsymbol\ell_\infty \\
  &=\begin{bmatrix}1\\-3\\4\end{bmatrix}
    \times
    \begin{bmatrix}0\\0\\1\end{bmatrix}
   =\begin{bmatrix}-3\\-1\\0\end{bmatrix}.
\end{aligned}
\]

Homogeneous coordinates are defined up to a nonzero scale. Therefore, an equivalent and more convenient answer is

\[
\boxed{\mathbf X_\infty\sim\begin{bmatrix}3\\1\\0\end{bmatrix}}.
\]

The last coordinate is zero, confirming that this is an infinity point. It also satisfies the line equation:

\[
1\cdot3+(-3)\cdot1+4\cdot0=0.
\]

The finite two-dimensional vector \((3,1)^T\) is the direction of the original line, since it is orthogonal to the normal \((1,-3)^T\).

## 2. Jacobian of the Brown distortion model

Let

\[
\mathbf p_n=\begin{bmatrix}x\\y\end{bmatrix},
\qquad
\mathbf p_d=\begin{bmatrix}x_d\\y_d\end{bmatrix},
\qquad
s=r^2=x^2+y^2.
\]

The given Brown model can be written as

\[
\begin{aligned}
x_d &=x\bigl(1+k_1s+k_2s^2+k_3s^3\bigr)
      +2\rho_1xy+\rho_2(s+2x^2),\\
y_d &=y\bigl(1+k_1s+k_2s^2+k_3s^3\bigr)
      +2\rho_2xy+\rho_1(s+2y^2).
\end{aligned}
\]

Here \(k_1,k_2,k_3,\rho_1,\rho_2\) are constants. Define

\[
A(s)=1+k_1s+k_2s^2+k_3s^3,
\qquad
B(s)=\frac{\mathrm dA}{\mathrm ds}=k_1+2k_2s+3k_3s^2.
\]

Since \(s=x^2+y^2\),

\[
\frac{\partial s}{\partial x}=2x,
\qquad
\frac{\partial s}{\partial y}=2y,
\qquad
\frac{\partial A}{\partial x}=2xB,
\qquad
\frac{\partial A}{\partial y}=2yB.
\]

Following the course convention that rows correspond to output components and columns to input variables,

\[
J=\frac{\partial\mathbf p_d}{\partial\mathbf p_n^T}
 =\begin{bmatrix}
 \dfrac{\partial x_d}{\partial x} & \dfrac{\partial x_d}{\partial y}\\[6pt]
 \dfrac{\partial y_d}{\partial x} & \dfrac{\partial y_d}{\partial y}
 \end{bmatrix}.
\]

For the radial terms,

\[
\begin{aligned}
\frac{\partial(xA)}{\partial x}&=A+2x^2B,&
\frac{\partial(xA)}{\partial y}&=2xyB,\\
\frac{\partial(yA)}{\partial x}&=2xyB,&
\frac{\partial(yA)}{\partial y}&=A+2y^2B.
\end{aligned}
\]

For the tangential terms, first write

\[
t_x=2\rho_1xy+\rho_2(3x^2+y^2),
\qquad
t_y=2\rho_2xy+\rho_1(x^2+3y^2).
\]

Their derivatives are

\[
\begin{aligned}
\frac{\partial t_x}{\partial x}&=2\rho_1y+6\rho_2x,&
\frac{\partial t_x}{\partial y}&=2\rho_1x+2\rho_2y,\\
\frac{\partial t_y}{\partial x}&=2\rho_2y+2\rho_1x,&
\frac{\partial t_y}{\partial y}&=2\rho_2x+6\rho_1y.
\end{aligned}
\]

Therefore,

\[
\boxed{
J=
\begin{bmatrix}
A+2x^2B+2\rho_1y+6\rho_2x
&2xyB+2\rho_1x+2\rho_2y\\[4pt]
2xyB+2\rho_1x+2\rho_2y
&A+2y^2B+2\rho_2x+6\rho_1y
\end{bmatrix}}
\]

where

\[
A=1+k_1r^2+k_2r^4+k_3r^6,
\qquad
B=k_1+2k_2r^2+3k_3r^4.
\]

Equivalently, the four entries are

\[
\begin{aligned}
J_{11}&=1+k_1r^2+k_2r^4+k_3r^6
       +2x^2(k_1+2k_2r^2+3k_3r^4)
       +2\rho_1y+6\rho_2x,\\
J_{12}&=2xy(k_1+2k_2r^2+3k_3r^4)+2\rho_1x+2\rho_2y,\\
J_{21}&=2xy(k_1+2k_2r^2+3k_3r^4)+2\rho_1x+2\rho_2y,\\
J_{22}&=1+k_1r^2+k_2r^4+k_3r^6
       +2y^2(k_1+2k_2r^2+3k_3r^4)
       +2\rho_2x+6\rho_1y.
\end{aligned}
\]

As checks, setting all distortion coefficients to zero gives \(J=I_2\), and evaluating at \((x,y)=(0,0)\) also gives \(J=I_2\). A direct symbolic differentiation of the original two equations produces the same matrix entry by entry.
