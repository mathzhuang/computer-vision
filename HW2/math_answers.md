# HW2-1 数学部分答案

## 1. 无穷远点


给定直线

\[
x-3y+4=0.
\]

将其写成齐次直线

\[
\ell=\begin{bmatrix}1\\-3\\4\end{bmatrix}.
\]

欧氏平面的无穷远线为

\[
\ell_\infty=\begin{bmatrix}0\\0\\1\end{bmatrix}.
\]

直线 $\ell$ 的无穷远点是它与无穷远线的交点：

\[
\begin{aligned}
\mathbf{x}_\infty
  &=\ell\times\ell_\infty\\
  &=\begin{bmatrix}1\\-3\\4\end{bmatrix}
    \times
    \begin{bmatrix}0\\0\\1\end{bmatrix}
   =\begin{bmatrix}-3\\-1\\0\end{bmatrix}.
\end{aligned}
\]

齐次坐标允许乘以任意非零尺度，因此取更直观的表示：

\[
\boxed{\mathbf{x}_\infty\sim\begin{bmatrix}3\\1\\0\end{bmatrix}}.
\]

其最后一个齐次坐标为 0，说明该点位于无穷远线上；前两个坐标 $(3,1)$ 也是原直线的方向向量，因为 $3-3\times1=0$。

也可直接把原直线齐次化为 $X-3Y+4W=0$。在无穷远线上 $W=0$，所以 $X=3Y$；取 $Y=1$ 即得到相同结果 $(3,1,0)^T$。

## 2. 畸变模型 Jacobian

令

\[
p_n=\begin{bmatrix}x\\y\end{bmatrix},\qquad
p_d=\begin{bmatrix}x_d\\y_d\end{bmatrix},\qquad
s=r^2=x^2+y^2.
\]

题目给出的 Brown 模型可以写为

\[
\begin{aligned}
x_d &=x(1+k_1s+k_2s^2+k_3s^3)
      +2\rho_1xy+\rho_2(s+2x^2),\\
y_d &=y(1+k_1s+k_2s^2+k_3s^3)
      +2\rho_2xy+\rho_1(s+2y^2).
\end{aligned}
\]

为简化求导，定义

\[
A(s)=1+k_1s+k_2s^2+k_3s^3,
\qquad
B(s)=\frac{\mathrm dA}{\mathrm ds}
     =k_1+2k_2s+3k_3s^2.
\]

由于 `s=x²+y²`，有

\[
\frac{\partial s}{\partial x}=2x,
\qquad
\frac{\partial s}{\partial y}=2y.
\]

按照课程中“输出分量为行、输入变量为列”的约定，所求 Jacobian 为

\[
J=\frac{\partial p_d}{\partial p_n^T}
 =\begin{bmatrix}
 \dfrac{\partial x_d}{\partial x} & \dfrac{\partial x_d}{\partial y}\\[6pt]
 \dfrac{\partial y_d}{\partial x} & \dfrac{\partial y_d}{\partial y}
 \end{bmatrix}.
\]

链式法则给出

\[
\frac{\partial A}{\partial x}=2xB,\qquad
\frac{\partial A}{\partial y}=2yB.
\]

因此径向项的导数为

\[
\begin{aligned}
\frac{\partial(xA)}{\partial x}&=A+2x^2B,&
\frac{\partial(xA)}{\partial y}&=2xyB,\\
\frac{\partial(yA)}{\partial x}&=2xyB,&
\frac{\partial(yA)}{\partial y}&=A+2y^2B.
\end{aligned}
\]

切向项可先写成多项式

\[
t_x=2\rho_1xy+\rho_2(3x^2+y^2),\qquad
t_y=2\rho_2xy+\rho_1(x^2+3y^2),
\]

于是

\[
\begin{aligned}
\frac{\partial t_x}{\partial x}&=2\rho_1y+6\rho_2x,&
\frac{\partial t_x}{\partial y}&=2\rho_1x+2\rho_2y,\\
\frac{\partial t_y}{\partial x}&=2\rho_2y+2\rho_1x,&
\frac{\partial t_y}{\partial y}&=2\rho_2x+6\rho_1y.
\end{aligned}
\]

将径向项和切向项相加，逐项求导得到

\[
\begin{aligned}
\frac{\partial x_d}{\partial x}
  &=A+2x^2B+2\rho_1y+6\rho_2x,\\
\frac{\partial x_d}{\partial y}
  &=2xyB+2\rho_1x+2\rho_2y,\\
\frac{\partial y_d}{\partial x}
  &=2xyB+2\rho_2y+2\rho_1x,\\
\frac{\partial y_d}{\partial y}
  &=A+2y^2B+2\rho_2x+6\rho_1y.
\end{aligned}
\]

因此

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

其中

\[
A=1+k_1r^2+k_2r^4+k_3r^6,
\qquad
B=k_1+2k_2r^2+3k_3r^4.
\]

将 `A` 和 `B` 展开后，矩阵元素分别为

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

本模型满足 $J_{12}=J_{21}$，这与上面的逐项求导一致。参数 $k_i$、$\rho_i$ 在本题中均为常量，因此没有对这些参数求偏导。

### 结果检查

1. 当所有畸变参数均为 0 时，$p_d=p_n$，所得 $J=I_2$。
2. 在归一化平面原点 $(x,y)=(0,0)$ 处，所得 $J=I_2$，符合畸变项在原点没有一阶贡献的性质。
3. 使用独立的符号求导计算原始模型的 Jacobian，与上式逐元素相减并化简，四个元素均为 0。
