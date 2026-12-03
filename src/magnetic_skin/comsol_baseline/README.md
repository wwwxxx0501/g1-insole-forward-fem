# 本地 COMSOL 方法基线

新增：[完整域多点按压与参数扫描](../../../docs/full_domain_reduction.md)。
`full_domain_campaign.py` 直接求解完整14×14 mm域，扫描压点位置、数量、尺寸与深度，分别测试未见形状和参数组合。该入口固定 `domain="full"`，不使用镜像重建。

新增：[POD 与单元采样超降阶说明](../../../docs/baseline_reduction.md)。
`reduction_campaign.py` 的默认实验采用 14×14 mm 磁膜、3×3 Hall（x/y 间距 6 mm）、5 mm 磁化周期。
下文原始基线默认参数保持兼容；横向宽度可用 `BaselineConfig(width_m=...)` 调整。

独立 NGSolve 高阶 FEM；运行时不调用 COMSOL、MATLAB 或 YYC 求解器。COMSOL 只用于离线参照数据。原 `magnetic_skin` 和 YYC 实现不替换。

## 范围

10×10 mm，硅胶 3.5 mm、磁膜 0.5 mm；E=83 kPa/2 MPa，ν=0.49；底固支、侧自由、界面完全黏结。准静态位移驱动，球/抛物面/椭球居中无摩擦压入，保留法向反力；没有摩擦、加速度或惯性，也无磁场向力学反馈。

力学采用完整张量积 Q2（27 节点等价）或更高阶连续 H1 位移、stable Neo-Hookean 全能量积分；与原 COMSOL 的材料能量完全相同。NGSolve 自动微分产生一致残差/切线，稀疏 Newton＋能量线搜索＋失败时加载步二分。底和两个对称面的位移约束是分量约束。

居中轴对称压头、矩形各向同性层允许四分之一力学域；全场按奇偶反射重建。该优化不能直接用于偏心/非对称接触。磁化纹理不必满足力学对称性，因为当前采用单向耦合；磁场始终在完整磁膜上积分。

## 安装与运行

只在项目虚拟环境安装（验证及画图另需 `.[dev,viz,comparison]`）：

```bash
.venv/bin/python -m pip install -e '.[baseline]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/local_baseline/run_case.py \
  --head sphere --nx 16 --ns 8 --nf 4 --order 2 --output output/my_local_baseline
```

`ngsolve==6.2.2603` 与 `mkl==2025.3.1` 固定，后者提供该 NGSolve wheel 所需的 `libmkl_rt.so.2`。不要安装到系统 Python。每个输出目录必须全新。

输出包括：21 个压深的 `load_path.csv`，同参考坐标的 `fields.npz`（表面 u、膜内 F/J、磁场 B），`states.npz`（每步 FE 系数），`mesh.vol.gz`、配置、Newton 日志和摘要。失败重试不会替代目标深度；目标状态仍为 0,0.1,…,2 mm。`B_T` 维度为 [深度,积分级别4/6,传感器,分量]。

`nx` 为整片 x/y 方向单元数；`ns`/`nf` 为厚度层数。`--contact-order` 是积分多项式阶数，默认30对应16×16点；并非30×30点。默认体积分阶数6对应4×4×4点。

## 磁场的两条计算路径

1. `MagneticForward`：对形变后的完整磁膜作磁源体积分，给出 μr=1、无自由电流、无限空气域的静磁解。它不是磁场 FEM，但避免了空气域截断，适合作为稳定的正向输出和磁场 FEM 校验。
2. `scalar_field(model=...)`：独立显式空气域磁标势 H1 FEM，求解 ∫∇φ·∇v=∫M·∇v，空气中 B=−μ0∇φ。支持输入已求解的非均匀力学状态；磁膜/空气网格随形变映射，检查全部四面体正 Jacobian。当前将磁化投影为每四面体常量，并返回同一投影下的体积分，以区分 PDE 离散和投影误差。外边界为 φ=0，必须单独检查空气范围。

默认磁化与工作区 COMSOL 静磁基准一致：M0=120335 A/m，沿 x 的6 mm周期，phase=−0.235；M0(X)=M[sin(phase),0,cos(phase)]。运输为 T2: M=F M0/J（参考磁矩为 F M0 dV0）；可选旋转锁定 T1: M=R M0/J。默认9个 Hall 点 x/y=−3,0,3 mm，z=−3.5 mm。上述参数和传感器可通过 Python API 传入，不混入机械材料模型。

```python
from magnetic_skin.comsol_baseline.model import BaselineFEM, BaselineConfig
from magnetic_skin.comsol_baseline.magnetics import MagneticForward
from magnetic_skin.comsol_baseline.scalar_potential import scalar_field
import ngsolve as ng

model = BaselineFEM(BaselineConfig(nx=8, ns=4, nf=2, contact_order=30))
with ng.TaskManager():
    model.advance(0, 0.0001)
B = MagneticForward(model, order=6).evaluate()  # Tesla, shape [9,3]
comparison = scalar_field(model=model, h=0.0005, order=2, air=0.04)
```

对保存的任意压深状态运行磁场 FEM：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/local_baseline/run_magnetic_fem.py \
  --case output/my_local_baseline --step 20 --h-mm .35 --order 3 --air-mm 40 \
  --output output/my_magnetic_fem.json
```

该脚本同时给出 FEM、同一分片磁化的体积分、原高阶力学场的体积分三者结果，不能只看某两者偶然接近。

## 验证原则

材料能量对现有独立 NumPy 本构；残差/切线对有限差分；磁场对解析均匀长方体及刚体旋转；机械三级加密、磁源4→6阶；空气域/磁网格独立加密；同几何同材料 COMSOL 对照。见 `tests/test_comsol_baseline.py` 及 `output/local_comsol_baseline_20260927/`。

“COMSOL 方法基线”指物理模型与高阶有限元方法可比，不表示使用 COMSOL 内核。相同 N 的 Q2 全张量空间与 COMSOL 的二阶六面体空间未必具有相同自由度；四分之一域的性能也不能直接与全域 COMSOL 用时排名。

方法依据：[NGSolve 变分非线性求解](https://docu.ngsolve.org/latest/i-tutorials/unit-3.4-nonlmin/nonlmin.html)、[结构化网格源码](https://github.com/NGSolve/ngsolve/blob/master/python/meshes.py)、工作区 `scripts/comsol/MeshIndentation.java.in` 与 `src/magnetic_skin/constitutive.py`。
