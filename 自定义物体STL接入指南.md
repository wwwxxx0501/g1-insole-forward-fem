# 自定义物体 STL 接入指南

[三维界面导入 STL 与编排动作](docs/STUDIO_QUICKSTART.md) · [返回首页](README.md) · [机器人接入与接口](机器人接入与接口.md) · [能力与边界矩阵](docs/CAPABILITY_MATRIX.md)

**v0.3.2 同版更新（2026-12-15）**　[多自由 STL 示例和并行验证](docs/MULTI_STL.md)覆盖 FR3 单指、双指和固定 G1 鞋垫。多物体通过命令行和插件接入，Studio 仍用于单物体编排。已安装旧版的用户请重新获取源码并运行 `bash apps/build.sh`。

本仿真器的 `Kind::Mesh` 后端直接读取 MuJoCo 编译后的**原始三角面顶点与面片**（`mjModel.mesh_vert` / `mesh_face`）构建 GPU BVH 并计算严格无穿透 FEM 接触，**绝不做静默凸包替代**。

---

## 一、10 秒跑通你自己的 `.stl`

完成 `bash apps/build.sh` 后，直接用仓库自带的开箱示例加载任意合规 `.stl`：

```bash
export TACTILE_EXPERIMENTAL_MESH=1
python examples/fr3_my_stl.py \
  --stl /path/to/your_object.stl \
  --scale 0.001 \
  --depths-mm 0.1 0.3 0.5 \
  --output runs/my_stl
```

- `--scale`：将 `.stl` 坐标换算为米（如果 `.stl` 单位是毫米填 `0.001`，本来就是米填 `1.0`）。
- `--half-mm x y z`（可选）：指定初始摆放包络半尺寸（mm），仅用于设定初始压入位置，**不改变真实三角面接触几何**。
- `--depths-mm`：压入深度序列（mm）。
- **输出结果**：`runs/my_stl/mesh_static.json`（完整力、间隙、`min_J`、三列耗时）、`mesh_static_f*.npz`（完整位移场、接触力与 Hall 读数），以及 `runs/my_stl/pressure/*_pressure.npz`（逐面压力 kPa）。

紧接着可用独立 CPU FP64 双精度复核器对刚刚算出的状态逐点对拍：

```bash
python apps/verification/mesh_fem_cpu.py \
  --input runs/my_stl --name mesh_static --tolerance 1e-6
```

---

## 二、STL 网格前置质检规范（Fail-Closed 拒绝策略）

C++ 导入层（`cpp/unified/mesh_mujoco_import.h`）在绑定阶段会自动对原始三角网格执行严格几何质检，**不合格网格会直接明确报错，绝不静默降级**：

| 检查项 | 合格要求 | 不满足时的行为 |
|---|---|---|
| **水密与流形** | 闭合、可定向的 2-流形（无开放边界边、无非流形边） | 显式抛出导入错误并报告缺陷统计 |
| **无自相交** | 表面三角面片不得自相交 | 显式拒绝导入 |
| **法向定向** | 一致向外定向，正有向体积 | 显式报错（需先统一重算外法向） |
| **坐标有限** | 无 `NaN` / `Inf` | 显式拒绝 |
| **物理尺寸** | 最大外接包络范围 `1 mm – 500 mm` | 超界显式拒绝（常见原因是忘记设 `--scale 0.001`） |
| **面数规模** | `≤ 200,000` 三角面（自由抓取推荐 `1,000 – 6,000` 面） | 超出上限拒绝；退化零面积三角会被计数并自动剔除 |

> **可选网格预处理依赖**：如需在本地用 Python 对原始 CAD/扫描模型做水密检查、减面或凸分解，可安装 `pip install -r requirements-mesh.txt` 并参考 `tools/ycb_prepare.py` 中的清洗与 Hausdorff 误差检查流程。

---

## 三、核心避坑：自由抓取中的「触觉体 / 环境碰撞体双轨分离」

如果物体不仅与指垫接触，还要**放在桌面上或与其他刚体碰撞**（例如自由抓取、抬升、放置），**必须严格区分“触觉目标”和“环境碰撞体”**：

- MuJoCo 原生刚体碰撞会自动对 `<geom type="mesh">` 取凸包；
- 我们的 FEM 插件直接读取原网格三角面，且要求**指垫与物体之间原生接触为 0**；
- 因此标准 MJCF 写法如下（**切勿把碰撞掩码 `4/8` 与 `8/4` 写反，否则物体会直接穿桌而过！**）：

```xml
<worldbody>
  <!-- 桌面：contype=8, conaffinity=4 -->
  <geom name="table" type="box" size="1 1 0.05" pos="0 0 -0.05"
        contype="8" conaffinity="4" friction="0.6 0.005 0.0001"/>

  <body name="my_object" pos="0.5 0 0.04">
    <freejoint/>
    <!-- 非凸物体须按真实体积显式填写质量与惯量，勿依赖 MuJoCo 凸包自动估算 -->
    <inertial pos="0 0 0" mass="0.080" diaginertia="2e-5 2e-5 2e-5"/>

    <!-- 1. 原始三角网格：仅供 FEM 触觉插件绑定与视觉渲染，彻底关闭 MuJoCo 原生碰撞 (0/0) -->
    <geom name="object_visual" type="mesh" mesh="original_stl"
          contype="0" conaffinity="0"/>

    <!-- 2. 经审计的 CoACD 凸分解块：仅用于物体 <-> 桌面/环境原生碰撞 (4/8) -->
    <geom name="object_coll_0" type="mesh" mesh="convex_piece_0"
          contype="4" conaffinity="8" group="3"/>
    <geom name="object_coll_1" type="mesh" mesh="convex_piece_1"
          contype="4" conaffinity="8" group="3"/>
  </body>
</worldbody>
```

**掩码逐位核对**：
- 物体凸分解块 `(4, 8)` vs 桌面 `(8, 4)`：`(4 & 4) = 4 ≠ 0` → **正常发生桌面碰撞**；
- 原始视觉网格 `(0, 0)` vs 任意物体：`0` → **永不产生原生接触，专供 FEM 插件读取原始三角面**；
- FR3 指垫硅胶 `(0, 0)` vs 物体凸分解块 `(4, 8)`：`0` → **保证指垫原生接触力 `native_N = 0`**。

---

## 四、基础形状回归与自由抓取命令

### 1. 重跑基础 STL 符合性套件（一键验证本机编译与精度）

```bash
export TACTILE_EXPERIMENTAL_MESH=1
python apps/stl_conformance.py --only C1,C2,C5 --output runs/stl_conformance_fast
```

套件覆盖 5 类基准用例（`tests/stl_cases.json`）：
- `C1`：12 面方块（`tests/assets/stl/box12.stl`）
- `C2`：1,024 面圆柱（力曲线与解析圆柱对拍误差 **`0.076%`**）
- `C3`：5,120 面 `ico4` 球体（`--subdiv 12` 下 `0.1–1.0 mm` 全曲线误差 **`0.618% < 1%`**）
- `C4`：196,608 面超密方块（`tests/assets/stl/dense196k.stl`，零溢出边界压测）
- `C5`：改名用户件走 `examples/fr3_my_stl.py` 全链路

### 2. 自由抓取闭环与离线 1080p 渲染

以已验证的 1,024 面 STL 圆柱自由抓取（`53.0 FPS`）为例：

```bash
export TACTILE_EXPERIMENTAL_MESH=1
# 运行 1,700 步自由抓取 + 独立 CPU 抽检
apps/tactile fr3 smoke 1700 --object-kind mesh --output runs/my_cyl_grasp

# 离线渲染 1080p / 50 fps 压力 + Hall 看板视频（不进入计时循环）
apps/tactile render --input runs/my_cyl_grasp --output runs/my_cyl_videos
```

### 3. 自定义物体调参提示
- **夹爪开度检查**：FR3 默认双指最大可用净间距约 `65.2 mm`，请先量测物体待抓取方向的包围盒宽度（建议 `≤ 62 mm` 留出余量）。
- **采样密度 `--subdiv`**：默认 `subdiv=7` 适合大多数光滑曲面与中低曲率物体（速度快，1k 面圆柱可达 `53 FPS`）；对高曲率球面高精度对拍（如 `ico4` 过 `< 1%` 误差门）可显式传 `--subdiv 12`（精度高但单步耗时增加）。
- **当前几何边界**：`r = 0.5 mm` 以上圆角棱与平滑曲面表现稳定；极小曲率半径/直角锐边（`r = 0`）与高曲率真实扫描尖点处的跨缝滑移属于下一阶段精确原语 IPC 升级范围，详见 [能力与边界矩阵](docs/CAPABILITY_MATRIX.md)。
