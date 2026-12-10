# 同一引擎的网格选择

FR3 的 NativePair 使用 mode="online"、"backup" 或 "offline_high_precision"。三档依次选择 h1.4_z4f1、h1_z4f1、band_full_h0.5_z8f2。两个指尖均由 tactile.unified 插件计算。G1 使用同一插件名与同一对共享库，family="g1" 按 mode 装入对应网格。模型实例的 profile、节点数、site 与目标 geom 须与绑定的网格一致。

可选 compensate=True 只用于 h1.4 网格的等效刚度一致性试验。系数来源于对 0.375 mm 胶囊压入轨迹的法向力拟合。名义材料是默认路径。实物标定单独管理。验收口径见 fr3/selection.json。

运行 apps/unified_probe.py --help 可查看使用归档位姿与位移的单步复核入口。该探针检查进程实际加载的两个共享库，并记录两侧输出。编译目录为 build-unified，编译时使用与 MuJoCo 安装相匹配的头文件及共享库。单步探针含首次求解开销，连续步性能须独立计时。
