# Linux 构建与回归
RTX 6000D 请参照[专用构建与测试](RTX6000D.md)。下述历史配置适用于 RTX 3060。

编译需要 CMake 3.24+、C++17、zlib 开发头、CUDA 12.3–12.9，目标 sm_86。工作站使用仓库 toolchain 下的 NVIDIA 官方 12.9.1 redist。按 nvidia_redistrib_12.9.1.json 的 relative_path 从 https://developer.download.nvidia.com/compute/cuda/redist/ 获取 cuda_nvcc、cuda_cccl、cuda_cudart 的 linux-x86_64 文件，验证 sha256 后分别 tar --strip-components=1 解入同一 toolchain，建立 lib64 -> lib。JSON 头源自 nlohmann/json v3.11.3，SHA-256 为 9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6。
在仓库根目录设置 CUPTI_ROOT 到含 include/cupti.h 与 lib/libcupti.so.12 的目录。用 cmake -S . -B build -DCMAKE_BUILD_TYPE=Release、cmake --build build -j4、ctest --test-dir build --output-on-failure。正式协议脚本为 tools/formal.sh，其参数依次为 si 或 u1、未使用过的运行目录名。输入重建使用冻结 Python 环境及 tools/export_mesh.py。GPU 核与图执行完全在 C++ 库内。
