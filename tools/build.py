"""Compile each published plugin snapshot against this interpreter and CUDA installation."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = sorted(p.name for p in (ROOT / "src").iterdir() if p.is_dir())


def find_file(directories, pattern):
    for folder in directories:
        paths = sorted(folder.glob(pattern))
        if paths:
            return paths[0]
    raise SystemExit(f"Missing {pattern}. Searched: {', '.join(map(str, directories))}")


def check(status, action):
    if status:
        raise RuntimeError(f"{action} returned CUDA status {status}")


def compile_ptx(source, nvrtc, requested):
    driver = ct.CDLL("libcuda.so.1")
    check(driver.cuInit(0), "cuInit")
    dev, major, minor = ct.c_int(), ct.c_int(), ct.c_int()
    check(driver.cuDeviceGet(ct.byref(dev), 0), "cuDeviceGet(0)")
    check(driver.cuDeviceComputeCapability(ct.byref(major), ct.byref(minor), dev), "compute capability")
    device_arch = 10 * major.value + minor.value
    name = ct.create_string_buffer(256)
    check(driver.cuDeviceGetName(name, len(name), dev), "device name")
    nv = ct.CDLL(str(nvrtc))
    count = ct.c_int()
    check(nv.nvrtcGetNumSupportedArchs(ct.byref(count)), "NVRTC architecture count")
    arches = (ct.c_int * count.value)()
    check(nv.nvrtcGetSupportedArchs(arches), "NVRTC architecture list")
    options = [arch for arch in arches if 60 <= arch <= device_arch]
    arch = requested if requested is not None else max(options, default=0)
    if arch not in options:
        raise SystemExit(f"Device sm_{device_arch}, compatible NVRTC choices: {options}, requested: {arch}")
    prog = ct.c_void_p()
    check(nv.nvrtcCreateProgram(ct.byref(prog), source.read_bytes(), b"material.cu", 0, None, None), "create program")
    try:
        flags = (ct.c_char_p * 2)(f"--gpu-architecture=compute_{arch}".encode(), b"--fmad=true")
        if nv.nvrtcCompileProgram(prog, len(flags), flags):
            size = ct.c_size_t()
            nv.nvrtcGetProgramLogSize(prog, ct.byref(size))
            log = ct.create_string_buffer(size.value or 1)
            nv.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.value.decode())
        size = ct.c_size_t()
        check(nv.nvrtcGetPTXSize(prog, ct.byref(size)), "get PTX size")
        buf = ct.create_string_buffer(size.value)
        check(nv.nvrtcGetPTX(prog, buf), "get PTX")
        return buf.value, dict(device=name.value.decode(), device_arch=device_arch, ptx_arch=arch)
    finally:
        nv.nvrtcDestroyProgram(ct.byref(prog))


def build(args):
    if platform.system() != "Linux":
        raise SystemExit("Use a Linux environment with an NVIDIA driver and CUDA 12 libraries")
    import mujoco
    site = Path(sysconfig.get_path("purelib"))
    nv = Path(os.getenv("NVIDIA_PY_LIB", site / "nvidia")).resolve()
    cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    cudss = Path(os.getenv("CUDSS_ROOT", cuda))
    mj = Path(mujoco.__file__).resolve().parent
    components = [nv / c for c in ("cu12", "cuda_runtime", "cublas", "cuda_nvrtc", "cuda_nvcc", "cuda_cccl")]
    roots = [*components, cudss, cuda]
    libs = [p / sub for p in roots for sub in ("lib", "lib64")] + [Path("/usr/lib") / sysconfig.get_config_var("MULTIARCH")]
    inc = [p / "include" for p in roots]
    inc += [nv.parent / "triton/backends/nvidia/include", Path(os.getenv("EIGEN3_INCLUDE_DIR", "/usr/include/eigen3")), mj / "include", ROOT / "runtime"]
    inc += [Path(p) for p in os.getenv("CPLUS_INCLUDE_PATH", "").split(os.pathsep) if p]
    linked = [find_file(libs, f) for f in ("libcublas.so.12", "libcudss.so.0", "libcudart.so.12")]
    nvrtc = find_file(libs, "libnvrtc.so.12")
    linked += [find_file([mj], "libmujoco.so.*"), find_file([site / "scipy.libs"], "libscipy_openblas*.so")]
    library_dirs = sorted({p.parent for p in linked} | {p for p in nv.glob("*/lib") if p.is_dir()} | {nvrtc.parent})
    compiler = os.getenv("CXX", "g++")
    for variant in VARIANTS if args.variant == "all" else [args.variant]:
        src = ROOT / "src" / variant
        dest = ROOT / "build" / variant
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            tmp = Path(tmp)
            ptx, metadata = compile_ptx(src / "material.cu", nvrtc, args.arch)
            flags = ["-std=c++17", "-O3", "-ffp-contract=off", "-fopenmp", "-DEIGEN_DONT_PARALLELIZE", "-DNDEBUG", "-DCUDA_API_PER_THREAD_DEFAULT_STREAM", "-DINSOLE_CUDSS", "-shared", "-fPIC", "-fvisibility=hidden"]
            if args.native:
                flags.append("-march=native")
            command = [compiler, *flags, *["-I" + str(p) for p in inc if p.is_dir()], str(src / "insole.cc"), *map(str, linked), "-l:libcuda.so.1", "-Wl,-rpath," + ":".join(map(str, library_dirs)), "-o", str(tmp / "libinsole.so")]
            print(f"Compiling {variant} on {metadata['device']} for compute_{metadata['ptx_arch']}", flush=True)
            subprocess.run(command, check=True)
            (tmp / "material.ptx").write_bytes(ptx)
            metadata.update(variant=variant, mujoco=mujoco.__version__, compiler=subprocess.check_output([compiler, "--version"], text=True).splitlines()[0], flags=flags, library_dirs=list(map(str, library_dirs)), libraries=list(map(str, linked)), nvrtc=str(nvrtc))
            metadata["sha256"] = {f: hashlib.sha256((tmp / f).read_bytes()).hexdigest() for f in ("libinsole.so", "material.ptx")}
            (tmp / "build.json").write_text(json.dumps(metadata, indent=2))
            for f in ("libinsole.so", "material.ptx", "build.json"):
                (tmp / f).replace(dest / f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["all", *VARIANTS])
    parser.add_argument("--arch", type=int, help="override automatic virtual architecture, e.g. 86")
    parser.add_argument("--native", action="store_true", help="optimize host C++ for this CPU")
    build(parser.parse_args())
