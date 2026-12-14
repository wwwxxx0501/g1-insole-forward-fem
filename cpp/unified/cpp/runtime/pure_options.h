#pragma once
#include <cstdlib>
#include <cstring>

namespace tactile {
inline bool pure_rigid_seed_enabled(bool pure_ipc) {
    if (!pure_ipc) return false;
    const char* value = std::getenv("TACTILE_PURE_RIGID_SEED");
    return value == nullptr || std::strcmp(value, "1") == 0;
}
}
