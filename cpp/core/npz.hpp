#pragma once
#include <map>
#include <string>
#include <vector>
struct Array { std::string dtype; std::vector<size_t> shape; std::vector<unsigned char> data; };
using Arrays=std::map<std::string,Array>;
Arrays load_npz(const std::string& path);
