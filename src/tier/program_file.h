// program_file.h - where the data files that belong to the program are found (--route-map auto, --topics auto).
// They belong to the program, not to the data: they lie beside nc.exe (release ZIP, tools/make_dist.ps1: an update never writes
// under data\), else in assets\ of the sources (build\nc.exe), else in data\ (one you made yourself), beside the directory of
// nc.exe or in it.
#pragma once
#include <string>

#include "../load/json.h"      // file_exists

namespace nc {
// v: "off" = "" ; "auto" = the first place that has the file, "" = none ; else v itself, a path. dir: the directory of nc.exe
inline std::string program_file(const std::string& dir, const std::string& v, const std::string& name) {
    if (v == "off") return std::string();
    if (v != "auto") return v;
    const size_t cut = dir.find_last_of("\\/");
    const std::string parent = cut == std::string::npos ? std::string(".") : dir.substr(0, cut);     // no "..": a \\?\ path keeps it literally
    for (const std::string& p : {dir + "\\" + name, parent + "\\assets\\" + name, parent + "\\data\\" + name, dir + "\\data\\" + name})
        if (file_exists(p)) return p;
    return std::string();
}
} // namespace nc
