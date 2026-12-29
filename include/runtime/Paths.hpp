#ifndef OPENISAC_RUNTIME_PATHS_HPP
#define OPENISAC_RUNTIME_PATHS_HPP

#include <string>
#include <unistd.h>

inline bool path_exists(const std::string& path) {
    return !path.empty() && ::access(path.c_str(), F_OK) == 0;
}

/**
 * @brief Get the directory of the current executable.
 */
inline std::string get_executable_dir() {
    char result[4096];
    ssize_t count = readlink("/proc/self/exe", result, 4096);
    if (count != -1) {
        std::string path(result, count);
        size_t last_slash_idx = path.rfind('/');
        if (std::string::npos != last_slash_idx) {
            return path.substr(0, last_slash_idx);
        }
    }
    return ".";
}

#endif // OPENISAC_RUNTIME_PATHS_HPP
