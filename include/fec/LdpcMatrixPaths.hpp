#ifndef OPENISAC_FEC_LDPC_MATRIX_PATHS_HPP
#define OPENISAC_FEC_LDPC_MATRIX_PATHS_HPP

#include <string>

#include "runtime/Paths.hpp"

/** @brief Resolve the bundled LDPC pair as a unit, preferring the standard build layout. */
inline std::string ldpc_matrix_directory(const std::string& executable_dir, bool cpu_aliases = false) {
    const auto complete = [cpu_aliases](const std::string& dir) {
        return path_exists(dir + "/LDPC_504_1008.alist") &&
               (path_exists(dir + "/LDPC_504_1008G.alist") ||
                (cpu_aliases && (path_exists(dir + "/LDPC_504_1008_G_fromH.alist") ||
                                 path_exists(dir + "/PEGReg504x1008_Gen.alist"))));
    };
    const std::string parent = executable_dir + "/..";
    return !complete(parent) && complete(executable_dir) ? executable_dir : parent;
}

#endif // OPENISAC_FEC_LDPC_MATRIX_PATHS_HPP
