#ifndef OPENISAC_RUNTIME_FFTWWISDOM_HPP
#define OPENISAC_RUNTIME_FFTWWISDOM_HPP

#include <cstdio>
#include <string>
#include <fftw3.h>
#include "AsyncLogger.hpp"

/**
 * @brief Manager for FFTW Wisdom.
 *
 * Handles importing and exporting FFTW wisdom to/from a file.
 * This allows saving optimized FFT plans to disk to speed up subsequent initializations.
 */
class FFTWManager {
public:
    static void import_wisdom(const std::string& filename = "fftw_wisdom.dat") {
        if (FILE* f = std::fopen(filename.c_str(), "r")) {
            fftwf_import_wisdom_from_file(f);
            std::fclose(f);
            LOG_G_INFO_M(Config) << "Imported FFTW wisdom from " << filename;
        } else {
            LOG_G_INFO_M(Config) << "No existing FFTW wisdom found (will act as cold start).";
        }
    }

    static void export_wisdom(const std::string& filename = "fftw_wisdom.dat") {
        if (FILE* f = std::fopen(filename.c_str(), "w")) {
            fftwf_export_wisdom_to_file(f);
            std::fclose(f);
            LOG_G_INFO_M(Config) << "Exported FFTW wisdom to " << filename;
        } else {
            LOG_G_ERROR_M(Config) << "Failed to export FFTW wisdom to " << filename;
        }
    }
};

#endif // OPENISAC_RUNTIME_FFTWWISDOM_HPP
