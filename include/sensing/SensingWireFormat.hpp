#ifndef OPENISAC_SENSING_SENSINGWIREFORMAT_HPP
#define OPENISAC_SENSING_SENSINGWIREFORMAT_HPP

#include <cstdint>

enum class SensingOnWireFormat : uint32_t {
    ComplexFloat32 = 0,
    ComplexFloat16 = 1,
};

#endif // OPENISAC_SENSING_SENSINGWIREFORMAT_HPP
