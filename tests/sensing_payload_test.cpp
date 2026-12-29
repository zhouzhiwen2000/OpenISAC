#include <stdexcept>
#include "sensing/SensingPayload.hpp"

namespace {
using Bytes = std::vector<uint8_t>;
void check(bool condition) {
    if (!condition)
        throw std::runtime_error("unexpected sensing wire bytes");
}

template <class T> void native(Bytes& out, T value) {
    const auto* ptr = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), ptr, ptr + sizeof(value));
}

void verify(bool compact, SensingOnWireFormat format) {
    SensingOutputFrame frame;
    frame.first_symbol_index = 0x0102030405060708ULL;
    frame.data = {{1.f, -2.f}};
    frame.mask_hash = 0x11223344;
    frame.metadata = {7, 8};
    Bytes expected;
    if (compact) {
        frame.format = SensingPayloadFormat::CompactMask;
        expected = {'C', 'S', 'M', '1', 0x11, 0x22, 0x33, 0x44, 0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8};
    }
    if (format == SensingOnWireFormat::ComplexFloat16) {
        native<uint16_t>(expected, 0x3c00);
        native<uint16_t>(expected, 0xc000);
    } else {
        native(expected, 1.f);
        native(expected, -2.f);
    }
    Bytes single;
    sensing_wire::append_payload(single, frame, format);
    check(single == expected && sensing_wire::payload_bytes(frame, format) == expected.size());
    SensingOutputFrame external = frame;
    external.data.clear();
    external.metadata = {9};
    external.external_data = frame.data.data();
    external.external_size = frame.data.size();
    Bytes aggregate;
    sensing_wire::append_aggregate_header(aggregate, 2, single.size(), 5, frame.first_symbol_index);
    sensing_wire::append_payload(aggregate, frame, format);
    sensing_wire::append_payload(aggregate, external, format);
    Bytes reference = {'A', 'S', 'G', '1', 0, 0, 0, 2, 0, 0, 0, static_cast<uint8_t>(expected.size()),
                       0,   0,   0,   5,   1, 2, 3, 4, 5, 6, 7, 8};
    for (int i = 0; i < 2; ++i)
        reference.insert(reference.end(), expected.begin(), expected.end());
    check(aggregate == reference);
    Bytes sidecar = {'A', 'S', 'M', '1'};
    for (auto field : {2u, 5u, 0u})
        native<uint32_t>(sidecar, field);
    native(sidecar, frame.first_symbol_index);
    sidecar.insert(sidecar.end(), {7, 8, 9});
    check(sensing_wire::aggregate_metadata({frame, external}, 5, frame.first_symbol_index) == sidecar);
    bool released = false;
    external.owner = std::shared_ptr<const void>(frame.data.data(), [&](const void*) { released = true; });
    external.detach_external();
    check(released && !external.external_data && external.external_size == 0 && external.data == frame.data);
    external.detach_external();
    Bytes detached;
    sensing_wire::append_payload(detached, external, format);
    check(detached == single && external.metadata == Bytes{9});
    external.metadata.clear();
    check(sensing_wire::aggregate_metadata({frame, external}, 5, frame.first_symbol_index).empty());
}
} // namespace
int main() {
    for (bool compact : {false, true}) {
        verify(compact, SensingOnWireFormat::ComplexFloat16);
        verify(compact, SensingOnWireFormat::ComplexFloat32);
    }
}
