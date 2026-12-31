#include <algorithm>
#include <type_traits>

#include "LDPCCodec.hpp"
#include "fec/LdpcMatrixPaths.hpp"
#include "fec/LdpcDecodeConfig.hpp"

#include <aff3ct.hpp>

#include "LDPC5041008SIMD.hpp"
#include "LongLdpcEncoder.hpp"
#include "NrBg2.hpp"

namespace {
class Bg2Decoder {
public:
    std::vector<uint8_t> valid;

    template <class Soft>
    void decode(const Soft& input, LDPCCodec::AlignedByteVector& bytes, const LDPCCodec::LDPCConfig& cfg) {
        if (input.size() % 1280)
            throw std::invalid_argument("Incomplete retained BG2 word");
        const size_t words = input.size() / 1280;
        bytes.resize(words * 64);
        valid.resize(words);
        for (size_t w = 0; w < words; ++w) {
            const auto* llr = input.data() + 1280 * w;
            auto* data = reinterpret_cast<uint8_t*>(bytes.data() + 64 * w);
            // Two single-erasure checks recover the punctured columns for a fast
            // high-SNR candidate. Accept it only if all 640 checks agree.
            std::copy_n(llr, 1280, _belief);
            to_words();
            _word[0] = _word[1] = _word[8] = _word[9] = 0;
            _word[0] = nr_bg2::rotate(nr_bg2::syndrome(nr_bg2::kGraph.rows[6], _word), 64 - 27);
            _word[1] = nr_bg2::rotate(nr_bg2::syndrome(nr_bg2::kGraph.rows[7], _word), 64 - 1);
            valid[w] = verified();
            if (!valid[w]) {
                std::fill_n(_messages, 10 * 512, 0.0f);
                for (int i = 0; i < cfg.decoder_iterations; ++i) {
                    for (int row = 0; row < 10; ++row) {
#pragma omp simd
                        for (int lane = 0; lane < 64; ++lane)
                            nr_bg2::update(nr_bg2::kGraph.rows[row], lane, _belief, _messages + 512 * row,
                                           cfg.nms_normalization_factor);
                    }
                    to_words();
                    if (verified()) {
                        valid[w] = 1;
                        break;
                    }
                }
            }
            for (int i = 0; i < 64; ++i)
                data[i] = uint8_t(_word[i / 8] >> (8 * (i % 8)));
        }
    }

private:
    bool verified() const {
        for (const auto& row : nr_bg2::kGraph.rows)
            if (nr_bg2::syndrome(row, _word))
                return false;
        return true;
    }
    void to_words() {
        for (int i = 0; i < 20; ++i) {
            uint64_t v = 0;
#pragma omp simd reduction(| : v)
            for (int j = 0; j < 64; ++j)
                v |= uint64_t(_belief[64 * i + j] < 0) << j;
            _word[i] = v;
        }
    }
    alignas(64) float _belief[1280], _messages[10 * 512];
    uint64_t _word[20];
};
} // namespace

struct LDPCCodec::Impl {
    LDPCConfig cfg;
    std::unique_ptr<Bg2Decoder> bg2;
    std::unique_ptr<aff3ct::factory::Codec_LDPC> codec_factory;
    std::unique_ptr<aff3ct::tools::Codec_LDPC<int, float>> codec;
    // Optional int16 (Q16) decoder, built only when cfg.fixed_point is set.
    // AFF3CT NMS supports 16-bit fixed point; INTER SIMD packs 32 frames/AVX-512
    // register at int16 (vs 16 at float), so its n_frames is doubled.
    std::unique_ptr<aff3ct::tools::Codec_LDPC<short, short>> codec_q16;
    std::unique_ptr<LDPC5041008SIMD> custom_encoder;
    std::unique_ptr<LongLdpcEncoder> long_encoder;
    AlignedIntVector parity;
    AlignedFloatVector float_failures;
    AlignedShortVector short_failures;
    std::vector<size_t> failed_indices;
    AlignedByteVector repaired;
    AlignedFloatVector float_tail;
    AlignedShortVector short_tail;
    AlignedIntVector float_hard_bits;
    AlignedShortVector short_hard_bits;
    AlignedByteVector short_valid;
    AlignedIntVector unpacked_bits;
    AlignedIntVector tmp_in;
    AlignedIntVector tmp_out;

    Impl(const LDPCConfig& config, Usage usage) : cfg(config) {
        LdpcDecodeConfig decode_cfg;
        decode_cfg.decoder_iterations = cfg.decoder_iterations;
        decode_cfg.nms_normalization_factor = cfg.nms_normalization_factor;
        decode_cfg.fixed_point = cfg.fixed_point;
        validate_ldpc_decode_config(decode_cfg);
        if (cfg.nr_bg2) {
            if (cfg.long_info_bits)
                throw std::invalid_argument("Conflicting LDPC profiles");
            if (usage == Usage::EncodeAndDecode)
                bg2 = std::make_unique<Bg2Decoder>();
            return;
        }
        auto parent_dir = [](const std::string& p) {
            const size_t slash = p.rfind('/');
            if (slash == std::string::npos) {
                return std::string(".");
            }
            if (slash == 0) {
                return std::string("/");
            }
            return p.substr(0, slash);
        };

        const auto exe_dir = get_executable_dir();
        if (cfg.h_matrix_path == "../LDPC_504_1008.alist" &&
            cfg.g_matrix_path == "../LDPC_504_1008_G_fromH.alist") {
            const auto dir = ldpc_matrix_directory(exe_dir, true);
            cfg.h_matrix_path = dir + "/LDPC_504_1008.alist";
            cfg.g_matrix_path = dir + "/LDPC_504_1008_G_fromH.alist";
        } else {
            if (!cfg.h_matrix_path.empty() && cfg.h_matrix_path[0] != '/') {
                cfg.h_matrix_path = exe_dir + "/" + cfg.h_matrix_path;
            }
            if (!cfg.g_matrix_path.empty() && cfg.g_matrix_path[0] != '/') {
                cfg.g_matrix_path = exe_dir + "/" + cfg.g_matrix_path;
            }
        }
        if (!cfg.g_matrix_path.empty() && !path_exists(cfg.g_matrix_path)) {
            const std::string g_parent = parent_dir(cfg.g_matrix_path);
            const std::string alt_g_1 = g_parent + "/LDPC_504_1008G.alist";
            const std::string alt_g_2 = g_parent + "/PEGReg504x1008_Gen.alist";
            if (path_exists(alt_g_1)) {
                cfg.g_matrix_path = alt_g_1;
            } else if (path_exists(alt_g_2)) {
                cfg.g_matrix_path = alt_g_2;
            }
        }

        if (cfg.long_info_bits) {
            long_encoder = std::make_unique<LongLdpcEncoder>(cfg.long_info_bits);
            if (usage == Usage::EncodeAndDecode)
                parity.resize(16200 - cfg.long_info_bits);
        } else if (cfg.use_custom_encoder) {
            custom_encoder = std::make_unique<LDPC5041008SIMD>(cfg.h_matrix_path, cfg.g_matrix_path);
        }

        if (usage == Usage::EncodeOnly && (custom_encoder || long_encoder))
            return;
        init_aff3ct_params();
        codec = std::unique_ptr<aff3ct::tools::Codec_LDPC<int, float>>(codec_factory->build<int, float>());
        codec->set_n_frames(cfg.n_frames);
        // AFF3CT grows SIMD waves without initializing their message buffers.
        // Reset after resizing so the first independent payload starts clean.
        codec->get_decoder_siho().reset();

        if (cfg.fixed_point) {
            codec_q16 = std::unique_ptr<aff3ct::tools::Codec_LDPC<short, short>>(
                codec_factory->build<short, short>());
            codec_q16->set_n_frames(cfg.n_frames * 2);
            codec_q16->get_decoder_siho().reset();
        }
    }

    void init_aff3ct_params() {
        std::ostringstream normalization;
        normalization << std::setprecision(std::numeric_limits<float>::max_digits10)
                      << cfg.nms_normalization_factor;
        std::vector<std::string> args = {
            "LDPCEncoder",
            "--enc-type",
            cfg.enc_type,
            "--enc-g-method",
            cfg.enc_g_method,
            "--dec-type",
            cfg.dec_type,
            "--dec-implem",
            cfg.dec_implem,
            "--dec-ite",
            std::to_string(cfg.decoder_iterations),
            "--dec-norm",
            normalization.str(),
            "--dec-synd-depth",
            "1",

        };
        if (cfg.long_info_bits) {
            args.insert(args.end(), {"-K", std::to_string(cfg.long_info_bits), "-N", "16200"});
        } else {
            args.insert(args.end(), {"--dec-h-path", cfg.h_matrix_path});
        }
        if (!cfg.dec_simd.empty()) {
            args.push_back("--dec-simd");
            args.push_back(cfg.dec_simd);
        }
        if (!cfg.use_custom_encoder && !cfg.g_matrix_path.empty()) {
            args.push_back("--enc-g-path");
            args.push_back(cfg.g_matrix_path);
        }

        codec_factory = std::make_unique<aff3ct::factory::Codec_LDPC>();

        std::vector<char*> argv;
        argv.reserve(args.size());
        for (auto& arg : args) {
            argv.push_back(arg.data());
        }
        int argc = static_cast<int>(argv.size());

        std::vector<aff3ct::factory::Factory*> params_list;
        params_list.push_back(codec_factory.get());

        aff3ct::tools::Command_parser cp(argc, argv.data(), params_list, true);
        aff3ct::tools::Header::print_parameters(params_list);
    }
};

LDPCCodec::LDPCCodec(const LDPCConfig& config, Usage usage) : impl_(std::make_unique<Impl>(config, usage)) {}

LDPCCodec::~LDPCCodec() = default;

void LDPCCodec::encode_frame(const AlignedByteVector& input, AlignedIntVector& encoded_bits) {
    if (input.empty()) {
        encoded_bits.clear();
        return;
    }

    if (impl_->cfg.nr_bg2) {
        if (input.size() % 64)
            throw std::invalid_argument("Incomplete NR BG2 information word");
        const size_t count = input.size() / 64;
        encoded_bits.resize(count * 1280);
        for (size_t w = 0; w < count; ++w) {
            uint64_t word[20];
            nr_bg2::encode(nr_bg2::kGraph, reinterpret_cast<const uint8_t*>(input.data() + 64 * w), word);
            for (int c = 0; c < 20; ++c) {
#pragma omp simd
                for (int j = 0; j < 64; ++j)
                    encoded_bits[w * 1280 + c * 64 + j] = (word[c] >> j) & 1;
            }
        }
        return;
    }
    if (impl_->long_encoder) {
        const size_t bytes = impl_->cfg.long_info_bits / 8;
        if (input.size() % bytes)
            throw std::invalid_argument("Incomplete long LDPC information word");
        const size_t blocks = input.size() / bytes;
        encoded_bits.resize(blocks * 16200);
        for (size_t i = 0; i < blocks; ++i)
            impl_->long_encoder->encode(reinterpret_cast<const uint8_t*>(input.data() + i * bytes),
                                        encoded_bits.data() + i * 16200);
        return;
    }
    if (impl_->custom_encoder) {
        impl_->custom_encoder->encode_bytes(input, encoded_bits);
        return;
    }

    auto& encoder = impl_->codec->get_encoder();
    impl_->unpacked_bits.resize(input.size() * 8);
    unpack_bits(input, impl_->unpacked_bits);
    const size_t N = encoder.get_N();
    const size_t K = encoder.get_K();
    const size_t batch = encoder.get_n_frames();
    const size_t total_frames = impl_->unpacked_bits.size() / K;

    encoded_bits.resize(total_frames * N);

    size_t i = 0;
    for (; i + batch <= total_frames; i += batch) {
        encoder.encode(impl_->unpacked_bits.data() + i * K, encoded_bits.data() + i * N, -1, false);
    }

    const size_t remaining = total_frames - i;
    if (remaining > 0) {
        impl_->tmp_in.assign(batch * K, 0);
        impl_->tmp_out.assign(batch * N, 0);
        std::memcpy(impl_->tmp_in.data(), impl_->unpacked_bits.data() + i * K,
                    remaining * K * sizeof(int32_t));
        encoder.encode(impl_->tmp_in.data(), impl_->tmp_out.data(), -1, false);
        std::memcpy(encoded_bits.data() + i * N, impl_->tmp_out.data(), remaining * N * sizeof(int32_t));
    }
}

namespace {
template <typename Decoder, typename LlrVector, typename BitVector>
void decode_packed(Decoder& decoder, const LlrVector& input, LlrVector& tail, BitVector& hard_bits,
                   LDPCCodec::AlignedByteVector& output, LDPCCodec::AlignedByteVector* valid = nullptr) {
    const size_t n = decoder.get_N();
    const size_t k = decoder.get_K();
    const size_t batch = decoder.get_n_frames();
    const size_t blocks = input.size() / n;
    if (input.size() % n)
        throw std::invalid_argument("Incomplete LDPC codeword");
    // AFF3CT writes one status per SIMD lane, including the padded final wave.
    if (valid)
        valid->resize(((blocks + batch - 1) / batch) * batch);
    output.resize(blocks * k / 8);
    hard_bits.resize(batch * k);
    // Each variable of the (1008,504) code has three neighbours. AFF3CT
    // bounds each Q16 check message at 8191. A saturated wrong sign would
    // outweigh all three. Leave room for their sum in int16.
    using Llr = typename LlrVector::value_type;
    const bool bound_short_llrs = std::is_same_v<Llr, int16_t> && n == 1008 && k == 504;
    for (size_t first = 0; first < blocks; first += batch) {
        const size_t active = std::min(batch, blocks - first);
        const auto* llrs = input.data() + first * n;
        if (bound_short_llrs || active < batch) {
            tail.resize(batch * n);
            if (bound_short_llrs) {
                constexpr Llr kLimit = 8191;
#pragma omp simd
                for (size_t i = 0; i < active * n; ++i)
                    tail[i] = std::clamp<Llr>(llrs[i], -kLimit, kLimit);
            } else {
                std::copy_n(llrs, active * n, tail.data());
            }
            std::fill(tail.begin() + active * n, tail.end(), 0);
            llrs = tail.data();
        }
        if (valid)
            decoder.decode_siho(llrs, valid->data() + first, hard_bits.data(), -1, false);
        else
            decoder.decode_siho(llrs, hard_bits.data(), -1, false);
        // Custom alists can have a non-byte-aligned K. Keep their bits contiguous across waves.
        if (k % 8 != 0) {
            for (size_t bit = 0; bit < active * k && first * k + bit < output.size() * 8; ++bit) {
                const size_t index = first * k + bit;
                auto& byte = output[index / 8];
                if (index % 8 == 0) {
                    byte = 0;
                }
                byte |= (hard_bits[bit] & 1) << (7 - index % 8);
            }
            continue;
        }
        auto* packed = output.data() + first * k / 8;
#pragma omp simd
        for (size_t byte = 0; byte < active * k / 8; ++byte) {
            uint8_t value = 0;
            for (int bit = 0; bit < 8; ++bit) {
                value |= (hard_bits[byte * 8 + bit] & 1) << (7 - bit);
            }
            packed[byte] = static_cast<int8_t>(value);
        }
    }
    if (valid)
        valid->resize(blocks);
}
// For a systematic code, equality of every regenerated parity bit verifies
// a full hard-decision codeword. Batch only the failures through soft BP.
template <class State, class Decoder, class Soft, class Hard>
void decode_payload(State& state, Decoder& decoder, const Soft& input, Soft& tail, Hard& hard, Soft& failures,
                    LDPCCodec::AlignedByteVector& output) {
    if (!state.long_encoder) {
        decode_packed(decoder, input, tail, hard, output, &state.short_valid);
        return;
    }
    const size_t k = state.cfg.long_info_bits;
    constexpr size_t n = 16200;
    if (input.size() % n)
        throw std::invalid_argument("Incomplete long LDPC codeword");
    const size_t bytes = k / 8;
    output.resize(input.size() / n * bytes);
    failures.clear();
    state.failed_indices.clear();
    for (size_t offset = 0, index = 0; offset < input.size(); offset += n, ++index) {
        const auto* llr = input.data() + offset;
        auto* candidate = reinterpret_cast<uint8_t*>(output.data() + index * bytes);
#pragma omp simd
        for (size_t i = 0; i < bytes; ++i) {
            uint8_t value = 0;
            for (int b = 0; b < 8; ++b)
                value |= unsigned(llr[i * 8 + b] < 0) << (7 - b);
            candidate[i] = value;
        }
        state.long_encoder->parity(candidate, state.parity.data());
        unsigned differs = 0;
#pragma omp simd reduction(| : differs)
        for (size_t i = 0; i < n - k; ++i)
            differs |= unsigned(state.parity[i]) ^ unsigned(llr[k + i] < 0);
        if (differs) {
            failures.insert(failures.end(), llr, llr + n);
            state.failed_indices.push_back(index);
        }
    }
    if (failures.empty())
        return;
    decode_packed(decoder, failures, tail, hard, state.repaired);
    for (size_t i = 0; i < state.failed_indices.size(); ++i)
        std::copy_n(state.repaired.data() + i * bytes, bytes,
                    output.data() + state.failed_indices[i] * bytes);
}
} // namespace

void LDPCCodec::decode_frame(const AlignedFloatVector& input, AlignedByteVector& output) {
    if (impl_->bg2)
        return impl_->bg2->decode(input, output, impl_->cfg);
    if (!impl_->codec)
        throw std::logic_error("LDPC decoder is not configured");
    decode_payload(*impl_, impl_->codec->get_decoder_siho(), input, impl_->float_tail, impl_->float_hard_bits,
                   impl_->float_failures, output);
}

void LDPCCodec::decode_frame(const AlignedShortVector& input, AlignedByteVector& output) {
    if (impl_->bg2 && impl_->cfg.fixed_point)
        return impl_->bg2->decode(input, output, impl_->cfg);
    if (!impl_->codec_q16) {
        throw std::runtime_error("LDPCCodec::decode_frame(int16) requires LDPCConfig::fixed_point = true");
    }
    decode_payload(*impl_, impl_->codec_q16->get_decoder_siho(), input, impl_->short_tail,
                   impl_->short_hard_bits, impl_->short_failures, output);
}

bool LDPCCodec::words_valid(size_t first, size_t count) const {
    // Long codes allow the outer BCH decoder to repair residual bit errors.
    if (impl_->long_encoder)
        return true;
    if (impl_->cfg.nr_bg2 && !impl_->bg2)
        return false;
    const auto check = [first, count](const auto& valid) {
        return first <= valid.size() && count <= valid.size() - first &&
               std::all_of(valid.begin() + first, valid.begin() + first + count,
                           [](auto ok) { return ok != 0; });
    };
    return impl_->bg2 ? check(impl_->bg2->valid) : check(impl_->short_valid);
}

size_t LDPCCodec::decode_batch_size(bool fixed_point) const {
    if (impl_->bg2 && (!fixed_point || impl_->cfg.fixed_point))
        return 1;
    if (fixed_point) {
        if (!impl_->codec_q16) {
            throw std::logic_error("Q16 decoder is not configured");
        }
        return impl_->codec_q16->get_decoder_siho().get_n_frames();
    }
    if (!impl_->codec)
        throw std::logic_error("LDPC decoder is not configured");
    return impl_->codec->get_decoder_siho().get_n_frames();
}

size_t LDPCCodec::get_K() const {
    if (impl_->cfg.nr_bg2)
        return 512;
    if (impl_->long_encoder)
        return impl_->cfg.long_info_bits;
    if (impl_->custom_encoder) {
        return static_cast<size_t>(LDPC5041008SIMD::K);
    }
    return impl_->codec->get_encoder().get_K();
}

size_t LDPCCodec::get_N() const {
    if (impl_->cfg.nr_bg2)
        return LdpcProfile::kNrRetainedBits;
    if (impl_->long_encoder)
        return 16200;
    if (impl_->custom_encoder) {
        return static_cast<size_t>(LDPC5041008SIMD::N);
    }
    return impl_->codec->get_encoder().get_N();
}

void LDPCCodec::pack_bits_qpsk(const AlignedIntVector& bits, AlignedIntVector& qpsk_ints) {
    const size_t bit_count = bits.size();
    const size_t symbol_count = (bit_count + 1) / 2;
    qpsk_ints.resize(symbol_count);
    const size_t even_pairs = bit_count / 2;
#pragma omp simd
    for (size_t k = 0; k < even_pairs; ++k) {
        int b0 = bits[2 * k] & 1;
        int b1 = bits[2 * k + 1] & 1;
        qpsk_ints[k] = (b0 << 1) | b1;
    }
    if (bit_count & 1) {
        qpsk_ints[even_pairs] = (bits[bit_count - 1] & 1) << 1;
    }
}

void LDPCCodec::unpack_bits(const AlignedByteVector& input_data, AlignedIntVector& unpacked_bits) {
    const int input_bytes = static_cast<int>(input_data.size());
#pragma omp simd
    for (int byte_idx = 0; byte_idx < input_bytes; ++byte_idx) {
        uint8_t byte = static_cast<uint8_t>(input_data[byte_idx]);
        unpacked_bits[byte_idx * 8 + 0] = (byte >> 7) & 1;
        unpacked_bits[byte_idx * 8 + 1] = (byte >> 6) & 1;
        unpacked_bits[byte_idx * 8 + 2] = (byte >> 5) & 1;
        unpacked_bits[byte_idx * 8 + 3] = (byte >> 4) & 1;
        unpacked_bits[byte_idx * 8 + 4] = (byte >> 3) & 1;
        unpacked_bits[byte_idx * 8 + 5] = (byte >> 2) & 1;
        unpacked_bits[byte_idx * 8 + 6] = (byte >> 1) & 1;
        unpacked_bits[byte_idx * 8 + 7] = (byte >> 0) & 1;
    }
}

LDPCCodec::LDPCConfig make_ldpc_5041008_cfg() {
    LDPCCodec::LDPCConfig c;
    c.h_matrix_path = "../LDPC_504_1008.alist";
    c.g_matrix_path = "../LDPC_504_1008_G_fromH.alist";
    c.n_frames = 16;
    c.enc_type = "LDPC_H";
    c.enc_g_method = "IDENTITY";
    c.dec_type = "BP_HORIZONTAL_LAYERED";
    c.dec_implem = "NMS";
    c.dec_simd = "INTER";
    c.use_custom_encoder = true;
    return c;
}

LDPCCodec::LDPCConfig make_ldpc_5041008_cfg(const LdpcDecodeConfig& decode_cfg) {
    validate_ldpc_decode_config(decode_cfg);
    LDPCCodec::LDPCConfig c = make_ldpc_5041008_cfg();
    c.decoder_iterations = decode_cfg.decoder_iterations;
    c.nms_normalization_factor = decode_cfg.nms_normalization_factor;
    c.fixed_point = decode_cfg.fixed_point;
    return c;
}

LDPCCodec::LDPCConfig make_payload_ldpc_cfg(const LdpcDecodeConfig& settings) {
    auto cfg = make_ldpc_5041008_cfg(settings);
    cfg.nr_bg2 = settings.profile.nr_bg2;
    if (settings.profile.long_code) {
        cfg.long_info_bits = settings.profile.long_info_bits;
        cfg.enc_type = "LDPC_DVBS2";
        cfg.use_custom_encoder = false;
        cfg.g_matrix_path.clear();
        cfg.h_matrix_path.clear();
    }
    return cfg;
}
