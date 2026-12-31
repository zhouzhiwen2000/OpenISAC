---
title: Downlink Communication
description: BS-to-UE channel estimation, CFO/SFO tracking, equalization, soft demapping, and LDPC decoding.
---

Downlink processing begins after the UE has completed [initial synchronization](/docs/signal-processing/initial-synchronization/) from the downlink fields and formed the FFT grid $\boldsymbol Y_\gamma^\mathrm{DL}$. The complete chain is

$$
\text{ZC channel estimation}
\rightarrow
\text{pilot phase tracking}
\rightarrow
\text{per-symbol channel reconstruction}
\rightarrow
\text{equalization}
\rightarrow
\text{payload LLRs}
\rightarrow
\text{LDPC decoding}.
$$

TDD processes $m\in\mathcal S_\mathrm{DL}$, while FDD processes the complete frame on the downlink carrier.

## Frequency-Domain Model

With sufficient cyclic-prefix length and small intra-symbol Doppler,

$$
Y_{n,m,\gamma}^\mathrm{DL}
=b_{n,m,\gamma}^\mathrm{DL}
H_{n,m,\gamma}^\mathrm{DL}
+Z_{n,m,\gamma}^\mathrm{DL},
$$

where $t_{m,\gamma}=(m+\gamma M)T_O$ and

$$
H_{n,m,\gamma}^\mathrm{DL}
=\sum_{l=1}^{L_\mathrm{DL}}
\alpha_l^\mathrm{DL}(t_{m,\gamma})
e^{j2\pi\left[
(f_{D,l}^\mathrm{DL}+\Delta\bar f_{c,\gamma}^\mathrm{DL})
t_{m,\gamma}
-\kappa_n\Delta f
(\tau_{l,\mathrm{prop}}(t_{m,\gamma})
+\tau_\mathrm{DL}^\mathrm{RF}
-\tau_d^\mathrm{UE}(t_{m,\gamma}))
\right]}.
$$

$\Delta\bar f_{c,\gamma}^\mathrm{DL}$ is the residual frequency offset after current compensation, while $\tau_d^\mathrm{UE}(t)$ is the time-varying offset of the UE's current demodulation window relative to the downlink transmitter frame boundary. See the [Signal Model](/docs/signal-processing/signal-model/#bidirectional-channel-delay-components) for the definitions of propagation delay, downlink RF group delay, and TO.

## Channel References, Residual CFO/SFO, and Intra-Frame Reconstruction

The full-band ZC gives

$$
\hat H_{n,m_\mathrm{sync},\gamma}^\mathrm{LS}
=\frac{Y_{n,m_\mathrm{sync},\gamma}^\mathrm{DL}}
{z_n^\mathrm{DL}}.
$$

Delay-support limiting and Wiener smoothing produce a lower-noise channel anchor. The dominant peak relative to $N_\mathrm{lag}$ also updates integer downlink timing; communication moves the frame origin only when the accumulated drift approaches the threshold.

For adjacent active downlink symbols that contain the same known pilots, define

$$
\bar R_\gamma^\mathrm{DL}[n]
=\frac{1}{|\mathcal A_\mathrm{DL}|}
\sum_{m\in\mathcal A_\mathrm{DL}}
(Y_{n,m,\gamma}^\mathrm{DL})^*
Y_{n,m+1,\gamma}^\mathrm{DL},
\qquad n\in\mathcal P.
$$

$\mathcal A_\mathrm{DL}$ contains only pairs wholly inside the active downlink region. After phase unwrapping,

$$
\varphi_\gamma^\mathrm{DL}[n]
=\arg\bar R_\gamma^\mathrm{DL}[n]
\approx2\pi\left(
f_{o,\gamma}^\mathrm{DL}T_O
-\kappa_n\Delta fN_s\Delta T_{s,\gamma}^\mathrm{DL}
\right).
$$

A fit weighted by $|\bar R_\gamma^\mathrm{DL}[n]|^2$ gives

$$
(\hat a,\hat b)
=\arg\min_{a,b}\sum_{n\in\mathcal P}
|\bar R_\gamma^\mathrm{DL}[n]|^2
\left|
\operatorname{unwrap}(\varphi_\gamma^\mathrm{DL}[n])-a-b\kappa_n
\right|^2,
$$

$$
\hat f_{o,\gamma}^\mathrm{DL}
=\frac{\hat a}{2\pi T_O},
\qquad
\Delta\hat T_{s,\gamma}^\mathrm{DL}
=-\frac{\hat b}{2\pi\Delta fN_s}.
$$

The common phase term estimates residual CFO plus dominant-path Doppler, while the evolving subcarrier slope estimates SFO. Both compensate the intra-frame channel phase.

Optional mid-frame full-band references provide more anchors $\hat H_{n,m_a,\gamma}$. Between adjacent anchors $m_a<m<m_b$,

$$
\hat H_{n,m,\gamma}^{\mathrm{base}}
=(1-\xi_m)\hat H_{n,m_a,\gamma}
+\xi_m\hat H_{n,m_b,\gamma},
\qquad
\xi_m=\frac{m-m_a}{m_b-m_a}.
$$

The residual CFO/SFO phase from the pilots is then applied at each symbol time. With no additional anchors,

$$
\hat H_{n,m,\gamma}^\mathrm{DL}
=\hat H_{n,m_\mathrm{sync},\gamma}^\mathrm{DL}
e^{j2\pi(m-m_\mathrm{sync})
(\hat f_{o,\gamma}^\mathrm{DL}T_O
-\kappa_n\Delta fN_s\Delta\hat T_{s,\gamma}^\mathrm{DL})}.
$$

The uplink uses the same residual-estimation and compensation form on its own references and observations.

## ZF and MMSE Equalization

The zero-forcing coefficient is

$$
G_{n,m}^{\mathrm{ZF}}
=\frac{(\hat H_{n,m}^\mathrm{DL})^*}
{\max(|\hat H_{n,m}^\mathrm{DL}|^2,\epsilon)},
$$

while the regularized MMSE coefficient is

$$
G_{n,m}^{\mathrm{MMSE}}
=\frac{(\hat H_{n,m}^\mathrm{DL})^*}
{|\hat H_{n,m}^\mathrm{DL}|^2+\hat\sigma_Z^2/E_s}.
$$

ZF directly inverts the estimated channel but can amplify noise in deep fades; MMSE regularization limits this noise enhancement. For data resources,

$$
\hat d_{n,m,\gamma}^\mathrm{DL}
=G_{n,m}Y_{n,m,\gamma}^\mathrm{DL}.
$$

Equalized pilot errors estimate the effective noise variance:

$$
\hat\sigma_\mathrm{eq}^2
=\frac{1}{|\Omega_\mathrm{ref}^\mathrm{DL}|}
\sum_{(n,m)\in\Omega_\mathrm{ref}^\mathrm{DL}}
|\hat p_{n,m}^\mathrm{DL}-p_{n,m}^\mathrm{DL}|^2.
$$

## Soft Information and LDPC

`modulation.scheme` selects BPSK, QPSK, 8PSK, 16QAM, 32QAM, or 64QAM; QPSK is the default. Packet markers and headers always use QPSK. The receiver parses the header first, then soft-demaps its payload with the selected constellation. Average symbol energy is normalized to one; 32QAM uses an 8×4 rectangular Gray constellation.

To use NR base graph 2 (BG2) for uplink and downlink payloads, set the following fields in both the BS and UE YAML files. Keep the other fields in each section and restart both endpoints.

```yaml
modulation:
  scheme: QPSK
ldpc:
  code_mode: nr_bg2
  code_rate: "1/2"
  outer_code: none
```

This mode uses a lifting size of 64 and carries 64 bytes per block. The transmitter pads a partial last block with zeros. After rate matching and bit interleaving, each block maps 1,024 coded bits to 512 QPSK payload symbols. The receiver uses the packet header length to recover the original data.

Uplink and downlink support `ldpc.code_mode: long`. Each long mother word has 16,200 bits. Set `ldpc.long_info_bits` to 13,320 or 14,400. The final word omits known-zero information bits and transmits all parity bits, so the effective rate depends on packet size. Small packets pay the full parity overhead.

Optional outer coding appends CRC-24/OPENPGP and then shortened BCH to segments of up to 2,000 payload bytes. `bch2_crc24` adds 7 bytes per segment and `bch4_crc24` adds 10. After LDPC decoding the receiver corrects BCH errors, verifies CRC and drops the entire datagram if any segment fails. A 1,316-byte short-code packet has 7 padding bytes available for `bch2_crc24`.

In short mode, `ldpc.code_rate` selects the payload rate: `1/2` (default), `2/3`, or `3/4`. Set the same value in BS and UE, then restart both backends. The setting applies to both link directions and can be combined with any supported payload modulation. Packet markers, BCH mini-headers, and frame identifiers retain their existing QPSK format.

| Payload rate | Information bits per block | Transmitted coded bits per block |
| --- | ---: | ---: |
| `1/2` | 504 | 1008 |
| `2/3` | 504 | 756 |
| `3/4` | 504 | 672 |

These are transmission rates derived from the existing LDPC(1008,504) mother code. Rates `2/3` and `3/4` puncture 252 and 336 bits respectively. Higher rates use fewer payload symbols but leave less error-correction margin. They do not reduce the mother-code decoder's work per information block in proportion to the transmitted length. The rates exclude control overhead, packet padding, and padding to a complete constellation symbol.

Each rate-matched block is mapped separately to whole payload symbols. Any trailing padding bits are discarded after demapping. Before LDPC decoding, the receiver inserts zero LLRs at punctured positions.

For equalized symbol $\hat d$, the max-log LLR of bit $i$ is

$$
L_i(\hat d)
\approx
\frac{
\min\limits_{a\in\mathcal A_i^{(1)}}|\hat d-a|^2
-\min\limits_{a\in\mathcal A_i^{(0)}}|\hat d-a|^2
}{\hat\sigma_\mathrm{eq}^2},
$$

where $\mathcal A_i^{(b)}$ is the subset of the selected constellation whose $i$th label bit equals $b$. Keeping LLR magnitude gives the LDPC decoder reliability information that hard decisions discard.

The transmit order is LDPC encoding, scrambling, interleaving, rate matching, and constellation mapping. The UE reverses this order with rate recovery, soft deinterleaving, soft descrambling, and LDPC decoding. The resulting $\hat H_{n,m,\gamma}^\mathrm{DL}$ and symbol decisions also feed [bistatic sensing](/docs/signal-processing/bistatic-sensing/).

### CPU LDPC decoding parameters and throughput benchmark

CPU decoder settings under `ldpc` in `BS.yaml` (uplink receiver) or `UE.yaml` (downlink receiver) can be tuned independently without changing the transmitter's code matrix or frame geometry (also editable under **LDPC decode** in [OpenISAC Studio](/docs/tools-workflows/web-config-console/)):

```yaml
ldpc:
  decoder_iterations: 12
  nms_normalization_factor: 0.75
  fixed_point: false
```

- `decoder_iterations`: positive maximum iteration count, default `12`. Syndrome early stopping remains enabled, so actual iterations may finish below the cap; higher limits can improve weak-signal decoding while increasing computation.
- `nms_normalization_factor`: finite NMS normalization factor in `(0, 1]`, default `0.75`. Q16 fixed-point mode supports multiples of `0.125` (`0.125`, `0.25`, `0.375`, `0.5`, `0.625`, `0.75`, `0.875`, and `1.0`). Evaluate NMS choices with BER/FER or full-payload integrity checks.
- `fixed_point`: set `true` to use the int16/Q16 layered-NMS CPU decoder, with `fixed_point_scale` specifying the LLR scale applied before int16 saturation (default `16`, powers of two recommended).

Restart BS or UE after saving YAML changes. Both Studio saves and backend YAML loading validate the iteration count and NMS normalization factor and report explicit errors for unsupported values.

To measure single-core CPU decoder throughput on your host across iteration counts, NMS factors, and fixed-point modes, build `LDPCFixedBench` from the repository root and run it from `build/` (this example pins an idle core to compare 6 iterations / factor 1.0 against the default 12 iterations / factor 0.75):

```bash
cmake --build build --target LDPCFixedBench -j4
cd build
taskset -c 5 ./LDPCFixedBench 32768 32 4 6 1.0 2 7
taskset -c 5 ./LDPCFixedBench 32768 32 4 12 0.75 2 7
```

Adjust the pinned CPU index for your host so it does not share a physical core with an active real-time worker. Optional positional arguments are `frames`, `q16_scale`, `q8_scale`, `iterations`, `nms`, `timing_esn0_db`, and `reps`, defaulting to `8192 64 4 12 0.75 2 5`. `frames` must be a positive multiple of 64. Replace `timing_esn0_db` (`2`) with `-0.5` to compare weak-signal load. The benchmark does not modify any runtime YAML.

The benchmark uses a fixed random seed, BPSK over AWGN, and the same `(1008, 504)` parity-check matrix to compare float32 and Q16 NMS. It evaluates BER/FER separately, then reports median information-bit throughput (Mbps) across repeated passes with syndrome early stopping enabled. Here $E_s/N_0$ is the energy per coded BPSK bit; for this rate-1/2 code, $E_b/N_0$ is `3.01 dB` higher, and coded-bit throughput is twice the information-bit rate. Q16 `dec+quant_Mbps` adds separately timed quantization to decoding and is not an end-to-end receiver measurement; the Q8 path uses MS without the NMS factor. Results measure a single CPU decoder core and exclude OFDM processing, SDR I/O, and UDP goodput.
