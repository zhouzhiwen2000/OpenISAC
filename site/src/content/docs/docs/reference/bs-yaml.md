---
title: BS YAML Reference
description: BS runtime configuration fields, values, and behavior.
---

## How to use this page

`BS` reads `BS.yaml` from its current working directory at startup. Copy a `config/BS_*.yaml` preset that matches your hardware and scenario, then edit the copy. Configuration is not hot-reloaded; restart the BS after making changes.

The tables follow the top-level YAML structure and use full paths such as `uplink.arq_enabled` to distinguish similarly named fields. A typical value is guidance, not a guaranteed default for every preset. If an optional section is omitted, the parser supplies its default values.

> Keep coupled frame-structure, duplex, frequency, and resource-mapping fields consistent with the UE configuration.

## Parameter tables

### `radio`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `radio.radio_backend` | `string` | `uhd` | Use `uhd` for USRP, `omnisdr` for OmniCore SDR USB, or `sim` for the shared-memory simulator. |
| `radio.timed_burst` | `bool` | `false` | Enable timed TDD bursts on UHD. Requires `uplink.enabled: true` and `uplink.duplex_mode: tdd`. RX stays continuous. |
| `radio.tx_ahead_frames` | `int` / frames | `2` | Submit frames 1–32 periods ahead of local RX progress. The device clock takes over at startup or when RX stalls. |
| `radio.tx_advance_samples` | `int` / samples | `0` | Fixed advance for the local TX chain, from zero to one sample less than a frame. It can exceed the cyclic prefix. |

With `BS_X310_Duplex.yaml` and `UE_X310_Duplex.yaml`, set `timed_burst: true` under `radio` on both hosts and restart. At 50 MS/s, each frame spans 115200 samples (2.304 ms). The BS sends the first 103680 samples and leaves the guard and uplink intervals idle. After changing the fixed advance, check the monostatic direct path and the `DUTI` uplink RX window.

For OmniCore SDR driver installation, port selection and startup, see the [USB radio guide](../../tools-workflows/omnisdr/).

### `simulation`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `simulation.session` | `string` | `oisac_sim` | Shared simulator session namespace used by BS, UE, and `ChannelSimulator`. |
| `simulation.enable_comm_rx` | `bool` | `true` | Simulator produces the communication RX path for UE. |
| `simulation.enable_sensing_rx` | `bool` | `true` | Simulator produces monostatic sensing RX paths. |
| `simulation.enable_uplink` | `bool` | `false` | Simulator routes the UE-to-BS uplink stream. |
| `simulation.pacing_enabled` | `bool` | `true` | Pace simulator output to wall-clock sample time. |
| `simulation.noise_power_dbfs` | `float` / dBFS | `-70` | AWGN power per RX channel; very low values effectively disable noise. |
| `simulation.snr_control_enable` | `bool` | `false` | Scale the clean simulated signal before AWGN to maintain `target_snr_db`. |
| `simulation.target_snr_db` | `float` / dB | `40` | Initial SNR target when SNR control is enabled. |
| `simulation.control_port` | `int` | `10002` | ChannelSimulator ZMQ control port for runtime SNR commands. |
| `simulation.cfo_hz` | `float` / Hz | `0` | Initial BS-to-UE CFO before UE RX correction. The initial UE-to-BS CFO has the opposite sign, is carrier-ratio-scaled in FDD, and its residual then follows UE uplink TX retuning. |
| `simulation.sample_rate_offset_ppm` | `float` / ppm | `0` | UE sample-clock offset relative to the BS clock. |
| `simulation.timing_offset_samples` | `int` / samples | `0` | Constant integer sample delay injected on RX. |
| `simulation.array_spacing_m` | `float` / m | `0.04283` | Physical ULA element spacing; set `<=0` to use `array_spacing_lambda`. |
| `simulation.array_spacing_lambda` | `float` / lambda | `0.5` | Legacy ULA spacing in wavelengths. |
| `simulation.ring_capacity_samples` | `int` / samples | `262144` | Per-stream shared-memory ring capacity. |
| `simulation.steering_override_file` | `string` | `""` | Optional array-manifold matrix file. When empty, the simulator generates a ULA manifold from `angle_deg`. When set, `angle_deg` no longer affects the array response; encode the angle-dependent amplitude and phase directly in the matrix. |
| `simulation.comm_multipath_taps[]` | `object[]` | optional | Communication tapped-delay-line taps with `delay_samples`, `gain_db`, and `phase_deg`. |
| `simulation.targets[]` | `object[]` | optional | Monostatic point scatterers with `range_m`, `velocity_mps`, `gain_db`, and `angle_deg`. |
| `simulation.bistatic_targets[]` | `object[]` | optional | Bistatic/communication point scatterers with the same target fields. |

### `modulation`

| Path | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `modulation.scheme` | `string` | `QPSK` | Payload modulation: `BPSK`, `QPSK`, `8PSK`, `16QAM`, `32QAM`, or `64QAM`. Applies to both downlink and uplink. Match BS and UE settings and restart both backends. |

Add or edit the following in both YAML files:

```yaml
modulation:
  scheme: 16QAM
```

Alternatively, select **Payload modulation** / `scheme` on both the BS and UE pages in `config_web_editor` and save. Stop both backends before changing the files, then restart using your usual launch script. Omitting this section selects QPSK.

All payload constellations use Gray labels and unit average symbol energy. 32QAM uses an **8×4 rectangular constellation**. Synchronization sequences and pilots retain their existing design; packet markers, headers, and frame identities remain QPSK. The two endpoints must agree through configuration; modulation is not negotiated automatically.

The six modes carry 1, 2, 3, 4, 5, and 6 coded bits per payload symbol respectively. Higher orders require better SNR, phase stability, and RF linearity. They increase theoretical payload capacity at a fixed sample rate and resource grid; actual UDP throughput also depends on LDPC processing capacity, frame overhead, and packet loss. See [soft demapping and LDPC](/docs/signal-processing/ue-reception/#soft-information-and-ldpc).

### `rf_sampling`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `rf_sampling.sample_rate` | `float` / Hz | `50000000` | Baseband sample rate. |
| `rf_sampling.bandwidth` | `float` / Hz | `50000000` | Analog bandwidth, usually matching `sample_rate`. |

### `radio_device`

Existing configurations can still use `usrp_device`. If both sections set the same field, `radio_device` takes precedence. The web editor saves device settings under `radio_device`.

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `radio_device.device_args` | `string` | `addr=...` | Shared device arguments for the selected radio backend. |

### `clock_time`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `clock_time.clock_source` | `string` | `external` | Global clock source: `internal`, `external`, or `gpsdo`. |
| `clock_time.time_source` | `string` | `internal` | Global time/PPS source; empty follows `clock_source`. |

Whenever the resolved BS `clock_source` is non-empty, CPU, CUDA, and HIP startup
waits for one observed PPS transition, then arms the TX USRP and every distinct
sensing/uplink RX USRP with `set_time_next_pps(0)`. This includes
`time_source: internal` on a single physical USRP; `time_source` selects the PPS
input but does not disable startup alignment. When the resolved target set
contains multiple distinct USRPs, every target must use `time_source: external`
or `gpsdo` so they share a common PPS epoch; otherwise startup rejects the
configuration before arming any device. Streaming starts only after
every device time counter is observed to reset at the target edge, reports
`time_last_pps=0`, and has a `time_now` value consistent with the other devices.
A missing PPS, unsupported backend, or failed verification aborts startup
instead of falling back to an arbitrary `set_time_now(0)` epoch. For `gpsdo`,
this intentionally replaces any UTC-like device-time epoch with zero. The step
removes the software-time-origin offset; it does not remove the X310 PPS capture
quantization (5 ns at a 200 MHz master clock).

### `ofdm_frame`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `ofdm_frame.fft_size` | `int` | `1024` | OFDM FFT size. |
| `ofdm_frame.cp_length` | `int` / samples | `128` | Cyclic prefix length. |
| `ofdm_frame.sync_pos` | `int` | `1` | Sync symbol index inside each frame. |
| `ofdm_frame.enable_sec_sync_symbol` | `bool` | `false` | Reserve `sync_pos-1` as a duplicate ZC sync symbol. |
| `ofdm_frame.enable_cfo_training_sequence` | `bool` | `false` | Reserve `sync_pos+1` as a repeated CFO training field. |
| `ofdm_frame.cfo_training_period_samples` | `int` / samples | `16` | Repetition period of the CFO training field; must divide `fft_size`. |
| `ofdm_frame.num_symbols` | `int` | `100` | Number of OFDM symbols per frame. |
| `ofdm_frame.sensing_symbol_num` | `int` | `100` | Number of symbols used in sensing processing. |
| `ofdm_frame.zc_root` | `int` | `29` | Zadoff-Chu root for sync/preamble. |
| `ofdm_frame.pilot_positions` | `int[]` | `[571,...]` | Comb-pilot subcarrier indices. |
| `ofdm_frame.midframe_pilot_symbols` | `int[]` | `[]` | Optional in-frame BPSK pilot symbol indices. |
| `ofdm_frame.midframe_pilot_seed` | `int` | `1296453708` | Deterministic mid-frame BPSK pilot seed; must match TX/RX. |

### `cuda`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `cuda.cuda_precision_profile` | `string` | `fp32` | `fp32` preserves the existing path. `mixed_fp16` uses FP16 for bulk OFDM FFT/IFFT storage and arithmetic while retaining FP32 for sensing, channel estimation, tracking, equalization, and sensitive reductions. Unsupported FP16 FFT shapes fall back to FP32. |
| `cuda.cuda_mod_pipeline_slots` | `int` | `3` | CUDA modulation pipeline slots; values below `1` are clamped. |

### `ldpc`

Select matching LDPC and outer-code settings on the BS and UE, then restart both endpoints. This example enables long LDPC with payload correction and integrity checking.

```yaml
ldpc:
  code_mode: long
  long_info_bits: 14400
  outer_code: bch4_crc24
```

Omitted keys select the original short format with no outer code. CPU, CUDA and ROCm endpoints support these combinations in either direction and can interoperate.

See [rate matching and decoding](/docs/signal-processing/ue-reception/#soft-information-and-ldpc) for the rate definitions and tradeoffs.

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `ldpc.code_mode` | `string` | `short` | `short` selects the 1,008-bit mother code. `long` selects the 16,200-bit mother code. `nr_bg2` uses BG2 with Zc=64 and 64 bytes per block. Set both ends to QPSK, rate `1/2` and `outer_code: none`. |
| `ldpc.long_info_bits` | `int` | `14400` | Long information block size. Select `13320` for more parity or `14400` for a higher rate. |
| `ldpc.outer_code` | `string` | `none` | `bch2_crc24` and `bch4_crc24` correct up to 2 or 4 bit errors per outer block and verify CRC-24. A failed check drops the whole packet. |
| `ldpc.code_rate` | `string` | `1/2` | Short-code rate: `1/2`, `2/3`, or `3/4`; match BS and UE and restart both. |
| `ldpc.decoder_iterations` | `int` | `12` | Maximum LDPC iterations, at least 1; syndrome early stopping stays enabled. |
| `ldpc.nms_normalization_factor` | `float` | `0.75` | NMS normalization factor, finite and in `(0, 1]`; Q16 requires multiples of `0.125`. |
| `ldpc.fixed_point` | `bool` | `false` | Use the int16/Q16 layered-NMS CPU decoder instead of float32. With `nr_bg2`, this quantizes the input LLRs. Internal iterations use float32. |
| `ldpc.fixed_point_scale` | `int` | `16` | Power-of-two LLR scale before int16 saturation in fixed-point mode. |

These fields configure CPU decoding on the BS uplink, for both float32 and Q16. GPU decoders also use these settings with long LDPC or an outer code. Omitting them selects 12 iterations and a factor of 0.75; explicit YAML values take precedence. Edit them under **LDPC decode** in [OpenISAC Studio](/docs/tools-workflows/web-config-console/), save, and restart the backend. Q16 supports `0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0`; the LLR scale applies only when `fixed_point: true`. More iterations may improve error correction while increasing computation for weak signals; see [CPU LDPC decoding parameters and throughput benchmark](/docs/signal-processing/ue-reception/#cpu-ldpc-decoding-parameters-and-throughput-benchmark) to benchmark decoder throughput.

### `downlink`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `downlink.center_freq` | `float` / Hz | `2400000000` | BS downlink RF center frequency. |
| `downlink.tx_gain` | `float` / dB | `60` | BS downlink TX gain. |
| `downlink.tx_channel` | `int` | `0` | BS downlink TX channel index. |
| `downlink.tx_device_args` | `string` | `""` | TX-specific device args; empty uses `radio_device.device_args`. |
| `downlink.tx_clock_source` | `string` | `""` | TX clock source override. |
| `downlink.tx_time_source` | `string` | `""` | TX time source override. |
| `downlink.wire_format_tx` | `string` | `sc16` | TX wire format, typically `sc16` or `sc8`. |
| `downlink.tx_circular_buffer_size` | `int` | `32` | Capacity of the modulated-frame queue feeding TX. |
| `downlink.data_packet_buffer_size` | `int` | `256` | Capacity of the encoded-packet buffer. |
| `downlink.arq_enabled` | `bool` | `false` | Enable downlink ARQ on the BS transmitter. |
| `downlink.arq_window_packets` | `int` | `256` | Downlink ARQ outstanding packet window; valid range `1`–`32767`. |
| `downlink.arq_retransmit_timeout_ms` | `int` / ms | `100` | Downlink ARQ retransmission timeout. |
| `downlink.arq_max_retries` | `int` | `5` | Max downlink retransmission retries; `0` means unlimited within the window. |

### `uplink`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `uplink.enabled` | `bool` | `false` | Master switch for the UE-to-BS uplink/duplex path. |
| `uplink.duplex_mode` | `string` | `tdd` | `tdd` uses an uplink symbol window; `fdd` uses `uplink.center_freq` and a full-frame uplink. |
| `uplink.center_freq` | `float` / Hz | `2500000000` | FDD-only uplink carrier. TDD uses the downlink center frequency. |
| `uplink.symbol_start` | `int` | `90` | TDD-only first uplink symbol in the downlink frame. |
| `uplink.symbol_count` | `int` | `10` | TDD-only uplink window length; `0` disables TDD uplink. |
| `uplink.guard_symbols` | `int` | `1` | TDD-only leading guard symbols inside the uplink window. |
| `uplink.bs_dl_ul_timing_diff` | `int` / samples | `50` | BS-side uplink RX window offset relative to the downlink TX frame anchor. |
| `uplink.bs_fft_advance_samples` | `int` / samples | `0` | Advance the BS uplink FFT window into the cyclic prefix by `0` to `ofdm_frame.cp_length` samples, inclusive. The default is `0`. The BS preserves the nominal phase reference, RX frame boundary, and `DUTI`. |
| `uplink.debug_self_channel` | `bool` | `false` | Estimate local TX leakage/self channel from uplink RX windows for `DUTI` debugging. |
| `uplink.ertm_to_enable` | `bool` | `false` | Enable eRTM timing-offset payloads and UE-side TO logs. |
| `uplink.ertm_report_interval_frames` | `int` / frames | `32` | BS eRTM payload/report cadence in downlink TX frames; each report also refreshes the BS PPS anchor. |
| `uplink.rx_gain` | `float` / dB | `0` | BS uplink RX gain. |
| `uplink.rx_channel` | `int` | `0` | BS uplink RX channel index. |
| `uplink.rx_antenna` | `string` | `""` | BS uplink RX antenna port. For UHD, use a port supported by the selected channel, such as `RX2` or `TX/RX`. OmniCore SDR uses `RX`. Leave empty or omit to keep the current device selection. |
| `uplink.rx_wire_format` | `string` | `sc16` | BS uplink RX wire format. |
| `uplink.rx_device_args` | `string` | `""` | Uplink RX device args override. |
| `uplink.rx_clock_source` | `string` | `""` | Uplink RX clock source override. |
| `uplink.rx_time_source` | `string` | `""` | Uplink RX time source override. |
| `uplink.rx_agc_enable` | `bool` | `false` | Enable BS uplink hardware RX AGC. |
| `uplink.rx_agc_low_threshold_db` | `float` / dB | `14` | Increase uplink RX gain below this filtered delay-spectrum peak threshold. |
| `uplink.rx_agc_high_threshold_db` | `float` / dB | `16` | Decrease uplink RX gain above this threshold. |
| `uplink.rx_agc_max_step_db` | `float` / dB | `1` | Maximum uplink RX gain step per AGC update. |
| `uplink.rx_agc_update_frames` | `int` | `4` | Minimum processed-uplink-frame interval between AGC updates. |
| `uplink.equalizer_mode` | `string` | `mmse` | BS uplink equalizer inverse mode: `zf` or `mmse`. |
| `uplink.channel_tracking_mode` | `string` | `pilot_phase` | Uplink per-symbol comb-pilot tracking mode: `disabled` or `pilot_phase`. |
| `uplink.equalizer_mag_floor` | `float` | `1e-6` | Lower bound for `|H|^2` in uplink channel inversion. |
| `uplink.channel_tracking_min_pilot_snr` | `float` | `1e-4` | Minimum comb-pilot residual weight before falling back. |
| `uplink.arq_enabled` | `bool` | `false` | Enable uplink ARQ on the BS receiver. |
| `uplink.arq_ordered_delivery` | `bool` | `false` | Buffer accepted uplink packets for in-order UDP delivery. |
| `uplink.arq_window_packets` | `int` | `256` | Uplink ARQ receive/reorder window; valid range `1`–`32767`. |
| `uplink.arq_feedback_interval_ms` | `int` / ms | `10` | Minimum interval between uplink ARQ ACK feedback packets. |

### `sensing`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `sensing.rx_wire_format` | `string` | `sc16` | Default sensing RX wire format. |
| `sensing.rx_device_args` | `string` | `""` | Default sensing RX args. |
| `sensing.rx_clock_source` | `string` | `""` | Default sensing RX clock source override. |
| `sensing.rx_time_source` | `string` | `""` | Default sensing RX time source override. |
| `sensing.joint_rx` | `bool` | `false` | Share one RX stream across sensing ports on each UHD device. |
| `sensing.rx_channel_count` | `int` | `1` | Number of monostatic sensing RX channels; `0` disables sensing RX. |
| `sensing.rx_channels[]` | `object[]` | see below | Per-channel sensing RX settings. |
| `sensing.range_fft_size` | `int` | `1024` | Range FFT size. |
| `sensing.doppler_fft_size` | `int` | `100` | Doppler FFT size. |
| `sensing.view_range_bins` | `int` | `0` | Backend RD view width; `0` means full `range_fft_size`. |
| `sensing.view_doppler_bins` | `int` | `0` | Backend RD view height; `0` means full `doppler_fft_size`. |
| `sensing.output_mode` | `string` | `dense` | `dense` uses STRD-based full output; `compact_mask` exports selected RE only. |
| `sensing.on_wire_format` | `string` | `complex_float32` | Sensing payload wire format. |
| `sensing.backend_processing_enabled` | `bool` | `false` | Publish backend RD/CFAR/micro-Doppler sidecars when supported. |
| `sensing.enable_mti` | `bool` | `true` | Enable monostatic moving target indication at startup. Set to `false` to retain static returns. |
| `sensing.mti.mode` | `string` | `tunable` | Use `tunable` for live main-spectrum cutoff control or `custom` to load fixed coefficients. |
| `sensing.mti.cutoff_hz` | `float` | `0.0` | One-sided cutoff in Hz for `tunable`, in 0.1 Hz steps. Zero keeps the original response. Positive values must be below half the slow-time sample rate and at most 52428.5 Hz. |
| `sensing.mti.sos` | `list` | — | Required in `custom` mode. Supply 1–8 stable real second-order sections as `[b0, b1, b2, a0, a1, a2]` with nonzero `a0`. |
| `sensing.symbol_stride` | `int` | `20` | Default dense-mode STRD applied at startup. |
| `sensing.capture_bind` | `string` | `0.0.0.0` | Bind address for dense monostatic capture control and data. |
| `sensing.capture_port` | `int` | `19640` | Base control port with two consecutive ports per channel. Set `0` to disable the independent DD service. |
| `sensing.dd.enabled` | `bool` | `false` | Enable independent micro-Doppler acquisition. |
| `sensing.dd.mode` | `string` | `burst` | Refresh after a complete `burst` or update continuously in `rolling` mode. |
| `sensing.dd.accelerator` | `string` | `auto` | Select the DD processing device automatically or specify `cpu` or `gpu`. |
| `sensing.dd.frontend_output` | `string` | `range_gate` | Send full CSI or `range_gate` IQ in frontend mode. |
| `sensing.dd.mti.domain` | `string` | `range_gate` | Filter gate IQ or `csi`. MTI defaults to enabled with a 30 Hz cutoff. |
| `iq_recording.enabled` | `bool` | `false` | Enable complex IQ recording at selected RD and DD points. |
| `sensing.frame_decimation` | `int` | `1` | Process/output one complete sensing frame out of N (`1..1000`), preserving within-frame STRD. Set live with the viewer’s `Frame every N` control. |
| `sensing.paired_frame_queue_size` | `int` | `64` | Per-channel RX/TX frame-pairing queue capacity. |
| `sensing.mask_blocks` | via `resource_preview.mask_blocks` | optional | Runtime sensing mask derived from resource preview. |

### Joint UHD reception

Set `sensing.joint_rx: true` in a multi-channel sensing profile. On each device, use the same device argument string and wire format and assign distinct `usrp_channel` values. At least one device needs two sensing channels. Uplink communication uses a separate stream and needs its own RX port.

The first channel's `rx_cpu_core` runs the shared receiver. All channels in the group share hardware timestamps. Each channel keeps its own antenna, gain, processing core and `alignment` within one frame of the reference in either direction. Each device has its own stream. Cross-device time synchronization and RF phase calibration remain separate tasks.

After overflow, a short read or a timestamp jump, the group skips incomplete windows. The next complete frame keeps its original position on the timeline and starts a fresh coherent processing interval. When the master clock is an integer multiple of the sample rate, the BS checks the recovered samples against the original sampling grid. An aligned stream continues immediately. An off-grid stream restarts on the original frame timeline at least 50 ms ahead, then the BS checks the timestamp again. Three consecutive failed reads also trigger a restart. Each restart affects only the corresponding RX group.

The BS uses the latest complete hardware frame boundary across joint RX groups to schedule continuous downlink and timed TDD. Set `radio.tx_ahead_frames` to the number of frames to submit ahead of RX. Per-channel `alignment` and processing queue delays do not shift the TX grid. At startup the BS reads device time. If RX stalls, the BS advances the last hardware timestamp using elapsed monotonic time and checks the device clock every 100 ms until RX catches up.

After a TX underrun or late command, the BS schedules a new transmission on a future frame boundary. It keeps the joint sensing and uplink receivers running and skips expired TX slots. If TX also fails while RX is stalled, the BS allows RX to catch up until the next 100 ms clock check before rescheduling. With `radio.timed_burst`, the fixed TX advance still applies to each active interval.

### `sensing.rx_channels[]` fields

| Field | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `usrp_channel` | `int` | `1` | USRP RX channel index for this sensing path. |
| `device_args` | `string` | `""` | Per-channel device args override. |
| `clock_source` | `string` | `""` | Per-channel clock source override. |
| `time_source` | `string` | `""` | Per-channel time source override. |
| `wire_format` | `string` | `""` | Per-channel wire-format override. |
| `rx_gain` | `float` / dB | `30` | Per-channel RX gain. |
| `alignment` | `int` / samples | `63` | Per-channel timing alignment offset. |
| `rx_antenna` | `string` | `RX2` | RX antenna port, such as `RX1`, `RX2`, or `TX/RX`. |
| `enable_system_delay_estimation` | `bool` | `false` | Run periodic ZC-based system-delay estimation and disable normal sensing for this channel. |
| `enable_sensing_output` | `bool` | inherits output switch | Per-channel monostatic output switch. |
| `rx_cpu_core` | `int` | `-1` | CPU core for the channel RX loop. |
| `processing_cpu_core` | `int` | `-1` | CPU core for the channel sensing-processing loop. |

### `resource_preview`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `resource_preview.data_resource_blocks[]` | `object[]` | optional | Payload / sensing-pilot RE rectangles. Each item has `kind`, `symbol_start`, `symbol_count`, `subcarrier_start`, and `subcarrier_count`. |
| `resource_preview.mask_blocks[]` | `object[]` | optional | Compact sensing RE rectangles with `symbol_start`, `symbol_count`, `subcarrier_start`, and `subcarrier_count`. |

### `measurement`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `measurement.measurement_enable` | `bool` | `false` | Enable internal PRBS measurement traffic. |
| `measurement.measurement_mode` | `string` | `internal_prbs` | Measurement generator/checker mode. |
| `measurement.measurement_run_id` | `string` | `""` | Run identifier written into measurement CSV summaries. |
| `measurement.measurement_output_dir` | `string` | `""` | Output directory for measurement CSV summaries. |
| `measurement.measurement_payload_bytes` | `int` / bytes | `1024` | Bytes per generated measurement payload. |
| `measurement.measurement_prbs_seed` | `int` | `0x5A` | Base seed for deterministic PRBS payload contents. |
| `measurement.measurement_packets_per_point` | `int` | `1` | Packets sent for one measurement epoch. |
| `measurement.measurement_max_packets_per_frame` | `int` | `1` | Max measurement packets pulled per frame; `0` means unlimited. |

### `network_output`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `network_output.udp_input_ip` | `string` / IPv4 | `0.0.0.0` | BS downlink payload UDP bind IP. |
| `network_output.udp_input_port` | `int` | `50000` | BS downlink payload UDP bind port. |
| `network_output.udp_output_ip` | `string` / IPv4 | `127.0.0.1` | BS decoded uplink UDP destination IP. |
| `network_output.udp_output_port` | `int` | `50003` | BS decoded uplink UDP destination port. |
| `network_output.udp_egress_pacer_enabled` | `bool` | `false` | Enable queued pacing for decoded UDP egress. |
| `network_output.udp_egress_pacer_target_mbps` | `float` / Mbps | `0` | Egress pacer target rate; `0` auto-estimates from enqueue rate. |
| `network_output.udp_egress_pacer_queue_packets` | `int` | `10240` | Egress pacer queue capacity in datagrams. |
| `network_output.udp_egress_pacer_max_delay_ms` | `float` / ms | `0` | Max queued packet age; `0` disables age drops. |
| `network_output.mono_sensing_output_enabled` | `bool` | `true` | Enable monostatic sensing ZMQ output. |
| `network_output.mono_sensing_ip` | `string` / IPv4 | `0.0.0.0` | Monostatic sensing/control ZMQ bind IP. |
| `network_output.mono_sensing_port` | `int` | `8888` | Monostatic sensing PUB port. |
| `network_output.uplink_channel_ip` | `string` / IPv4 | `0.0.0.0` | BS uplink channel-estimate debug PUB IP. |
| `network_output.uplink_channel_port` | `int` | `12358` | BS uplink channel-estimate debug PUB port. |
| `network_output.uplink_pdf_ip` | `string` / IPv4 | `0.0.0.0` | BS uplink delay-spectrum debug PUB IP. |
| `network_output.uplink_pdf_port` | `int` | `12359` | BS uplink delay-spectrum debug PUB port. |
| `network_output.uplink_constellation_ip` | `string` / IPv4 | `0.0.0.0` | BS uplink constellation debug PUB IP. |
| `network_output.uplink_constellation_port` | `int` | `12356` | BS uplink constellation debug PUB port. |
| `network_output.self_channel_ip` | `string` / IPv4 | `0.0.0.0` | BS self-channel debug PUB IP. |
| `network_output.self_channel_port` | `int` | `12360` | BS self-channel debug PUB port. |
| `network_output.self_pdf_ip` | `string` / IPv4 | `0.0.0.0` | BS self-delay-spectrum debug PUB IP. |
| `network_output.self_pdf_port` | `int` | `12361` | BS self-delay-spectrum debug PUB port. |
| `network_output.ertm_debug_ip` | `string` / IPv4 | `0.0.0.0` | eRTM debug PUB IP. |
| `network_output.ertm_debug_port` | `int` | `12362` | eRTM debug PUB port. |
| `network_output.control_port` | `int` | `9999` | ZMQ ROUTER port for runtime control. |

### `cpu_cores`

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `cpu_cores.downlink_cpu_cores` | `int[]` | `[1,2,3,-1]` | BS downlink cores: TX, modulation, LDPC encode, UDP receive. |
| `cpu_cores.uplink_cpu_cores` | `int[]` | `[]` | BS uplink cores: RX ingest, OFDM/LLR processing, LDPC decode + UDP output. |
| `cpu_cores.main_cpu_core` | `int` | `-1` | Main-thread CPU core; `-1` disables binding. |

### `logging`

Profile timing dumps and diagnostic logs are gated by the hierarchical logging filter (not a separate `profiling_modules` key).

| Path | Type/Unit | Typical Value | Description |
| :--- | :--- | :--- | :--- |
| `logging.default_level` | `string` | `warn` | Global verbosity: `off` / `error` / `warn` / `info` / `debug`. |
| `logging.force_error` | `bool` | `true` | Always emit unrecoverable `Error` lines. |
| `logging.timestamps` | `bool` | `false` | Prefix lines with local `HH:MM:SS.uuuuuu`. |
| `logging.modules` | `map` | `{}` | Per-module overrides. **Debug** modules inherit parents (e.g. `mod`, `sensing`, `ertm`). **Performance** modules end with `_profiling` (e.g. `mod_profiling`, `sensing_profiling`) and stay **off** until set explicitly. |

## Sensing frame decimation

If a low STRD overloads sensing processing or the viewer, set `sensing.frame_decimation: 5` to output one complete sensing frame (CPI) out of every five. The default, `1`, keeps all frames. Adjust it live with the viewer’s `Frame every N` input and `Set` button; `every=N` in `Params` shows the value reported by the backend. Live changes do not write YAML; save the startup setting with config_web_editor.

Decimation preserves each retained frame’s symbol spacing, sample count, and unambiguous Doppler interval while reducing the display update rate. Sampling, channel estimation, and MTI continue; omitted frames skip range–Doppler FFTs, detection, and transmission, primarily reducing downstream processing and transport load. All sensing channels use the same frame-selection rule.

The monostatic fast viewer retains rolling micro-Doppler history and zero-fills missing samples using timestamps. Missing echoes are not recovered; gaps may weaken peaks or introduce sidelobes. Use `1` for continuous observations. Communication traffic and RF transmission timing are unaffected. Update the backend and viewer together to the same version.
