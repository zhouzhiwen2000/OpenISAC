---
title: Multichannel Monostatic Sensing
description: BS-side multichannel modulation removal, clutter suppression, range–Doppler–angle, and micro-Doppler processing.
---

The BS illuminates the scene with its known downlink OFDM waveform and receives echoes through $R$ synchronized sensing channels. Keeping their relative complex phases allows the system to estimate angle under the ULA model in addition to range and Doppler.

See the [Sensing Viewer Guide](/docs/tools-workflows/sensing-viewers/) for monostatic interface screenshots, controls, and experiment workflows.

## 1. Multichannel Time-Frequency Grid

Define the received vector on resource $(n,m,\gamma)$ as

$$
\boldsymbol Y_{n,m,\gamma}^\mathrm{sens}
=
\begin{bmatrix}
Y_{n,m,\gamma}^{(0)}&\cdots&Y_{n,m,\gamma}^{(R-1)}
\end{bmatrix}^{T}.
$$

When the maximum echo delay fits inside the cyclic prefix and intra-symbol Doppler is much smaller than $\Delta f$,

$$
\boldsymbol Y_{n,m,\gamma}^\mathrm{sens}
=b_{n,m,\gamma}^\mathrm{DL}
\sum_{p=1}^{P+C}
\beta_p\boldsymbol a(\theta_p)
e^{j2\pi\left(f_{D,s,p}t_{m,\gamma}
-\kappa_n\Delta f\tau_{s,p}^\mathrm{link}\right)}
+\boldsymbol Z_{n,m,\gamma},
$$

where $t_{m,\gamma}=(\gamma M+m)T_O$ and $\tau_{s,p}^\mathrm{link}=\tau_{s,p}^\mathrm{prop}+\tau_\mathrm{sens}^\mathrm{RF}$. Since $b_{n,m,\gamma}^\mathrm{DL}$ is known, modulation is removed element-wise:

$$
\boldsymbol F_{n,m,\gamma}
=\frac{\boldsymbol Y_{n,m,\gamma}^\mathrm{sens}}
{b_{n,m,\gamma}^\mathrm{DL}}
=\sum_{p=1}^{P+C}
\beta_p\boldsymbol a(\theta_p)
e^{j2\pi\left(f_{D,s,p}t_{m,\gamma}
-\kappa_n\Delta f\tau_{s,p}^\mathrm{link}\right)}
+\tilde{\boldsymbol Z}_{n,m,\gamma}.
$$

Retaining every channel forms the tensor, where $M_\mathrm{sens}$ is the sensing-symbol count per frame:

$$
\mathcal F_\gamma
\in\mathbb C^{N\times M_\mathrm{sens}\times R}.
$$

## 2. Array-Channel Calibration

Let fixed relative complex gains be

$$
\boldsymbol C=\operatorname{diag}(g_0,g_1,\ldots,g_{R-1}).
$$

The calibrated vector is

$$
\boldsymbol F_{n,m,\gamma}^{\mathrm{cal}}
=\boldsymbol C^{-1}\boldsymbol F_{n,m,\gamma}.
$$

Range and Doppler can be processed per channel, but angle estimation must use calibrated inter-channel phase. A common complex gain changes only total amplitude and phase; relative channel-phase error directly biases angle.

## 3. Slow Time and Clutter Suppression

Select uniformly spaced sensing symbols from continuous frames:

$$
\boldsymbol F[n,q]
=\boldsymbol F_{n,m_q,\gamma_q}^{\mathrm{cal}},
\qquad
t_q=qT_\mathrm{slow}.
$$

With one sample every $M_D$ OFDM symbols, $T_\mathrm{slow}=M_DT_O$. TDD uses only active downlink resources. A conventional Doppler FFT requires uniform samples; a nonuniform selection must use the actual $t_q$.

Static and near-static reflections concentrate near zero Doppler. Apply a high-pass MTI filter along $q$ for each subcarrier and array channel:

$$
\tilde{\boldsymbol F}[n,q]
=\frac{1}{a_0}
\left(
\sum_{i=0}^{I}b_i\boldsymbol F[n,q-i]
-\sum_{j=1}^{J}a_j\tilde{\boldsymbol F}[n,q-j]
\right).
$$

$\{b_i\}$ and $\{a_j\}$ are the feedforward and feedback coefficients. The filter creates a stopband around zero Doppler, suppressing fixed leakage and static clutter while retaining motion outside the notch. Near-stationary targets require a narrower notch or the unfiltered tensor.

## 4. Range–Doppler Processing

Split the slow-time stream into coherent intervals of $M_s$ samples. Let $N_\mathrm{Per}$ and $M_\mathrm{Per}$ be the delay-IFFT and Doppler-FFT lengths. With two-dimensional window $w[n,q]$, the array vector in each range–Doppler cell is

$$
\boldsymbol z_\gamma[k_\tau,k_f]
=\sum_{q=0}^{M_s-1}\sum_{n=0}^{N-1}
\tilde{\boldsymbol F}_\gamma[n,q]w[n,q]
e^{j2\pi\kappa_n k_\tau/N_\mathrm{Per}}
e^{-j2\pi qk_f/M_\mathrm{Per}}.
$$

Angle-independent array power is

$$
P_\mathrm{RD}[k_\tau,k_f]
=\frac{1}{NM_s}
\left\|\boldsymbol z_\gamma[k_\tau,k_f]\right\|_2^2.
$$

With signed, FFT-shifted Doppler index $k_f$,

$$
\hat\tau^\mathrm{link}=\frac{\hat k_\tau}{N_\mathrm{Per}\Delta f},
\qquad
\hat f_D=\frac{\hat k_f}{M_\mathrm{Per}T_\mathrm{slow}},
$$

$$
\hat\tau^\mathrm{prop}
=\hat\tau^\mathrm{link}-\tau_\mathrm{sens}^\mathrm{RF},
\qquad
\hat r=\frac{c\hat\tau^\mathrm{prop}}{2},
\qquad
\hat v=\frac{c\hat f_D}{2f_c}.
$$

Zero padding increases display sampling density, but fundamental range resolution remains set by $B$ and Doppler resolution by coherent duration $M_sT_\mathrm{slow}$.

## Resolution and Unambiguous Ranges

With contiguous bandwidth $B=N\Delta f$, delay resolution is $\Delta\tau=1/B$, giving monostatic range resolution

$$
\Delta r_\mathrm{mono}=\frac{c}{2B}.
$$

Uniform subcarrier sampling has circular delay-ambiguity period $1/\Delta f$, corresponding to monostatic range period $c/(2\Delta f)$; the interference-free echo delay should still remain within $T_\mathrm{CP}$. For slow-time interval $T_\mathrm{slow}$ and coherent length $M_s$,

$$
\Delta f_D=\frac{1}{M_sT_\mathrm{slow}},
\qquad
|f_D|<\frac{1}{2T_\mathrm{slow}}.
$$

The velocity resolution is $c\Delta f_D/(2f_c)$. Zero padding increases display sampling density but does not change these fundamental resolution or ambiguity limits.

## 5. ULA Angle Processing

Scan the ULA steering vector at a fixed $(k_\tau,k_f)$ cell:

$$
P_\mathrm{RDA}[k_\tau,k_f,\theta]
=\frac{
\left|\boldsymbol a^H(\theta)
\boldsymbol z_\gamma[k_\tau,k_f]\right|^2
}{R^2NM_s},
$$

$$
\hat\theta
=\arg\max_\theta P_\mathrm{RDA}[k_\tau,k_f,\theta].
$$

For one dominant target, calibrated array phase follows

$$
\angle z_r\approx\phi_0+r\mu,
\qquad
\mu=\frac{2\pi d_a}{\lambda}\sin\theta.
$$

After phase unwrapping and slope fitting,

$$
\hat\theta
=\arcsin\!\left(\frac{\lambda\hat\mu}{2\pi d_a}\right).
$$

$d_a\le\lambda/2$ prevents visible-region spatial aliasing. If several targets share a range–Doppler cell, one phase slope no longer represents one angle; beam scanning, a spatial FFT, or a higher-resolution array estimator is then required.

## 6. Multichannel Micro-Doppler

First transform subcarriers to per-channel range–slow-time data:

$$
\boldsymbol r[k_\tau,q]
=\frac{1}{N}\sum_{n=0}^{N-1}
\tilde{\boldsymbol F}[n,q]e^{j2\pi nk_\tau/N}.
$$

At target range cell $k_\tau^\star$, either combine channel powers or beamform toward $\theta_0$:

$$
r_{\theta_0}[q]
=\frac{1}{R}\boldsymbol a^H(\theta_0)
\boldsymbol r[k_\tau^\star,q].
$$

The short-time Fourier transform is

$$
G[u,k_f]
=\sum_{\ell=0}^{M_w-1}
r_{\theta_0}[uM_H+\ell]
w_\mathrm{md}[\ell]
e^{-j2\pi k_f\ell/M_\mathrm{md}}.
$$

$|G[u,k_f]|^2$ shows fine motion over time. Beamforming before the STFT can suppress other directions that occupy the same range cell.

## 7. Independent micro-Doppler acquisition and multipoint IQ recording

Select a display channel in the monostatic viewer. Expand **Micro-Doppler** and choose **rolling** or **burst** under **Mode**. Use **Connection → Capture connection** to change the capture host and base port. A blank host follows the main connection. By default, channel $k$ listens on localhost at port $19640+2k$ and the following port. Forward both TCP ports over SSH for remote access. Independent micro-Doppler (DD) and IQ recording both default to off. Select points under **IQ Recording** in the web editor or merge these settings into `BS.yaml`. Use **IQ Recorder** in the viewer for live changes. Click **Trigger IQ recording** to record 500 ms of RD receive symbols and DD gates before and after filtering together.

```yaml
sensing:
  output_mode: dense
  capture_bind: 127.0.0.1
  capture_port: 19640
  dd:
    enabled: true
    mode: rolling
    accelerator: auto
    frontend_output: range_gate
    range_gate: {bin: 8, bin_count: 3}
    mti: {enabled: true, domain: range_gate, cutoff_hz: 30}
    burst: {symbol_stride: 2, capture_duration_ms: 500, period_ms: 2000, trigger: auto}
    rolling: {symbol_stride: 4, history_duration_ms: 3000, refresh_interval_ms: 50}

iq_recording:
  enabled: true
  mode: triggered
  duration_ms: 500
  rd_rx: true
  dd_gate: true
  dd_mti: true
```

DD uses its own symbol stride. The default `burst` mode captures 500 ms every 2 seconds and refreshes once per complete spectrogram. The `single` trigger captures once. The `external` trigger waits for **Trigger burst** or a control command. The `rolling` mode continuously updates the last 3 seconds. The `stft` defaults for `window_length`, `hop_length`, and `fft_size` are 256, 8, and 1024 for bursts and 128, 8, and 512 for rolling. MTI operates on complex range gates by default and also supports `csi`.

`sensing.dd.range_window` selects the subcarrier window before the range transform. `sensing.dd.stft_window` selects the slow-time window for each STFT segment. Both default to `hamming` and accept `hann`, `blackman` or `rectangular` (off). The processor compensates for coherent gain using the sum of each window’s coefficients.

Both `sensing.dd.track_strongest` and `sensing.dd.cancel_center` default to false. For tracking, keep the viewer connected and display the desired channel. The viewer maps the RD peak delay to the micro-Doppler gate. The BS holds the last reference after disconnect. During continuous rolling acquisition, a gate change preserves previous columns. New columns append after the first full window at the new gate. The time axis counts displayed hops with no blank columns. In burst mode, tracking changes the gate at the next burst.

For center Doppler compensation, keep the viewer connected and the target within the visible RD span. The reference is the strongest peak at the selected delay or the tracked peak when tracking is enabled. Optional MTI suppresses near-zero clutter at the original frequencies. Each STFT window then shifts by the negative reference frequency, preserving the main peak amplitude. Gate IQ recordings retain the original frequencies.

Use **BS compute** to select the processing device. With the default `accelerator: auto`, a GPU BS uses the GPU for DD FFTs and channel estimation and falls back to the CPU if initialization fails. Select `cpu` to run on the host or `gpu` to require a GPU BS. When system response calibration is active, DD applies the calibration for the selected channel.

With `sensing.backend_processing_enabled: false`, **Frontend input** selects the data sent to Python or an external processor.

- `frontend_output: range_gate` sends only the selected gates’ complex IQ by default. The frontend applies range-gate MTI. With CSI-domain MTI, the BS filters before gate selection and sets `gate_filtered` in the header so the frontend can proceed directly to the STFT.
- `frontend_output: csi` sends the full CSI before MTI. The frontend performs the range transform, gate selection, MTI and STFT.

At 50 MS/s with a 1024-point FFT, 128-sample CP and DD stride 2, the slow-time interval is 46.08 μs. At 8 bytes per complex sample, the continuous payload is about 177.8 MB/s for full CSI or 0.52 MB/s for three gates. In backend mode the BS sends spectra directly.

With MTI enabled, the filter runs continuously between bursts and while waiting for a trigger. Each burst starts a new STFT window. The first spectrum follows filter warm-up and one full capture. Subsequent automatic captures start one period apart, or back to back when the period is shorter than the capture duration. Editing the STFT grid or burst timing preserves filter state.

When the frontend applies MTI, it receives IQ throughout the waiting interval. It uses these samples only for filtering. A viewer that joins late or misses IQ warms up locally before displaying the next complete burst. Use range-gated IQ to limit network traffic.

When a rolling selection moves along a continuous timeline, overlapping bins retain their filter state and new bins warm up. Changing the stride or filter settings or encountering a gap resets the filter. The viewer retains the last image until a new spectrum is ready.

| RD | DD | Data |
| --- | --- | --- |
| `rd_rx` | `dd_rx` | Receive symbols after CP removal |
| — | `dd_tx` | Frequency-domain TX reference before the IFFT |
| `rd_csi` | `dd_csi` | Channel estimates before MTI |
| `rd_range` | `dd_range` | Range transform output, before filtering for DD |
| `rd_mti` | `dd_mti` | RD channel estimates or DD range gate IQ after MTI. **Range gate IQ after MTI** records all selected delay bins before Doppler compensation and STFT. Enable micro-Doppler acquisition and MTI |
| `rd_map` | `dd_gate` | Complex RD matrix or unfiltered DD gates |

Select **Micro-Doppler → RX after CP removal (every symbol)** for `dd_rx`. This tap saves every CP-free receive symbol in the recording window with stride 1, independently of micro-Doppler acquisition, stride, Burst pauses and MTI warm-up. The `rd_rx` tap follows the RD stride. DD processing taps follow micro-Doppler acquisition. The `dd_csi`, `dd_range` and `dd_gate` taps retain warm-up samples. The `dd_mti` tap starts after warm-up.

Select **Micro-Doppler → TX Reference (frequency domain, every symbol)** or set `iq_recording.dd_tx: true` (off by default). Each row contains `fft_size` complex64 bins with DC at index 0. Stride is 1 even between bursts. Record TX alone or select `dd_rx` as well for matching segment boundaries. Align rows by `first_symbol` and divide the FFT of each RX row by the TX row on nonzero TX bins to estimate the channel before calibration. Recording both doubles the raw IQ data rate.

On Linux, single and triggered `dd_rx` and `dd_tx` recordings are buffered in RAM. A separate thread writes to disk when the buffer fills or the interval ends. Each channel can use up to 4 GiB or its equal share of one quarter of free memory at writer startup, whichever is smaller. Wait for **Writing** to change to **Complete** before copying the file. Check **Drops** and the `gap_symbols` field in each YAML sidecar when aligning segments.

Use `continuous` for uninterrupted recording, `single` for one interval on enable, `triggered` for manual triggering, or `periodic` for intervals every `period_ms` (default 2000 ms). The last three modes use `duration_ms`. Only active processing stages produce data. Use overlapping acquisition and recording windows for processed DD taps. Run the corresponding transforms on the BS to record RD range profiles or maps.

Select recording channels on the same BS under **IQ Recorder → Recording channels**. CH1 corresponds to logical channel 0 and CH2 to logical channel 1. Select points, match the mode, duration and period, and enable recording. For manual capture choose `triggered`. Click **Trigger IQ recording** for one channel or **Trigger selected channels together** for several. Processed micro-Doppler taps use each channel’s own acquisition settings.

In **Synchronized IQ trigger**, leave **Start symbol** blank to round up to a frame boundary at least 50 ms and two frames beyond the latest frame in the group. Alternatively, enter a future absolute symbol index divisible by the number of symbols per frame. Click **Start IQ group** and check the **Start** value for each channel.

Starting a group ends any existing recording windows on the selected channels, leaving a gap until the scheduled start. For automation, send `{"action":"start_iq_group","channels":[0,1,2,3]}` once to any member’s control port. Add `"symbol":102000` to specify the start. Check the reply for `iq_trigger_symbol` or `rejected`. Each file records the shared window start in `trigger_symbol` and the first available sample or complete map in `first_symbol`. Strides, Burst pauses and dropped frames can shift the first available sample. Use `first_symbol` and `stride` to pair samples across taps.

The BS writes a row-major `.c64` file per point and channel under `capture/` in its working directory. Read with NumPy `complex64` and reshape using `width` from the matching `.c64.yaml`. Settings changes and time discontinuities split files. Align segments with `first_symbol`, `stride`, and `gap_symbols`. The first symbol determines which recording window contains a complete RD map.
