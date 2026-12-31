---
title: OpenISAC Studio
description: Configure BS and UE, assign threads to CPUs, apply and restore host settings, and compare runtime measurements.
---

Start Studio on the Linux computer running BS or UE. Each instance manages the programs, configuration files and hardware on that computer. If BS and UE run on separate hosts, start an instance on each.

## Start locally

Run these commands as a regular user from the repository root. The project includes the compiled web assets.

```bash
python3 -m pip install -r requirements.txt
python3 scripts/config_web_editor.py
```

Studio reads and writes `build/BS.yaml` and `build/UE.yaml` in the repository and starts programs with `build/` as their working directory. Use `--program-dir` if the executables are installed separately. Use `--build-dir` to change the configuration and working directory.

Open [Studio on this host](http://127.0.0.1:8765/). The first visit uses the browser language and system theme. Use the upper-right controls to change either preference.

## Configure a signal path

1. Select **BS** or **UE** and the compute backend. Choose a template to load it into the current draft. Switching sides keeps both drafts. **Reload** reads the selected side from disk.
2. Click a node to edit its YAML values under **Startup defaults**. Use **CPU & logs** to assign logical CPUs and set log levels. Select inherit to use the parent level. Changes to shared threads and loggers appear in every related module. Blue lines carry data, green lines carry references, and orange lines show timing and eRTM. Faded nodes with dashed outlines show why they are inactive. Scroll to zoom, drag the background to pan, or double-click a node to focus. Search across modules by YAML key.
3. Open **Resource map** to draw payload and sensing pilot regions in `data_resource_blocks`. Open **Sensing map** to edit `sensing.mask_blocks` for compact output. Rectangle boundaries snap to the resource element (RE) grid. Apply the map to BS and UE separately and keep their communication maps aligned.
4. Select **Save YAML** on each side to write `BS.yaml` or `UE.yaml` in the build directory. Changes take effect the next time you start that program.

![UE architecture and parameter editor](/images/studio-ue-en.png)

| Task | Module |
| --- | --- |
| Connect an application | Set the local address and port in **UDP payload in**. Set the destination and pacing in **UDP payload out**. BS sends downlink and receives uplink. UE sends uplink and receives downlink. |
| Inspect signals and control the radio | **ZMQ & control** groups diagnostic streams, sensing outputs and the control port. |
| Configure the radio | **Radio & sampling** sets the backend, sample rate and bandwidth. Use **Radio TX** and **Radio RX** for the local transmit and receive channels, gains and wire formats. |
| Enable duplex operation | In **Duplex & timing**, enable uplink and set the TDD window or FDD uplink carrier, BS timing difference (DUTI) and UE timing advance (TADV). Configure each direction in **ARQ feedback**. |
| Configure sensing | On BS, add or remove channels in **Sensing RX**. Removing all channels disables monostatic sensing. On UE, set `sensing.bi_enabled` in **Channel extraction**. With **Backend RD** off, you can still publish channel data to the viewer. |

### Select devices and channels

1. Switch to UHD or OmniCore SDR in **Radio & sampling**. Select **Radio TX**, **Radio RX** or **Sensing RX** on BS and open **Devices & channels** in the parameter panel. UHD uses `uhd_find_devices`. **Read channels** briefly opens the radio with `uhd_usrp_probe`. OmniCore uses `och find --json`.
2. The module selects its signal path. Click a physical TX or RX port and choose the wire format and receive antenna. On BS, use **＋ Sensing RX** to add channels and set gain, alignment and system delay estimation per channel.
3. On each device card, select **Clock source** for the frequency reference and **Time source** for time synchronization. Channels on the same device share both settings. UE uses one device for TX and RX.
4. Review the device addresses, serial numbers and channels. Studio generates device arguments and OmniCore TX and RX masks. Choose **Update YAML draft**, then **Save YAML**.

If discovery finds no device or cannot read its channels, **Devices & channels** opens **Offline setup**. You can also select **Configure offline**. For UHD, select X310, B210, another Ethernet device or another USB device. Enter the data IP or serial number and select the TX and RX port counts and wire format. Leave the serial blank to select a single B210 or OmniCore device automatically at startup. For multiple BS devices, choose **Add device** and enter a unique address or serial number for each. After connecting the hardware, choose **Discover** to verify the ports.

### Configure eRTM

1. Enable uplink on both ends. On BS, set `uplink.bs_fft_advance_samples` under **OFDM demod** from zero to the CP length in samples. On UE, `sync_tracking.sfo_physical_frames` defaults to true.
2. Turn on `uplink.ertm_to_enable` in **eRTM report** on BS and **eRTM offset** on UE. BS sends the uplink channel estimate, frame identity and DUTI for frame M over the LDPC downlink. Reports travel even when the BS receives no UDP payloads.
3. UE pairs the decoded report with the uplink transmit timing at frame M and the local downlink channel estimate at frame N to obtain `TO_UE`. Estimation continues with bistatic sensing off. Hardware synchronization can also use this estimate for clock control.
4. To apply the estimate to bistatic sensing, enable `sensing.bi_enabled` and select `ertm_absolute`. UE tracks the line of sight until a valid estimate arrives. The `sensing.ertm_clock_compensate` switch defaults to true. Set `sensing.los_limit_samples` to a nonnegative threshold in samples or use the default `-1` to disable the LoS guard.

## Assign threads using the topology

In **Hardware**, select a logical CPU to inspect its socket, NUMA node, shared caches, SMT siblings and availability to the probe process. Filter IRQs by interface or PCI address. Compare allowed and effective affinity with the interrupt counts observed during the sample. A question mark marks an unavailable reading.

Select BS or UE and configure the sample path, uplink and sensing channels. Open **System**, choose a method under **CPU isolation**, and select **BS + UE** when both run on the host. Expand **Thread demand** to review physical core counts. Each thread requiring isolation or deep isolation gets one physical core with its online SMT siblings. The reference uses active roles and their isolation requirements, ignoring existing CPU numbers and locks. It excludes the boot core, system reservations and IRQ or DPDK reservations for the active path. It favors physical cores near the preferred device and sharing an L3 cache. When cores are scarce, deep isolation takes priority and the panel shows the shortfall.

Use the references in systemd and GRUB as needed. Preview and apply each separately. Reboot for GRUB changes to take effect. For kernel networking, assign receive and transmit queue IRQs outside the isolated set under **System → Kernel NIC**. Check the live CPU sets and select **Tune with live CPUs →**.

1. In **Tuning**, select one side or **BS + UE**. Enter CPU lists such as `0,2-3` for the OS and, according to the sample path, NIC IRQs or DPDK. Under **BS NUMA preference** or **UE NUMA preference**, select a NIC or GPU by name and PCI address. Automatic assignment favors CPUs on the same NUMA node. This setting only affects CPU placement.
2. Check **systemd CPU sets** and **Available CPUs**. When enabled, Studio assigns BS and UE threads within the effective CPU set of `rt-workload.slice`. When disabled, they inherit Studio’s CPU affinity. If the target CPU set is unknown, Studio displays a notice and uses its own affinity for planning.
3. Choose **Auto assign**. Auxiliary CPUs suit background tasks and regular CPUs suit compute workers. The main thread and real-time processing prefer isolated CPUs. Sample I/O prefers deep isolation. Isolated CPUs require systemd or kernel isolation. Deep isolation requires both and kernel-isolated or offline SMT siblings. IRQ status is shown separately as none, idle, active or unknown. Idle means an IRQ is assigned but no interrupts were observed during sampling. Otherwise equivalent CPUs are ranked by IRQ status and observed interrupt count, preferring unassigned CPUs. Compare each thread’s requirements with its assigned CPU to see unmet conditions. After starting the program, choose **Refresh** to see live scheduling policies and priorities.
4. Select a thread row and click a CPU, or choose a CPU within the row. Manual assignment locks the corresponding slot. Unlock it to let the planner move it again. A dash means unbound. Roles sharing a short array slot move together. Joint RX shares one receiver per device and keeps processing cores per channel.
5. Choose **Use in draft**, then save the YAML on each side. Studio stores tuning preferences in `studio.json` in the build directory.

## Apply and restore system settings

On Linux hosts with systemd, Studio connects to the tuning service at startup. Approve the local administrator prompt if requested during initial setup. When **System** shows **System tuning ready**, you can apply changes. Without authorization you can preview changes. Use `--no-auto-tuning` to skip automatic installation.

- **System → Live settings** shows the current values and lets you adjust CPU frequency policy, real-time budget (µs) and round-robin quantum (ms). **Kernel NIC** provides socket buffer limits (bytes), receive backlog and port settings for the Linux path. **DPDK** provides the hugepage count for UHD DPDK. Select **Preview** to compare current and target values, then **Apply**.
- Select **Refresh** to read the current values again. You can apply successive changes. Select **Restore system defaults** and confirm to return each live setting to its value before Studio first changed it. Restore NIC drivers and GRUB on their respective pages.
- In **Kernel NIC**, select a data port and click logical CPUs on the **IRQ CPUs** map. Dots mark effective CPUs. Filled cells select the CPUs allowed for all receive and transmit queues on that port. **Reserved IRQ CPUs** in CPU assignment only reserves cores for thread planning. Select IRQ CPUs when changing the combined queue count. The executor reads the new IRQ numbers after changing the queues. Management and default route interfaces are protected.
- Enable **systemd CPU sets**, choose a service group and click logical CPUs grouped by physical core. System services use the system CPUs in the reference plan. The reference for `rt-workload.slice` permits all online CPUs while YAML assignments pin critical threads. This switch also selects the slice in Runtime.
- Enable **GRUB Isolation** and choose `isolcpus`, `nohz_full` or `rcu_nocbs`. Dots show the current boot settings, diamonds show the reference generated from the current draft or **BS + UE**, and filled buttons show selected CPUs. Choose **Use reference for selection** or **Use all references** to copy the reference into the draft, or click individual CPUs.
- After preview and application, the GRUB cards show the values written by Studio separately. Restart manually and verify the live values. Restoring GRUB also requires a restart.

## Select a NIC data path

Select UHD in **Radio & sampling** on BS or UE. Open **Tuning → NIC data path** or use the same option under **System**. Check the kernel route to the radio's `addr`, the host port, PCI address, MAC and current driver. This choice affects radio samples. Application UDP and ZMQ continue to use Linux networking.

On BS you can select the shared device, transmitter, uplink receiver or a sensing receiver. Updating an inherited value creates a device override. Select **Use inherited arguments** to return to the parent settings.

![UE selecting UHD DPDK with the current driver, host address and proposed device arguments](/images/studio-nic-en.png)

### Use UHD DPDK

1. Select **UHD DPDK**. Use a DPDK-enabled UHD build and reserve hugepages and dedicated CPUs. Keep management traffic on the original port and preserve any `mgmt_addr` device argument.
2. Keep `mlx5_core` for mlx5 devices. For a NIC that needs VFIO, stop programs using the data port. The port must have no carrier, no IP addresses and a dedicated IOMMU group. Choose **Preview driver change**, verify the PCI address and MAC, then select **Bind VFIO**. Reconnect the data link.
3. Check the host MAC and enter the host IPv4 address and prefix, such as `192.168.10.1/24`. The radio's `addr` must be a different address on that subnet. Select distinct online logical CPUs for the main and polling cores. Enter the mbuf count and a power of two for the ring descriptor count. Select **Preview UHD**, check the port settings and select **Save UHD**.
4. Choose **Update YAML draft** to add `use_dpdk=1`. Close the dialog and choose **Save YAML**. **Studio UHD settings** is enabled by default in **Runtime**. The next launch passes `studio-uhd.conf` through `UHD_CONFIG_FILE`. If the file has not been saved, Studio uses the system UHD configuration.

### Use the Linux network stack

Stop programs using the port and choose **Linux network stack**. If Studio bound the port to VFIO, select its original PCI address and choose **Preview driver change → Restore kernel driver**. Configure the host IP, refresh and verify that the kernel route to `addr` uses the intended port. Select **Update YAML draft** to remove `use_dpdk`, save YAML and restart the program.

## Run and compare

Select **BS** or **UE** and a compute backend in the toolbar. Choose **Start** and confirm the saved YAML file. The toolbar shows the running backend and PID. Switch sides to start or stop each program independently.

Studio also detects BS and UE processes started from a terminal by the same Linux user in the same working directory. Select the matching side and compute backend. The toolbar shows **External** and the PID. You can view status and profile modules in Studio. Use the original terminal to stop the program.

With the program running, select **Channel extraction** or **Backend RD** to check the current symbol stride, frame decimation, MTI, and backend CFAR state. On BS, select **IQ recording** to check each channel and its recording points. For example, **Armed** means the recorder is waiting for a trigger. Changes made in the [sensing viewer](/docs/tools-workflows/sensing-viewers/) leave both the Studio draft and the saved YAML unchanged.

**Systemd CPU sets** is enabled by default in **Runtime**. Studio starts each program in `rt-workload.slice` with the CPUs assigned to **Radio programs** under **System → systemd**. Clear this option if the tuning service is unavailable. After launch, compare each thread's planned core, allowed CPUs, last CPU and scheduling priority. **Stop** sends SIGINT.

Studio samples once per second and keeps five minutes of history. Once the workload is stable, choose a window of 2–300 seconds and select **Save baseline**. After tuning, run the same program and workload for the same duration and select **Compare**. Results are saved to `studio-baseline.json` and `studio-comparison.json` in the build directory.

### View module performance

Select a block in the diagram and check **Profile** below it. You can do this before startup or while the program runs. Studio keeps separate selections for BS and UE and clears them when Studio restarts. The backend stops profiling a module when its last subscriber disconnects.

Each block updates once a second. The left value shows mean host time per call and the right value shows calls per second. Select a block to see how many calls were timed out of the total. Studio counts every call and samples timings at high call rates. **Idle** means no calls occurred in the current interval.

Radio I/O includes time waiting for data or buffers. A block that calls other blocks includes their time. CUDA timings cover host submission and waits.

## Sign in over HTTPS

Prepare a certificate chain matching the host name, a private key and an owner-only file containing the Studio password. Substitute the paths to those files below.

```bash
chmod 600 "$HOME/.config/openisac/password"
python3 scripts/config_web_editor.py --host 0.0.0.0 --port 8765 \
  --cert "$HOME/.config/openisac/server.crt" --key "$HOME/.config/openisac/server.key" \
  --password-file "$HOME/.config/openisac/password"
```

Open `https://hostname:8765/` and enter the password stored in the file. Sessions expire after one hour. **Sign out** ends the session immediately.

## CPU LDPC decoding parameters

The **LDPC decode** section on both BS and UE tabs provides:

- `decoder_iterations`: a positive maximum iteration count, default `12`.
- `nms_normalization_factor`: a finite NMS factor in `(0, 1]`, default `0.75`.
- `fixed_point`: selects Q16 decoding; enabling it reveals `fixed_point_scale`.

The defaults are 12 maximum iterations and a factor of 0.75:

```yaml
ldpc:
  decoder_iterations: 12
  nms_normalization_factor: 0.75
  fixed_point: false
```

Save to `build/UE.yaml` and restart UE to configure downlink CPU decoding, or save to `build/BS.yaml` and restart BS to configure uplink CPU decoding. Receiver settings can be tuned independently while keeping the transmitter's code matrices and frame geometry matched.

Syndrome early stopping remains enabled, so decoding can finish before the maximum count. Increasing the maximum normally increases computation for weak signals. Evaluate NMS settings using BER/FER or full-payload integrity checks; explicit YAML values remain in effect when upgrading. Q16 supports `0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0`. Both Web saves and backend YAML loading validate these settings and report specific errors for unsupported values.

Stopping a backend sends SIGINT so UHD streaming and thread cleanup finish before the next start.

### Measure CPU LDPC throughput

Build the public CPU benchmark and run it from `build/`. For example, pin it to an available CPU and compare a 6-iteration, 1.0-factor baseline with the current defaults:

```bash
cmake --build build --target LDPCFixedBench -j4
cd build
taskset -c 5 ./LDPCFixedBench 32768 32 4 6 1.0 2 7
taskset -c 5 ./LDPCFixedBench 32768 32 4 12 0.75 2 7
```

Choose a CPU that is available on your host and does not share a physical core with an active real-time worker. The optional positional arguments are `frames`, `q16_scale`, `q8_scale`, `iterations`, `nms`, `timing_esn0_db`, and `reps`; defaults are `8192 64 4 12 0.75 2 5`. Frame count must be a positive multiple of 64. Replace the timing value `2` with `-0.5` to compare a weak-signal case. Copy iteration and factor values from the YAML you want to evaluate; the benchmark does not edit runtime YAML.

The benchmark uses a fixed random seed, BPSK AWGN, and the same `(1008,504)` matrix for float32 and Q16 NMS. It checks BER/FER separately, then reports median information-bit Mbps across repeated decoding passes, with syndrome early stopping enabled. Here Es/N0 refers to energy per coded BPSK bit; for this rate-1/2 code, Eb/N0 is 3.01 dB higher. Coded-bit rates are twice the information-bit rates. Q16 `dec+quant_Mbps` is an estimate that adds separately timed quantization to decoding; it is not an end-to-end measurement of the receiver. Q8 uses MS without the NMS factor. These results measure a single CPU decoder and do not include OFDM processing, SDR I/O, or UDP goodput.
