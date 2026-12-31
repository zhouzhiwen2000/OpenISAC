---
title: OpenISAC Studio
description: Configure BS and UE signal paths in a browser, plan CPU isolation and thread affinity from host topology, apply or restore host settings, and monitor or compare runtime metrics.
---

OpenISAC Studio is a browser console running on a Linux host that operates BS or UE. Use it to edit signal paths and resource maps, inspect host hardware topology, plan CPU isolation and thread pinning, manage host system and NIC settings, and launch or compare radio processes. Each instance manages its own host; when BS and UE run on separate hosts, start one instance on each.

The top navigation bar provides five workspaces: **Architecture**, **Hardware**, **Tuning**, **System**, and **Runtime**.

## Start locally

Run these commands from the repository root as a regular (non-root) user. Compiled web assets are bundled with the repository.

```bash
python3 -m pip install -r requirements.txt
python3 scripts/config_web_editor.py
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--host <ip>`, `--port <port>` | `127.0.0.1`, `8765` | Listen address and port. Non-loopback bindings require HTTPS login (see [Sign in over HTTPS](#sign-in-over-https)). |
| `--build-dir <dir>` | `build` | Directory used for `BS.yaml`, `UE.yaml`, and program working directory. |
| `--program-dir <dir>` | Same as `--build-dir` | Separate directory for executables when deployed outside the working directory. |
| `--no-auto-tuning` | Off | Skip automatic systemd tuning-service setup at startup. If the local tuning service is already running, Studio still connects and can apply settings. |

Open `http://127.0.0.1:8765/` in a browser to enter the **Architecture** view. First visit follows browser language and system theme; use the upper-right controls to toggle either. Press `Ctrl+C` in the Studio terminal to exit; Studio sends `SIGINT` to any BS or UE processes it launched and waits for clean shutdown.

## Configure a signal path

1. Select **BS** or **UE** and the compute backend (`CPU` or `CUDA`) in the toolbar, and optionally load a `BS_*.yaml` or `UE_*.yaml` preset from the template dropdown. Switching sides preserves both browser drafts; click **Reload** to discard unsaved edits and read the active side from disk.
2. Click a diagram node to edit YAML fields under **Startup defaults**, or switch to **CPU & logs** to pin threads and set log levels (`inherit` follows the parent logger; shared threads and loggers update together). Blue lines carry data, green lines carry references, orange lines show timing and eRTM, and dashed faded nodes state why inactive stages are disabled. Scroll to zoom, drag blank canvas to pan, double-click a node to focus, or search by YAML key across modules.
3. Open **Resource map** to draw `data_resource_blocks` (payload and sensing pilots) or **Sensing map** to draw `sensing.mask_blocks` (compact sensing masks); selections snap to integer resource element (RE) cells. Use **Load from BS** / **Load from UE** to pull a map and **Apply to BS** / **Apply to UE** to write it. Note: **Apply** saves the **entire current configuration draft** for that side, so any other unsaved edits on that side are written to disk as well. Apply communication maps to BS and UE separately and keep them aligned.
4. Select **Save YAML** on each edited side to write `BS.yaml` or `UE.yaml` in the build directory. Changes take effect on the next program launch.

![UE architecture diagram and parameter editor](/images/studio-ue-en.png)

| Task | Modules and settings |
| --- | --- |
| Application payloads | Set listen address and port in **UDP payload in**, and destination, port, and pacing in **UDP payload out**. BS sends downlink and receives uplink; UE uses the opposite directions. |
| Channel coding | Configure code mode, rate, outer code, decoder iterations, NMS factor, and fixed-point options in **LDPC encode** and **LDPC decode**. See [BS YAML Reference](/docs/reference/bs-yaml/#ldpc), [UE YAML Reference](/docs/reference/ue-yaml/#ldpc), and [Downlink Communication](/docs/signal-processing/ue-reception/#soft-information-and-ldpc) for details and benchmarks. |
| Diagnostics and control | **ZMQ & control** groups diagnostic streams, sensing outputs, and the runtime control port. |
| Radio hardware | **Radio & sampling** sets backend, sample rate, and bandwidth; **Radio TX** and **Radio RX** set channels, gains, and wire formats. |
| Duplex operation | In **Duplex & timing**, enable uplink and set the TDD window or FDD uplink carrier, `DUTI`, and `TADV`; configure per-direction retransmission in **ARQ feedback**. |
| Sensing | On BS, add or remove channels in **Sensing RX** (removing all disables monostatic sensing); on UE, set `sensing.bi_enabled` in **Channel extraction**. Turning off **Backend RD** still allows publishing channel data to viewers. |

### Select devices and channels

1. Choose `uhd` or `omnisdr` in **Radio & sampling**. Click **Radio TX**, **Radio RX**, or (on BS) **Sensing RX**, then open **Devices & channels** to discover hardware. UHD uses `uhd_find_devices`, and **Read channels** briefly opens the radio with `uhd_usrp_probe` (stop any active radio program first). OmniCore SDR uses `och find --json`.
2. The active signal path is preselected. Click a TX or RX channel on a device card and pick the wire format (`sc16` or `sc8`). For BS uplink RX, UE downlink RX, and BS sensing RX, select the antenna port that matches the cable connection (e.g., `TX/RX` or `RX2` on an X310 with a UBX daughterboard). For BS uplink RX, **Device default** keeps the current antenna selection. On BS, use **＋ Sensing RX** to add channels (**− Last RX** to remove the last) and set per-channel receive gain (dB), alignment offset (samples), and system-delay estimation.
3. Choose **Clock source** (frequency reference) and **Time source** (time synchronization) on each device card. Channels on the same device share both settings; UE uses one device for TX and RX.
4. Review the generated arguments (and OmniCore `rx_mask`/`tx_mask` masks), select **Update YAML draft**, then select **Save YAML** in the main view.

When discovery finds no radio or cannot read channels, **Devices & channels** switches to **Offline setup** (also available via **Configure offline**). For UHD, pick `X310`, `B210`, **Other Ethernet**, or **Other USB**, enter the data IP or serial number, and choose port counts and wire format. Leave the serial blank for a single B210 or OmniCore device to auto-select at startup. On BS with multiple devices, use **Add device** with distinct addresses or serials, then select **Discover** once hardware is connected.

### Configure eRTM

1. Enable uplink on both ends. On BS, set `uplink.bs_fft_advance_samples` under **OFDM demod** (`0` to `ofdm_frame.cp_length`, in samples); on UE, `sync_tracking.sfo_physical_frames` defaults to `true`.
2. Enable `uplink.ertm_to_enable` in **eRTM report** on BS and **eRTM offset** on UE. BS transmits the uplink channel estimate, frame identity, and `DUTI` for frame $M$ over the LDPC downlink even without UDP payload input. On the CPU backend, BS internal PRBS measurement mode (`measurement.measurement_enable: true` with `measurement.measurement_mode: internal_prbs`) is mutually exclusive with BS eRTM reporting; disable PRBS measurement mode when using eRTM.
3. UE pairs the decoded report with uplink transmit timing at frame $M$ and local downlink channel estimate at frame $N$ to compute `TO_UE`. Estimation continues with bistatic sensing off and can feed hardware clock sync.
4. To apply `TO_UE` to bistatic sensing, enable `sensing.bi_enabled` and set `sensing.sensing_delay_correction_mode` to `ertm_absolute`. UE uses direct-path tracking until a valid estimate arrives; `sensing.ertm_clock_compensate` defaults to `true`. Set `sensing.los_limit_samples` (in samples) to a nonnegative threshold to enable the LoS guard, or keep `-1` to disable it.

## Plan CPU isolation and thread affinity

Start in **Hardware** to inspect host resources (`?` marks an unavailable reading):

| Section | What it shows |
| --- | --- |
| **Processor topology** | Logical CPUs grouped by socket, NUMA node, and shared L3 cache, with SMT siblings, kernel isolation state, confirmed hybrid core classes (**Performance**, **Compact**, or **Efficiency**), and CPUs available to Studio or `rt-workload.slice`. |
| **CPU sets** | Kernel boot arguments, sysfs `nohz_full`, default IRQ affinity, and configured vs. effective systemd cgroup CPU sets. |
| **PCIe devices & network ports** | NIC/GPU BDF, driver, NUMA node, IOMMU group, plus port link state, queue counts, ring depths, RSS, and live TX/RX and drop rates. |
| **DPDK & interrupts** | `irqbalance` state, hugepages, socket buffers, and `/etc/uhd/uhd.conf`; filter interrupts by IRQ, PCI address, or interface to compare allowed affinity, effective affinity, and observed deltas. |

### 1. Generate an isolation plan

1. Configure the radio path, uplink, and sensing channels in **Architecture** first, then open **System** and check **systemd CPU sets** and/or **GRUB Isolation** under **CPU isolation**. Check **BS + UE** when both run on the same host.
2. Expand **Thread demand** to verify required physical core counts. Reference generation follows three rules:
   - **Whole physical cores**: each thread needing **Isolated** or **Fully isolated** reserves a full physical core with its online SMT siblings, ignoring existing YAML pins and locks.
   - **Automatic exclusions**: excludes the boot core, system reservations, and active IRQ or DPDK reservations.
   - **Locality and priority**: favors physical cores near the preferred device and sharing an L3 cache; if physical cores are scarce, **Fully isolated** (sample I/O) roles take priority and the shortfall is shown.

### 2. Apply CPU isolation

1. In **systemd** and **GRUB**, adopt the reference (**Use reference for selection** / **Use all references**) or click CPUs manually, then select **Preview** and **Apply** for each. GRUB changes take effect after a manual reboot.
2. For Linux kernel networking, open **System → Kernel NIC** and bind data-port queue IRQs outside the isolated CPUs.
3. Verify the live CPU sets, then select **Tune with live CPUs →** to open thread assignment.

### 3. Assign threads automatically

1. In **Tuning** (**CPU assignment**), choose one side or check **BS + UE**. Enter **System CPUs** and (for UHD DPDK) **DPDK CPUs** as CPU lists such as `0,2-3`; for kernel networking, expand **Reserved IRQ CPUs** and click CPUs on the map. Select a NIC or GPU under **BS / UE NUMA preference** so automatic placement favors CPUs on the same NUMA node (affects CPU placement only).
2. Check **systemd CPU sets** and **Available CPUs**. When enabled, planning uses `rt-workload.slice`'s effective CPU set; when disabled or unreadable, it falls back to Studio's own affinity.
3. Select **Auto assign**, then review **Isolation needed**, **CPU isolation**, and **Constraints** in the table. While running, select **Refresh** to inspect live scheduling policies and priorities.
4. To override manually, click a thread row and then a CPU card (or pick from the row dropdown; `—` means unbound). Manual selection checks **Lock**; uncheck **Lock** to let **Auto assign** move it again. Roles sharing a short YAML array slot move together; with Joint RX enabled, each device shares one receive thread while processing cores remain per channel.
5. Select **Use in draft** (also saves tuning preferences to `studio.json` in the working directory), then select **Save YAML** on each edited side.

| Tier | Typical threads | Requirements |
| --- | --- | --- |
| **Support** | Background tasks | Online and inside available CPUs (includes efficiency/compact cores). |
| **Standard** | Compute workers | Online, inside available CPUs, and non-efficiency core. |
| **Isolated** | Main thread, real-time processing | Either systemd exclusion **or** kernel isolation active. |
| **Fully isolated** | Sample I/O threads | Both systemd exclusion and kernel isolation active, with kernel-isolated or offline SMT siblings. |

IRQ activity is shown separately as **None**, **Idle** (assigned with zero observed interrupts), **Active**, or `?`; equivalent CPUs favor unassigned cores or fewer interrupts.

## Apply and restore system settings

On systemd Linux hosts, Studio connects to its local tuning service at startup and requests local administrator authorization on initial setup; **System tuning ready** indicates changes can be applied. Passing `--no-auto-tuning` only skips automatic setup at startup: if the local tuning service is already running, Studio still connects and can apply changes; otherwise **System** operates in **System tuning · preview only** mode.

| Section | Configurable items | Activation and rollback |
| --- | --- | --- |
| **Live settings** | CPU frequency policy, real-time budget (µs), round-robin quantum (ms). | Immediate; **Restore system defaults** reverts to values before Studio's first edit. |
| **Kernel NIC** | Socket buffer limits (bytes), receive backlog (packets), `irqbalance`, MTU, combined queues, RX/TX rings, and **IRQ CPUs**. | Immediate; **Restore system defaults** reverts. Default-route, remote-management, and bridge/bond member ports are protected. |
| **DPDK** | Hugepage count (displays free / total hugepages). | Immediate; **Restore system defaults** reverts. |
| **systemd** | CPU sets for `system.slice`, `user.slice`, `init.scope`, and `rt-workload.slice` (linked with **Runtime**). | Immediate; reference keeps system services on system CPUs and opens all online CPUs to `rt-workload.slice` for YAML pinning. |
| **GRUB** | `isolcpus`, `nohz_full`, and `rcu_nocbs` kernel boot arguments. | Requires **manual reboot**; **Restore GRUB** on the GRUB page also requires a reboot. |

- Always select **Preview** to compare current and target values before selecting **Apply**. Select **Refresh** to reread host values; successive edits can be applied without resetting.
- On the **Kernel NIC** map, dots (`●`) mark effective CPUs and filled cells select target CPUs (distinct from **Tuning → Reserved IRQ CPUs**, which only reserves cores for planning). Changing `combined` queues requires selecting **IRQ CPUs** in the same step so affinity is written to the new IRQ numbers.
- On the **GRUB** map, dots (`●`) mark current boot parameters, diamonds (`◆`) mark the generated reference, and filled cells show draft edits; after applying, cards display written values separately for post-reboot verification. NIC drivers and GRUB are restored on their own pages.

## Select a NIC data path

Available when **Radio & sampling** uses `uhd`, under **Tuning → NIC data path** or **System → NIC data path**. This switches only host-to-USRP sample transport; application UDP and ZMQ always use Linux networking. On BS, configure the shared device, transmitter, uplink receiver, or sensing channels independently; updating an inherited item creates an override, and **Use inherited arguments** reverts it.

| Data path | Driver and prerequisites | Key settings |
| --- | --- | --- |
| **Linux network stack** | Kernel NIC driver active; kernel route to the radio's `addr` passes through the chosen data port. | Removes `use_dpdk` from device arguments and streams over the kernel stack. |
| **UHD DPDK** | DPDK-enabled UHD, hugepages, and dedicated CPUs. `mlx5` keeps `mlx5_core`; VFIO NICs must have no carrier, no IP, and a dedicated IOMMU group. Keep management traffic on its original port and retain `mgmt_addr`. | Host MAC, IPv4/prefix on the same subnet as `addr` (distinct IP), two distinct online CPUs (**Main CPU** / **Polling CPU**), `mbufs`, and power-of-two **Ring descriptors**; saves `studio-uhd.conf` and adds `use_dpdk=1`. |

![UE selecting UHD DPDK with the current driver, host address, and proposed device arguments](/images/studio-nic-en.png)

### Switch to UHD DPDK

1. Verify the host data port, PCI address, MAC, and current driver, then select **UHD DPDK**.
2. For NICs needing VFIO, stop port users, confirm the idle requirements above, choose **Preview driver change** → **Bind VFIO**, then reconnect the data link.
3. Enter host IPv4/prefix, **Main CPU**, **Polling CPU**, `mbufs`, and **Ring descriptors**, then select **Preview UHD** → **Save UHD** to write `studio-uhd.conf` in the build directory.
4. Select **Update YAML draft** to add `use_dpdk=1`, close the dialog, and select **Save YAML**. **Studio UHD settings** is enabled by default in **Runtime**, passing `studio-uhd.conf` via `UHD_CONFIG_FILE` on the next launch (system UHD settings are used until the file is saved).

### Switch to the Linux network stack

1. Stop programs using the port and select **Linux network stack**. If Studio bound VFIO earlier, pick its original PCI address and select **Preview driver change** → **Restore kernel driver**.
2. Configure the host IP, select **Refresh**, and verify that the kernel route to `addr` uses the intended port.
3. Select **Update YAML draft** to remove `use_dpdk`, save YAML, and restart the program.

## Run, monitor, and compare

Select **BS** or **UE** and a compute backend in the toolbar, choose **Start**, and confirm launching from the saved YAML. The toolbar displays the running backend and PID, and each side starts or stops independently. **Stop** sends `SIGINT` so UHD streaming and worker threads clean up before exit. Studio also discovers BS and UE processes started manually from a terminal by the same Linux user in the same working directory, displaying **External** and the PID for read-only monitoring and profiling (stop them from the original terminal).

While running, select **Channel extraction** or **Backend RD** to view live symbol stride, frame decimation, MTI, and backend CFAR state below the diagram; on BS, select **IQ recording** to check per-channel states and capture taps (for example, **Armed** means ready for a trigger). Live adjustments in the [sensing viewer](/docs/tools-workflows/sensing-viewers/) leave Studio drafts and saved YAML unchanged.

In **Runtime**, **systemd CPU sets** and **Studio UHD settings** are enabled by default (launch inside `rt-workload.slice` and load `studio-uhd.conf`; clear **systemd CPU sets** if the tuning service is unavailable). After launch, compare planned cores, allowed CPUs, last CPU, and scheduling policy/priority per thread, alongside live CPU load, IRQ rate, NIC throughput/drops, overflow/underflow counts, and logs.

Studio samples once per second and keeps 5 minutes (300 s) of history. Once stable, select a `2`–`300` s window and click **Save baseline**; after tuning, run the same binary, non-affinity config, and window length, then click **Compare**. Results are written to `studio-baseline.json` and `studio-comparison.json` in the build directory.

### View module performance

Select a block in the diagram and check **Profile** below it (configurable before launch or live while running). Selections are tracked separately per side and cleared when Studio restarts.

Profiling subscriptions are managed by the **Studio backend service**, not the browser tab: closing the browser does not unsubscribe or stop sampling. Uncheck **Profile** or stop the Studio service; once no subscribers remain, the radio process stops collecting timings for that module.

Blocks refresh once per second, showing mean host time per call on the left and calls per second on the right; select a block to view timed samples and total calls. High-rate paths sample timings automatically while counting every call, and **Idle** marks zero calls in the current sampling interval. Radio I/O includes time waiting on samples or buffers, and outer blocks include nested calls. On the CUDA backend, timings measure host-side call duration (including kernel submission and host waits) and cannot be equated directly with GPU execution time.

## Sign in over HTTPS

Non-loopback bindings (such as `--host 0.0.0.0`) require HTTPS and password authentication. Prepare a certificate chain matching the hostname, a private key, and a non-empty owner-only password file (`chmod 600`), then run from the repository root (substituting actual paths):

```bash
chmod 600 "$HOME/.config/openisac/password"
python3 scripts/config_web_editor.py --host 0.0.0.0 --port 8765 \
  --cert "$HOME/.config/openisac/server.crt" \
  --key "$HOME/.config/openisac/server.key" \
  --password-file "$HOME/.config/openisac/password"
```

Open `https://<hostname>:8765/` and enter the password from the file. Sessions expire after 1 hour; select **Sign out** to end the session immediately.

## Troubleshooting

- **System shows "System tuning · preview only"**: The local `openisac-studio-tuning` service is not running or inaccessible to the current user. Launch Studio as a regular user on a systemd host without `--no-auto-tuning` and approve the initial administrator prompt in the terminal or desktop session.
- **Toolbar shows "Unavailable"**: The executable for the selected backend (`BS`/`UE` or `CUDABS`/`CUDAUE`) is missing or lacks execute permission. Studio looks in the working directory (`--build-dir`) by default. If the executables are deployed separately, specify their location with `--program-dir <dir>`.
- **Edited parameters do not affect a running program**: Changes under **Startup defaults** require **Save YAML** and a program restart. **Apply to BS** and **Apply to UE** on the resource maps save that side's entire current draft immediately, and still require a restart.
- **Cannot bind VFIO for UHD DPDK**: Stop port users and verify the port has no carrier, no IP address, and a dedicated IOMMU group, and is neither the default-route nor management interface. `mlx5` NICs stay on `mlx5_core` and do not bind to VFIO.
- **Baseline save or comparison fails**: Confirm the program ran steadily for the full `2`–`300` s window without restarting or changing binaries or non-affinity YAML settings, and use the same window length as `studio-baseline.json`.
