// Keys are editor data_key values. Distinguish fields within the same YAML
// section and identify shared parameters without duplicating the form model.
export type Translate = (en: string, zh: string) => string;
// Hardware assignments are edited together so shared radios use one clock and PPS source.
export const deviceFields = new Set([
  "device_args",
  "clock_source",
  "time_source",
  "tx_device_args",
  "tx_clock_source",
  "tx_time_source",
  "tx_channel",
  "wire_format_tx",
  "rx_channel",
  "downlink.rx_antenna",
  "downlink.rx_wire_format",
  "uplink.rx_device_args",
  "uplink.rx_channel",
  "uplink.rx_antenna",
  "uplink.rx_clock_source",
  "uplink.rx_time_source",
  "uplink.rx_wire_format",
  "sensing.rx_device_args",
  "sensing.rx_channel_count",
  "sensing.rx_channels",
  "sensing.rx_clock_source",
  "sensing.rx_time_source",
  "sensing.rx_wire_format",
]);
export function owners(section: string, key: string, bs: boolean): string[] {
  const downlink = bs ? "ofdm_mod" : "ofdm_demod";
  switch (section) {
    case "Network":
      if (key.startsWith("udp_input_")) return ["udp_input"];
      if (/^udp_(output|egress)_/.test(key)) return ["udp_output"];
      return ["zmq"];
    case "Measurement mode":
      return ["measurement"];
    case "Logging":
      return key === "logging.modules" ? [] : ["main"];
    case "CPU Cores":
      if (key === "demod_worker_cpu_cores") return ["ofdm_demod"];
      if (key === "ldpc_worker_cpu_cores") return ["ldpc_decode"];
      return key === "main_cpu_core" ? ["main"] : [];
    case "Runtime / Debug":
      return ["udp_output"];
    case "Channel simulator":
      return ["sim"];
    case "Radio Device Args":
    case "Radio Device / Link":
    case "Clock / Time Sources":
      return ["radio"];
    case "Radio backend":
      if (key === "timed_burst" || key.startsWith("tx_")) return ["radio_tx"];
      if (key.startsWith("xr1710g_")) return ["radio_rx"];
      return ["radio"];
    case "RF / Sampling":
      return key.startsWith("rx_") ? ["radio_rx"] : ["radio"];
    case "Sync / Tracking":
      return ["sync"];
    case "OFDM Frame":
      if (key === "sensing_symbol_num") return ["sensing"];
      if (["fft_size", "cp_length", "num_symbols"].includes(key)) return ["ofdm_mod", "ofdm_demod", "frame"];
      if (key === "frame_queue_size") return ["ofdm_demod"];
      return [downlink, "frame"];
    case "Payload modulation":
      return ["ofdm_mod", "ofdm_demod", "frame"];
    case "Resource Preview":
      return key === "sensing.mask_blocks" ? ["sensing"] : [downlink, "frame"];
    case "LDPC":
      return /^(code_mode|long_info_bits|outer_code|code_rate)$/.test(key)
        ? ["ldpc_encode", "ldpc_decode"]
        : ["ldpc_decode"];
    case "CUDA":
      return key.startsWith("cuda_ldpc_") ? ["ldpc_decode"] : [downlink];
    case "IQ Recording":
      return ["recording"];
    case "Sensing":
      if (/^sensing\.(rx_|joint_rx)/.test(key)) return ["sensing_rx"];
      if (/^sensing\.(sensing_delay_correction_mode|ertm_clock_compensate)$/.test(key))
        return ["sensing", "ertm"];
      if (
        /^(range_fft_size|doppler_fft_size|sensing\.(backend_processing_enabled|view_|enable_mti|mti|dd))/.test(
          key,
        )
      )
        return ["rd"];
      if (/^sensing\.capture_/.test(key)) return ["recording"];
      return ["sensing"];
    case "Downlink":
    case "Uplink":
      if (/^(downlink|uplink)\.arq_/.test(key)) return ["arq"];
      if (key === "uplink.ertm_debug_output_enabled") return ["zmq"];
      if (key.startsWith("uplink.ertm_")) return ["ertm"];
      if (/^(equalizer_|channel_tracking_|uplink\.bs_fft_advance_samples)/.test(key)) return ["ofdm_demod"];
      if (key === "uplink.idle_waveform") return ["ofdm_mod"];
      if (key.startsWith("uplink.debug_")) return ["zmq"];
      if (key === "data_packet_buffer_size") return ["ldpc_encode"];
      if (key === "center_freq") return [bs ? "radio_tx" : "radio_rx"];
      if (/^(tx_|wire_format_tx)/.test(key)) return ["radio_tx"];
      if (/^((uplink|downlink)\.)?rx_/.test(key)) return ["radio_rx"];
      return ["uplink"];
  }
  return [];
}

export function moduleNames(t: Translate, bs: boolean) {
  return {
    radio: t("Radio & sampling", "射频与采样"),
    radio_tx: "Radio TX",
    radio_rx: "Radio RX",
    ofdm_mod: t("OFDM mod", "OFDM 调制"),
    ofdm_demod: t("OFDM demod", "OFDM 解调"),
    ldpc_encode: t("LDPC encode", "LDPC 编码"),
    ldpc_decode: t("LDPC decode", "LDPC 译码"),
    udp_input: t("UDP payload in", "UDP 载荷输入"),
    udp_output: t("UDP payload out", "UDP 载荷输出"),
    sync: t("Sync & tracking", "同步与跟踪"),
    sensing_rx: t("Sensing RX", "感知接收"),
    sensing: t("Channel extraction", "感知信道提取"),
    rd: t("Backend RD", "后端 RD 处理"),
    reference: t("Reconstruction", "参考信号重建"),
    recording: t("IQ recording", "IQ 记录"),
    ertm: bs ? t("eRTM report", "eRTM 测量回传") : t("eRTM offset", "eRTM 时差估计"),
    main: t("Global defaults", "全局默认值"),
    uplink: t("Duplex & timing", "双工与时序"),
    zmq: t("ZMQ & control", "ZMQ 与控制"),
    arq: t("ARQ feedback", "ARQ 与重传"),
    measurement: t("PRBS test", "PRBS 测量"),
    frame: t("Frame & pilots", "帧与导频"),
    sim: t("Simulator", "信道仿真"),
    all: t("All parameters", "全部参数"),
  };
}
export type ModuleId = keyof ReturnType<typeof moduleNames>;
export type Binding = {
  role: string;
  module: string;
  core: number;
  channels: number[];
  yaml_path: string | null;
  required_rt: number;
};
export function relatedThreads(id: ModuleId, threads: Binding[], bs: boolean, backend: string) {
  const decode =
    !bs && backend !== "cpu" && !threads.some((b) => b.module === "ldpc_worker")
      ? ["ofdm_demod"]
      : ["ldpc_decode", "ldpc_worker"];
  const map: Partial<Record<ModuleId, string[]>> = {
    ldpc_decode: decode,
    ofdm_demod: ["ofdm_demod", "demod_worker"],
    sync: ["ofdm_demod"],
    reference: ["ofdm_demod", "demod_worker"],
    rd: [bs || backend === "cpu" ? "sensing" : "ofdm_demod"],
    sensing: [bs || backend === "cpu" ? "sensing" : "ofdm_demod"],
    recording: ["sensing"],
    udp_output: decode,
    ertm: bs ? ["ofdm_demod", "ldpc_encode"] : ["ldpc_decode", "ldpc_worker", "ofdm_demod", "radio_tx"],
    measurement: [bs ? "ldpc_encode" : "ldpc_decode"],
    arq: [...decode, "ldpc_encode"],
  };
  return threads.filter((b) => id === "all" || (map[id] || [id]).includes(b.module));
}

export const switches = [
  "radio_backend",
  "uplink.enabled",
  "duplex_mode",
  "uplink.ertm_to_enable",
  "sensing.bi_enabled",
  "sensing.rx_channel_count",
  "sensing.backend_processing_enabled",
  "sensing.sensing_delay_correction_mode",
  "iq_recording.enabled",
  "iq_recording.dd_tx",
  "uplink.arq_enabled",
  "downlink.arq_enabled",
  "measurement_enable",
  "measurement_mode",
  "udp_input_port",
  "udp_output_port",
  "sensing.joint_rx",
  "hardware_sync",
  "uplink.ertm_report_interval_frames",
  "simulation.enable_uplink",
  "simulation.enable_sensing_rx",
  "iq_recording.rd_rx",
  "iq_recording.dd_rx",
  "iq_recording.rd_csi",
  "iq_recording.rd_mti",
  "iq_recording.rd_range",
  "iq_recording.rd_map",
  "iq_recording.dd_csi",
  "iq_recording.dd_range",
  "iq_recording.dd_gate",
  "iq_recording.dd_mti",
];
export function graphState(
  bs: boolean,
  backend: string,
  values: Record<string, any>,
  threads: Binding[],
  t: Translate,
) {
  const radio = values.radio_backend || "uhd";
  const sim = radio === "sim";
  const count = Number(values["sensing.rx_channel_count"] || 0);
  const sensing = bs ? count > 0 : values["sensing.bi_enabled"] !== false;
  const enabled = !!values["uplink.enabled"];
  const ul =
    enabled &&
    radio !== "xr1710g" &&
    (!threads.length || threads.some((b) => b.module === (bs ? "radio_rx" : "radio_tx")));
  const prbs =
    backend === "cpu" &&
    values.measurement_enable &&
    (values.measurement_mode || "internal_prbs") === "internal_prbs";
  const ertm = ul && !!values["uplink.ertm_to_enable"] && !(bs && prbs);
  const absolute = ertm && sensing && values["sensing.sensing_delay_correction_mode"] === "ertm_absolute";
  const arq = ul && (values["uplink.arq_enabled"] || values["downlink.arq_enabled"]);
  const rd = sensing && !!values["sensing.backend_processing_enabled"];
  const muted: Partial<Record<ModuleId, string>> = {};
  if (!ul) {
    const why =
      radio === "xr1710g"
        ? t("RX only", "仅接收")
        : enabled
          ? t("No UL symbols", "上行窗口无效")
          : t("Uplink off", "上行关闭");
    const ids: ModuleId[] = bs
      ? ["radio_rx", "ofdm_demod", "ldpc_decode", "udp_output"]
      : ["udp_input", "ldpc_encode", "ofdm_mod", "radio_tx"];
    ids.forEach((id) => (muted[id] = why));
    muted.ertm = muted.arq = muted.uplink = why;
  }
  if (!sensing) {
    const why = bs ? t("No RX channels", "无感知通道") : t("Sensing off", "双站感知关闭");
    muted.sensing_rx = muted.sensing = muted.reference = muted.rd = muted.recording = why;
  }
  const off = t("Off", "已关闭");
  if (!rd) muted.rd ||= off;
  const taps = Object.keys(values).filter((k) => /^iq_recording\.(rd|dd)_/.test(k) && values[k]);
  if (!values["iq_recording.enabled"]) muted.recording ||= off;
  else if (!taps.length) muted.recording ||= t("No taps", "未选记录点");
  if (!sim) muted.sim = off;
  if (!arq) muted.arq ||= off;
  if (!prbs) muted.measurement = backend === "cpu" ? off : t("CPU only", "仅 CPU");
  if (bs && prbs) muted.udp_input = muted.ertm = t("PRBS mode", "PRBS 模式");
  if (!ertm) muted.ertm ||= off;
  const rxTap = taps.some((k) => k.endsWith("_rx"));
  const processedTap = taps.some((k) => !k.endsWith("_rx") && !k.endsWith("_tx"));
  const simUlMissing = bs && ul && sim && values["simulation.enable_uplink"] === false;
  const simSenseMissing = bs && sensing && sim && values["simulation.enable_sensing_rx"] === false;
  return {
    muted,
    hardwareSync: !bs && !!values.hardware_sync,
    radio,
    sim,
    sensing,
    ul,
    enabled,
    ertm,
    absolute,
    prbs,
    rd,
    count,
    arq,
    rxTap,
    processedTap,
    simUlMissing,
    simSenseMissing,
  };
}
export type GraphState = ReturnType<typeof graphState>;

export function describe(id: ModuleId, bs: boolean, t: Translate) {
  const detail: Record<ModuleId, string> = {
    all: t("Search by YAML key or choose a processing stage.", "按 YAML 键名搜索，或选择处理模块。"),
    radio: t(
      "Choose the backend, sample rate and bandwidth. Configure devices on the TX and RX nodes.",
      "选择后端、采样率与带宽。在收发节点配置设备、通道与时钟。",
    ),
    frame: t(
      "Match frame structure, pilots, constellation and downlink resources at both ends.",
      "两端的下行帧结构、导频、星座和资源映射需要一致。",
    ),
    uplink: t(
      "Select TDD windows or the FDD carrier, BS timing (DUTI) or UE transmit advance (TADV).",
      "设置 TDD 窗口或 FDD 载频，以及 BS 接收时序 DUTI 或 UE 发送提前量 TADV。",
    ),
    arq: t(
      "ACKs use the reverse link. Set retransmission and in-order delivery per direction.",
      "反向链路携带 ACK。按方向设置重传窗口、超时与有序交付。",
    ),
    zmq: t(
      "Channel, constellation, sensing and diagnostic streams and the control endpoint.",
      "信道、星座、感知与调试数据的发布端点，以及运行控制端口。",
    ),
    sim: t(
      "Route the simulated sample streams between processes via shared memory.",
      "SIM 通过共享内存传递下行、感知和上行采样。",
    ),
    measurement: t(
      "CPU test mode generates PRBS at the BS and checks it at the UE.",
      "CPU 测量模式下，BS 生成 PRBS，UE 校验测量载荷。",
    ),
    main: t(
      "Main thread and default logging. Select a processing module to edit its CPU and logging.",
      "设置主线程和默认日志。各处理模块可独立选择关联线程的 CPU 和日志级别。",
    ),
    udp_input: bs
      ? t(
          "Application payloads for the BS downlink encoder.",
          "接收应用发给 BS 的下行 UDP 载荷，交给编码器。",
        )
      : t("Application payloads for the UE uplink encoder.", "接收应用发给 UE 的上行 UDP 载荷，交给编码器。"),
    udp_output: bs
      ? t(
          "Deliver decoded uplink payloads with optional pacing.",
          "将译码后的上行载荷发给应用，可设置 UDP 发送节奏。",
        )
      : t(
          "Deliver decoded downlink payloads. Timing reports stay in the UE.",
          "将下行业务载荷发给应用。eRTM 报告在 UE 内部处理。",
        ),
    ldpc_encode: t(
      "Encode payloads for OFDM mapping. The decoder shares the code parameters.",
      "对载荷进行编码，交给 OFDM 映射。编码规格与译码器共用。",
    ),
    ldpc_decode: t(
      "Decode soft bits and separate payloads from link control packets.",
      "译码软比特，分离业务载荷与链路控制包。",
    ),
    radio_tx: bs
      ? t(
          "Transmit modulated downlink samples. Set the TX device, channel and gain.",
          "发射下行调制采样，设置发射设备、通道与增益。",
        )
      : t(
          "Transmit UL samples and retain timing history for eRTM.",
          "按上行时序发射，并保留发射时序历史供 eRTM 配对。",
        ),
    radio_rx: bs
      ? t(
          "Receive the UE uplink. Echoes arrive on dedicated sensing channels.",
          "接收 UE 上行采样。单站感知回波使用独立的感知接收通道。",
        )
      : t("Receive downlink samples for synchronization and demodulation.", "接收下行采样，送入同步与解调。"),
    ofdm_mod: bs
      ? t(
          "Map coded symbols, insert pilots and supply the sensing TX reference.",
          "映射编码符号、插入导频，同时为单站感知提供发射参考。",
        )
      : t(
          "Build the waveform in the TDD window or on the FDD uplink carrier.",
          "在 TDD 上行窗口或 FDD 上行载波生成波形。",
        ),
    ofdm_demod: bs
      ? t(
          "Estimate H_UL, equalize and demap. eRTM takes the estimate before LDPC decoding.",
          "估计上行信道、均衡和解映射。eRTM 在 LDPC 译码前取得 H_UL。",
        )
      : t(
          "Estimate H_DL and produce soft bits, RX symbols and equalized symbols.",
          "估计 H_DL，输出软比特、接收符号和均衡符号，分别供译码和感知使用。",
        ),
    sync: t(
      "Track timing, CFO and SFO. Alignment affects RX timing and uplink transmission.",
      "跟踪定时、CFO 和 SFO。对齐量同时作用于下行接收和上行发射。",
    ),
    sensing_rx: t(
      "Pair each echo channel with the corresponding transmitted frame.",
      "按帧匹配各通道的回波与下行发射参考。",
    ),
    reference: t(
      "Reconstruct from equalized symbols and known pilots before LDPC decoding.",
      "从均衡符号和已知导频重建参考，无需等待 LDPC 译码。",
    ),
    sensing: bs
      ? t(
          "Combine echoes and TX references. Publish CSI or process RD locally.",
          "用接收回波和发射参考提取信道，可发布 CSI 或在后端处理 RD。",
        )
      : t(
          "Combine RX symbols and reconstructed references. Apply LoS tracking or a valid eRTM estimate.",
          "用接收符号和重建参考提取信道，按配置使用直达径跟踪或有效的 eRTM 时差。",
        ),
    rd: t(
      "Backend range–Doppler processing is optional. CSI can go directly to a viewer.",
      "后端可选做距离–多普勒处理。关闭时仍可向前端发布信道数据。",
    ),
    recording: t(
      "Record selected RX, TX and intermediate processing taps in parallel.",
      "并行记录所选的接收、发射和中间处理结果。",
    ),
    ertm: bs
      ? t(
          "Pack H_UL[M], frame ID and DUTI into a downlink LDPC packet even without UDP input.",
          "将 H_UL[M]、帧标识与 DUTI 编成下行 LDPC 载荷。没有 UDP 输入时也可回传。",
        )
      : t(
          "Pair the BS report with H_DL[N] and UL timing at M. TO_UE remains available with sensing off.",
          "将 BS 回传的上行测量与本地 H_DL[N]、第 M 帧的发射时序配对。双站感知关闭时仍可估计 TO_UE。",
        ),
  };
  return detail[id];
}

// Logger names follow the runtime hierarchy. A shared logger has one draft value.
export function moduleLogs(
  id: ModuleId,
  backend: string,
  bs: boolean,
  logs: { path: string; level: string; options: string[] }[],
  radio: string,
) {
  const paths: Partial<Record<ModuleId, string[]>> = {
    main: ["config", "recovery", "cuda"],
    radio: ["radio", "radio.uhd"],
    sim: ["channelsim", "radio.sim"],
    frame: ["air_frame"],
    uplink: ["air_frame", "ul_rx", "ul_tx"],
    radio_rx: ["radio", "radio.uhd", "agc", "ul_rx", "recovery"],
    radio_tx: ["radio", "radio.uhd", "ul_tx", "recovery"],
    sync: ["sync", "ocxo", "cfo", "recovery"],
    ofdm_mod: ["mod", "mod_profiling", bs ? "air_frame" : "ul_tx"],
    ofdm_demod: [
      "demod",
      "demod.snr",
      "demod.llr",
      "demod_profiling",
      "demod_eq_profiling",
      "cfo",
      bs ? "ul_rx" : "sync",
    ],
    ldpc_encode: ["mod.ldpc", "mod.ldpc.detail", "mod_ldpc_profiling", "ldpc"],
    ldpc_decode: ["demod.ldpc", "demod.ldpc.detail", "ldpc"],
    udp_input: [bs ? "mod.ldpc" : "ul_tx"],
    udp_output: ["udp_egress_profiling", bs ? "ul_rx" : "demod.ldpc"],
    arq: ["arq", "arq.dl", "arq.ul"],
    ertm: ["ertm", "air_frame"],
    sensing_rx: ["sensing", "radio", "radio.uhd"],
    sensing: ["sensing", "sensing.aggregate", "sensing_profiling"],
    recording: ["sensing"],
    rd: ["sensing", "sensing_profiling"],
    reference: ["demod", "sensing"],
    measurement: ["config", bs ? "mod.ldpc" : "demod.ldpc"],
    zmq: ["config", "ertm", "sensing"],
  };
  return logs.filter(
    (m) =>
      id === "all" ||
      ((m.path !== "radio.uhd" || radio === "uhd") &&
        !(backend === "cpu" && m.path.startsWith("cuda")) &&
        paths[id]?.includes(m.path.replace(/^cuda\./, ""))),
  );
}
