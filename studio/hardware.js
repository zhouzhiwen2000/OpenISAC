// Host readings and draft bindings have separate labels throughout this view.
export function createHardwareDialog(api, getThreads) {
  const dialog = document.getElementById("hardware");
  const body = document.getElementById("hwBody");
  const refresh = document.getElementById("hwRefresh");
  const summary = document.getElementById("hwSummary");
  let zh = navigator.language.startsWith("zh");
  const t = (en, cn) => (zh ? cn : en);
  const close = document.getElementById("hwClose");
  dialog.querySelector("strong").textContent = t("Hardware", "硬件资源");
  refresh.textContent = t("Refresh", "刷新");
  close.textContent = t("Close", "关闭");
  function node(parent, tag, text, cls) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (cls) el.className = cls;
    parent.append(el);
    return el;
  }
  function list(values) {
    if (!values) return "?";
    const ranges = [];
    for (const i of values) {
      const last = ranges.at(-1);
      if (last && last[1] + 1 === i) last[1] = i;
      else ranges.push([i, i]);
    }
    return ranges.map(([a, b]) => (a === b ? a : a + "–" + b)).join(", ") || "∅";
  }
  function table(parent, columns, rows) {
    const wrap = node(parent, "div", null, "hw-scroll");
    const grid = node(wrap, "table");
    const head = node(node(grid, "thead"), "tr");
    for (const col of columns) node(head, "th", col);
    const tbody = node(grid, "tbody");
    for (const row of rows) {
      const tr = node(tbody, "tr");
      for (const v of row) node(tr, "td", v ?? "?");
    }
  }
  function render(s) {
    body.replaceChildren();
    const cpus = s.cpus;
    const workload = s.groups?.["rt-workload.slice"]?.effective;
    const scoped = document.body.dataset.workloadSlice === "true" && workload != null;
    const allowed = (c) => (scoped ? workload.includes(c.id) : c.allowed);
    const available = cpus.filter((c) => c.online && allowed(c)).length;
    summary.textContent =
      s.source +
      " · " +
      cpus.length +
      " CPU · " +
      (cpus.some((c) => allowed(c) != null) ? available : "?") +
      (scoped
        ? t(" available in rt-workload.slice", " 个 BS / UE 可用")
        : t(" available to Studio", " 个 Studio 进程可用")) +
      " · " +
      s.irqs.length +
      " IRQ";
    node(body, "h3", t("Processor topology", "处理器拓扑"));
    node(
      body,
      "p",
      t(
        "Select a CPU for details. Blue = kernel isolated · Gray = restricted · Dashed = offline · ? = unknown",
        "选择 CPU 查看详情。蓝色为内核隔离，灰色为受限，虚线为离线，? 为未知",
      ),
    );
    const layout = node(body, "div", null, "hw-layout");
    const groups = new Map();
    for (const c of cpus) {
      const l3 = c.caches.find((x) => x.level === 3);
      const name =
        "Socket " +
        (c.socket ?? "?") +
        " · NUMA " +
        (c.numa ?? "?") +
        " · L3 " +
        (l3?.size ?? "?") +
        " · CPU " +
        list(l3?.shared);
      if (!groups.has(name)) groups.set(name, new Map());
      const cores = groups.get(name);
      const key = list(c.siblings?.length ? c.siblings : [c.id]);
      if (!cores.has(key)) cores.set(key, []);
      cores.get(key).push(c);
    }
    const detail = node(layout, "aside");
    const tree = node(layout, "div");
    const draft = getThreads();
    let selected = null;
    for (const [label, cores] of groups) {
      const section = node(tree, "section", null, "hw-domain");
      node(section, "strong", label);
      const grid = node(section, "div", null, "hw-grid");
      for (const units of cores.values()) {
        const core = node(grid, "div");
        const type = {
          performance: t("Performance", "大核"),
          compact: t("Compact", "小核"),
          efficiency: t("Efficiency", "小核"),
        }[units[0].core_class];
        node(core, "small", (type || t("Core", "核")) + " " + (units[0].core ?? "?"));
        for (const c of units) {
          const btn = node(core, "button", "CPU " + c.id);
          btn.classList.toggle("restricted", allowed(c) === false);
          btn.classList.toggle("isolated", !!c.isolated);
          btn.classList.toggle("offline", c.online === false);
          btn.onclick = () => {
            selected?.setAttribute("aria-pressed", "false");
            selected = btn;
            btn.setAttribute("aria-pressed", "true");
            detail.replaceChildren();
            node(detail, "strong", "CPU " + c.id);
            const state = (v) => (v == null ? "?" : v ? t("Yes", "是") : t("No", "否"));
            const rows = [
              [t("Online", "在线"), state(c.online)],
              [t("Studio allowed", "Studio 进程可用"), state(c.allowed)],
              ["rt-workload.slice", state(workload?.includes(c.id))],
              [t("Isolated", "内核隔离"), state(c.isolated)],
              [t("Kind", "核心类型"), type || c.kind],
              ["SMT", list(c.siblings)],
              ...c.caches.map((k) => [
                "L" + k.level + " " + k.kind,
                (k.size ?? "?") + " · CPU " + list(k.shared),
              ]),
              [
                "MHz (min / now / max)",
                c.khz.map((k) => (k == null ? "?" : Math.round(k / 1000))).join(" / "),
              ],
              ["Governor", c.governor],
              [
                t("Draft roles", "当前草稿线程"),
                draft
                  .filter((x) => x.core === c.id)
                  .map((x) => x.role)
                  .join(", ") || "—",
              ],
              [
                t("Effective IRQ", "有效 IRQ"),
                s.irqs.some((x) => x.effective != null)
                  ? list(s.irqs.filter((x) => x.effective?.includes(c.id)).map((x) => x.irq))
                  : "?",
              ],
              [
                t("Observed IRQ", "观测到的 IRQ"),
                s.irqs.some((x) => x.delta != null)
                  ? list(s.irqs.filter((x) => x.delta?.[c.id]).map((x) => x.irq))
                  : "?",
              ],
            ];
            for (const [k, v] of rows) {
              const line = node(detail, "div");
              node(line, "span", k);
              node(line, "b", v ?? "?");
            }
          };
          if (!selected) btn.click();
        }
      }
    }
    node(body, "h3", t("CPU sets", "CPU 集合"));
    node(
      body,
      "p",
      [...s.boot, "nohz_full (sysfs) " + list(s.nohz), "IRQ default " + list(s.default_irq)].join(" · "),
    );
    table(
      body,
      ["cgroup", "cpuset.cpus", "cpuset.cpus.effective"],
      Object.entries(s.groups).map(([name, g]) => [name, list(g.configured), list(g.effective)]),
    );
    node(body, "h3", t("PCIe devices", "PCIe 设备"));
    table(
      body,
      ["BDF", t("Type", "类型"), "ID", t("Driver", "驱动"), "NUMA", "CPU", "IOMMU", "MSI / MSI-X"],
      s.pci.map((d) => [
        d.bdf,
        d.kind,
        d.vendor + ":" + d.device,
        d.driver,
        d.numa,
        list(d.local),
        d.iommu,
        list(d.irqs),
      ]),
    );
    node(body, "h3", t("Network ports", "网络端口"));
    const rate = (v, m = 1) => (v == null ? "?" : (v * m).toFixed(2));
    table(
      body,
      [
        t("Interface", "接口"),
        "PCI / Driver",
        "MAC / IP",
        t("Link", "链路"),
        "MTU",
        "RX / TX queues",
        "RX / TX ring",
        "RSS (queue × entries)",
        "RX / TX Mb/s",
        t("Drops/s RX / TX", "丢包/秒 RX / TX"),
        t("Errors/s RX / TX", "错误/秒 RX / TX"),
      ],
      s.ports.map((p) => [
        p.name,
        [p.bdf, p.driver].filter(Boolean).join(" ") || "—",
        [p.mac, ...(p.ip || [])].join(" "),
        p.state + (p.speed ? " · " + p.speed + " Mb/s" : ""),
        p.mtu,
        p.queues.join(" / "),
        p.options.ring?.map((v) => v ?? "?").join(" / "),
        p.options.rss
          ? Object.entries(p.options.rss)
              .map(([q, n]) => q + "×" + n)
              .join(" ")
          : "?",
        ...["bytes", "dropped", "errors"].map((k) =>
          ["rx", "tx"].map((dir) => rate(p.rates[dir + "_" + k], k === "bytes" ? 0.000008 : 1)).join(" / "),
        ),
      ]),
    );
    node(body, "h3", "DPDK · HugePages · irqbalance");
    node(
      body,
      "p",
      "irqbalance " +
        (s.network.irqbalance ?? "?") +
        " · " +
        Object.entries({ ...s.network.hugepages, ...s.network.buffers })
          .map(([k, v]) => k + " " + (v ?? "?"))
          .join(" · "),
    );
    table(
      body,
      ["/etc/uhd/uhd.conf", t("Configured values", "配置文件中的值")],
      Object.entries(s.network.uhd).map(([section, fields]) => [
        section,
        Object.entries(fields)
          .map(([k, v]) => k + "=" + v)
          .join(" · "),
      ]),
    );
    node(body, "h3", t("Interrupts", "中断") + " · " + Math.round(s.interval * 1000) + " ms");
    const filter = node(body, "input");
    filter.type = "search";
    filter.placeholder = t("Filter by IRQ, PCI address or port", "按 IRQ、PCI 地址或端口筛选");
    filter.setAttribute("aria-label", filter.placeholder);
    const target = node(body, "div");
    const data = s.irqs.map((x) => {
      const dev = s.pci.find((d) => d.irqs.includes(x.irq));
      const label = dev
        ? [dev.bdf, ...s.ports.filter((p) => p.bdf === dev.bdf).map((p) => p.name)].join(" ")
        : "—";
      const n = x.delta ? Object.values(x.delta).reduce((a, b) => a + b, 0) : null;
      return [
        x.irq,
        label,
        x.name,
        list(x.allowed),
        list(x.effective),
        x.delta
          ? Object.entries(x.delta)
              .map(([i, v]) => "CPU " + i + " × " + v)
              .join(", ") || "0"
          : "?",
        n == null ? "?" : rate(n / s.interval),
        x.flags?.join(", "),
      ];
    });
    filter.oninput = () => {
      target.replaceChildren();
      table(
        target,
        [
          "IRQ",
          "PCI / NIC",
          t("Source", "来源"),
          t("Allowed", "允许"),
          t("Effective", "有效"),
          t("Observed Δ", "实测增量"),
          "/s",
          t("Kernel flags", "内核标志"),
        ],
        data.filter((r) => r.slice(0, 3).join(" ").toLowerCase().includes(filter.value.trim().toLowerCase())),
      );
    };
    filter.oninput();
  }
  async function load() {
    refresh.disabled = true;
    summary.textContent = t("Sampling…", "采样中…");
    try {
      render(await api("/api/hardware"));
    } catch (e) {
      body.replaceChildren();
      summary.textContent = e.message;
    } finally {
      refresh.disabled = false;
    }
  }
  refresh.onclick = load;
  close.onclick = () => dialog.close();
  return () => {
    zh = document.documentElement.lang.startsWith("zh");
    dialog.querySelector("strong").textContent = t("Hardware", "硬件资源");
    refresh.textContent = t("Refresh", "刷新");
    close.textContent = t("Close", "关闭");
    dialog.showModal();
    if (!refresh.disabled) load();
  };
}
