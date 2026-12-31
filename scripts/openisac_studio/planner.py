"""Deterministic read-only allocation of draft threads to Linux CPU IDs."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict

from .isolation import format_cpu_list, parse_cpu_list_text
from .threads import ThreadBinding


def capabilities(host, *, workload_cpus=None):
    """Classify only observed isolation. A zero IRQ delta is never an exclusion."""
    groups = [
        host["groups"].get(name, {}).get("effective") for name in ("system.slice", "user.slice", "init.scope")
    ]
    irqs = host["irqs"]
    known = bool(irqs) and all(x["effective"] is not None for x in irqs)
    assigned = {i for x in irqs for i in x["effective"] or []}
    counts = Counter()
    unsampled = set()
    for irq in irqs:
        if irq["delta"] is None:
            unsampled.update(irq["effective"] or [])
        else:
            for cpu, count in irq["delta"].items():
                counts[int(cpu)] += count
    protected = {c["id"] for c in host["cpus"] if c["isolated"] or c["online"] is False}
    result = {}
    for c in host["cpus"]:
        i = c["id"]
        # A scoped BS/UE leaves Studio's cgroup before exec. Its effective
        # cpuset can be either wider or narrower than the probe's affinity.
        allowed = c["allowed"] if workload_cpus is None else i in workload_cpus
        excluded = all(i not in g for g in groups) if all(g is not None for g in groups) else None
        siblings = c["siblings"]
        smt_quiet = (set(siblings) - {i} <= protected) if siblings else None
        rt = None
        if c["online"] and allowed:
            rt = 0 if c.get("kind") in {"IntelAtom", "E-Core"} else 1
            if excluded or c["isolated"]:
                rt = 3 if excluded and c["isolated"] and smt_quiet else 2
        if counts[i]:
            activity = "active"
        elif i in unsampled or not known:
            activity = "unknown"
        else:
            activity = "idle" if i in assigned else "unassigned"
        result[i] = dict(
            id=i,
            rt=rt,
            online=c["online"],
            allowed=allowed,
            isolated=c["isolated"],
            smt_quiet=smt_quiet,
            system_excluded=excluded,
            irq=activity,
            irq_count=counts[i],
            siblings=siblings,
            socket=c.get("socket"),
            core=c.get("core"),
            numa=c["numa"],
            l3=next((k["shared"] for k in c["caches"] if k["level"] == 3), None),
        )
    return result


def isolation_reference(host: dict, threads: list[ThreadBinding], options: dict):
    """Size an isolation pool before affinity assignment, independent of current pins."""
    online = {c["id"]: c for c in host["cpus"] if c["online"]}
    reserved = {min(online)} if online else set()
    for key in ("system", "irq", "dpdk"):
        reserved.update(parse_cpu_list_text(options.get(key, ""), max_cpu=max(online, default=-1)))

    # Never split an SMT core between system tasks and a real-time thread.
    groups = defaultdict(list)
    for i, cpu in sorted(online.items()):
        if cpu.get("siblings"):
            key = tuple(sorted(cpu["siblings"]))
        elif cpu.get("core") is not None:
            key = ("core", cpu.get("socket"), cpu["core"])
        else:
            raise ValueError("Missing physical CPU topology")
        groups[key].append(i)
    pool = {ids[0]: ids for ids in groups.values() if reserved.isdisjoint(ids)}
    nodes = {d["bdf"]: d.get("numa") for d in host.get("pci", [])}
    demand = []
    for thread in threads:
        level = int(options.get("levels", {}).get(thread.role, thread.required_rt))
        if not 0 <= level <= 3:
            raise ValueError("Invalid isolation level")
        if thread.yaml_path and level >= 2:
            demand.append((level, thread.role))
    isolated = []
    assignments = []
    l3 = {
        i: tuple(next((c["shared"] or [] for c in online[i]["caches"] if c["level"] == 3), [])) for i in pool
    }
    capacity = Counter(cache for cache in l3.values() if cache)
    remaining = Counter(role.split(".")[0] for _, role in demand)
    locality = {}
    for level, role in sorted(demand, key=lambda item: -item[0]):
        side = role.split(".")[0]
        node = nodes.get(options.get("devices", {}).get(side))

        def score(i):
            cpu = online[i]
            return (
                cpu.get("kind") in {"IntelAtom", "E-Core"},
                node is not None and cpu["numa"] != node,
                i not in locality.get(side, ()),
                -min(remaining[side], capacity[l3[i]]),
                i,
            )

        chosen = min(pool, key=score, default=None)
        ids = pool.pop(chosen) if chosen is not None else []
        if ids:
            locality[side] = l3[chosen]
            if l3[chosen]:
                capacity[l3[chosen]] -= 1
        remaining[side] -= 1
        isolated.extend(ids)
        assignments.append(dict(role=role, level=level, cpus=ids))
    system = sorted(set(online) - set(isolated))
    return dict(
        demand=assignments,
        shortage=sum(not a["cpus"] for a in assignments),
        isolated_cpus=sorted(isolated),
        isolated_cpu_spec=format_cpu_list(sorted(isolated)),
        system_cpus=system,
        system_cpu_spec=format_cpu_list(system),
        process_cpu_spec=format_cpu_list(sorted(online)),
    )


def allocate(host: dict, threads: list[ThreadBinding], options: dict, automatic=False, *, scope=False):
    workload = host["groups"].get("rt-workload.slice", {}).get("effective") if scope else None
    cores = capabilities(host, workload_cpus=workload)
    online = {i for i, c in cores.items() if c["online"]}
    available = {i for i, c in cores.items() if c["rt"] is not None}
    reserved = {}
    errors = []
    for key in ("system", "irq", "dpdk"):
        spec = options.get(key, "")
        if not isinstance(spec, str):
            raise ValueError("Expected a CPU list")
        chosen = set(parse_cpu_list_text(spec, max_cpu=max(online, default=-1)))
        if key == "system" and not chosen and available:
            # A dedicated workload slice need not contain any system CPUs.
            system = {c["id"] for c in host["cpus"] if c["online"] and c["allowed"]}
            if system:
                chosen = {min(system)}
        for i in sorted(chosen):
            if i not in online or (key == "dpdk" and i not in available):
                errors.append(f"{key}: CPU {i} unavailable")
            if i in reserved:
                errors.append(f"CPU {i}: {reserved[i]} / {key}")
            reserved[i] = key
    locks = options.get("locks", {})
    levels = options.get("levels", {})
    assignments = defaultdict(list)
    for t in threads:
        if t.yaml_path:
            assignments[(t.role.split(".")[0], t.yaml_path)].append(t)
    used = set()
    exclusive = set()

    def physical(i):
        return set(cores.get(i, {}).get("siblings") or [i])

    for i in reserved:
        exclusive.update(physical(i))
    placements = {}
    levels_by_path = {}
    locked = set()
    for key, roles in assignments.items():
        level = max(int(levels.get(t.role, t.required_rt)) for t in roles)
        if not 0 <= level <= 3:
            raise ValueError("RT must be 0–3")
        levels_by_path[key] = level
        pins = {int(locks[t.role]) for t in roles if t.role in locks}
        if len(pins) > 1:
            errors.append(f"{key}: conflicting locks")
        if pins:
            locked.add(key)
        if any(i < -1 for i in pins):
            raise ValueError("Invalid CPU id")
        if pins or not automatic:
            i = min(pins) if pins else roles[0].core
            placements[key] = i
            if i >= 0:
                used.add(i)
                if level >= 2:
                    exclusive.update(physical(i))
    last = {}
    devices = {x["bdf"]: x for x in host.get("pci", [])}
    for key in sorted(assignments, key=lambda k: (-levels_by_path[k], k)):
        side, path = key
        if key not in placements:
            level = levels_by_path[key]
            candidates = available - used - exclusive
            if level >= 2:
                candidates = {i for i in candidates if not physical(i) & used}
            node = devices.get(options.get("devices", {}).get(side), {}).get("numa")

            def score(i):
                c = cores[i]
                return (
                    max(0, level - c["rt"]),
                    level < 2 and c["rt"] >= 2,
                    bool(physical(i) & used),
                    node is not None and c["numa"] != node,
                    {"unassigned": 0, "idle": 1, "unknown": 2, "active": 3}[c["irq"]],
                    c["irq_count"],
                    last.get(side) not in (c["l3"] or []),
                    i,
                )

            i = min(candidates, key=score, default=-1)
            placements[key] = i
            if i >= 0:
                used.add(i)
                if level >= 2:
                    exclusive.update(physical(i))
        if placements[key] >= 0:
            last[side] = placements[key]
    rows = []
    for t in threads:
        key = (t.role.split(".")[0], t.yaml_path)
        i = placements.get(key, -1)
        need = int(levels.get(t.role, t.required_rt))
        row = asdict(t)
        issues = []
        if t.yaml_path and i < 0:
            issues.append("unbound")
        elif i >= 0:
            if i not in available:
                errors.append(f"{t.role}: CPU {i} unavailable")
            if i in reserved:
                errors.append(f"{t.role}: CPU {i} reserved for {reserved[i]}")
            if physical(i) & set(reserved):
                issues.append("reserved sibling")
            if (
                any(other != key and j in physical(i) for other, j in placements.items())
                or len(assignments[key]) > 1
            ):
                issues.append("shared core")
            if (cores.get(i, {}).get("rt") or 0) < need:
                issues.append("RT")
        row.update(
            target=i, need=need, actual=cores.get(i, {}).get("rt"), locked=key in locked, issues=issues
        )
        rows.append(row)
    return dict(
        cores=list(cores.values()),
        reserved=reserved,
        threads=rows,
        errors=errors,
        scoped=workload is not None,
    )
