# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the PCIe link reported by Linux for each assigned GPU and its ancestors."""

import re
import shutil
import subprocess
from pathlib import Path

PCI_ADDRESS = re.compile(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
LINK_FIELDS = ("current_link_speed", "current_link_width")
PCI_FIELDS = (
    "class",
    "vendor",
    "device",
    "physical_slot",
    "numa_node",
    "max_link_speed",
    "max_link_width",
    *LINK_FIELDS,
    "aer_dev_correctable",
    "aer_dev_nonfatal",
    "aer_dev_fatal",
    "aer_rootport_total_err_cor",
    "aer_rootport_total_err_nonfatal",
    "aer_rootport_total_err_fatal",
)


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def gpu_paths(addresses, pci_root=Path("/sys/bus/pci/devices")):
    paths = {}
    for address in addresses.lower().split():
        if not PCI_ADDRESS.fullmatch(address):
            continue
        domain, location = address.split(":", 1)
        bdf = f"{int(domain, 16):04x}:{location}"
        paths[bdf] = []
        try:
            endpoint = (pci_root / bdf).resolve(strict=True)
        except OSError:
            continue
        # Sysfs symlinks resolve to the topology Linux exposes to this runner.
        paths[bdf] = [
            path
            for path in (endpoint, *endpoint.parents)
            if PCI_ADDRESS.fullmatch(path.name)
        ]
    return paths


def pci_details(bdf):
    if shutil.which("lspci") is None:
        return {"available": False}
    try:
        status = subprocess.run(
            ["lspci", "-Dnnvv", "-s", bdf],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": type(exc).__name__}
    # Keep link and error fields without collecting device serial numbers.
    prefixes = (
        bdf,
        "Physical Slot:",
        "Bus:",
        "LnkCap",
        "LnkCtl",
        "LnkSta",
        "SltCap",
        "SltSta",
        "DevSta",
        "UeSta",
        "CeSta",
        "RootSta",
        "LaneErrStat",
    )
    lines = [
        line.strip()
        for line in status.stdout.splitlines()
        if line.strip().startswith(prefixes)
        or "<access denied>" in line
        or (line.lstrip().startswith("Capabilities:") and "Express" in line)
    ]
    return {
        "returncode": status.returncode,
        "fields": lines,
        "stderr": status.stderr.strip(),
    }


def snapshot(paths):
    dmi = Path("/sys/class/dmi/id")
    cpuinfo = read("/proc/cpuinfo") or ""
    return {
        "system": {
            name: read(dmi / name) for name in ("sys_vendor", "product_name")
        },
        "hypervisor_flag": any(
            line.startswith("flags") and "hypervisor" in line.split()
            for line in cpuinfo.splitlines()
        ),
        "gpu_paths": {
            bdf: [p.name for p in chain] for bdf, chain in paths.items()
        },
        "devices": {
            device.name: {
                "sysfs": {name: read(device / name) for name in PCI_FIELDS},
                "lspci": pci_details(device.name),
            }
            for device in dict.fromkeys(
                p for chain in paths.values() for p in chain
            )
        },
    }
