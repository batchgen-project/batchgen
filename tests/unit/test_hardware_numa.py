"""CPU unit tests for batchgen.hardware.numa against a fake sysfs/procfs tree.

Every reader is pointed at a temporary directory through the module's path
constants, and the syscall/affinity seams are monkeypatched, so the tests run
on any host (including macOS) and never change this process's placement.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from batchgen.hardware import numa


# --------------------------------------------------------------------------- #
#  Fake host                                                                  #
# --------------------------------------------------------------------------- #


class FakeHost:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch):
        self.root = root
        self.node_root = root / "sys/devices/system/node"
        self.pci_root = root / "sys/bus/pci/devices"
        self.status = root / "proc/self/status"
        self.node_root.mkdir(parents=True)
        self.pci_root.mkdir(parents=True)
        self.status.parent.mkdir(parents=True)
        self.affinity: tuple[int, ...] = ()
        self.policy: tuple[int, tuple[int, ...]] | None = (numa.MPOL_DEFAULT, ())
        self.set_calls: list[tuple[int, tuple[int, ...]]] = []
        self.affinity_calls: list[tuple[int, ...]] = []
        monkeypatch.setattr(numa, "SYSFS_NODE_ROOT", str(self.node_root))
        monkeypatch.setattr(numa, "SYSFS_PCI_DEVICES_ROOT", str(self.pci_root))
        monkeypatch.setattr(numa, "PROC_SELF_STATUS", str(self.status))
        monkeypatch.setattr(numa, "_sched_getaffinity", lambda: self.affinity)
        monkeypatch.setattr(numa, "_sched_setaffinity", self._set_affinity)
        monkeypatch.setattr(numa, "_get_mempolicy", lambda flags=0: self.policy)
        monkeypatch.setattr(numa, "set_mempolicy", self._set_mempolicy)
        monkeypatch.setattr(numa, "numa_syscalls_available", lambda: True)
        monkeypatch.setattr(numa, "_nvml_bus_ids", lambda identifiers: None)

    def _set_affinity(self, cpus):
        self.affinity_calls.append(tuple(sorted(cpus)))

    def _set_mempolicy(self, mode, nodes=()):
        self.set_calls.append((mode, tuple(nodes)))
        self.policy = (mode, tuple(nodes))

    def nodes(self, cpus_by_node: dict[int, str], online: str | None = None) -> None:
        for node, cpulist in cpus_by_node.items():
            directory = self.node_root / f"node{node}"
            directory.mkdir(exist_ok=True)
            (directory / "cpulist").write_text(cpulist + "\n")
        (self.node_root / "online").write_text(
            (online if online is not None else ",".join(map(str, sorted(cpus_by_node)))) + "\n"
        )
        self.affinity = numa.parse_cpulist(",".join(c for c in cpus_by_node.values() if c))

    def mems_allowed(self, text: str) -> None:
        self.status.write_text(
            f"Name:\tpython3\nCpus_allowed_list:\t0-63\nMems_allowed:\t00000003\nMems_allowed_list:\t{text}\n"
        )

    def gpu(self, address: str, numa_node: str | None) -> None:
        directory = self.pci_root / address
        directory.mkdir()
        if numa_node is not None:
            (directory / "numa_node").write_text(numa_node + "\n")


@pytest.fixture
def host(tmp_path, monkeypatch) -> FakeHost:
    return FakeHost(tmp_path, monkeypatch)


TWO_SOCKETS = {0: "0-3,8-11", 1: "4-7,12-15"}


# --------------------------------------------------------------------------- #
#  Parsers and topology readers                                               #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0-3,8,10-11\n", (0, 1, 2, 3, 8, 10, 11)),
        ("", ()),
        ("\n", ()),
        ("5", (5,)),
        ("3,1,2", (1, 2, 3)),
    ],
)
def test_parse_cpulist(text, expected):
    assert numa.parse_cpulist(text) == expected


@pytest.mark.parametrize("text", ["a-b", "3-1", "-1"])
def test_parse_cpulist_rejects_malformed(text):
    with pytest.raises(ValueError):
        numa.parse_cpulist(text)


def test_online_nodes_and_cpulists(host):
    host.nodes(TWO_SOCKETS)
    assert numa.online_numa_nodes() == (0, 1)
    assert numa.node_cpulist(1) == (4, 5, 6, 7, 12, 13, 14, 15)
    assert numa.node_cpulist(7) == ()


def test_no_numa_sysfs_means_no_facts(host):
    assert numa.online_numa_nodes() == ()
    assert numa.cpuset_mems_allowed() is None


def test_cpuset_mems_allowed(host):
    host.mems_allowed("0")
    assert numa.cpuset_mems_allowed() == (0,)
    host.status.write_text("Name:\tpython3\n")
    assert numa.cpuset_mems_allowed() is None


def test_active_membind_detects_only_mpol_bind(host):
    host.policy = (numa.MPOL_BIND, (1,))
    assert numa.active_membind_nodes() == (1,)
    host.policy = (numa.MPOL_INTERLEAVE, (0, 1))
    assert numa.active_membind_nodes() is None
    host.policy = (numa.MPOL_DEFAULT, ())
    assert numa.active_membind_nodes() is None
    host.policy = None
    assert numa.active_membind_nodes() is None


def test_get_mempolicy_strips_mode_flags(monkeypatch):
    """A static-nodes BIND (numactl --membind with MPOL_F_STATIC_NODES)
    is still a BIND: the flag bits are masked off the returned mode."""

    class FakeLibc:
        def syscall(self, number, mode_ref, mask, maxnode, addr, flags):
            mode_ref._obj.value = numa.MPOL_BIND | (1 << 15)
            mask[0] = 0b10
            return 0

    monkeypatch.setattr(numa, "_numa_syscall_number", lambda table: 239)
    monkeypatch.setattr(numa, "_libc", lambda: FakeLibc())
    assert numa._get_mempolicy(0) == (numa.MPOL_BIND, (1,))


# --------------------------------------------------------------------------- #
#  Resolution and validation                                                  #
# --------------------------------------------------------------------------- #


def test_resolve_defaults_to_every_usable_node(host):
    host.nodes(TWO_SOCKETS)
    host.mems_allowed("0-1")
    assert numa.resolve_effective_numa_nodes() == (0, 1)


def test_resolve_respects_cpuset_mems_allowed(host):
    host.nodes(TWO_SOCKETS)
    host.mems_allowed("1")
    assert numa.resolve_effective_numa_nodes() == (1,)


def test_resolve_preserves_numactl_membind(host):
    """numactl --membind=0 must not be widened back to the cpuset's nodes."""
    host.nodes(TWO_SOCKETS)
    host.mems_allowed("0-1")
    host.policy = (numa.MPOL_BIND, (0,))
    assert numa.resolve_effective_numa_nodes() == (0,)


def test_resolve_drops_nodes_without_usable_cpus(host):
    """numactl --cpunodebind=1: node 0's CPUs are outside the affinity, so
    pinned first-touch could never place a page there."""
    host.nodes(TWO_SOCKETS)
    host.mems_allowed("0-1")
    host.affinity = numa.parse_cpulist(TWO_SOCKETS[1])
    assert numa.resolve_effective_numa_nodes() == (1,)


def test_resolve_drops_cpuless_memory_node(host):
    host.nodes({0: "0-3", 1: "4-7", 2: ""})
    host.mems_allowed("0-2")
    assert numa.resolve_effective_numa_nodes() == (0, 1)


def test_resolve_refuses_contradictory_constraints(host):
    host.nodes(TWO_SOCKETS)
    host.mems_allowed("1")
    host.policy = (numa.MPOL_BIND, (0,))
    with pytest.raises(numa.NumaPlacementError, match="no NUMA node is usable"):
        numa.resolve_effective_numa_nodes()


def test_resolve_without_numa_sysfs_is_unrestricted(host):
    assert numa.resolve_effective_numa_nodes() == ()


def test_resolve_validates_explicit_nodes(host):
    host.nodes(TWO_SOCKETS)
    host.mems_allowed("0-1")
    assert numa.resolve_effective_numa_nodes([1]) == (1,)
    with pytest.raises(numa.NumaPlacementError, match="not online"):
        numa.resolve_effective_numa_nodes([2])


def test_validate_names_every_problem(host):
    host.nodes({0: "0-3", 1: "4-7", 2: "8-11"}, online="0-2")
    host.mems_allowed("0-1")
    host.affinity = (0, 1, 2, 3, 8, 9)
    with pytest.raises(numa.NumaPlacementError) as refusal:
        numa.validate_allowed_numa_nodes([0, 1, 2, 3])
    message = str(refusal.value)
    assert "node 3 is not online" in message
    assert "node 2 is outside the cpuset's Mems_allowed" in message
    assert "node 1 has no CPU in this process's affinity" in message
    assert "node 0" not in message.split(":", 1)[1].replace("[0, 1, 2, 3]", "")


@pytest.mark.parametrize("bad", [[], [0, 0], [-1], [True], [1.5]])
def test_validate_rejects_malformed_sets(host, bad):
    host.nodes(TWO_SOCKETS)
    with pytest.raises(numa.NumaPlacementError):
        numa.validate_allowed_numa_nodes(bad)


def test_validate_without_topology_refuses(host):
    with pytest.raises(numa.NumaPlacementError, match="exposes no NUMA topology"):
        numa.validate_allowed_numa_nodes([0])


def test_validate_returns_sorted(host):
    host.nodes(TWO_SOCKETS)
    assert numa.validate_allowed_numa_nodes([1, 0]) == (0, 1)


# --------------------------------------------------------------------------- #
#  Per-node meminfo                                                           #
# --------------------------------------------------------------------------- #


MEMINFO = """\
Node 1 MemTotal:       1000 kB
Node 1 MemFree:         300 kB
Node 1 MemUsed:         700 kB
Node 1 FilePages:       250 kB
Node 1 Shmem:           200 kB
Node 1 SReclaimable:     40 kB
Node 1 HugePages_Total:     8
Node 1 HugePages_Free:      2
"""


def test_numa_node_meminfo_parses_bytes_and_counts(host):
    host.nodes(TWO_SOCKETS)
    (host.node_root / "node1" / "meminfo").write_text(MEMINFO)
    info = numa.numa_node_meminfo(1)
    assert info.node == 1
    assert info.mem_total_bytes == 1000 * 1024
    assert info.mem_free_bytes == 300 * 1024
    assert info.file_pages_bytes == 250 * 1024
    assert info.shmem_bytes == 200 * 1024
    assert info.sreclaimable_bytes == 40 * 1024
    assert info.fields["HugePages_Total"] == 8
    assert info.fields["MemUsed"] == 700 * 1024
    # Shmem sits inside FilePages and is not reclaimable:
    # 1000 - 300 - (250 - 200) - 40 = 610 kB.
    assert info.nonreclaimable_bytes == 610 * 1024


def test_numa_node_meminfo_missing_node(host):
    host.nodes(TWO_SOCKETS)
    with pytest.raises(numa.NumaPlacementError, match="no readable meminfo"):
        numa.numa_node_meminfo(0)


def test_numa_node_meminfo_missing_field(host):
    host.nodes(TWO_SOCKETS)
    (host.node_root / "node0" / "meminfo").write_text("Node 0 MemTotal: 10 kB\n")
    with pytest.raises(numa.NumaPlacementError, match="lacks MemFree"):
        numa.numa_node_meminfo(0)


def test_numa_node_meminfo_wrong_node(host):
    host.nodes(TWO_SOCKETS)
    (host.node_root / "node0" / "meminfo").write_text(MEMINFO)
    with pytest.raises(numa.NumaPlacementError, match="reports node 1"):
        numa.numa_node_meminfo(0)


# --------------------------------------------------------------------------- #
#  GPU PCIe affinity                                                          #
# --------------------------------------------------------------------------- #


SMI = (
    "0, GPU-aaaa, 00000000:1B:00.0\n"
    "1, GPU-bbbb, 00000000:9C:00.0\n"
)


def _smi(monkeypatch, output=SMI, calls=None):
    def run(argv):
        if calls is not None:
            calls.append(tuple(argv))
        return output

    monkeypatch.setattr(numa, "_run_nvidia_smi", run)


@pytest.mark.parametrize(
    ("bus_id", "address"),
    [
        ("00000000:1B:00.0", "0000:1b:00.0"),
        ("0000:9c:00.0", "0000:9c:00.0"),
        ("00000001:0A:1F.7", "0001:0a:1f.7"),
    ],
)
def test_sysfs_pci_address(bus_id, address):
    assert numa.sysfs_pci_address(bus_id) == address


@pytest.mark.parametrize("bus_id", ["garbage", "zz:1b:00.0", "0000:1b"])
def test_sysfs_pci_address_rejects(bus_id):
    with pytest.raises(numa.NumaPlacementError):
        numa.sysfs_pci_address(bus_id)


def test_gpu_numa_nodes_by_uuid_and_index(host, monkeypatch):
    host.nodes(TWO_SOCKETS)
    host.gpu("0000:1b:00.0", "0")
    host.gpu("0000:9c:00.0", "1")
    calls = []
    _smi(monkeypatch, calls=calls)
    assert numa.gpu_numa_nodes(["GPU-bbbb", 0]) == {"GPU-bbbb": 1, "0": 0}
    assert calls == [("nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader")]


def test_gpu_numa_nodes_prefers_nvml(host, monkeypatch):
    host.nodes(TWO_SOCKETS)
    host.gpu("0000:9c:00.0", "1")
    monkeypatch.setattr(numa, "_nvml_bus_ids", lambda ids: {i: "00000000:9C:00.0" for i in ids})
    monkeypatch.setattr(numa, "_run_nvidia_smi", lambda argv: pytest.fail("nvidia-smi must not run"))
    assert numa.gpu_numa_nodes(["GPU-bbbb"]) == {"GPU-bbbb": 1}


def test_gpu_unknown_affinity_on_single_numa_host_is_node_zero(host, monkeypatch):
    host.nodes({0: "0-15"})
    host.gpu("0000:1b:00.0", "-1")
    _smi(monkeypatch)
    assert numa.gpu_numa_nodes(["GPU-aaaa"]) == {"GPU-aaaa": 0}


def test_gpu_unknown_affinity_on_multi_numa_host_fails_loud(host, monkeypatch):
    host.nodes(TWO_SOCKETS)
    host.gpu("0000:1b:00.0", "-1")
    _smi(monkeypatch)
    with pytest.raises(numa.NumaPlacementError, match="refusing to guess"):
        numa.gpu_numa_nodes(["GPU-aaaa"])


def test_gpu_missing_numa_node_file_on_multi_numa_host_fails_loud(host, monkeypatch):
    host.nodes(TWO_SOCKETS)
    host.gpu("0000:1b:00.0", None)
    _smi(monkeypatch)
    with pytest.raises(numa.NumaPlacementError, match="missing"):
        numa.gpu_numa_nodes(["0"])


def test_gpu_on_offline_node_fails(host, monkeypatch):
    host.nodes({0: "0-7"})
    host.gpu("0000:1b:00.0", "3")
    _smi(monkeypatch)
    with pytest.raises(numa.NumaPlacementError, match="not online"):
        numa.gpu_numa_nodes(["GPU-aaaa"])


def test_gpu_not_listed_fails(host, monkeypatch):
    host.nodes(TWO_SOCKETS)
    _smi(monkeypatch)
    with pytest.raises(numa.NumaPlacementError, match="lists no GPU"):
        numa.gpu_numa_nodes(["GPU-zzzz"])


def test_gpu_nvidia_smi_failure_fails(host, monkeypatch):
    host.nodes(TWO_SOCKETS)

    def run(argv):
        raise subprocess.CalledProcessError(9, argv)

    monkeypatch.setattr(numa, "_run_nvidia_smi", run)
    with pytest.raises(numa.NumaPlacementError, match="cannot resolve GPU PCIe affinity"):
        numa.gpu_numa_nodes(["0"])


def test_gpu_numa_nodes_empty():
    assert numa.gpu_numa_nodes([]) == {}


# --------------------------------------------------------------------------- #
#  Applying a placement                                                       #
# --------------------------------------------------------------------------- #


def test_bind_single_node_uses_mpol_bind(host):
    host.nodes(TWO_SOCKETS)
    host.mems_allowed("0-1")
    assert numa.bind_process_or_thread_to_numa([1]) is True
    assert host.affinity_calls == [(4, 5, 6, 7, 12, 13, 14, 15)]
    assert host.set_calls == [(numa.MPOL_BIND, (1,))]


def test_bind_several_nodes_interleaves(host):
    host.nodes(TWO_SOCKETS)
    host.mems_allowed("0-1")
    assert numa.bind_process_or_thread_to_numa([0, 1]) is True
    assert host.affinity_calls == [tuple(range(16))]
    assert host.set_calls == [(numa.MPOL_INTERLEAVE, (0, 1))]


def test_bind_intersects_inherited_affinity(host):
    host.nodes(TWO_SOCKETS)
    host.mems_allowed("0-1")
    host.affinity = (0, 1, 4)
    assert numa.bind_process_or_thread_to_numa([0]) is True
    assert host.affinity_calls == [(0, 1)]


def test_bind_strict_raises_and_lenient_reports(host, caplog):
    host.nodes(TWO_SOCKETS)
    host.mems_allowed("0")
    with pytest.raises(numa.NumaPlacementError, match="Mems_allowed"):
        numa.bind_process_or_thread_to_numa([1])
    assert numa.bind_process_or_thread_to_numa([1], strict=False) is False
    assert host.affinity_calls == [] and host.set_calls == []
    assert "NUMA binding not applied" in caplog.text


def test_bind_kernel_refusal_is_a_placement_error(host, monkeypatch):
    host.nodes(TWO_SOCKETS)

    def refuse(mode, nodes=()):
        raise OSError(22, "set_mempolicy refused")

    monkeypatch.setattr(numa, "set_mempolicy", refuse)
    with pytest.raises(numa.NumaPlacementError, match="refused"):
        numa.bind_process_or_thread_to_numa([0])
    assert numa.bind_process_or_thread_to_numa([0], strict=False) is False


def test_placement_mode():
    assert numa.placement_mode([3]) == numa.MPOL_BIND
    assert numa.placement_mode([0, 1]) == numa.MPOL_INTERLEAVE
    with pytest.raises(numa.NumaPlacementError):
        numa.placement_mode([])


def test_task_mempolicy_restores_previous_binding(host):
    """A thread under numactl --membind=0 gets its binding back, not
    MPOL_DEFAULT, when the temporary interleave ends."""
    host.policy = (numa.MPOL_BIND, (0,))
    with numa.task_mempolicy(numa.MPOL_INTERLEAVE, (0, 1)) as applied:
        assert applied is True
        assert host.policy == (numa.MPOL_INTERLEAVE, (0, 1))
    assert host.set_calls[-1] == (numa.MPOL_BIND, (0,))


def test_task_mempolicy_restores_default(host):
    with numa.task_mempolicy(numa.MPOL_INTERLEAVE, (0, 1)):
        pass
    assert host.set_calls == [(numa.MPOL_INTERLEAVE, (0, 1)), (numa.MPOL_DEFAULT, ())]


def test_task_mempolicy_refusal_runs_body(host, monkeypatch, caplog):
    def refuse(mode, nodes=()):
        raise OSError(22, "refused")

    monkeypatch.setattr(numa, "set_mempolicy", refuse)
    ran = []
    with numa.task_mempolicy(numa.MPOL_INTERLEAVE, (0, 1)) as applied:
        ran.append(applied)
    assert ran == [False]
    assert "existing mempolicy" in caplog.text


def test_set_mempolicy_requires_nodes_for_binding_modes(monkeypatch):
    monkeypatch.setattr(numa, "_numa_syscall_number", lambda table: 238)
    with pytest.raises(numa.NumaPlacementError, match="needs at least one node"):
        numa.set_mempolicy(numa.MPOL_BIND, ())


def test_set_mempolicy_unavailable_off_linux(monkeypatch):
    monkeypatch.setattr(numa, "_numa_syscall_number", lambda table: None)
    with pytest.raises(numa.NumaPlacementError, match="unavailable"):
        numa.set_mempolicy(numa.MPOL_BIND, (0,))


def test_set_mempolicy_builds_multiword_mask(monkeypatch):
    seen = {}

    class FakeLibc:
        def syscall(self, number, mode, mask, maxnode):
            seen["mode"] = mode.value
            seen["words"] = list(mask)
            seen["maxnode"] = maxnode.value
            return 0

    monkeypatch.setattr(numa, "_numa_syscall_number", lambda table: 238)
    monkeypatch.setattr(numa, "_libc", lambda: FakeLibc())
    numa.set_mempolicy(numa.MPOL_INTERLEAVE, (1, 65))
    assert seen == {"mode": numa.MPOL_INTERLEAVE, "words": [0b10, 0b10], "maxnode": 129}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="real NUMA syscalls need Linux")
def test_real_host_readers_are_consistent():
    """On a Linux host the live readers agree with each other."""
    online = numa.online_numa_nodes()
    if not online:
        pytest.skip("kernel without NUMA sysfs")
    resolved = numa.resolve_effective_numa_nodes()
    assert set(resolved) <= set(online)
    info = numa.numa_node_meminfo(resolved[0])
    assert info.mem_total_bytes > 0


# --------------------------------------------------------------------------- #
#  weight_store_staging delegates to this module                              #
# --------------------------------------------------------------------------- #


def test_weight_store_staging_has_no_private_syscall_wrapper():
    source = Path(numa.__file__).parent.parent / "server" / "weight_store_staging.py"
    text = source.read_text()
    assert "_SYS_SET_MEMPOLICY" not in text
    assert "libc.syscall" not in text
    assert "from batchgen.hardware import numa" in text


def test_staging_interleave_uses_effective_nodes(host):
    from batchgen.server import weight_store_staging

    host.nodes(TWO_SOCKETS)
    host.mems_allowed("0-1")
    with weight_store_staging.interleave_all_nodes():
        assert host.policy == (numa.MPOL_INTERLEAVE, (0, 1))
    assert host.policy == (numa.MPOL_DEFAULT, ())


def test_staging_interleave_is_noop_when_membind_narrows_to_one_node(host):
    from batchgen.server import weight_store_staging

    host.nodes(TWO_SOCKETS)
    host.mems_allowed("0-1")
    host.policy = (numa.MPOL_BIND, (1,))
    with weight_store_staging.interleave_all_nodes():
        assert host.policy == (numa.MPOL_BIND, (1,))
    assert host.set_calls == []
