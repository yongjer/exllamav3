"""
Disk-backed expert arena (moe_cpu_arena_dir) and the cgroup-aware host memory guard. No GPU or model needed.
"""

import os
from types import SimpleNamespace
import pytest
import torch

from exllamav3.model.moe_cpu_host import MoeCpuHost, _HugeArena, _disk_arena_ram_budget, check_arena_dir
from exllamav3.util import memory

pytestmark = pytest.mark.nogpu

GIB = 1 << 30


@pytest.fixture
def small_chunks(monkeypatch):
    monkeypatch.setattr(_HugeArena, "CHUNK_BYTES", 4 << 20)


def test_disk_arena_holds_the_same_data(small_chunks, tmp_path):
    torch.manual_seed(0)
    tensors = [torch.randint(-(1 << 15), 1 << 15, (32, 32, 64), dtype = torch.int16) for _ in range(100)]
    ram, disk = _HugeArena(), _HugeArena(disk_dir = str(tmp_path))
    pairs = []
    for i, t in enumerate(tensors):
        kwargs = {"band_swizzle": 2, "planar": True} if i % 2 else {}
        assert ram.reserve(t.numel() * 2) == disk.reserve(t.numel() * 2)
        pairs.append((ram.rehome(t, **kwargs), disk.rehome(t, **kwargs)))
    assert len(disk.chunks) > 1
    for a, b in pairs:
        assert torch.equal(a, b)
    # Views stay writable: placement swaps install experts in place
    pairs[0][1].copy_(pairs[1][1])
    assert torch.equal(pairs[0][1], pairs[1][1])
    # Unnamed files: nothing to clean up, even after a crash
    assert os.listdir(tmp_path) == []


def test_disk_arena_does_not_count_against_ram(small_chunks, tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "host_memory_available", lambda: 0)
    t = torch.zeros((32, 32, 64), dtype = torch.int16)
    with pytest.raises(RuntimeError, match = "moe_cpu_arena_dir"):
        _HugeArena().rehome(t)
    _HugeArena(disk_dir = str(tmp_path)).rehome(t)


def test_arena_dir_checks(tmp_path):
    with pytest.raises(ValueError, match = "not a directory"):
        check_arena_dir(str(tmp_path / "missing"))
    if os.path.isdir("/dev/shm"):
        with pytest.raises(ValueError, match = "held in RAM"):
            check_arena_dir("/dev/shm")


def test_excludes_pinned_arena(tmp_path):
    ip = SimpleNamespace(moe_cpu_pinned_arena = True, moe_cpu_arena_dir = str(tmp_path))
    with pytest.raises(ValueError, match = "mutually exclusive"):
        MoeCpuHost(SimpleNamespace(infer_params = ip, directory = str(tmp_path)))


def make_group(path, limit, current, active_file = 0, inactive_file = 0):
    path.mkdir(parents = True, exist_ok = True)
    (path / "memory.max").write_text(f"{limit}\n")
    (path / "memory.current").write_text(f"{current}\n")
    (path / "memory.stat").write_text(f"anon 1\nactive_file {active_file}\ninactive_file {inactive_file}\n")


def test_cgroup_limit(tmp_path):
    root, proc = tmp_path / "cgroup", tmp_path / "self"
    get = lambda: memory._cgroup_memory_available(str(proc), str(root))
    assert get() is None                                    # no such file (Windows, macOS)
    proc.write_text("0::/a/b\n")
    root.mkdir()
    assert get() is None                                    # no limits anywhere
    make_group(root / "a" / "b", "max", 5 * GIB)
    assert get() is None
    make_group(root / "a", 16 * GIB, 10 * GIB, GIB, 2 * GIB)
    assert get() == 9 * GIB                                 # a parent's limit applies; page cache is reclaimable
    make_group(root / "a" / "b", 8 * GIB, 5 * GIB)
    assert get() == 3 * GIB                                 # the tightest one wins
    make_group(root / "a" / "b", 8 * GIB, 9 * GIB)
    assert get() == 0
    proc.write_text("0::/\n")                               # inside a container's cgroup namespace
    make_group(root, 4 * GIB, GIB)
    assert get() == 3 * GIB
    proc.write_text("4:memory:/a\n")                        # cgroup v1 only
    assert get() is None


def test_host_memory_available_honours_the_limit(monkeypatch):
    monkeypatch.setattr(memory, "_cgroup_memory_available", lambda: None)
    whole = memory.host_memory_available()
    if not os.path.exists("/proc/meminfo"):
        pytest.skip("needs /proc/meminfo")
    monkeypatch.setattr(memory, "_cgroup_memory_available", lambda: 123)
    assert memory.host_memory_available() == 123 < whole


def test_disk_arena_ram_budget(monkeypatch):
    import exllamav3.model.moe_cpu_host as mch
    monkeypatch.setattr(mch, "host_memory_available", lambda: 10 * GIB)
    monkeypatch.delenv("EXL3_MOE_ARENA_RAM_MB", raising = False)
    assert _disk_arena_ram_budget() == 10 * GIB - (5632 << 20)
    monkeypatch.setattr(mch, "host_memory_available", lambda: 5 * GIB)
    assert _disk_arena_ram_budget() == 0
    monkeypatch.setenv("EXL3_MOE_ARENA_RAM_MB", "0")
    monkeypatch.setattr(mch, "host_memory_available", lambda: 16 * GIB)
    assert _disk_arena_ram_budget() == 0
    monkeypatch.setenv("EXL3_MOE_ARENA_RAM_MB", "3072")
    assert _disk_arena_ram_budget() == 3072 << 20
    monkeypatch.setattr(mch, "host_memory_available", lambda: 4 * GIB)
    assert _disk_arena_ram_budget() == 2 * GIB


@pytest.mark.parametrize("spill_mode", ["budget", "ram_guard"])
def test_hybrid_ram_and_ssd_placement_and_spill(small_chunks, tmp_path, monkeypatch, spill_mode):
    """Hot CPU experts land in the anonymous RAM arena while the cold tail (or any RAM-guard trip)
    spills to SSD, keeping identical data and still promoting already-filled RAM chunks."""
    import multiprocessing as mp
    from multiprocessing import shared_memory
    import exllamav3.model.moe_cpu_host as mch
    import exllamav3.loader.safetensors as st_mod
    import exllamav3.ext as ext_mod
    import exllamav3.util.misc as misc_mod

    torch.manual_seed(42)
    n_experts = 4
    tensors = {}
    for e in range(n_experts):
        for p in ("g", "u", "d"):
            k = f"l0.e{e}.{p}"
            tensors[k + ".trellis"] = torch.randint(-(1 << 15), 1 << 15, (4, 4, 64), dtype = torch.int16)
            tensors[k + ".suh"] = torch.randn(64, dtype = torch.float16)
            tensors[k + ".svh"] = torch.randn(64, dtype = torch.float16)

    class _FakeSTC:
        def __init__(self, _dir): pass
        def begin_deferred_load(self): pass
        def end_deferred_load(self): pass
        def close(self): pass
        def get_tensor(self, key, device, optional = False, float2half = False):
            t = tensors.get(key)
            if t is None:
                if optional:
                    return None
                raise KeyError(key)
            return t.clone()

    created_arenas = []
    promoted_arenas = []
    orig_init = _HugeArena.__init__
    orig_promote = _HugeArena.promote_hugepages
    orig_rehome = _HugeArena.rehome

    def _track_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        created_arenas.append(self)

    def _track_promote(self):
        promoted_arenas.append(self)
        orig_promote(self)

    ram_rehome_calls = [0]
    def _maybe_trip_rehome(self, t, *args, **kwargs):
        if spill_mode == "ram_guard" and self.disk_dir is None:
            ram_rehome_calls[0] += 1
            # Succeed for expert 0 (12 calls: 3 trellis + 3x3 aux including None bias), trip on expert 1
            if ram_rehome_calls[0] > 12:
                raise OSError("simulated anonymous mmap failure")
        return orig_rehome(self, t, *args, **kwargs)

    made_layers = []
    class _FakeCext:
        def exl3_moe_cpu_swizzle_group(self, k): return 0
        def exl3_moe_cpu_planar_layout(self, k): return False
        def exl3_moe_cpu_set_prof(self, v): pass
        def exl3_moe_cpu_worker_run(self, *args): pass
        def exl3_moe_cpu_make_layer(self, g_tr, g_suh, g_svh, u_tr, u_suh, u_svh, d_tr, d_suh, d_svh, *rest):
            made_layers.append((g_tr, u_tr, d_tr))

    monkeypatch.setattr(st_mod, "SafetensorsCollection", _FakeSTC)
    monkeypatch.setattr(ext_mod, "exllamav3_ext", _FakeCext())
    monkeypatch.setattr(misc_mod, "install_parent_death_signal", lambda: None)
    monkeypatch.setattr(mch, "_disk_arena_ram_budget", lambda: 1 << 30)
    monkeypatch.setattr(_HugeArena, "__init__", _track_init)
    monkeypatch.setattr(_HugeArena, "promote_hugepages", _track_promote)
    monkeypatch.setattr(_HugeArena, "rehome", _maybe_trip_rehome)

    # Size of one expert = 3 * (4*4*64*2 + 64*2 + 64*2) = 3 * (2048 + 256) = 6912 B
    one_expert_bytes = 3 * (4 * 4 * 64 * 2 + 64 * 2 + 64 * 2)
    hot_ram_bytes = one_expert_bytes * 2 if spill_mode == "budget" else one_expert_bytes * n_experts

    parent_conn, child_conn = mp.Pipe()
    shm = shared_memory.SharedMemory(create = True, size = 4096)
    try:
        spec = dict(
            gate_keys = [f"l0.e{e}.g" for e in range(n_experts)],
            up_keys = [f"l0.e{e}.u" for e in range(n_experts)],
            down_keys = [f"l0.e{e}.d" for e in range(n_experts)],
            activation = 0, act_limit = 0.0, act_limit2 = 0.0,
            hot_ram_bytes = hot_ram_bytes,
        )
        layout = dict(
            num_slots = 1, slot_size = 64, cap_rows = 1, max_hi = 64, max_ho = 64,
            max_topk = 1, wstage_off = 0, num_wslots = 0, wslot_size = 0, cpu_prof = False,
        )
        parent_conn.send(("layer", spec))
        parent_conn.send(("start", shm.name, layout))
        parent_conn.send(("quit",))

        mch._moe_cpu_child_main(child_conn, str(tmp_path), 1, 1, arena_dir = str(tmp_path))
        ack = parent_conn.recv()
        assert ack[0] == "ok"

        # Two arenas created: disk arena and anonymous RAM arena
        assert len(created_arenas) == 2
        disk_a, ram_a = created_arenas
        assert disk_a.disk_dir == str(tmp_path)
        assert ram_a.disk_dir is None
        assert len(ram_a.chunks) >= 1
        assert len(disk_a.chunks) >= 1

        # Verify every expert's trellis matches source bit-for-bit, and check RAM vs SSD placement
        import ctypes
        g_tr, u_tr, d_tr = made_layers[0]
        def _span(mm):
            base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            return (base, base + len(mm))
        ram_ptrs = [_span(c) for c in ram_a.chunks]
        disk_ptrs = [_span(c) for c in disk_a.chunks]
        in_ram = lambda t: any(lo <= t.data_ptr() < hi for lo, hi in ram_ptrs)
        in_disk = lambda t: any(lo <= t.data_ptr() < hi for lo, hi in disk_ptrs)

        expected_ram = 2 if spill_mode == "budget" else 1
        for e in range(n_experts):
            assert torch.equal(g_tr[e], tensors[f"l0.e{e}.g.trellis"])
            assert torch.equal(u_tr[e], tensors[f"l0.e{e}.u.trellis"])
            assert torch.equal(d_tr[e], tensors[f"l0.e{e}.d.trellis"])
            if e < expected_ram:
                assert in_ram(g_tr[e]) and in_ram(u_tr[e]) and in_ram(d_tr[e])
            else:
                assert in_disk(g_tr[e]) and in_disk(u_tr[e]) and in_disk(d_tr[e])

        # Wait briefly for the background _promote_all daemon thread to call promote_hugepages on BOTH arenas
        import time
        deadline = time.time() + 2.0
        while ram_a not in promoted_arenas and time.time() < deadline:
            time.sleep(0.01)
        assert disk_a in promoted_arenas
        assert ram_a in promoted_arenas
    finally:
        parent_conn.close()
        child_conn.close()
        shm.close()
        shm.unlink()
