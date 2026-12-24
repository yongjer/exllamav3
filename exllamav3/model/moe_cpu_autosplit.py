"""
Automatic --moe_cpu_split: find the smallest number of tail experts per layer that has to live on the CPU for the
model, its cache and its working memory to fit the VRAM budget.

What a forward pass allocates on top of the weights cannot be predicted reliably from a config, but the autosplit
loader measures it. So the checkpoint headers only provide a starting point and the exact price of moving one expert
per layer; the loader's own verdict (Model_LSMixin.autosplit_report: which module failed, or how much room was left)
decides whether another attempt with a corrected split is worth it. Weights come out of the OS page cache after the
first attempt, and the result is remembered per model and configuration so later loads start from it.
"""

from __future__ import annotations
import hashlib
import json
import os
import tempfile
import torch

from ..util.memory import device_mem_info, free_mem, host_memory_available

AUTO_SPLIT = -1

_MAX_ATTEMPTS = 5
# Physical VRAM left free on top of the autosplit loader's own margin. A split picked by hand rarely ends up exactly at
# the limit, this one always does, and what the process takes after the load (kernels compiled or loaded later, a
# drafter's prefill, allocator fragmentation) used up the loader's margin with NemoChonk-Nano and MTP drafting. 256 MiB
# still failed now and then on a GPU that also drives a desktop, whose share moves by tens of MiB
_EXTRA_MARGIN = 512 << 20
# Starting guess for the transient memory of a forward pass, replaced by the loader's measurement
_FIRST_TRANSIENT = 1 << 30

# Directory of the remembered splits; None = <user cache dir>/exllamav3/moe_cpu_split
AUTO_SPLIT_DIR = None


def parse_split(value) -> int:
    """Value of --moe_cpu_split / EXL3_MOE_CPU_SPLIT: a number of experts per layer, or "auto" """
    if isinstance(value, str) and value.strip().lower() == "auto":
        return AUTO_SPLIT
    value = int(value)
    if value < 0 and value != AUTO_SPLIT:
        raise ValueError("moe_cpu_split must be a number of experts per layer, or auto")
    return value


class SplitCosts:
    """VRAM cost of a model as a function of the split, from the checkpoint headers"""

    def __init__(self, model, draft = None):
        from ..modules.block_sparse_mlp_cpu import BlockSparseMLP_CPU
        from ..modules.hyperconnections import GatedResidual, _gr_int8_enable
        stc = model.config.stc
        gr_int8 = _gr_int8_enable and torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8

        def size(key):
            return sum(stc.get_tensor_sizes(key))

        self.fixed = []             # per top-level module: bytes that stay on the GPU whatever the split
        self.experts = []           # per top-level module: [bytes of expert e, ...] for each splittable layer
        for top in model.modules:
            fixed, layers = 0, []
            if not top.caps.get("prefer_cpu"):
                routed = set()
                for m in top:
                    if isinstance(m, BlockSparseMLP_CPU) and m._cpu_incompatible(split = True) is None \
                            and self._offloadable(stc, m):
                        groups = ([m.gates] if m.gated else []) + [m.ups, m.downs]
                        layers.append([sum(size(g[e].key) for g in groups) for e in range(m.num_experts)])
                        routed.update(id(l) for g in groups for l in g)
                for m in top:
                    if not m.modules and not m.caps.get("prefer_cpu") and id(m) not in routed:
                        s = size(m.key)
                        # EXL3_GR_INT8 halves the fp16 projection tables of tiled GatedResidual sites
                        if gr_int8 and isinstance(m, GatedResidual) and m.hc_mult == 4 and m.hidden_size % 128 == 0:
                            s //= 2
                        fixed += s
                for m in top:
                    fixed += sum(int(l.storage_size()) for l in getattr(m, "cache_layers", ()))
            self.fixed.append(fixed)
            self.experts.append(layers)
        if draft is not None and draft.caps.get("load_with_target"):
            dstc = draft.config.stc
            draft_fixed = 0
            for top in draft.modules:
                if not top.caps.get("prefer_cpu"):
                    for m in top:
                        if not m.modules and not m.caps.get("prefer_cpu"):
                            s = sum(dstc.get_tensor_sizes(m.key))
                            if gr_int8 and isinstance(m, GatedResidual) and m.hc_mult == 4 and m.hidden_size % 128 == 0:
                                s //= 2
                            draft_fixed += s
                        draft_fixed += sum(int(l.storage_size()) for l in getattr(m, "cache_layers", ()))
            if self.fixed:
                self.fixed[-1] += draft_fixed
        sizes = [len(l) for ls in self.experts for l in ls]
        self.max_split = max(sizes) - 1 if sizes else 0

    @staticmethod
    def _offloadable(stc, m) -> bool:
        # The codebook the CPU kernels need, as load_cpu_split probes it
        return stc.has_tensor(m.ups[-1].key + ".mul1")

    def gpu_bytes(self, split: int, first_module: int = 0) -> int:
        """Weights and cache on the GPU with `split` tail experts per layer on the CPU, counting the modules from
        first_module on"""
        return sum(self.fixed[first_module:]) + sum(
            sum(l[:max(1, len(l) - split)]) for ls in self.experts[first_module:] for l in ls
        )

    def cpu_bytes(self, split: int) -> int:
        return sum(sum(l[max(1, len(l) - split):]) for ls in self.experts for l in ls)

    def smallest_split(self, capacity: int) -> int:
        """Smallest split whose GPU share fits in capacity (max_split when none does)"""
        lo, hi = 0, self.max_split
        while lo < hi:
            mid = (lo + hi) // 2
            if self.gpu_bytes(mid) <= capacity:
                hi = mid
            else:
                lo = mid + 1
        return lo


def _capacity(use_per_device, reserve_per_device) -> int:
    """Bytes the split may use over all devices, from the arguments of Model.load"""
    gib = 1024 ** 3
    total = 0
    for i in range(torch.cuda.device_count()):
        free = device_mem_info(i)[0] + torch.cuda.memory_reserved(i) - torch.cuda.memory_allocated(i)
        if use_per_device is not None:
            use = use_per_device if isinstance(use_per_device, (int, float)) else \
                use_per_device[i] if i < len(use_per_device) else 0
            total += min(free, int(use * gib)) if use > 0 else 0
        else:
            reserve = 0.5 if reserve_per_device is None else \
                reserve_per_device if isinstance(reserve_per_device, (int, float)) else \
                reserve_per_device[i] if i < len(reserve_per_device) else 0.5
            total += max(0, free - int(reserve * gib)) if reserve >= 0 else 0
    return total


def _memo_path(model, capacity: int, load_args: dict) -> str:
    """The key holds what decides the fit; capacity is rounded so that a few MiB taken by the desktop don't miss"""
    caches = sorted(
        (type(l).__name__, int(l.storage_size())) for m in model for l in getattr(m, "cache_layers", ())
    )
    draft = load_args.get("draft_model")
    draft_key = os.path.abspath(draft.config.directory) if (draft is not None and draft.caps.get("load_with_target")) else None
    ip = model.config.infer_params
    key = json.dumps([
        os.path.abspath(model.config.directory), capacity >> 28, _EXTRA_MARGIN, caches,
        load_args.get("max_chunk_size"), load_args.get("max_batch_size"),
        draft_key,
        os.environ.get("EXL3_GR_INT8", "0") != "0",
        os.environ.get("EXL3_AUTOSPLIT_MARGIN_MB", "256"),
        bool(getattr(ip, "moe_cpu_pinned_arena", False)),
        os.environ.get("EXL3_MOE_CPU_PROMOTE", "4"),
    ])
    root = AUTO_SPLIT_DIR
    if root is None:
        cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        root = os.path.join(cache, "exllamav3", "moe_cpu_split")
    return os.path.join(root, hashlib.sha1(key.encode()).hexdigest()[:16] + ".json")


def _memo_load(path: str) -> int | None:
    try:
        with open(path) as f:
            return int(json.load(f)["split"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _memo_save(path: str, split: int, directory: str):
    try:
        os.makedirs(os.path.dirname(path), exist_ok = True)
        fd, tmp = tempfile.mkstemp(dir = os.path.dirname(path), suffix = ".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump({"model_dir": os.path.abspath(directory), "split": split}, f)
        os.replace(tmp, path)
    except OSError as e:
        print(f" !! automatic CPU split not saved ({path}): {e}")


def next_split(costs: SplitCosts, split: int, report: dict, too_small: int, fits: int | None) -> int | None:
    """
    The split to try after an attempt, or None when the attempt's outcome stands.

    :param report:
        autosplit_report of the attempt that just ran with `split`

    :param too_small:
        Largest split known not to fit (-1: none)

    :param fits:
        Smallest split known to fit (None: none so far)
    """
    if report["failed_module"] is not None:
        # The modules from the failed one on still need room, and so does the largest transient
        missing = costs.gpu_bytes(split, report["failed_module"])
        want = costs.smallest_split(costs.gpu_bytes(split) - missing)
        new = max(split + 1, want)
        if fits is not None:
            new = min(new, (split + fits + 1) // 2)
            return new if new < fits else None
        return min(new, costs.max_split) if split < costs.max_split else None

    spare = sum(max(0, h) for h in report["headroom"].values())
    new = max(costs.smallest_split(costs.gpu_bytes(split) + spare), too_small + 1)
    # A reload has to buy a visible share of the experts
    return new if split - new > max(1, costs.max_split // 64) else None


def load_auto_split(model, load_args: dict):
    """Generator behind Model.load_gen for infer_params.moe_cpu_split == AUTO_SPLIT"""
    ip = model.config.infer_params
    draft = load_args.get("draft_model")
    costs = SplitCosts(model, draft)
    if not costs.max_split:
        print(" !! moe_cpu_split = auto: no expert layers the CPU can take, loading without a split")
        ip.moe_cpu_split = 0
        yield from model.load_gen(**load_args)
        return
    capacity = _capacity(load_args.get("use_per_device"), load_args.get("reserve_per_device"))
    memo = _memo_path(model, capacity, load_args)
    split = _memo_load(memo)
    if split is None or split > costs.max_split:
        split = costs.smallest_split(capacity - _FIRST_TRANSIENT)

    draft_ip = getattr(draft.config, "infer_params", None) if (draft is not None and draft.caps.get("load_with_target")) else None
    def _reset_split_counters():
        ip.moe_cpu_split_assigned = 0
        ip.moe_cpu_split_capped = ()
        if draft_ip is not None:
            draft_ip.moe_cpu_split_assigned = 0
            draft_ip.moe_cpu_split_capped = ()

    too_small, fits = -1, None
    attempt = 0
    succeeded = False
    model.autosplit_extra_margin = _EXTRA_MARGIN
    try:
        while True:
            attempt += 1
            ram, available = costs.cpu_bytes(split), host_memory_available()
            if available is not None and ram > available and not getattr(ip, "moe_cpu_arena_dir", None):
                raise RuntimeError(
                    f"moe_cpu_split = auto: {split} of {costs.max_split + 1} experts per layer have to go to system "
                    f"RAM ({ram / 1024**3:.1f} GiB), but only {available / 1024**3:.1f} GiB is available. Use a "
                    f"smaller cache or a lower bitrate, or keep them on an SSD with moe_cpu_arena_dir"
                )
            print(f" -- CPU split auto: trying {split} experts per layer on the CPU ({ram / 1024**3:.1f} GiB of RAM)")
            ip.moe_cpu_split = split
            _reset_split_counters()
            error = None
            try:
                yield from model.load_gen(**load_args)
            except RuntimeError as e:
                # Anything but the loader's verdict that the split is too small is not ours to handle
                if "Insufficient VRAM in split" not in str(e):
                    raise
                error = str(e)
            if error is None:
                fits = split if fits is None else min(fits, split)
            else:
                too_small = max(too_small, split)
                # Free VRAM can shrink between attempts (e.g. desktop activity): a previously fitting
                # split that just failed is no longer valid and must be searched upward again
                if fits is not None and split >= fits:
                    fits = None

            new = next_split(costs, split, model.autosplit_report, too_small, fits)
            if attempt >= _MAX_ATTEMPTS and fits is not None:
                new = None
            if new is None:
                if fits is None:
                    raise RuntimeError(
                        f"{error}, even with {split} of {costs.max_split + 1} experts per layer on the CPU"
                    )
                if error is None and fits == split:
                    succeeded = True
                    break
                new = fits      # the last attempt went below what fits: go back
            model.unload()
            if draft is not None and draft.caps.get("load_with_target"):
                draft.unload()
            free_mem()
            split = new
    finally:
        model.autosplit_extra_margin = 0
        # Only a load that succeeded leaves its split in place; any failure restores AUTO_SPLIT
        ip.moe_cpu_split = split if succeeded else AUTO_SPLIT
        if not succeeded:
            _reset_split_counters()
    _memo_save(memo, split, model.config.directory)
    print(f" -- CPU split auto: {split} of {costs.max_split + 1} experts per layer on the CPU")
