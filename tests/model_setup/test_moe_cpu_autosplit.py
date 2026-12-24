"""
Automatic --moe_cpu_split (exllamav3/model/moe_cpu_autosplit.py): the search over load attempts, against a simulated
loader with a transient the headers know nothing about. No GPU or model needed.
"""

from types import SimpleNamespace
import pytest

import exllamav3.model.moe_cpu_autosplit as mas
from exllamav3.model.moe_cpu_autosplit import AUTO_SPLIT, SplitCosts, load_auto_split, next_split, parse_split

pytestmark = pytest.mark.nogpu

MIB = 1 << 20


def make_costs(layers = 40, experts = 256, expert_bytes = 2 * MIB, fixed = 100 * MIB):
    c = SplitCosts.__new__(SplitCosts)
    c.fixed = [fixed] * layers
    c.experts = [[[expert_bytes] * experts] for _ in range(layers)]
    c.max_split = experts - 1 if experts else 0
    return c


class FakeModel:
    """Loads module by module like the autosplit loader: a module that leaves no room for the transient fails"""

    def __init__(self, costs, capacity, transient, other_error = None):
        self.costs, self.capacity, self.transient, self.other_error = costs, capacity, transient, other_error
        self.config = SimpleNamespace(directory = "/fake", infer_params = SimpleNamespace(moe_cpu_split = AUTO_SPLIT))
        self.tried, self.unloads, self.loaded = [], 0, False
        self.modules = []

    def __iter__(self):
        return iter(())

    def fits(self, split):
        return self.costs.gpu_bytes(split) + self.transient <= self.capacity

    def load_gen(self, **kwargs):
        assert not self.loaded, "attempt started without unloading the previous one"
        split = self.config.infer_params.moe_cpu_split
        self.tried.append(split)
        self.loaded = True
        yield 0, 1
        if self.other_error:
            raise self.other_error
        total = self.costs.gpu_bytes(split)
        for i in range(len(self.costs.fixed)):
            done = total - self.costs.gpu_bytes(split, i + 1)
            if done + self.transient > self.capacity:
                self.autosplit_report = {"failed_module": i, "headroom": {}, "max_transient": {0: self.transient}}
                raise RuntimeError("Insufficient VRAM in split for model and cache")
        self.autosplit_report = {
            "failed_module": None, "headroom": {0: self.capacity - total - self.transient}, "max_transient": {},
        }

    def unload(self):
        self.loaded = False
        self.unloads += 1


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.setattr(mas, "AUTO_SPLIT_DIR", str(tmp_path))
    monkeypatch.setattr(mas, "free_mem", lambda: None)
    monkeypatch.setattr(mas, "host_memory_available", lambda: 1 << 40)

    def run(model, load_args = None):
        monkeypatch.setattr(mas, "SplitCosts", lambda m, draft = None: model.costs)
        monkeypatch.setattr(mas, "_capacity", lambda *a: model.capacity)
        for _ in load_auto_split(model, load_args or {}):
            pass
        return model.config.infer_params.moe_cpu_split
    return run


def test_parse_split():
    assert parse_split("auto") == parse_split("AUTO") == parse_split("-1") == AUTO_SPLIT
    assert parse_split("12") == parse_split(12) == 12
    with pytest.raises(ValueError):
        parse_split("-2")
    with pytest.raises(ValueError):
        parse_split("some")


@pytest.mark.parametrize("transient_mib", [100, 1024, 1500, 4000, 7000])
@pytest.mark.parametrize("capacity_gib", [12, 15, 20])
def test_finds_a_tight_split(run, capacity_gib, transient_mib):
    model = FakeModel(make_costs(), capacity_gib << 30, transient_mib * MIB)
    split = run(model)
    assert model.loaded and model.tried[-1] == split
    assert model.fits(split)
    # No more than the reload threshold away from the smallest split that fits
    best = next(k for k in range(256) if model.fits(k))
    assert split - best <= max(1, model.costs.max_split // 64) + 1
    assert len(model.tried) <= mas._MAX_ATTEMPTS + 1
    assert model.unloads == len(model.tried) - 1


def test_second_load_starts_from_the_result(run):
    model = FakeModel(make_costs(), 15 << 30, 3000 * MIB)
    split = run(model)
    assert len(model.tried) > 1
    again = FakeModel(make_costs(), 15 << 30, 3000 * MIB)
    assert run(again) == split
    assert again.tried == [split]


def test_everything_fits_without_a_split(run):
    model = FakeModel(make_costs(), 64 << 30, 500 * MIB)
    assert run(model) == 0
    assert model.tried == [0]


def test_model_without_experts(run):
    model = FakeModel(make_costs(experts = 0), 64 << 30, 500 * MIB)
    assert run(model) == 0
    assert model.tried == [0] and model.loaded


def test_does_not_fit_at_all(run):
    model = FakeModel(make_costs(), 4 << 30, 500 * MIB)
    with pytest.raises(RuntimeError, match = "even with 255 of 256 experts"):
        run(model)
    assert model.config.infer_params.moe_cpu_split == AUTO_SPLIT


def test_other_errors_pass_through(run):
    model = FakeModel(make_costs(), 15 << 30, 500 * MIB, other_error = RuntimeError("corrupt tensor"))
    with pytest.raises(RuntimeError, match = "corrupt tensor"):
        run(model)
    assert len(model.tried) == 1


def test_not_enough_system_ram(run, monkeypatch):
    monkeypatch.setattr(mas, "host_memory_available", lambda: 1 << 30)
    model = FakeModel(make_costs(), 12 << 30, 500 * MIB)
    with pytest.raises(RuntimeError, match = "system RAM"):
        run(model)
    assert model.tried == []


def test_never_retries_a_split_known_to_fail():
    costs = make_costs()
    ok = {"failed_module": None, "headroom": {0: 8 << 30}, "max_transient": {}}
    assert next_split(costs, 100, ok, too_small = 90, fits = 100) == 91
    assert next_split(costs, 92, ok, too_small = 91, fits = 92) is None


def test_reload_of_previously_fitting_split_failing_recovers(run):
    # If VRAM shrinks between attempts so reloading `fits` fails, load_auto_split must NOT treat
    # the failed reload as success or memoize it; it must invalidate `fits` and search upward.
    model = FakeModel(make_costs(), 15 << 30, 1500 * MIB)
    orig_load = model.load_gen
    calls = [0]

    def shrinking_load(**kwargs):
        calls[0] += 1
        # After attempt 2 (downward probe) fails, shrink capacity so attempt 3 (retry of fits) fails too
        if calls[0] == 3:
            model.capacity -= 1024 * MIB
        yield from orig_load(**kwargs)

    model.load_gen = shrinking_load
    split = run(model)
    assert model.loaded
    assert model.fits(split)
    assert model.tried[-1] == split


def test_exception_during_downward_probe_restores_auto(run):
    model = FakeModel(make_costs(), 15 << 30, 100 * MIB)
    orig_load = model.load_gen
    calls = [0]

    def oom_on_second(**kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("CUDA out of memory")
        yield from orig_load(**kwargs)

    model.load_gen = oom_on_second
    with pytest.raises(RuntimeError, match = "CUDA out of memory"):
        run(model)
    assert model.config.infer_params.moe_cpu_split == AUTO_SPLIT


def test_memo_key_separates_gr_int8_and_draft(monkeypatch, tmp_path):
    monkeypatch.setattr(mas, "AUTO_SPLIT_DIR", str(tmp_path))
    model = FakeModel(make_costs(), 15 << 30, 1000 * MIB)
    draft = SimpleNamespace(config = SimpleNamespace(directory = "/fake_draft"), caps = {"load_with_target": True})
    monkeypatch.setenv("EXL3_GR_INT8", "0")
    p0 = mas._memo_path(model, 15 << 30, {})
    monkeypatch.setenv("EXL3_GR_INT8", "1")
    p1 = mas._memo_path(model, 15 << 30, {})
    p_draft = mas._memo_path(model, 15 << 30, {"draft_model": draft})
    assert len({p0, p1, p_draft}) == 3
