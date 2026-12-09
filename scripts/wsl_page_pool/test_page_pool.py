import os

import page_pool as pp


def _meminfo_locked():
    return pp.meminfo().get("Mlocked", 0)


def test_holds_follows_symlinks_and_releases(tmp_path):
    a = tmp_path / "Core-v2.gguf"; a.write_bytes(os.urandom(1 << 20))
    b = tmp_path / "Core-v3.gguf"; b.write_bytes(os.urandom(1 << 20))
    link = tmp_path / "core-gpu.gguf"; os.symlink(a, link)
    pool = pp.Pool()
    base = _meminfo_locked()
    pool.sync(str(tmp_path), ["core-gpu.gguf", "missing.gguf"])
    assert [v[2] for v in pool.held.values()] == [str(a)]
    assert pool.bytes == 1 << 20 and _meminfo_locked() > base   # system-wide counter: just rises
    os.remove(link); os.symlink(b, link)          # a new bake behind the link
    pool.sync(str(tmp_path), ["core-gpu.gguf"])
    assert [v[2] for v in pool.held.values()] == [str(b)]
    pool.release_all()
    assert pool.held == {}


def test_clear_only_past_headroom_and_not_while_loading():
    gb = pp.GB
    assert pp.should_clear({"Cached": 20 * gb, "Mlocked": 14 * gb}, 6 * gb, False)[0] is False
    assert pp.should_clear({"Cached": 21 * gb, "Mlocked": 14 * gb}, 6 * gb, False)[0] is True
    assert pp.should_clear({"Cached": 30 * gb, "Mlocked": 0}, 6 * gb, True)[0] is False


def test_training_releases_the_pool(tmp_path, monkeypatch):
    f = tmp_path / "m.gguf"; f.write_bytes(b"x" * 4096)
    pool = pp.Pool(); pool.sync(str(tmp_path), ["m.gguf"])
    monkeypatch.setattr(pp, "orchestrator_state", lambda url: ("meditation", False))
    monkeypatch.setattr(pp, "drop_caches", lambda: (_ for _ in ()).throw(AssertionError("no clear")))
    cfg = {"dir": str(tmp_path), "headroom": 1e18, "min_avail": 0, "orch": "", "interval": 600}
    pp.cycle(pool, cfg)
    assert pool.held == {}


def test_pool_is_the_next_gears_files_not_the_loaded_ones():
    assert pp.pool_names("awake") == ["prime-nf4", "core.gguf"]
    assert pp.pool_names("focusing") == ["core-gpu.gguf", "core-mmproj.gguf", "prime.gguf"]
    assert pp.pool_names("parked") == pp.pool_names("sleep") == pp.pool_names("focusing")
    assert pp.pool_names("meditation") == []
    assert pp.pool_names("someday") is None


def _gear_dir(tmp_path):
    for n in ("gpu.gguf", "cpu.gguf"):
        (tmp_path / n).write_bytes(b"x" * 8192)
    d = tmp_path / "nf4"; d.mkdir()
    (d / "a.safetensors").write_bytes(b"y" * 4096); (d / "config.json").write_text("{}")
    return {"awake": ["gpu.gguf"], "focusing": ["nf4", "cpu.gguf"], "parked": ["cpu.gguf"]}


def test_flips_on_a_shift_and_holds_still_mid_shift(tmp_path, monkeypatch):
    gears = _gear_dir(tmp_path)
    cfg = {"dir": str(tmp_path), "gears": gears, "min_avail": 0, "interval": 600}
    pool = pp.Pool()
    held = lambda: sorted(os.path.basename(v[2]) for v in pool.held.values())
    pp.tend_pool(pool, cfg, "awake", False)
    assert held() == ["a.safetensors", "cpu.gguf"]          # directory expanded, json skipped
    pp.tend_pool(pool, cfg, "focusing", True)                 # mid-shift: unchanged
    assert held() == ["a.safetensors", "cpu.gguf"]
    pp.tend_pool(pool, cfg, "focusing", False)
    assert held() == ["gpu.gguf"]
    pool.release_all()


def test_low_memory_releases_then_backs_off(tmp_path, monkeypatch):
    gears = _gear_dir(tmp_path)
    cfg = {"dir": str(tmp_path), "gears": gears, "min_avail": 1 << 30, "interval": 600}
    pool = pp.Pool(); pool.sync(str(tmp_path), ["gpu.gguf"])
    monkeypatch.setattr(pp, "meminfo", lambda: {"MemAvailable": 0})
    pp.tend_pool(pool, cfg, "focusing", False, now=1000.0)
    assert pool.held == {} and pool.backoff_until == 1600.0
    monkeypatch.setattr(pp, "meminfo", lambda: {"MemAvailable": 1 << 40})
    pp.tend_pool(pool, cfg, "focusing", False, now=1300.0)    # still backing off
    assert pool.held == {}
    pp.tend_pool(pool, cfg, "focusing", False, now=1700.0)
    assert len(pool.held) == 1
    pool.release_all()


def test_maintenance_releases_the_pool(tmp_path, monkeypatch):
    gears = _gear_dir(tmp_path)
    cfg = {"dir": str(tmp_path), "gears": gears, "min_avail": 0, "interval": 600,
           "headroom": 1e18, "orch": "", "doctor": ""}
    pool = pp.Pool(); pool.sync(str(tmp_path), ["gpu.gguf"])
    monkeypatch.setattr(pp, "orchestrator_state", lambda url: ("parked", False))
    monkeypatch.setattr(pp, "maintenance_active", lambda url: True)
    pp.cycle(pool, cfg)
    assert pool.held == {}
    monkeypatch.setattr(pp, "maintenance_active", lambda url: False)
    pp.cycle(pool, cfg)                                       # out of maintenance: holds for the wake
    assert [os.path.basename(v[2]) for v in pool.held.values()] == ["gpu.gguf"]
    pool.release_all()


def test_a_long_gap_is_a_wake():
    assert pp.resumed((1000.0, 50.0), (1015.0, 65.0), 15) == 0
    assert pp.resumed((1000.0, 50.0), (1000.0 + 8 * 3600, 65.0), 15) == 8 * 3600
    assert pp.resumed((1000.0, 50.0), (1015.0, 50.0 + 3600), 15) == 3600 - 0
