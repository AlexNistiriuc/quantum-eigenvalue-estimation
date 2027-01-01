"""Unique output names: runs started in the same second never overwrite each other."""

from concurrent.futures import ProcessPoolExecutor

from qpe.qpe_code import phase_utils as pu

TS = "2027-01-01_12.00.00"


def _reserve(args):
    root, ts = args
    return pu.reserve_run_stem(root, ts)[0]


def _reserve_dir(args):
    root, ts = args
    return pu.reserve_run_dir(root, ts).name


def test_sequential_runs_get_suffixes(tmp_path):
    stems = [pu.reserve_run_stem(tmp_path, TS)[0] for _ in range(3)]
    assert stems == [TS, f"{TS}_2", f"{TS}_3"]
    for s in stems:
        assert (tmp_path / f"{s}_run.log").exists()


def test_existing_png_of_an_older_run_blocks_the_name(tmp_path):
    (tmp_path / f"{TS}_single_run.png").write_text("old")
    stem, log = pu.reserve_run_stem(tmp_path, TS)
    assert stem == f"{TS}_2"
    assert log.name == f"{TS}_2_run.log"
    assert not (tmp_path / f"{TS}_run.log").exists()  # the probe on TS was released


def test_suffixed_files_do_not_block_the_base_name(tmp_path):
    (tmp_path / f"{TS}_2_run.log").write_text("other run")
    assert pu.reserve_run_stem(tmp_path, TS)[0] == TS


def test_parallel_processes_get_unique_names(tmp_path):
    with ProcessPoolExecutor(max_workers=8) as ex:
        stems = list(ex.map(_reserve, [(str(tmp_path), TS)] * 24))
    assert len(set(stems)) == 24
    assert set(stems) == {TS} | {f"{TS}_{i}" for i in range(2, 25)}


def test_parallel_run_directories_are_unique(tmp_path):
    with ProcessPoolExecutor(max_workers=8) as ex:
        names = list(ex.map(_reserve_dir, [(str(tmp_path), TS)] * 16))
    assert len(set(names)) == 16
    assert all((tmp_path / n).is_dir() for n in names)
