"""Focused tests for the CLI cohort selector's integer-parameter contract."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cellgemma_plus.cli import (
    _load_raw_cache,
    naive_baseline_reconstruct,
    run_benchmark,
    stratified_k562_perturbations,
)


def _pie_fixture(tmp_path: Path) -> tuple[Path, Path]:
    meta = {
        "genes": ["G1", "G2", "G3"],
        "pert_to_id": {"P1": 0, "P2": 1},
        "context_to_id": {"k562": 0},
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    np.save(tmp_path / "ctx_ids.npy", np.array([0, 0]))
    np.save(tmp_path / "pert_ids.npy", np.array([0, 1]))
    np.save(
        tmp_path / "delta_p.npy",
        np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32),
    )
    split_file = tmp_path / "split.json"
    split_file.write_text(
        json.dumps({"replogle.k562": ["P1", "P2"]}), encoding="utf-8"
    )
    return tmp_path, split_file


def test_naive_baseline_reconstruct_rejects_malformed_arguments() -> None:
    # Regression: non-string raw_text and wrong-typed control/bundle/assets
    # failed with raw AttributeErrors on .split/.genes/.baseline.../.decoder.
    import sys
    sys.path.insert(0, "tests")
    from test_assets_and_wiener import _make_dummy_decoder_assets, _wiener_preds

    pred = _wiener_preds()[0]
    assets = _make_dummy_decoder_assets()
    good = (pred.control, pred.prompt_bundle, assets)
    for bad, tn in [(None, "NoneType"), (123, "int"), (["+G1"], "list")]:
        with pytest.raises(TypeError, match=f"raw_text must be a string, got {tn}"):
            naive_baseline_reconstruct(bad, *good)  # type: ignore[arg-type]
    for pos, bad, name in [(0, object(), "control"), (1, object(), "prompt_bundle"), (2, object(), "decoder_assets")]:
        args = list(good); args[pos] = bad
        with pytest.raises(TypeError, match=f"{name} must be a"):
            naive_baseline_reconstruct("+G1", *args)  # type: ignore[arg-type]
    # Valid call still works.
    pred_lfc, stats = naive_baseline_reconstruct("+G1 -G2", *good)
    assert stats["up_kept"] == 1 and stats["down_kept"] == 1
    assert pred_lfc.shape == pred.control.expression.shape


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"n_perts": 0}, "n_perts must be >= 1"),
        ({"n_perts": -1}, "n_perts must be >= 1"),
        ({"n_perts": 1.5}, "n_perts must be an integer"),
        ({"n_perts": True}, "n_perts must be an integer"),
        ({"n_perts": "2"}, "n_perts must be an integer"),
        ({"n_perts": 1, "cohort_offset": 0.5}, "cohort_offset must be an integer"),
        ({"n_perts": 1, "cohort_offset": True}, "cohort_offset must be an integer"),
        ({"n_perts": 1, "cohort_offset": "1"}, "cohort_offset must be an integer"),
    ],
)
def test_stratified_k562_rejects_invalid_integer_parameters(
    kwargs: dict, match: str, tmp_path: Path
) -> None:
    pie_dir, split_file = _pie_fixture(tmp_path)

    # Regression: n_perts=0 used to fail deep in np.stack with a raw
    # "need at least one array to stack" error, while booleans/floats were
    # silently coerced into a cohort size.
    with pytest.raises(ValueError, match=match):
        stratified_k562_perturbations(
            pie_dir=pie_dir,
            split_file=split_file,
            cg_genes=("G1", "G2", "G3"),
            kg_sentences={"P1": "p1", "P2": "p2"},
            **kwargs,
        )


def test_stratified_k562_rejects_malformed_arguments(tmp_path: Path) -> None:
    # Regression: bad pie_dir/split_file types crashed raw (unsupported
    # operand / no read_text), a plain-string cg_genes was iterated
    # character-by-character, non-mapping kg_sentences failed deep in
    # np.stack, and non-string exclusions crashed on .upper().
    pie_dir, split_file = _pie_fixture(tmp_path)
    base = {
        "pie_dir": pie_dir,
        "split_file": split_file,
        "cg_genes": ("G1", "G2", "G3"),
        "kg_sentences": {"P1": "p1", "P2": "p2"},
    }
    cases = [
        ({"pie_dir": 123}, TypeError, "pie_dir must be a str or Path, got int"),
        ({"pie_dir": None}, TypeError, "pie_dir must be a str or Path, got NoneType"),
        ({"pie_dir": ""}, ValueError, "pie_dir must be a non-empty path"),
        ({"pie_dir": split_file}, ValueError, "pie_dir must be a directory path, got file"),
        ({"split_file": 123}, TypeError, "split_file must be a str or Path, got int"),
        ({"split_file": None}, TypeError, "split_file must be a str or Path, got NoneType"),
        ({"split_file": "  "}, ValueError, "split_file must be a non-empty path"),
        ({"split_file": tmp_path}, ValueError, "split_file must be a file path, got directory"),
        ({"cg_genes": "G1"}, TypeError, "cg_genes must be a sequence of strings, got str"),
        ({"cg_genes": None}, TypeError, "cg_genes must be a sequence of strings, got NoneType"),
        ({"cg_genes": ("G1", 123)}, TypeError, "cg_genes entry 1 must be a string, got int"),
        ({"kg_sentences": []}, TypeError, "kg_sentences must be a mapping, got list"),
        ({"kg_sentences": None}, TypeError, "kg_sentences must be a mapping, got NoneType"),
        ({"kg_sentences": "x"}, TypeError, "kg_sentences must be a mapping, got str"),
        ({"exclude_perts": "P1"}, TypeError, "exclude_perts must be a sequence of strings, got str"),
        ({"exclude_perts": None}, TypeError, "exclude_perts must be a sequence of strings, got NoneType"),
        ({"exclude_perts": (123,)}, TypeError, "exclude_perts entry 0 must be a string, got int"),
    ]
    for over, exc, match in cases:
        kwargs = dict(base); kwargs.update(over)
        with pytest.raises(exc, match=match):
            stratified_k562_perturbations(1, **kwargs)
    # String paths remain supported.
    chosen, *_ = stratified_k562_perturbations(
        1, **{**base, "pie_dir": str(pie_dir), "split_file": str(split_file)}
    )
    assert chosen == ["P2"]


def test_run_benchmark_rejects_malformed_arguments_before_loading(tmp_path: Path) -> None:
    # Regression: counts/dtype/output paths were passed to RunConfig, the
    # engine, or Path() only after asset loading (which can trigger a
    # model download) instead of failing at the benchmark boundary.
    base = {"model_dir": tmp_path, "pie_dir": tmp_path, "split_file": tmp_path / "s.json"}
    cases = [
        ({"n_perts": "8"}, TypeError, "n_perts must be an integer, got str"),
        ({"n_perts": True}, TypeError, "n_perts must be an integer, got bool"),
        ({"n_perts": 0}, ValueError, "n_perts must be >= 1"),
        ({"max_new_tokens": 1.5}, TypeError, "max_new_tokens must be an integer, got float"),
        ({"max_new_tokens": 0}, ValueError, "max_new_tokens must be >= 1"),
        ({"k_ensemble": "4"}, TypeError, "k_ensemble must be an integer, got str"),
        ({"k_ensemble": -1}, ValueError, "k_ensemble must be >= 1"),
        ({"dtype": 123}, TypeError, "dtype must be a string, got int"),
        ({"dtype": "float64"}, ValueError, "dtype must be one of"),
        ({"outfile": 123}, TypeError, "outfile must be a str or Path, got int"),
        ({"outfile": []}, TypeError, "outfile must be a str or Path, got list"),
        ({"raw_cache_file": 123}, TypeError, "raw_cache_file must be a str or Path, got int"),
        ({"outfile": ""}, ValueError, "outfile must be non-empty"),
        ({"outfile": "   "}, ValueError, "outfile must be non-empty"),
        ({"raw_cache_file": ""}, ValueError, "raw_cache_file must be non-empty"),
        ({"raw_cache_file": "  "}, ValueError, "raw_cache_file must be non-empty"),
        ({"outfile": tmp_path}, ValueError, "outfile must be a file path, got directory"),
        ({"raw_cache_file": tmp_path}, ValueError, "raw_cache_file must be a file path, got directory"),
    ]
    for over, exc, match in cases:
        kwargs = dict(base); kwargs.update(over)
        with pytest.raises(exc, match=match):
            run_benchmark(**kwargs)


def test_cli_main_validates_scalar_and_exclusion_report_arguments(tmp_path: Path, monkeypatch) -> None:
    # Regression: malformed numeric CLI values reached run_benchmark only
    # after the exclusion report was read, and a non-object report crashed
    # raw on .get(). Both now fail as parser errors (SystemExit 2).
    from cellgemma_plus.cli import main

    def _run(**over):
        argv = ["--pie-dir", str(tmp_path), "--split-file", str(tmp_path / "s.json")]
        for k, v in over.items():
            argv += [k, v]
        with pytest.raises(SystemExit) as ei:
            main(argv)
        return ei.value.code

    for flag in ("--n-perts", "--max-new-tokens", "--k-ensemble"):
        assert _run(**{flag: "0"}) == 2
        assert _run(**{flag: "-3"}) == 2

    # Blank/directory output paths must fail as parser errors, not after
    # asset loading inside run_benchmark.
    for flag in ("--outfile", "--raw-cache-file"):
        assert _run(**{flag: ""}) == 2
        assert _run(**{flag: "   "}) == 2
        assert _run(**{flag: str(tmp_path)}) == 2

    # Missing file, directory, invalid JSON, non-object payload, bad list.
    assert _run(**{"--exclude-from-report": str(tmp_path / "nope.json")}) == 2
    assert _run(**{"--exclude-from-report": str(tmp_path)}) == 2
    bad_json = tmp_path / "bad.json"; bad_json.write_text("{nope", encoding="utf-8")
    assert _run(**{"--exclude-from-report": str(bad_json)}) == 2
    for payload in ('["P1"]', '"P1"', '{"perturbations": "P1"}', '{"perturbations": [123]}'):
        p = tmp_path / "excl.json"; p.write_text(payload, encoding="utf-8")
        assert _run(**{"--exclude-from-report": str(p)}) == 2

    # A valid report is accepted by the parser and reaches run_benchmark,
    # which is stubbed here so no assets or model are touched.
    import cellgemma_plus.cli as cli_mod

    def _fake_run(**kwargs):
        assert kwargs["exclude_perts"] == ["P1"]
        return {"perturbations": [], "summary": {}}

    monkeypatch.setattr(cli_mod, "run_benchmark", _fake_run)
    ok = tmp_path / "ok.json"; ok.write_text('{"perturbations": ["P1"]}', encoding="utf-8")
    assert main(["--pie-dir", str(tmp_path), "--split-file", str(tmp_path / "s.json"),
                 "--exclude-from-report", str(ok)]) == 0


def test_stratified_k562_valid_selection(tmp_path: Path) -> None:
    pie_dir, split_file = _pie_fixture(tmp_path)

    chosen, obs_matrix, p_idx, c_idx, _common_g2i = stratified_k562_perturbations(
        1,
        pie_dir=pie_dir,
        split_file=split_file,
        cg_genes=("G1", "G2", "G3"),
        kg_sentences={"P1": "p1", "P2": "p2"},
    )

    # P2 has the larger delta norm, so the single-point linspace picks it.
    assert chosen == ["P2"]
    assert obs_matrix.shape == (1, 3)
    assert p_idx.tolist() == [0, 1, 2]
    assert c_idx.tolist() == [0, 1, 2]


def test_stratified_k562_rejects_malformed_pie_payloads(tmp_path):
    pie_dir, split_file = _pie_fixture(tmp_path)
    meta_path = pie_dir / "meta.json"
    good_meta = meta_path.read_text(encoding="utf-8")
    good_split = split_file.read_text(encoding="utf-8")
    cases = [(payload, good_split, "PIE meta.json") for payload in ("{nope", "[1, 2]")]
    cases.extend(
        (meta, good_split, "PIE meta.json")
        for meta in (
            '{"pert_to_id": {"P1": 0}, "context_to_id": {"k562": 0}}',
            '{"genes": ["G1"], "context_to_id": {"k562": 0}}',
            '{"genes": ["G1"], "pert_to_id": {"P1": 0}}',
            '{"genes": "G1", "pert_to_id": {"P1": 0}, "context_to_id": {"k562": 0}}',
            '{"genes": [1], "pert_to_id": {"P1": 0}, "context_to_id": {"k562": 0}}',
            '{"genes": ["G1"], "pert_to_id": ["P1"], "context_to_id": {"k562": 0}}',
            '{"genes": ["G1"], "pert_to_id": {"P1": "0"}, "context_to_id": {"k562": 0}}',
            '{"genes": ["G1"], "pert_to_id": {"P1": true}, "context_to_id": {"k562": 0}}',
            '{"genes": ["G1"], "pert_to_id": {"P1": 0}, "context_to_id": [0]}',
            '{"genes": ["G1"], "pert_to_id": {"P1": 0}, "context_to_id": {"hepg2": 0}}',
            '{"genes": ["G1"], "pert_to_id": {"P1": 0}, "context_to_id": {"k562": "0"}}',
        )
    )
    cases.extend(
        (good_meta, split, "PIE split file")
        for split in ("{nope", "[1, 2]", '{"other": []}', '{"replogle.k562": "P1"}', '{"replogle.k562": [1]}', '{"replogle.k562": null}')
    )
    for meta_text, split_text, match in cases:
        meta_path.write_text(meta_text, encoding="utf-8")
        split_file.write_text(split_text, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            stratified_k562_perturbations(1, pie_dir=pie_dir, split_file=split_file, cg_genes=("G1", "G2", "G3"), kg_sentences={"P1": "p1", "P2": "p2"})


def test_load_raw_cache_rejects_malformed_payloads(tmp_path):
    # Regression: a corrupt raw-run cache leaked raw JSONDecodeError /
    # KeyError / TypeError deep in scoring instead of failing at load.
    cache = tmp_path / "cache.json"
    valid = (
        '{"P1": {"raw_t0p7_cell0": {"raw_text": "x"},'
        ' "raw_greedy_cell0": {"raw_text": "x"},'
        ' "pb_vstd_greedy": {"raw_text": "x"},'
        ' "pb_vstd_k4": [{"raw_text": "y"}]}}'
    )
    cache.write_text(valid, encoding="utf-8")
    assert _load_raw_cache(cache)["P1"]["pb_vstd_k4"][0]["raw_text"] == "y"
    cases = [
        ("{nope", "is not valid JSON"),
        ("[1, 2]", "must contain a JSON object, got list"),
        ('{"P1": 123}', r"raw cache entry for 'P1' must be an object, got int"),
        ('{"P1": {}}', r"raw cache entry 'P1'\.raw_t0p7_cell0 must be an object"),
        (
            '{"P1": {"raw_t0p7_cell0": {"raw_text": 123}, "raw_greedy_cell0": {"raw_text": "x"}, "pb_vstd_greedy": {"raw_text": "x"}, "pb_vstd_k4": []}}',
            r"raw_text must be a string, got int",
        ),
        (
            '{"P1": {"raw_t0p7_cell0": {"raw_text": "x"}, "raw_greedy_cell0": {"raw_text": "x"}, "pb_vstd_greedy": {"raw_text": "x"}, "pb_vstd_k4": {}}}',
            r"pb_vstd_k4 must be a list, got dict",
        ),
        (
            '{"P1": {"raw_t0p7_cell0": {"raw_text": "x"}, "raw_greedy_cell0": {"raw_text": "x"}, "pb_vstd_greedy": {"raw_text": "x"}, "pb_vstd_k4": ["x"]}}',
            r"pb_vstd_k4\[0\] must be an object, got str",
        ),
        (
            '{"P1": {"raw_t0p7_cell0": {"raw_text": "x"}, "raw_greedy_cell0": {"raw_text": "x"}, "pb_vstd_greedy": {"raw_text": "x"}, "pb_vstd_k4": [{"raw_text": 1}]}}',
            r"pb_vstd_k4\[0\]\.raw_text must be a string, got int",
        ),
    ]
    for payload, match in cases:
        cache.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            _load_raw_cache(cache)

    # Regression: a BOM-prefixed cache was rejected as invalid JSON.
    cache.write_bytes(b"\xef\xbb\xbf" + b"{}")
    assert _load_raw_cache(cache) == {}


def test_stratified_k562_rejects_malformed_pie_arrays(tmp_path):
    pie_dir, split_file = _pie_fixture(tmp_path)
    kg = {"P1": "p1", "P2": "p2"}
    def _restore():
        import shutil as _shutil
        _ctx = pie_dir / "ctx_ids.npy"
        if _ctx.is_dir():
            _shutil.rmtree(_ctx)
        np.save(pie_dir / "ctx_ids.npy", np.array([0, 0]))
        np.save(pie_dir / "pert_ids.npy", np.array([0, 1]))
        np.save(pie_dir / "delta_p.npy", np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32))
    def _call():
        return stratified_k562_perturbations(1, pie_dir=pie_dir, split_file=split_file, cg_genes=("G1", "G2", "G3"), kg_sentences=kg)
    assert _call()[0]
    _restore()
    (pie_dir / "ctx_ids.npy").unlink()
    with pytest.raises(ValueError, match=r"is not a valid \.npy array"):
        _call()
    _restore()
    (pie_dir / "ctx_ids.npy").write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError, match=r"is not a valid \.npy array"):
        _call()
    _restore()
    np.save(pie_dir / "ctx_ids.npy", np.array([[0, 0]]))
    with pytest.raises(ValueError, match=r"ctx_ids\.npy must be 1-D"):
        _call()
    _restore()
    np.save(pie_dir / "pert_ids.npy", np.array([0, 1, 0]))
    with pytest.raises(ValueError, match=r"must match ctx_ids\.npy shape"):
        _call()
    _restore()
    np.save(pie_dir / "delta_p.npy", np.array([1.0, 2.0, 3.0], dtype=np.float32))
    with pytest.raises(ValueError, match=r"delta_p\.npy must be 2-D"):
        _call()
    _restore()
    np.save(pie_dir / "delta_p.npy", np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32))
    with pytest.raises(ValueError, match=r"must be \(2, 3\) to match"):
        _call()
    _restore()
    np.save(pie_dir / "delta_p.npy", np.array([["a", "b", "c"], ["d", "e", "f"]]))
    with pytest.raises(ValueError, match="must contain numeric values"):
        _call()
    _restore()
    (pie_dir / "ctx_ids.npy").unlink()
    (pie_dir / "ctx_ids.npy").mkdir()
    with pytest.raises(ValueError, match="must be a file, got directory"):
        _call()
    _restore()
    np.save(pie_dir / "delta_p.npy", np.array([[1.0, float("nan"), 0.0], [0.0, 2.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="must contain only finite values"):
        _call()
    _restore()
    np.save(pie_dir / "delta_p.npy", np.array([[1.0, float("inf"), 0.0], [0.0, 2.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="must contain only finite values"):
        _call()


def test_stratified_k562_rejects_empty_eligible_cohort(tmp_path):
    # Regression: an empty eligible cohort fell through to np.stack and
    # failed with "need at least one array to stack".
    pie_dir, split_file = _pie_fixture(tmp_path)
    kg = {"P1": "p1", "P2": "p2"}
    def _call(**kw):
        return stratified_k562_perturbations(1, pie_dir=pie_dir, split_file=split_file, cg_genes=("G1", "G2", "G3"), **kw)
    # Empty split list.
    split_file.write_text(json.dumps({"replogle.k562": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="no eligible perturbations"):
        _call(kg_sentences=kg)
    # Every split entry excluded.
    _p, split_file2 = _pie_fixture(tmp_path)
    with pytest.raises(ValueError, match="no eligible perturbations"):
        stratified_k562_perturbations(1, pie_dir=pie_dir, split_file=split_file2, cg_genes=("G1", "G2", "G3"), kg_sentences=kg, exclude_perts=("P1", "P2"))
    # No KG coverage for any split entry.
    with pytest.raises(ValueError, match="no eligible perturbations"):
        _call(kg_sentences={})


def test_cli_json_outputs_require_json_suffix(tmp_path):
    # Regression: --outfile/--raw-cache-file with a .txt (or no) suffix were
    # accepted upfront and only failed after asset/model loading.
    kw = {"model_dir": str(tmp_path / "nope"), "pie_dir": str(tmp_path), "split_file": str(tmp_path / "s.json")}
    for name in ("outfile", "raw_cache_file"):
        for bad in ("o.txt", "o"):
            with pytest.raises(ValueError, match=r"must have a '.json' suffix"):
                run_benchmark(**kw, **{name: str(tmp_path / bad)})
    # An uppercase .JSON suffix is accepted and reaches asset loading.
    with pytest.raises(FileNotFoundError, match="model directory not found"):
        run_benchmark(**kw, outfile=str(tmp_path / "o.JSON"))
    from cellgemma_plus.cli import main as _main
    with pytest.raises(SystemExit) as exc_info:
        _main(["--pie-dir", str(tmp_path), "--split-file", str(tmp_path / "s.json"), "--model-dir", str(tmp_path / "nope"), "--outfile", str(tmp_path / "o.txt")])
    assert exc_info.value.code == 2


def test_cli_required_paths_must_be_nonblank_str_or_path(tmp_path):
    # Regression: model_dir=None/'' fell through to a Hub fetch, and
    # pie_dir/split_file ints crashed raw in Path(..).
    base = {"model_dir": str(tmp_path / "nope"), "pie_dir": str(tmp_path), "split_file": str(tmp_path / "s.json")}
    for name in ("model_dir", "pie_dir", "split_file"):
        with pytest.raises((TypeError, ValueError), match=name):
            run_benchmark(**{**base, name: 123})
        with pytest.raises(ValueError, match=name):
            run_benchmark(**{**base, name: "  "})
    with pytest.raises(TypeError, match="model_dir"):
        run_benchmark(**{**base, "model_dir": None})
    # A valid nonblank source still reaches asset loading.
    with pytest.raises(FileNotFoundError, match="model directory not found"):
        run_benchmark(**base)
    from cellgemma_plus.cli import main as _main
    with pytest.raises(SystemExit) as exc_info:
        _main(["--pie-dir", str(tmp_path), "--split-file", str(tmp_path / "s.json"), "--model-dir", "  "])
    assert exc_info.value.code == 2


def test_resolve_model_dir_treats_posix_paths_as_local_not_hf_repo(monkeypatch):
    import builtins
    from cellgemma_plus.assets import _looks_like_hf_repo_id, resolve_model_dir

    assert _looks_like_hf_repo_id("google/cellgemma-e4b") is True
    assert _looks_like_hf_repo_id("/nonexistent/local/path") is False
    assert _looks_like_hf_repo_id("./local/path") is False

    real_import = builtins.__import__

    def _no_hf(name, *args, **kwargs):
        if name == "huggingface_hub":
            raise ImportError("simulated missing huggingface_hub")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_hf)
    with pytest.raises(FileNotFoundError, match="CellGemma model directory not found"):
        resolve_model_dir("/nonexistent/local/path")
