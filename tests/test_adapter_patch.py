"""Unit tests for CellGemma+ pure-Linear patch loading, HF Hub delegation, and round-trip apply/revert."""

from __future__ import annotations

import json
import sys
import types

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from cellgemma_plus import (
    DEFAULT_ADAPTER_REPO,
    apply_adapter_patch,
    load_adapter_manifest,
    load_adapter_patch,
    revert_adapter_patch,
)


class _MockAttn(nn.Module):
    def __init__(self, hidden: int = 32, q_heads: int = 8, kv_heads: int = 2, head_dim: int = 8) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(q_heads * head_dim, hidden, bias=False)


class _MockMLP(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 64) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)


class _MockLayer(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 64, head_dim: int = 8) -> None:
        super().__init__()
        self.self_attn = _MockAttn(hidden=hidden, head_dim=head_dim)
        self.mlp = _MockMLP(hidden=hidden, inter=inter)


class _MockInner(nn.Module):
    def __init__(self, num_layers: int = 42) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MockLayer() for _ in range(num_layers)])


class _MockCellGemma(nn.Module):
    def __init__(self, num_layers: int = 42) -> None:
        super().__init__()
        self.model = _MockInner(num_layers=num_layers)


def _make_synthetic_patch(hidden: int = 32, inter: int = 64, head_dim: int = 8) -> dict[str, torch.Tensor]:
    torch.manual_seed(7)
    tensors: dict[str, torch.Tensor] = {
        "l23_k_kv1_A": torch.randn(1, hidden, dtype=torch.bfloat16) * 0.05,
        "l23_k_kv1_B": torch.randn(head_dim, 1, dtype=torch.bfloat16) * 0.05,
        "l23_v_kv1_A": torch.randn(4, hidden, dtype=torch.bfloat16) * 0.05,
        "l23_v_kv1_B": torch.randn(head_dim, 4, dtype=torch.bfloat16) * 0.05,
        "delta_l35_q56": torch.randn(2 * head_dim, hidden, dtype=torch.bfloat16) * 0.05,
        "delta_l35_o56": torch.randn(hidden, 2 * head_dim, dtype=torch.bfloat16) * 0.05,
    }
    for l_idx in range(36, 41):
        sl = torch.arange(0, 8, dtype=torch.int64)
        tensors[f"S_{l_idx}"] = sl
        tensors[f"delta_l{l_idx}_gate"] = torch.randn(8, hidden, dtype=torch.bfloat16) * 0.05
        tensors[f"delta_l{l_idx}_up"] = torch.randn(8, hidden, dtype=torch.bfloat16) * 0.05
        tensors[f"delta_l{l_idx}_down"] = torch.randn(hidden, 8, dtype=torch.bfloat16) * 0.05
    tensors["S_41_128"] = torch.arange(0, 16, dtype=torch.int64)
    tensors["delta_l41_gate"] = torch.randn(16, hidden, dtype=torch.bfloat16) * 0.05
    tensors["delta_l41_up"] = torch.randn(16, hidden, dtype=torch.bfloat16) * 0.05
    tensors["l41_down_A"] = torch.randn(6, inter, dtype=torch.bfloat16) * 0.05
    tensors["l41_down_B"] = torch.randn(hidden, 6, dtype=torch.bfloat16) * 0.05
    return tensors


def test_apply_and_revert_adapter_patch_local_dir(tmp_path) -> None:
    patch = _make_synthetic_patch()
    save_file(patch, str(tmp_path / "cellgemma_plus_patch.safetensors"))
    (tmp_path / "manifest.json").write_text(json.dumps({"winner": "CellGemma+-ROM+"}), encoding="utf-8")

    model = _MockCellGemma().to(torch.bfloat16)
    orig_l0_k = model.model.layers[0].self_attn.k_proj.weight.detach().clone()
    orig_l23_k0 = model.model.layers[23].self_attn.k_proj.weight.detach()[:8].clone()
    orig_l23_k1 = model.model.layers[23].self_attn.k_proj.weight.detach()[8:16].clone()
    orig_l41_down = model.model.layers[41].mlp.down_proj.weight.detach().clone()

    info = apply_adapter_patch(model, tmp_path)
    assert info["action"] == "applied"
    assert info["layers_patched"] == [23, 35, 36, 37, 38, 39, 40, 41]
    assert load_adapter_manifest(tmp_path)["winner"] == "CellGemma+-ROM+"

    assert torch.equal(model.model.layers[0].self_attn.k_proj.weight, orig_l0_k)
    assert torch.equal(model.model.layers[23].self_attn.k_proj.weight[:8], orig_l23_k0)

    expected_k1 = orig_l23_k1 + (patch["l23_k_kv1_B"] @ patch["l23_k_kv1_A"])
    assert torch.allclose(model.model.layers[23].self_attn.k_proj.weight[8:16], expected_k1, atol=1e-4)

    expected_d41 = orig_l41_down + (patch["l41_down_B"] @ patch["l41_down_A"])
    assert torch.allclose(model.model.layers[41].mlp.down_proj.weight, expected_d41, atol=1e-4)

    rev = revert_adapter_patch(model, tmp_path)
    assert rev["action"] == "reverted"
    assert torch.allclose(model.model.layers[23].self_attn.k_proj.weight[8:16], orig_l23_k1, atol=1e-3)
    assert torch.allclose(model.model.layers[41].mlp.down_proj.weight, orig_l41_down, atol=1e-3)


@pytest.mark.parametrize("payload", [[1, 2], "hello", 7, None])
def test_load_adapter_manifest_rejects_non_object_json(payload, tmp_path) -> None:
    # Regression: a JSON list/string/number/null manifest used to be returned
    # as-is despite the dict return contract, breaking callers downstream.
    (tmp_path / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON object"):
        load_adapter_manifest(tmp_path)


def test_load_adapter_patch_uses_private_hf_repo_by_default(tmp_path, monkeypatch) -> None:
    patch = _make_synthetic_patch()
    patch_file = tmp_path / "cellgemma_plus_patch.safetensors"
    save_file(patch, str(patch_file))

    calls: list[dict] = []

    def _fake_hf_hub_download(**kwargs):
        calls.append(kwargs)
        return str(patch_file)

    fake_hub = types.SimpleNamespace(hf_hub_download=_fake_hf_hub_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    loaded = load_adapter_patch(token="hf_test_token")
    assert set(loaded.keys()) == set(patch.keys())
    assert len(calls) == 1
    assert calls[0]["repo_id"] == DEFAULT_ADAPTER_REPO
    assert calls[0]["filename"] == "cellgemma_plus_patch.safetensors"
    assert calls[0]["token"] == "hf_test_token"


def test_apply_adapter_patch_rejects_shape_mismatch() -> None:
    model = _MockCellGemma().to(torch.bfloat16)
    bad_patch = _make_synthetic_patch(hidden=16)
    with pytest.raises(ValueError, match="Shape mismatch"):
        apply_adapter_patch(model, bad_patch)


def test_apply_adapter_patch_late_shape_error_leaves_model_untouched() -> None:
    # Regression: validation must complete before any weight is mutated, so a
    # late (layer-41) shape error cannot leave layers 23-40 half-patched.
    model = _MockCellGemma().to(torch.bfloat16)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    patch = _make_synthetic_patch()
    patch["delta_l41_gate"] = torch.randn(15, 32, dtype=torch.bfloat16)  # S_41_128 has 16 rows
    with pytest.raises(ValueError, match=r"Shape mismatch for l41\.gate"):
        apply_adapter_patch(model, patch)

    for name, param in model.named_parameters():
        assert torch.equal(param, before[name]), f"{name} was mutated before validation failed"


def test_apply_adapter_patch_nonfinite_delta_leaves_model_untouched() -> None:
    # Regression: shape/index validation alone let a NaN late-layer delta
    # through Phase 1 and poison model weights in Phase 2.
    model = _MockCellGemma().to(torch.bfloat16)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    patch = _make_synthetic_patch()
    patch["delta_l41_gate"] = patch["delta_l41_gate"].clone()
    patch["delta_l41_gate"][0, 0] = float("nan")
    with pytest.raises(ValueError, match=r"Non-finite values in adapter patch tensor 'l41\.gate"):
        apply_adapter_patch(model, patch)

    for name, param in model.named_parameters():
        assert torch.equal(param, before[name]), f"{name} was mutated before validation failed"


def test_apply_adapter_patch_duplicate_selector_leaves_model_untouched() -> None:
    # Regression: duplicate selector indices passed range validation, and
    # fancy-index patching silently dropped all but one delta per row.
    model = _MockCellGemma().to(torch.bfloat16)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    patch = _make_synthetic_patch()
    patch["S_38"] = torch.tensor([3, 3, 5], dtype=torch.int64)
    patch["delta_l38_gate"] = torch.randn(3, 32, dtype=torch.bfloat16)
    patch["delta_l38_up"] = torch.randn(3, 32, dtype=torch.bfloat16)
    patch["delta_l38_down"] = torch.randn(32, 3, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="duplicate indices"):
        apply_adapter_patch(model, patch)

    for name, param in model.named_parameters():
        assert torch.equal(param, before[name]), f"{name} was mutated before validation failed"


def test_resolve_patch_file_rejects_malformed_arguments_and_traversal(tmp_path) -> None:
    from cellgemma_plus.adapter import _resolve_patch_file

    with pytest.raises(TypeError, match=r"source must be a string or pathlib\.Path, got NoneType"):
        _resolve_patch_file(None, "patch.safetensors")
    with pytest.raises(TypeError, match=r"source must be a string or pathlib\.Path, got int"):
        _resolve_patch_file(123, "patch.safetensors")
    with pytest.raises(ValueError, match="source must be non-empty"):
        _resolve_patch_file("  ", "patch.safetensors")
    with pytest.raises(TypeError, match="filename must be a string, got int"):
        _resolve_patch_file("repo", 123)
    with pytest.raises(ValueError, match="filename must be a relative path"):
        _resolve_patch_file("repo", "../secret.safetensors")
    with pytest.raises(ValueError, match="filename must be a relative path"):
        _resolve_patch_file("repo", "/etc/passwd")
    with pytest.raises(TypeError, match="token must be a string or None, got int"):
        _resolve_patch_file("repo", "patch.safetensors", token=123)
    with pytest.raises(TypeError, match="revision must be a string or None, got int"):
        _resolve_patch_file("repo", "patch.safetensors", revision=123)
    with pytest.raises(TypeError, match="local_files_only must be a bool, got str"):
        _resolve_patch_file("repo", "patch.safetensors", local_files_only="yes")
    inside = tmp_path / "patch.safetensors"
    inside.write_bytes(b"x")
    assert _resolve_patch_file(tmp_path, "patch.safetensors") == inside.resolve()


def test_adapter_loaders_reject_blank_token_and_revision() -> None:
    # Regression: a blank token slipped past the resolver to the Hub
    # client, failing with a raw illegal-header error.
    for kwargs, match in [
        ({"token": "  "}, "token must be non-empty"),
        ({"token": ""}, "token must be non-empty"),
        ({"revision": "  "}, "revision must be non-empty"),
        ({"revision": ""}, "revision must be non-empty"),
    ]:
        with pytest.raises(ValueError, match=match):
            load_adapter_patch("google/cellgemma-plus-adapter", **kwargs)
    with pytest.raises(ValueError, match="token must be non-empty"):
        load_adapter_manifest("google/cellgemma-plus-adapter", token=" ")


def test_apply_adapter_patch_rejects_nontensor_and_noninteger_selector_values() -> None:
    # Regression: mapping patch values that were not tensors failed raw on
    # `.to()`, and float/bool selectors passed range validation (then were
    # silently truncated by `.to(dtype=torch.long)` in Phase 1).
    for key, bad, match in [
        ("S_36", [1, 2], r"must be a torch\.Tensor, got list"),
        ("delta_l36_gate", [[0.0]], r"must be a torch\.Tensor, got list"),
        ("S_36", torch.tensor([1.9, 2.0]), r"Selector S_36 must have an integer dtype"),
        ("S_36", torch.tensor([True, False]), r"Selector S_36 must have an integer dtype"),
        ("S_36", torch.tensor([1 + 1j, 2 + 0j]), r"Selector S_36 must have an integer dtype"),
    ]:
        model = _MockCellGemma().to(torch.bfloat16)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        patch = _make_synthetic_patch()
        patch[key] = bad  # type: ignore[assignment]
        with pytest.raises((TypeError, ValueError), match=match):
            apply_adapter_patch(model, patch)
        for name, param in model.named_parameters():
            assert torch.equal(param, before[name]), f"{name} was mutated before validation failed"


def test_apply_adapter_patch_out_of_range_selector_leaves_model_untouched() -> None:
    model = _MockCellGemma().to(torch.bfloat16)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    patch = _make_synthetic_patch()
    patch["S_38"] = torch.tensor([0, 999], dtype=torch.int64)  # intermediate layer is only 64 wide
    patch["delta_l38_gate"] = torch.randn(2, 32, dtype=torch.bfloat16)
    patch["delta_l38_up"] = torch.randn(2, 32, dtype=torch.bfloat16)
    patch["delta_l38_down"] = torch.randn(32, 2, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Index out of range for S_38"):
        apply_adapter_patch(model, patch)

    for name, param in model.named_parameters():
        assert torch.equal(param, before[name]), f"{name} was mutated before validation failed"


def test_adapter_loaders_reject_wrong_suffix_files(tmp_path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"winner": "x"}), encoding="utf-8")
    patch = tmp_path / "cellgemma_plus_patch.safetensors"
    save_file(_make_synthetic_patch(), str(patch))

    # Regression: a manifest JSON fed to the patch loader (or vice versa)
    # previously failed deep in the safetensors parser with a raw header error.
    with pytest.raises(ValueError, match=r"Adapter patch file must have a '.safetensors' suffix"):
        load_adapter_patch(manifest)
    with pytest.raises(ValueError, match=r"Adapter manifest file must have a '.json' suffix"):
        load_adapter_manifest(patch)
    with pytest.raises(ValueError, match=r"Adapter patch file must have a '.safetensors' suffix"):
        load_adapter_patch(manifest, filename="manifest.json")


def test_load_adapter_patch_missing_local_path_fails_clearly(tmp_path) -> None:
    # Regression: a nonexistent pathlib.Path source fell through to HF Hub
    # resolution and failed with a misleading HFValidationError about repo
    # IDs, instead of a clear missing-file error at the local boundary.
    for loader, name in [
        (load_adapter_patch, "missing.safetensors"),
        (load_adapter_manifest, "missing.json"),
    ]:
        missing = tmp_path / name
        with pytest.raises(FileNotFoundError, match=r"Adapter patch source does not exist"):
            loader(missing)


def test_load_adapter_manifest_accepts_utf8_bom(tmp_path) -> None:
    # Regression: a BOM-prefixed manifest failed with a raw JSONDecodeError.
    (tmp_path / "manifest.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"winner": "x"}).encode("utf-8"))
    assert load_adapter_manifest(tmp_path) == {"winner": "x"}


def test_adapter_apply_revert_reject_non_module_model_upfront() -> None:
    # Regression: a wrong-typed model was accepted verbatim; with a string
    # source it triggered Hub resolution before failing deep in layer lookup.
    patch = _make_synthetic_patch()
    for bad, typename in [(None, "NoneType"), ([], "list"), (123, "int"), ("x", "str")]:
        with pytest.raises(TypeError, match=rf"model must be a torch\.nn\.Module, got {typename}"):
            apply_adapter_patch(bad, patch)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=rf"model must be a torch\.nn\.Module, got {typename}"):
            revert_adapter_patch(bad, patch)  # type: ignore[arg-type]
    # The guard fires before any file/Hub resolution for a string source.
    with pytest.raises(TypeError, match=r"model must be a torch\.nn\.Module, got NoneType"):
        apply_adapter_patch(None, "google/bogus-repo")  # type: ignore[arg-type]
