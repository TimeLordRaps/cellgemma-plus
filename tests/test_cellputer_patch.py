"""Unit tests for Cellputer pure-Linear patch loading, HF Hub delegation, and round-trip apply/revert."""

from __future__ import annotations

import json
import sys
import types

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from cellgemma_plus import (
    DEFAULT_CELLPUTER_REPO,
    apply_cellputer_patch,
    load_cellputer_manifest,
    load_cellputer_patch,
    revert_cellputer_patch,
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


def test_apply_and_revert_cellputer_patch_local_dir(tmp_path) -> None:
    patch = _make_synthetic_patch()
    save_file(patch, str(tmp_path / "cellputer_patch.safetensors"))
    (tmp_path / "manifest.json").write_text(json.dumps({"winner": "Cellputer-ROM+"}), encoding="utf-8")

    model = _MockCellGemma().to(torch.bfloat16)
    orig_l0_k = model.model.layers[0].self_attn.k_proj.weight.detach().clone()
    orig_l23_k0 = model.model.layers[23].self_attn.k_proj.weight.detach()[:8].clone()
    orig_l23_k1 = model.model.layers[23].self_attn.k_proj.weight.detach()[8:16].clone()
    orig_l41_down = model.model.layers[41].mlp.down_proj.weight.detach().clone()

    info = apply_cellputer_patch(model, tmp_path)
    assert info["action"] == "applied"
    assert info["layers_patched"] == [23, 35, 36, 37, 38, 39, 40, 41]
    assert load_cellputer_manifest(tmp_path)["winner"] == "Cellputer-ROM+"

    # Untouched layers & kv=0 must remain bit-identical
    assert torch.equal(model.model.layers[0].self_attn.k_proj.weight, orig_l0_k)
    assert torch.equal(model.model.layers[23].self_attn.k_proj.weight[:8], orig_l23_k0)

    expected_k1 = orig_l23_k1 + (patch["l23_k_kv1_B"] @ patch["l23_k_kv1_A"])
    assert torch.allclose(model.model.layers[23].self_attn.k_proj.weight[8:16], expected_k1, atol=1e-4)

    expected_d41 = orig_l41_down + (patch["l41_down_B"] @ patch["l41_down_A"])
    assert torch.allclose(model.model.layers[41].mlp.down_proj.weight, expected_d41, atol=1e-4)

    rev = revert_cellputer_patch(model, tmp_path)
    assert rev["action"] == "reverted"
    assert torch.allclose(model.model.layers[23].self_attn.k_proj.weight[8:16], orig_l23_k1, atol=1e-3)
    assert torch.allclose(model.model.layers[41].mlp.down_proj.weight, orig_l41_down, atol=1e-3)


def test_load_cellputer_patch_uses_private_hf_repo_by_default(tmp_path, monkeypatch) -> None:
    patch = _make_synthetic_patch()
    patch_file = tmp_path / "cellputer_patch.safetensors"
    save_file(patch, str(patch_file))

    calls: list[dict] = []

    def _fake_hf_hub_download(**kwargs):
        calls.append(kwargs)
        return str(patch_file)

    fake_hub = types.SimpleNamespace(hf_hub_download=_fake_hf_hub_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    loaded = load_cellputer_patch(token="hf_test_token")
    assert set(loaded.keys()) == set(patch.keys())
    assert len(calls) == 1
    assert calls[0]["repo_id"] == DEFAULT_CELLPUTER_REPO
    assert calls[0]["filename"] == "cellputer_patch.safetensors"
    assert calls[0]["token"] == "hf_test_token"


def test_apply_cellputer_patch_rejects_shape_mismatch() -> None:
    model = _MockCellGemma().to(torch.bfloat16)
    bad_patch = _make_synthetic_patch(hidden=16)  # wrong hidden size
    with pytest.raises(ValueError, match="Shape mismatch"):
        apply_cellputer_patch(model, bad_patch)
