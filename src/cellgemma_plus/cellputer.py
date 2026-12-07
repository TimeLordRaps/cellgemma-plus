"""Load and apply compact pure-Linear Cellputer weight-programmed patches to CellGemma-E4B."""

from __future__ import annotations

import json
import pathlib
from typing import Any, Mapping, MutableMapping

import torch
from safetensors.torch import load_file

DEFAULT_CELLPUTER_REPO = "TimeLordRaps/cellputer-v1"
DEFAULT_CELLPUTER_FILENAME = "cellputer_patch.safetensors"
DEFAULT_CELLPUTER_MANIFEST = "manifest.json"

REQUIRED_PATCH_KEYS = (
    "l23_k_kv1_A",
    "l23_k_kv1_B",
    "l23_v_kv1_A",
    "l23_v_kv1_B",
    "delta_l35_q56",
    "delta_l35_o56",
    "S_36",
    "delta_l36_gate",
    "delta_l36_up",
    "delta_l36_down",
    "S_37",
    "delta_l37_gate",
    "delta_l37_up",
    "delta_l37_down",
    "S_38",
    "delta_l38_gate",
    "delta_l38_up",
    "delta_l38_down",
    "S_39",
    "delta_l39_gate",
    "delta_l39_up",
    "delta_l39_down",
    "S_40",
    "delta_l40_gate",
    "delta_l40_up",
    "delta_l40_down",
    "S_41_128",
    "delta_l41_gate",
    "delta_l41_up",
    "l41_down_A",
    "l41_down_B",
)


def _resolve_patch_file(
    source: str | pathlib.Path,
    filename: str,
    *,
    token: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> pathlib.Path:
    p = pathlib.Path(source)
    if p.is_file():
        return p
    if p.is_dir():
        cand = p / filename
        if not cand.is_file():
            raise FileNotFoundError(f"Expected {filename!r} inside local directory {p}")
        return cand

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to download Cellputer patches from Hugging Face Hub. "
            "Install with `pip install 'cellgemma-plus[hf]'`."
        ) from exc

    downloaded = hf_hub_download(
        repo_id=str(source),
        filename=filename,
        token=token,
        revision=revision,
        local_files_only=local_files_only,
    )
    return pathlib.Path(downloaded)


def load_cellputer_patch(
    source: str | pathlib.Path = DEFAULT_CELLPUTER_REPO,
    *,
    filename: str = DEFAULT_CELLPUTER_FILENAME,
    token: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> dict[str, torch.Tensor]:
    """Load a Cellputer `.safetensors` patch from a local path or private/public HF Hub repo."""
    patch_path = _resolve_patch_file(
        source,
        filename,
        token=token,
        revision=revision,
        local_files_only=local_files_only,
    )
    tensors = load_file(str(patch_path))
    missing = [k for k in REQUIRED_PATCH_KEYS if k not in tensors]
    if missing:
        raise ValueError(f"Cellputer patch {patch_path} is missing required keys: {missing}")
    return tensors


def load_cellputer_manifest(
    source: str | pathlib.Path = DEFAULT_CELLPUTER_REPO,
    *,
    filename: str = DEFAULT_CELLPUTER_MANIFEST,
    token: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Load the JSON manifest accompanying a Cellputer adapter."""
    manifest_path = _resolve_patch_file(
        source,
        filename,
        token=token,
        revision=revision,
        local_files_only=local_files_only,
    )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _get_transformer_layers(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError("Could not locate `model.model.layers` or `model.layers` on model.")


def _validate_delta_shape(name: str, target_shape: tuple[int, ...], delta: torch.Tensor) -> None:
    if tuple(delta.shape) != tuple(target_shape):
        raise ValueError(
            f"Shape mismatch for {name}: expected {tuple(target_shape)}, got {tuple(delta.shape)}"
        )


def _apply_or_revert(
    model: Any,
    patch_or_source: str | pathlib.Path | Mapping[str, torch.Tensor],
    *,
    sign: float,
    filename: str = DEFAULT_CELLPUTER_FILENAME,
    token: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    if isinstance(patch_or_source, Mapping):
        pt: Mapping[str, torch.Tensor] = patch_or_source
        missing = [k for k in REQUIRED_PATCH_KEYS if k not in pt]
        if missing:
            raise ValueError(f"Cellputer patch mapping is missing required keys: {missing}")
        source_label = "<in-memory-mapping>"
    else:
        pt = load_cellputer_patch(
            patch_or_source,
            filename=filename,
            token=token,
            revision=revision,
            local_files_only=local_files_only,
        )
        source_label = str(patch_or_source)

    layers = _get_transformer_layers(model)
    if len(layers) < 42:
        raise ValueError(f"Expected at least 42 transformer layers for Cellputer-v1, got {len(layers)}")

    sa23 = layers[23].self_attn
    sa35 = layers[35].self_attn
    mlp41 = layers[41].mlp

    # Infer kv=1 slice width from factorized l23_k_kv1_B (512 on CellGemma-E4B)
    kv_width = int(pt["l23_k_kv1_B"].shape[0])
    q56_width = int(pt["delta_l35_q56"].shape[0])
    # H5..H6 start at 5 * head_dim where head_dim == kv_width (5 * 512 = 2560 on CellGemma-E4B)
    q56_start = 5 * kv_width
    q56_end = q56_start + q56_width

    with torch.no_grad():
        # Layer 23 kv=1 Shared KV RAM writer
        k_dev, k_dt = sa23.k_proj.weight.device, sa23.k_proj.weight.dtype
        dk = pt["l23_k_kv1_B"].to(device=k_dev, dtype=k_dt) @ pt["l23_k_kv1_A"].to(device=k_dev, dtype=k_dt)
        _validate_delta_shape("l23.k_proj[kv=1]", tuple(sa23.k_proj.weight.data[kv_width : 2 * kv_width].shape), dk)
        sa23.k_proj.weight.data[kv_width : 2 * kv_width].add_(dk, alpha=sign)

        v_dev, v_dt = sa23.v_proj.weight.device, sa23.v_proj.weight.dtype
        dv = pt["l23_v_kv1_B"].to(device=v_dev, dtype=v_dt) @ pt["l23_v_kv1_A"].to(device=v_dev, dtype=v_dt)
        _validate_delta_shape("l23.v_proj[kv=1]", tuple(sa23.v_proj.weight.data[kv_width : 2 * kv_width].shape), dv)
        sa23.v_proj.weight.data[kv_width : 2 * kv_width].add_(dv, alpha=sign)

        # Layer 35 dormant heads H5 & H6
        q_dev, q_dt = sa35.q_proj.weight.device, sa35.q_proj.weight.dtype
        dq = pt["delta_l35_q56"].to(device=q_dev, dtype=q_dt)
        _validate_delta_shape("l35.q_proj[H5:H6]", tuple(sa35.q_proj.weight.data[q56_start:q56_end].shape), dq)
        sa35.q_proj.weight.data[q56_start:q56_end].add_(dq, alpha=sign)

        o_dev, o_dt = sa35.o_proj.weight.device, sa35.o_proj.weight.dtype
        do = pt["delta_l35_o56"].to(device=o_dev, dtype=o_dt)
        _validate_delta_shape("l35.o_proj[:, H5:H6]", tuple(sa35.o_proj.weight.data[:, q56_start:q56_end].shape), do)
        sa35.o_proj.weight.data[:, q56_start:q56_end].add_(do, alpha=sign)

        # Layers 36..40 5-step contractive Neumann GRN MLPs
        for l_idx in range(36, 41):
            mlp = layers[l_idx].mlp
            sl = pt[f"S_{l_idx}"].to(device=mlp.gate_proj.weight.device, dtype=torch.long)
            dg = pt[f"delta_l{l_idx}_gate"].to(device=mlp.gate_proj.weight.device, dtype=mlp.gate_proj.weight.dtype)
            du = pt[f"delta_l{l_idx}_up"].to(device=mlp.up_proj.weight.device, dtype=mlp.up_proj.weight.dtype)
            dd = pt[f"delta_l{l_idx}_down"].to(device=mlp.down_proj.weight.device, dtype=mlp.down_proj.weight.dtype)
            _validate_delta_shape(f"l{l_idx}.gate[S]", tuple(mlp.gate_proj.weight.data[sl].shape), dg)
            _validate_delta_shape(f"l{l_idx}.up[S]", tuple(mlp.up_proj.weight.data[sl].shape), du)
            _validate_delta_shape(f"l{l_idx}.down[:, S]", tuple(mlp.down_proj.weight.data[:, sl].shape), dd)
            mlp.gate_proj.weight.data[sl] += sign * dg
            mlp.up_proj.weight.data[sl] += sign * du
            mlp.down_proj.weight.data[:, sl] += sign * dd

        # Layer 41 sign-multiplexed readout + P_perp(M41_diff)
        s41 = pt["S_41_128"].to(device=mlp41.gate_proj.weight.device, dtype=torch.long)
        dg41 = pt["delta_l41_gate"].to(device=mlp41.gate_proj.weight.device, dtype=mlp41.gate_proj.weight.dtype)
        du41 = pt["delta_l41_up"].to(device=mlp41.up_proj.weight.device, dtype=mlp41.up_proj.weight.dtype)
        _validate_delta_shape("l41.gate[S_128]", tuple(mlp41.gate_proj.weight.data[s41].shape), dg41)
        _validate_delta_shape("l41.up[S_128]", tuple(mlp41.up_proj.weight.data[s41].shape), du41)
        mlp41.gate_proj.weight.data[s41] += sign * dg41
        mlp41.up_proj.weight.data[s41] += sign * du41

        d41_dev, d41_dt = mlp41.down_proj.weight.device, mlp41.down_proj.weight.dtype
        dd41 = pt["l41_down_B"].to(device=d41_dev, dtype=d41_dt) @ pt["l41_down_A"].to(device=d41_dev, dtype=d41_dt)
        _validate_delta_shape("l41.down_proj", tuple(mlp41.down_proj.weight.data.shape), dd41)
        mlp41.down_proj.weight.data.add_(dd41, alpha=sign)

    total_bytes = sum(int(t.numel() * t.element_size()) for t in pt.values())
    return {
        "source": source_label,
        "action": "applied" if sign > 0 else "reverted",
        "layers_patched": [23, 35, 36, 37, 38, 39, 40, 41],
        "patch_mb": round(total_bytes / (1024**2), 3),
    }


def apply_cellputer_patch(
    model: Any,
    patch_or_source: str | pathlib.Path | Mapping[str, torch.Tensor] = DEFAULT_CELLPUTER_REPO,
    *,
    filename: str = DEFAULT_CELLPUTER_FILENAME,
    token: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Apply a pure-Linear Cellputer weight-programmed patch to `model` in memory."""
    return _apply_or_revert(
        model,
        patch_or_source,
        sign=1.0,
        filename=filename,
        token=token,
        revision=revision,
        local_files_only=local_files_only,
    )


def revert_cellputer_patch(
    model: Any,
    patch_or_source: str | pathlib.Path | Mapping[str, torch.Tensor] = DEFAULT_CELLPUTER_REPO,
    *,
    filename: str = DEFAULT_CELLPUTER_FILENAME,
    token: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Revert a previously applied Cellputer patch from `model` in memory."""
    return _apply_or_revert(
        model,
        patch_or_source,
        sign=-1.0,
        filename=filename,
        token=token,
        revision=revision,
        local_files_only=local_files_only,
    )
