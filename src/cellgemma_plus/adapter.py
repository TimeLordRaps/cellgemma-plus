"""Load and apply compact pure-Linear CellGemma+ weight-programmed patches to CellGemma-E4B."""

from __future__ import annotations

import json
import pathlib
from typing import Any
from collections.abc import Mapping

import torch
from safetensors.torch import load_file

DEFAULT_ADAPTER_REPO = "TimeLordRaps/cellgemma-plus"
DEFAULT_ADAPTER_FILENAME = "cellgemma_plus_patch.safetensors"
DEFAULT_ADAPTER_MANIFEST = "manifest.json"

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
    if not isinstance(source, (str, pathlib.Path)):
        raise TypeError(
            f"source must be a string or pathlib.Path, got {type(source).__name__}"
        )
    if isinstance(source, str) and not source.strip():
        raise ValueError("source must be non-empty")
    if not isinstance(filename, str):
        raise TypeError(f"filename must be a string, got {type(filename).__name__}")
    if not filename.strip():
        raise ValueError("filename must be non-empty")
    rel = pathlib.PurePath(filename)
    win = pathlib.PureWindowsPath(filename)
    posix = pathlib.PurePosixPath(filename)
    if (
        rel.is_absolute()
        or win.is_absolute()
        or win.root
        or win.drive
        or posix.is_absolute()
        or ".." in rel.parts
        or ".." in win.parts
        or ".." in posix.parts
    ):
        raise ValueError(f"filename must be a relative path inside the source, got {filename!r}")
    if token is not None and not isinstance(token, str):
        raise TypeError(f"token must be a string or None, got {type(token).__name__}")
    if token is not None and not token.strip():
        raise ValueError("token must be non-empty")
    if revision is not None and not isinstance(revision, str):
        raise TypeError(f"revision must be a string or None, got {type(revision).__name__}")
    if revision is not None and not revision.strip():
        raise ValueError("revision must be non-empty")
    if not isinstance(local_files_only, bool):
        raise TypeError(
            f"local_files_only must be a bool, got {type(local_files_only).__name__}"
        )
    p = pathlib.Path(source)
    if isinstance(source, pathlib.Path) and not p.exists():
        raise FileNotFoundError(f"Adapter patch source does not exist: {p}")
    if p.is_file():
        return p
    if p.is_dir():
        cand = (p / filename).resolve()
        base = p.resolve()
        if not cand.is_relative_to(base):
            raise ValueError(f"filename {filename!r} escapes local directory {p}")
        if not cand.is_file():
            raise FileNotFoundError(f"Expected {filename!r} inside local directory {p}")
        return cand

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to download CellGemma+ patches from Hugging Face Hub. "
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


def load_adapter_patch(
    source: str | pathlib.Path = DEFAULT_ADAPTER_REPO,
    *,
    filename: str = DEFAULT_ADAPTER_FILENAME,
    token: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> dict[str, torch.Tensor]:
    """Load a CellGemma+ `.safetensors` patch from a local path or private/public HF Hub repo."""
    patch_path = _resolve_patch_file(
        source,
        filename,
        token=token,
        revision=revision,
        local_files_only=local_files_only,
    )
    if patch_path.suffix.lower() != ".safetensors":
        raise ValueError(
            f"Adapter patch file must have a '.safetensors' suffix, got {str(patch_path)!r}"
        )
    tensors = load_file(str(patch_path))
    missing = [k for k in REQUIRED_PATCH_KEYS if k not in tensors]
    if missing:
        raise ValueError(f"Adapter patch {patch_path} is missing required keys: {missing}")
    return tensors


def load_adapter_manifest(
    source: str | pathlib.Path = DEFAULT_ADAPTER_REPO,
    *,
    filename: str = DEFAULT_ADAPTER_MANIFEST,
    token: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Load the JSON manifest accompanying a CellGemma+ adapter."""
    manifest_path = _resolve_patch_file(
        source,
        filename,
        token=token,
        revision=revision,
        local_files_only=local_files_only,
    )
    if manifest_path.suffix.lower() != ".json":
        raise ValueError(
            f"Adapter manifest file must have a '.json' suffix, got {str(manifest_path)!r}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict):
        raise ValueError(
            f"Adapter manifest {manifest_path} must contain a JSON object, "
            f"got {type(manifest).__name__}"
        )
    return manifest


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


def _validate_index_range(name: str, indices: torch.Tensor, size: int) -> None:
    if indices.dtype == torch.bool or indices.is_floating_point() or indices.is_complex():
        raise TypeError(
            f"Selector {name} must have an integer dtype, got {indices.dtype}"
        )
    if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= size):
        raise ValueError(
            f"Index out of range for {name}: selector values must lie in [0, {size})"
        )
    if indices.numel() > 1 and int(torch.unique(indices).numel()) != int(indices.numel()):
        raise ValueError(
            f"Selector {name} contains duplicate indices; fancy-index patching "
            "would silently drop all but one delta per duplicated row"
        )


def _validate_finite(name: str, tensor: torch.Tensor) -> None:
    if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"Non-finite values in adapter patch tensor {name!r}")


def _apply_or_revert(
    model: Any,
    patch_or_source: str | pathlib.Path | Mapping[str, torch.Tensor],
    *,
    sign: float,
    filename: str = DEFAULT_ADAPTER_FILENAME,
    token: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"model must be a torch.nn.Module, got {type(model).__name__}")
    if isinstance(patch_or_source, Mapping):
        pt: Mapping[str, torch.Tensor] = patch_or_source
        missing = [k for k in REQUIRED_PATCH_KEYS if k not in pt]
        if missing:
            raise ValueError(f"Adapter patch mapping is missing required keys: {missing}")
        _bad_types = [
            (k, type(pt[k]).__name__)
            for k in REQUIRED_PATCH_KEYS
            if not isinstance(pt[k], torch.Tensor)
        ]
        if _bad_types:
            _k, _t = _bad_types[0]
            raise TypeError(
                f"Adapter patch mapping value for {_k!r} must be a torch.Tensor, got {_t}"
                + (f" (+{len(_bad_types) - 1} more)" if len(_bad_types) > 1 else "")
            )
        source_label = "<in-memory-mapping>"
    else:
        pt = load_adapter_patch(
            patch_or_source,
            filename=filename,
            token=token,
            revision=revision,
            local_files_only=local_files_only,
        )
        source_label = str(patch_or_source)

    layers = _get_transformer_layers(model)
    if len(layers) < 42:
        raise ValueError(f"Expected at least 42 transformer layers for CellGemma+ v1, got {len(layers)}")

    sa23 = layers[23].self_attn
    sa35 = layers[35].self_attn
    mlp41 = layers[41].mlp

    kv_width = int(pt["l23_k_kv1_B"].shape[0])
    q56_width = int(pt["delta_l35_q56"].shape[0])
    q56_start = 5 * kv_width
    q56_end = q56_start + q56_width

    with torch.no_grad():
        # Phase 1: materialize and validate every delta before mutating any
        # weights, so a late shape/index error cannot leave a half-patched model.
        k_dev, k_dt = sa23.k_proj.weight.device, sa23.k_proj.weight.dtype
        dk = pt["l23_k_kv1_B"].to(device=k_dev, dtype=k_dt) @ pt["l23_k_kv1_A"].to(device=k_dev, dtype=k_dt)
        _validate_delta_shape("l23.k_proj[kv=1]", tuple(sa23.k_proj.weight.data[kv_width : 2 * kv_width].shape), dk)
        _validate_finite("l23.k_proj[kv=1]", dk)

        v_dev, v_dt = sa23.v_proj.weight.device, sa23.v_proj.weight.dtype
        dv = pt["l23_v_kv1_B"].to(device=v_dev, dtype=v_dt) @ pt["l23_v_kv1_A"].to(device=v_dev, dtype=v_dt)
        _validate_delta_shape("l23.v_proj[kv=1]", tuple(sa23.v_proj.weight.data[kv_width : 2 * kv_width].shape), dv)
        _validate_finite("l23.v_proj[kv=1]", dv)

        q_dev, q_dt = sa35.q_proj.weight.device, sa35.q_proj.weight.dtype
        dq = pt["delta_l35_q56"].to(device=q_dev, dtype=q_dt)
        _validate_delta_shape("l35.q_proj[H5:H6]", tuple(sa35.q_proj.weight.data[q56_start:q56_end].shape), dq)
        _validate_finite("l35.q_proj[H5:H6]", dq)

        o_dev, o_dt = sa35.o_proj.weight.device, sa35.o_proj.weight.dtype
        do = pt["delta_l35_o56"].to(device=o_dev, dtype=o_dt)
        _validate_delta_shape("l35.o_proj[:, H5:H6]", tuple(sa35.o_proj.weight.data[:, q56_start:q56_end].shape), do)
        _validate_finite("l35.o_proj[:, H5:H6]", do)

        sparse_deltas: list[tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for l_idx in range(36, 41):
            mlp = layers[l_idx].mlp
            _validate_index_range(f"S_{l_idx}", pt[f"S_{l_idx}"], int(mlp.gate_proj.weight.data.shape[0]))
            sl = pt[f"S_{l_idx}"].to(device=mlp.gate_proj.weight.device, dtype=torch.long)
            dg = pt[f"delta_l{l_idx}_gate"].to(device=mlp.gate_proj.weight.device, dtype=mlp.gate_proj.weight.dtype)
            du = pt[f"delta_l{l_idx}_up"].to(device=mlp.up_proj.weight.device, dtype=mlp.up_proj.weight.dtype)
            dd = pt[f"delta_l{l_idx}_down"].to(device=mlp.down_proj.weight.device, dtype=mlp.down_proj.weight.dtype)
            _validate_delta_shape(f"l{l_idx}.gate[S]", (len(sl), mlp.gate_proj.weight.data.shape[1]), dg)
            _validate_delta_shape(f"l{l_idx}.up[S]", (len(sl), mlp.up_proj.weight.data.shape[1]), du)
            _validate_delta_shape(f"l{l_idx}.down[:, S]", (mlp.down_proj.weight.data.shape[0], len(sl)), dd)
            _validate_finite(f"l{l_idx}.gate[S]", dg)
            _validate_finite(f"l{l_idx}.up[S]", du)
            _validate_finite(f"l{l_idx}.down[:, S]", dd)
            sparse_deltas.append((mlp, sl, dg, du, dd))

        _validate_index_range("S_41_128", pt["S_41_128"], int(mlp41.gate_proj.weight.data.shape[0]))
        s41 = pt["S_41_128"].to(device=mlp41.gate_proj.weight.device, dtype=torch.long)
        dg41 = pt["delta_l41_gate"].to(device=mlp41.gate_proj.weight.device, dtype=mlp41.gate_proj.weight.dtype)
        du41 = pt["delta_l41_up"].to(device=mlp41.up_proj.weight.device, dtype=mlp41.up_proj.weight.dtype)
        _validate_delta_shape("l41.gate[S_128]", (len(s41), mlp41.gate_proj.weight.data.shape[1]), dg41)
        _validate_delta_shape("l41.up[S_128]", (len(s41), mlp41.up_proj.weight.data.shape[1]), du41)
        _validate_finite("l41.gate[S_128]", dg41)
        _validate_finite("l41.up[S_128]", du41)

        d41_dev, d41_dt = mlp41.down_proj.weight.device, mlp41.down_proj.weight.dtype
        dd41 = pt["l41_down_B"].to(device=d41_dev, dtype=d41_dt) @ pt["l41_down_A"].to(device=d41_dev, dtype=d41_dt)
        _validate_delta_shape("l41.down_proj", tuple(mlp41.down_proj.weight.data.shape), dd41)
        _validate_finite("l41.down_proj", dd41)

        # Phase 2: every delta is materialized and validated; now mutate.
        sa23.k_proj.weight.data[kv_width : 2 * kv_width].add_(dk, alpha=sign)
        sa23.v_proj.weight.data[kv_width : 2 * kv_width].add_(dv, alpha=sign)
        sa35.q_proj.weight.data[q56_start:q56_end].add_(dq, alpha=sign)
        sa35.o_proj.weight.data[:, q56_start:q56_end].add_(do, alpha=sign)

        for mlp, sl, dg, du, dd in sparse_deltas:
            mlp.gate_proj.weight.data[sl] += sign * dg
            mlp.up_proj.weight.data[sl] += sign * du
            mlp.down_proj.weight.data[:, sl] += sign * dd

        mlp41.gate_proj.weight.data[s41] += sign * dg41
        mlp41.up_proj.weight.data[s41] += sign * du41
        mlp41.down_proj.weight.data.add_(dd41, alpha=sign)

    total_bytes = sum(int(t.numel() * t.element_size()) for t in pt.values())
    return {
        "source": source_label,
        "action": "applied" if sign > 0 else "reverted",
        "layers_patched": [23, 35, 36, 37, 38, 39, 40, 41],
        "patch_mb": round(total_bytes / (1024**2), 3),
    }


def apply_adapter_patch(
    model: Any,
    patch_or_source: str | pathlib.Path | Mapping[str, torch.Tensor] = DEFAULT_ADAPTER_REPO,
    *,
    filename: str = DEFAULT_ADAPTER_FILENAME,
    token: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Apply a pure-Linear CellGemma+ weight-programmed patch to `model` in memory."""
    return _apply_or_revert(
        model,
        patch_or_source,
        sign=1.0,
        filename=filename,
        token=token,
        revision=revision,
        local_files_only=local_files_only,
    )


def revert_adapter_patch(
    model: Any,
    patch_or_source: str | pathlib.Path | Mapping[str, torch.Tensor] = DEFAULT_ADAPTER_REPO,
    *,
    filename: str = DEFAULT_ADAPTER_FILENAME,
    token: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Revert a previously applied CellGemma+ patch from `model` in memory."""
    return _apply_or_revert(
        model,
        patch_or_source,
        sign=-1.0,
        filename=filename,
        token=token,
        revision=revision,
        local_files_only=local_files_only,
    )
