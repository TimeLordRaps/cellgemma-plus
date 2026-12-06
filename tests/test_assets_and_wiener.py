from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import safetensors.torch
import torch

from cellgemma_plus import (
    ControlCellState,
    DecoderAssets,
    ExpressionDecoder,
    GeneticPerturbation,
    PredictionBundle,
    SmallMoleculePerturbation,
    build_prompt,
    build_pseudobulk_control,
    build_pseudobulk_from_mapping,
    build_stage1_consensus_prediction,
    compute_biophysical_kd_delta,
    load_control_sample,
    load_decoder_assets,
    parse_residual_tokens_audited,
    reconstruct_expression,
    reconstruct_wiener_ensemble,
)


def _make_dummy_decoder_assets(dataset: str = "k562") -> DecoderAssets:
    decoder = ExpressionDecoder(12, [16, 16])
    with torch.no_grad():
        for p in decoder.parameters():
            p.zero_()
        last_lin = decoder.mlp[-1]
        assert isinstance(last_lin, torch.nn.Linear)
        last_lin.bias.fill_(0.25)
    decoder.eval()
    return DecoderAssets(
        dataset=dataset,
        decoder=decoder,
        mean_deltas={"G1": 0.1, "G2": 0.05, "G3": -0.02, "G4": 0.0},
        config={"input_dim": 12, "hidden_dims": [16, 16]},
        config_sha256="cfg",
        weights_sha256="w",
        mean_deltas_sha256="m",
    )


def test_prompt_and_non_overwriting_parse() -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    assets = _make_dummy_decoder_assets("k562")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    assert "Source: G1 G2 G3 G4" in bundle.prompt
    assert "Gene knockdown: G2 knockdown sentence" in bundle.prompt
    assert bundle.turn_wrapped_prompt.startswith("<bos><|turn>user\n")

    audit = parse_residual_tokens_audited("+G1 -G2 +G1 +G2 +UNKNOWN MALFORMED", {g: i for i, g in enumerate(ctrl.genes)})
    assert not audit.is_clean
    assert len(audit.duplicate_emissions) == 1
    assert audit.sign_contradictions == ("G2",)
    assert audit.out_of_dataset_genes == ("+UNKNOWN",)
    assert audit.malformed_tokens == ("MALFORMED",)
    assert audit.up_ranks["G1"] == 0

    with pytest.raises(ValueError):
        reconstruct_expression("+G1 -G1", ctrl, bundle, assets, strict_reject_contradictions=True)


def test_wiener_shrinkage_preserves_agreement_and_suppresses_noise() -> None:
    ctrl = ControlCellState(
        cell_id="pb",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.5, 1.0, 0.5], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = SmallMoleculePerturbation("TestDrug", "CC(=O)O", 1.0)
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)

    # G1 appears in all 4 draws (+G1); G4 appears only once (+G4) -> G4 must be heavily shrunk.
    raws = ["+G1", "+G1", "+G1", "+G1 +G4"]
    preds = [
        PredictionBundle(
            prediction_id=f"p_{i}",
            control=ctrl,
            perturbation=pert.to_jsonable(),
            prompt_bundle=bundle,
            raw_text=rt,
            reconstruction=reconstruct_expression(rt, ctrl, bundle, assets, effective_len_floor=550),
            telemetry={"gene_token_logprobs": {"+G1": -0.2, "+G4": -1.5}},
        )
        for i, rt in enumerate(raws)
    ]

    wiener = reconstruct_wiener_ensemble(preds, residual_weight=0.5, wiener_tau=1.0)
    assert wiener.shrinkage_weights[0] > 0.99
    assert wiener.shrinkage_weights[3] < 0.30
    assert abs(wiener.wiener_residual[0]) > 2.0 * abs(wiener.wiener_residual[3])
    assert wiener.prediction.reconstruction.non_negative_expression
    assert wiener.prediction.reconstruction.max_additive_residual_error < 1e-5

    cons, summary = build_stage1_consensus_prediction(preds, assets, min_vote_margin=2, effective_len_floor=550)
    assert summary.consensus_up_count == 1
    assert cons.reconstruction.parse_audit.up_genes == ("G1",)


def test_local_checkpoint_loading_roundtrip(tmp_path: Path) -> None:
    dec_dir = tmp_path / "decoders" / "k562"
    dec_dir.mkdir(parents=True)
    dec = ExpressionDecoder(12, [8])
    raw_sd = {k: v.clone() for k, v in dec.state_dict().items() if not k.startswith("mlp.0.")}
    safetensors.torch.save_file(raw_sd, str(dec_dir / "model.safetensors"))
    (dec_dir / "config.json").write_text(json.dumps({"input_dim": 12, "hidden_dims": [8]}), encoding="utf-8")
    (dec_dir / "mean_delta_global.json").write_text(json.dumps({"G1": 0.1, "G2": -0.1}), encoding="utf-8")
    (tmp_path / "kg_sentences.json").write_text(json.dumps({"G1": "G1 info"}), encoding="utf-8")
    (tmp_path / "controls_sample.json").write_text(
        json.dumps(
            {
                "k562": {
                    "genes": ["G1", "G2"],
                    "cells": [{"cell_id": "c0", "expression": [1.0, 3.0]}, {"cell_id": "c1", "expression": [3.0, 1.0]}],
                }
            }
        ),
        encoding="utf-8",
    )

    loaded_dec = load_decoder_assets("k562", model_dir=tmp_path)
    assert loaded_dec.dataset == "k562"
    c0 = load_control_sample("k562", 0, model_dir=tmp_path)
    pb = build_pseudobulk_control("k562", model_dir=tmp_path)
    np.testing.assert_allclose(c0.expression, [1.0, 3.0])
    np.testing.assert_allclose(pb.expression, [2.0, 2.0])

    ext = build_pseudobulk_from_mapping(
        "hepg2",
        {"g1": 1.8},
        reference_genes=["G1", "G2"],
    )
    np.testing.assert_allclose(ext.expression, [1.8, 0.0])


def test_biophysical_kd_delta_conservation_and_wiener_hook() -> None:
    d_low = compute_biophysical_kd_delta(0.2, remaining_fraction=0.20)
    d_high = compute_biophysical_kd_delta(2.0, remaining_fraction=0.20)
    assert -0.2 <= d_low < 0.0
    assert -2.0 <= d_high < d_low

    ctrl = ControlCellState(
        cell_id="pb",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.5, 1.0, 0.25], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G4", mode="knockdown", kg_sentence="G4 kd")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    preds = [
        PredictionBundle(
            prediction_id=f"p_{i}",
            control=ctrl,
            perturbation=pert.to_jsonable(),
            prompt_bundle=bundle,
            raw_text="+G1",
            reconstruction=reconstruct_expression("+G1", ctrl, bundle, assets, effective_len_floor=550),
        )
        for i in range(4)
    ]
    w_kd = reconstruct_wiener_ensemble(
        preds,
        residual_weight=0.5,
        knockdown_target_gene="G4",
        knockdown_remaining_fraction=0.20,
    )
    exp_d = compute_biophysical_kd_delta(0.25, remaining_fraction=0.20)
    np.testing.assert_allclose(w_kd.prediction.reconstruction.predicted_lfc[3], exp_d, atol=1e-6)
    assert w_kd.prediction.reconstruction.non_negative_expression
    assert w_kd.prediction.reconstruction.max_additive_residual_error < 1e-5


def test_pseudobulk_from_mapping_coverage_and_max_missing() -> None:
    ext = build_pseudobulk_from_mapping(
        "hepg2",
        {"g1": 1.8},
        reference_genes=["G1", "G2", "G3", "G4"],
        max_missing_fraction=0.75,
    )
    assert "coverage=1/4" in ext.provenance
    np.testing.assert_allclose(ext.expression, [1.8, 0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="missing"):
        build_pseudobulk_from_mapping(
            "hepg2",
            {"g1": 1.8},
            reference_genes=["G1", "G2", "G3", "G4"],
            max_missing_fraction=0.50,
        )


def test_wiener_diagnostics_clipping_warnings_and_ensemble_hash() -> None:
    ctrl = ControlCellState(
        cell_id="pb_clip",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([0.01, 1.5, 1.0, 0.5], dtype=np.float32),
    )
    dec_neg = ExpressionDecoder(12, [16, 16])
    with torch.no_grad():
        for p in dec_neg.parameters():
            p.zero_()
        last_lin = dec_neg.mlp[-1]
        assert isinstance(last_lin, torch.nn.Linear)
        last_lin.bias.fill_(-0.5)
    dec_neg.eval()
    assets = DecoderAssets(
        dataset="k562",
        decoder=dec_neg,
        mean_deltas={"G1": 0.5, "G2": 0.05, "G3": -0.02, "G4": 0.0},
        config={"input_dim": 12, "hidden_dims": [16, 16]},
        config_sha256="cfg",
        weights_sha256="w",
        mean_deltas_sha256="m",
    )
    pert = SmallMoleculePerturbation("Drug", "CCO", 1.0)
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    preds = [
        PredictionBundle(
            prediction_id=f"c_{i}",
            control=ctrl,
            perturbation=pert.to_jsonable(),
            prompt_bundle=bundle,
            raw_text=rt,
            reconstruction=reconstruct_expression(rt, ctrl, bundle, assets, effective_len_floor=550),
        )
        for i, rt in enumerate(["-G1", "-G1 +G2"])
    ]
    w_clip = reconstruct_wiener_ensemble(preds, residual_weight=1.0, mean_shift_weight=0.1, wiener_tau=1.0)
    assert w_clip.clipped_to_zero_genes >= 1
    assert w_clip.snr_sample_count == 2
    assert len(w_clip.raw_ensemble_sha256) == 64
    assert any("clipped" in w.lower() for w in w_clip.warnings)

    # Hash changes when raw ensemble text changes
    preds_diff = list(preds[:1]) + [
        PredictionBundle(
            prediction_id="c_diff",
            control=ctrl,
            perturbation=pert.to_jsonable(),
            prompt_bundle=bundle,
            raw_text="+G2 -G4",
            reconstruction=reconstruct_expression("+G2 -G4", ctrl, bundle, assets, effective_len_floor=550),
        )
    ]
    w_diff = reconstruct_wiener_ensemble(preds_diff, residual_weight=0.5, wiener_tau=1.0)
    assert w_diff.raw_ensemble_sha256 != w_clip.raw_ensemble_sha256

    # n_samples == 1 + unknown knockdown target emits explicit warnings
    w_single = reconstruct_wiener_ensemble(
        preds[:1],
        residual_weight=0.5,
        knockdown_target_gene="NOT_IN_PANEL",
        knockdown_remaining_fraction=0.20,
    )
    assert w_single.snr_sample_count == 1
    assert any("n_samples < 2" in w for w in w_single.warnings)
    assert any("NOT_IN_PANEL" in w for w in w_single.warnings)
