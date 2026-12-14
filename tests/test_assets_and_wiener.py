from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import safetensors.torch
import torch

from cellgemma_plus import (
    ClinicalPerturbation,
    CombinatorialPerturbation,
    ControlCellState,
    aggregate_ensemble,
    DecoderAssets,
    ExpressionDecoder,
    GeneticPerturbation,
    PredictionBundle,
    PromptBundle,
    RankingTelemetry,
    ReconstructionResult,
    ResidualParseAudit,
    SmallMoleculePerturbation,
    build_prompt,
    build_pseudobulk_control,
    format_perturbation_block,
    build_pseudobulk_from_mapping,
    build_stage1_consensus_prediction,
    compute_biophysical_kd_delta,
    load_control_sample,
    load_decoder_assets,
    load_kg_sentences,
    parse_residual_tokens_audited,
    rank_top_genes,
    reconstruct_expression,
    reconstruct_wiener_ensemble,
)
from cellgemma_plus.types import EnsembleSummary, Stage1ConsensusSummary


@pytest.mark.parametrize(
    "hidden_dims,max_exp_arg,match",
    [
        ([0], 88.0, "hidden_dims must be positive"),
        ([16, 0], 88.0, "hidden_dims must be positive"),
        ([-4], 88.0, "hidden_dims must be positive"),
        ([16], 0.0, "max_exp_arg must be finite and positive"),
        ([16], -1.0, "max_exp_arg must be finite and positive"),
        ([16], float("nan"), "max_exp_arg must be finite and positive"),
        ([16], float("inf"), "max_exp_arg must be finite and positive"),
    ],
)
def test_expression_decoder_rejects_degenerate_architecture(
    hidden_dims: list[int], max_exp_arg: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        ExpressionDecoder(12, hidden_dims, max_exp_arg=max_exp_arg)


def test_expression_decoder_rejects_malformed_architecture_values() -> None:
    # Regression: float/bool/string dimensions were silently int()-truncated
    # (12.9 -> 12, True -> 1, "16" -> 16), and a string hidden_dims container
    # was exploded into per-character widths.
    dec = ExpressionDecoder(np.int64(12), [np.int32(16), 8], max_exp_arg=np.float64(88.0))
    assert dec.input_dim == 12 and type(dec.input_dim) is int
    assert dec.hidden_dims == (16, 8)
    assert dec.max_exp_arg == 88.0

    for bad_input, match in [
        (12.0, "input_dim must be a non-boolean integer, got float"),
        (12.9, "input_dim must be a non-boolean integer, got float"),
        (True, "input_dim must be a non-boolean integer, got bool"),
        (np.bool_(True), "input_dim must be a non-boolean integer, got bool"),
        ("12", "input_dim must be a non-boolean integer, got str"),
        (None, "input_dim must be a non-boolean integer, got NoneType"),
        ([12], "input_dim must be a non-boolean integer, got list"),
        (12 + 0j, "input_dim must be a non-boolean integer, got complex"),
    ]:
        with pytest.raises(TypeError, match=match):
            ExpressionDecoder(bad_input, [16])  # type: ignore[arg-type]

    for bad_hidden, match in [
        ([16.9], "hidden_dims must contain only non-boolean integers, got float at index 0"),
        (["16"], "hidden_dims must contain only non-boolean integers, got str at index 0"),
        ([True], "hidden_dims must contain only non-boolean integers, got bool at index 0"),
        ([None], "hidden_dims must contain only non-boolean integers, got NoneType at index 0"),
        ([[16]], "hidden_dims must contain only non-boolean integers, got list at index 0"),
        ("16", "hidden_dims must be a sequence of integers, got str"),
        (b"16", "hidden_dims must be a sequence of integers, got bytes"),
        (16, "hidden_dims must be a sequence of integers, got int"),
        (None, "hidden_dims must be a sequence of integers, got NoneType"),
        (iter([16]), "hidden_dims must be a sequence of integers, got list_iterator"),
        (np.array([[16, 8]]), "hidden_dims must be a sequence of integers, got ndarray with shape"),
    ]:
        with pytest.raises(TypeError, match=match):
            ExpressionDecoder(12, bad_hidden)  # type: ignore[arg-type]

    for bad_exp, match in [
        (True, "max_exp_arg must be a real numeric value, got bool"),
        (np.bool_(True), "max_exp_arg must be a real numeric value, got bool"),
        ("88", "max_exp_arg must be a real numeric value, got str"),
        (None, "max_exp_arg must be a real numeric value, got NoneType"),
        ([88], "max_exp_arg must be a real numeric value, got list"),
        (88 + 1j, "max_exp_arg must be a real numeric value, got complex"),
        (np.complex128(88 + 1j), "max_exp_arg must be a real numeric value, got complex"),
    ]:
        with pytest.raises(TypeError, match=match):
            ExpressionDecoder(12, [16], max_exp_arg=bad_exp)  # type: ignore[arg-type]

    from decimal import Decimal

    assert ExpressionDecoder(12, [16], max_exp_arg=Decimal("88")).max_exp_arg == 88.0


def test_expression_decoder_forward_rejects_mismatched_shapes() -> None:
    decoder = ExpressionDecoder(4, [8])
    decoder.eval()

    # Regression: these used to surface as cryptic BatchNorm RuntimeErrors
    # or a raw IndexError instead of naming the expected/actual shapes.
    with pytest.raises(ValueError, match="features must be a 2-D tensor"):
        decoder(torch.randn(4), torch.rand(1))
    with pytest.raises(ValueError, match="does not match decoder input_dim"):
        decoder(torch.randn(3, 5), torch.rand(3))
    with pytest.raises(ValueError, match="does not match decoder input_dim"):
        decoder(torch.randn(3, 3), torch.rand(3))
    with pytest.raises(ValueError, match="one value per feature row"):
        decoder(torch.randn(3, 4), torch.rand(5))
    with pytest.raises(ValueError, match="one value per feature row"):
        decoder(torch.randn(3, 4), torch.rand(3, 2))


def test_expression_decoder_forward_is_deterministic_in_train_mode() -> None:
    decoder = ExpressionDecoder(4, [8])
    decoder.bn0.running_mean.fill_(10.0)
    decoder.bn0.running_var.fill_(4.0)
    decoder.bn0.num_batches_tracked.fill_(7)
    decoder.train()

    features = torch.zeros((4, 4))
    controls = torch.ones(4)
    running_mean_before = decoder.bn0.running_mean.clone()
    running_var_before = decoder.bn0.running_var.clone()
    batches_before = int(decoder.bn0.num_batches_tracked)

    with torch.no_grad():
        first = decoder(features, controls).clone()
        second = decoder(features, controls).clone()

    # Regression: train-mode BatchNorm used to make repeated reconstruction
    # depend on call order and mutate the shared decoder's running stats.
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(decoder.bn0.running_mean, running_mean_before)
    torch.testing.assert_close(decoder.bn0.running_var, running_var_before)
    assert int(decoder.bn0.num_batches_tracked) == batches_before
    assert decoder.training
    assert decoder.bn0.training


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


def test_control_cell_state_does_not_freeze_caller_array() -> None:
    expr = np.array([2.0, 1.0, 0.5], dtype=np.float32)
    ctrl = ControlCellState(
        cell_id="alias-check",
        dataset="k562",
        genes=("G1", "G2", "G3"),
        expression=expr,
    )

    # Regression: construction must not make the caller's source array read-only.
    assert expr.flags.writeable
    expr[0] = 9.0
    assert ctrl.expression[0] == np.float32(2.0)

    # The stored state itself remains immutable.
    assert not ctrl.expression.flags.writeable
    with pytest.raises(ValueError):
        ctrl.expression[0] = 1.0


def test_control_cell_state_rejects_nonstring_gene_symbols() -> None:
    expr = np.array([1.0, 2.0], dtype=np.float32)

    # Regression: non-string genes were silently coerced via str(), so
    # 5/None/True became the bogus symbols "5"/"NONE"/"TRUE".
    for bad_genes, match in [
        (("G1", 5), "genes must contain only strings, got int at index 1"),
        (("G1", None), "genes must contain only strings, got NoneType at index 1"),
        (("G1", True), "genes must contain only strings, got bool at index 1"),
        (("G1", ["G2"]), "genes must contain only strings, got list at index 1"),
        (("G1", "  "), "genes\\[1\\] must be a non-empty gene symbol"),
        ("G1G2", "genes must be a sequence of gene strings, got str"),
    ]:
        with pytest.raises((TypeError, ValueError), match=match):
            ControlCellState(
                cell_id="bad-genes",
                dataset="k562",
                genes=bad_genes,  # type: ignore[arg-type]
                expression=expr,
            )


def test_control_cell_state_rejects_complex_expression() -> None:
    # Regression: complex expression values were cast to float32 with only a
    # ComplexWarning, silently discarding their imaginary parts.
    with pytest.raises(TypeError, match="expression must be real-valued, got complex"):
        ControlCellState(
            cell_id="complex-expr",
            dataset="k562",
            genes=("G1", "G2"),
            expression=np.array([1 + 2j, 0.0]),
        )

    with pytest.raises(TypeError, match="expression must be real-valued, got complex"):
        ControlCellState(
            cell_id="pure-imag-expr",
            dataset="k562",
            genes=("G1", "G2"),
            expression=np.array([1j, 2j]),
        )


def test_control_cell_state_rejects_malformed_identity_and_containers() -> None:
    from decimal import Decimal
    from fractions import Fraction

    expr = np.array([1.0, 2.0], dtype=np.float32)

    def make(**overrides):
        kwargs = {
            "cell_id": "c0",
            "dataset": "k562",
            "genes": ("G1", "G2"),
            "expression": expr,
        }
        kwargs.update(overrides)
        return ControlCellState(**kwargs)

    # Regression: non-string cell_id/dataset/normalization/provenance were
    # stored verbatim (5, True, b"c0", ["c0"]) despite str annotations.
    for field, bad, match in [
        ("cell_id", 5, "cell_id must be a string, got int"),
        ("cell_id", None, "cell_id must be a string, got NoneType"),
        ("cell_id", True, "cell_id must be a string, got bool"),
        ("cell_id", b"c0", "cell_id must be a string, got bytes"),
        ("cell_id", ["c0"], "cell_id must be a string, got list"),
        ("dataset", 5, "dataset must be a string, got int"),
        ("dataset", None, "dataset must be a string, got NoneType"),
        ("dataset", ["k562"], "dataset must be a string, got list"),
        ("normalization", 5, "normalization must be a string, got int"),
        ("normalization", None, "normalization must be a string, got NoneType"),
        ("provenance", 5, "provenance must be a string, got int"),
        ("provenance", None, "provenance must be a string, got NoneType"),
        ("provenance", ["p"], "provenance must be a string, got list"),
    ]:
        with pytest.raises(TypeError, match=match):
            make(**{field: bad})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="cell_id must be non-empty"):
        make(cell_id="   ")

    # Regression: unordered gene containers (set/dict) silently reordered
    # the panel relative to expression values; generators/non-sequences
    # failed with raw iteration errors or empty-panel messages.
    for bad_genes, match in [
        ({"G1", "G2"}, "genes must be a sequence of gene strings, got set"),
        ({"G1": 0, "G2": 1}, "genes must be a sequence of gene strings, got dict"),
        (iter(["G1", "G2"]), "genes must be a sequence of gene strings, got list_iterator"),
        (7, "genes must be a sequence of gene strings, got int"),
        (None, "genes must be a sequence of gene strings, got NoneType"),
        (np.array([["G1", "G2"]]), "genes must be a sequence of gene strings, got ndarray with shape"),
    ]:
        with pytest.raises(TypeError, match=match):
            make(genes=bad_genes)  # type: ignore[arg-type]

    # Regression: bool/string expression containers were silently cast
    # (True -> 1.0, "2.0" -> 2.0) instead of failing as non-numeric data.
    for bad_expr, match in [
        ([True, False], "expression must be a real numeric array, got dtype bool"),
        (np.array([True, False]), "expression must be a real numeric array, got dtype bool"),
        (["2.0", "1.0"], "expression must be a real numeric array"),
        ("ab", "expression must be a real numeric array, got str"),
        (None, "expression must be a real numeric array, got NoneType"),
        (np.array([2.0, None], dtype=object), "expression must be real-valued, got complex/object values"),
        ({'a': 2.0, 'b': 1.0}, "expression must be a real numeric array|expression must be real-valued"),
    ]:
        with pytest.raises(TypeError, match=match):
            make(expression=bad_expr)  # type: ignore[arg-type]

    # Valid ordered containers and genuine real numerics still work, and
    # NumPy strings normalize to plain str.
    ok = make(
        cell_id=np.str_("c0"),
        dataset=" K562 ",
        genes=["g1", " G2 "],
        expression=[Decimal("1.0"), Fraction(2, 1)],
        normalization=np.str_("log1p_libnorm"),
        provenance=np.str_("caller"),
    )
    assert ok.cell_id == "c0" and type(ok.cell_id) is str
    assert ok.dataset == "k562"
    assert ok.genes == ("G1", "G2")
    assert ok.normalization == "log1p_libnorm" and type(ok.normalization) is str
    assert ok.provenance == "caller" and type(ok.provenance) is str
    np.testing.assert_allclose(ok.expression, [1.0, 2.0])


def test_residual_parse_audit_rejects_malformed_sequences_and_ranks() -> None:
    def audit(**overrides):
        kwargs = {
            "raw_token_count": 2,
            "up_genes": ("G1",),
            "down_genes": ("G2",),
            "up_ranks": {"G1": 0},
            "down_ranks": {"G2": 0},
            "duplicate_emissions": (),
            "sign_contradictions": (),
            "out_of_dataset_genes": (),
            "malformed_tokens": (),
        }
        kwargs.update(overrides)
        return ResidualParseAudit(**kwargs)

    # Valid lists are normalized to the declared tuple/dict shapes and
    # NumPy integer ranks become plain ints.
    valid = audit(
        raw_token_count=np.int64(3),
        up_genes=["G1"],
        up_ranks={"G1": np.int32(0)},
        duplicate_emissions=[["+", "G1", 0, 1]],
    )
    assert valid.raw_token_count == 3 and type(valid.raw_token_count) is int
    assert valid.up_genes == ("G1",)
    assert valid.up_ranks == {"G1": 0}
    assert valid.duplicate_emissions == (("+", "G1", 0, 1),)
    assert valid.to_jsonable()["up_genes"] == ["G1"]

    # Regression: a plain string was iterated character-by-character, so
    # up_genes="G1" produced count 2 and genes ["G", "1"] in JSON.
    for bad in ("G1", b"G1", (5,), (None,), ("  ",)):
        with pytest.raises((TypeError, ValueError)):
            audit(up_genes=bad)  # type: ignore[arg-type]
    for field in ("down_genes", "sign_contradictions", "out_of_dataset_genes", "malformed_tokens"):
        with pytest.raises(TypeError, match=f"{field} must be a sequence of strings"):
            audit(**{field: "G1"})  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="raw_token_count must be an integer"):
        audit(raw_token_count="2")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="raw_token_count must be an integer"):
        audit(raw_token_count=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="raw_token_count must be non-negative"):
        audit(raw_token_count=-1)

    with pytest.raises(TypeError, match="up_ranks must be a mapping"):
        audit(up_ranks=[("G1", 0)])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="up_ranks keys must be strings"):
        audit(up_ranks={5: 0})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="up_ranks values must be integers"):
        audit(up_ranks={"G1": 0.5})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="up_ranks rank for gene 'G1' must be non-negative"):
        audit(up_ranks={"G1": -1})

    with pytest.raises(TypeError, match="duplicate_emissions must be a sequence"):
        audit(duplicate_emissions="+G1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must have 4 items"):
        audit(duplicate_emissions=(("+", "G1", 0),))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="first_rank must be an integer"):
        audit(duplicate_emissions=(("+", "G1", 0.5, 1),))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate_rank must be non-negative"):
        audit(duplicate_emissions=(("+", "G1", 0, -1),))


def test_parse_residual_tokens_rejects_malformed_inputs() -> None:
    # Regression: non-string raw_text crashed with a raw AttributeError on
    # .strip(), and a string gene_to_idx silently matched genes by
    # substring membership instead of as a mapping.
    for bad_text in (None, 123, ["+G1"], b"+G1"):
        with pytest.raises(TypeError, match="raw_text must be a string"):
            parse_residual_tokens_audited(bad_text, {"G1": 0})  # type: ignore[arg-type]

    for bad_map in (None, "G1", ["G1"], 7):
        with pytest.raises(TypeError, match="gene_to_idx must be a mapping"):
            parse_residual_tokens_audited("+G1", bad_map)  # type: ignore[arg-type]

    audit = parse_residual_tokens_audited("+G1 -G2", {"G1": 0, "G2": 1})
    assert audit.up_genes == ("G1",)
    assert audit.down_genes == ("G2",)
    assert audit.is_clean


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


def test_reconstruct_expression_rejects_malformed_objects_and_flag() -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    assets = _make_dummy_decoder_assets("k562")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)

    # Regression: malformed object arguments crashed with raw
    # AttributeErrors on .dataset/.baseline_mean_prediction.
    for bad, match in [
        (None, "control must be a ControlCellState, got NoneType"),
        ("ctrl", "control must be a ControlCellState, got str"),
        (7, "control must be a ControlCellState, got int"),
    ]:
        with pytest.raises(TypeError, match=match):
            reconstruct_expression("+G1", bad, bundle, assets)  # type: ignore[arg-type]

    for bad, match in [
        (None, "prompt_bundle must be a PromptBundle, got NoneType"),
        ("bundle", "prompt_bundle must be a PromptBundle, got str"),
        (7, "prompt_bundle must be a PromptBundle, got int"),
    ]:
        with pytest.raises(TypeError, match=match):
            reconstruct_expression("+G1", ctrl, bad, assets)  # type: ignore[arg-type]

    for bad, match in [
        (None, "decoder_assets must be DecoderAssets, got NoneType"),
        ("assets", "decoder_assets must be DecoderAssets, got str"),
        (7, "decoder_assets must be DecoderAssets, got int"),
    ]:
        with pytest.raises(TypeError, match=match):
            reconstruct_expression("+G1", ctrl, bundle, bad)  # type: ignore[arg-type]

    # Regression: truthy non-bool flags ("no", [1], 1.0, ...) silently
    # enabled strict contradiction rejection.
    for bad_flag, match in [
        ("yes", "strict_reject_contradictions must be a boolean, got str"),
        ("no", "strict_reject_contradictions must be a boolean, got str"),
        (1, "strict_reject_contradictions must be a boolean, got int"),
        (1.0, "strict_reject_contradictions must be a boolean, got float"),
        ([1], "strict_reject_contradictions must be a boolean, got list"),
        (None, "strict_reject_contradictions must be a boolean, got NoneType"),
    ]:
        with pytest.raises(TypeError, match=match):
            reconstruct_expression(
                "+G1 -G1", ctrl, bundle, assets,
                strict_reject_contradictions=bad_flag,  # type: ignore[arg-type]
            )

    # Genuine booleans (incl. NumPy scalars) keep their semantics.
    with pytest.raises(ValueError, match="Contradictory"):
        reconstruct_expression(
            "+G1 -G1", ctrl, bundle, assets, strict_reject_contradictions=np.bool_(True)
        )
    relaxed = reconstruct_expression(
        "+G1 -G1", ctrl, bundle, assets, strict_reject_contradictions=False
    )
    assert relaxed.parse_audit.sign_contradictions == ("G1",)

    # Regression: raw_text/flag/floor validation used to run only after the
    # decoder_assets check (and the floor only after parsing), so a bad
    # scalar behind a bad assets argument reported the wrong argument.
    for bad_raw, tn in [(123, "int"), (None, "NoneType"), ([], "list")]:
        with pytest.raises(TypeError, match=f"raw_text must be a string, got {tn}"):
            reconstruct_expression(bad_raw, ctrl, bundle, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict_reject_contradictions must be a boolean"):
        reconstruct_expression("+G1", ctrl, bundle, None, strict_reject_contradictions="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="effective_len_floor must be an integer"):
        reconstruct_expression("+G1", ctrl, bundle, None, effective_len_floor="550")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_baseline,match",
    [
        (np.array([1 + 1j, 0, 0, 0]), "baseline_mean_prediction must be real-valued, got complex dtype"),
        (np.array([True, True, False, True]), "baseline_mean_prediction must be a real numeric array, got dtype bool"),
        ("abc", "baseline_mean_prediction must be a real numeric array, got str"),
        (None, "baseline_mean_prediction must be a real numeric array, got NoneType"),
        (np.array(["a", "b", "c", "d"]), "baseline_mean_prediction must be a real numeric array"),
        (np.array([1, None, 2, 3], dtype=object), "baseline_mean_prediction must be real-valued, got complex/object values"),
    ],
)
def test_reconstruct_expression_rejects_malformed_baseline_values(bad_baseline, match: str) -> None:
    from dataclasses import replace

    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    assets = _make_dummy_decoder_assets("k562")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)

    # Regression: complex/bool baselines were silently cast (imaginary
    # parts discarded, True treated as 1.0), and a list baseline crashed
    # with a raw AttributeError on .shape.
    with pytest.raises(TypeError, match=match):
        replace(bundle, baseline_mean_prediction=bad_baseline)

    # A plain numeric list baseline converts cleanly to a real array.
    list_bundle = replace(
        bundle, baseline_mean_prediction=[2.1, 1.05, 0.48, 0.1]
    )
    ok = reconstruct_expression("+G1", ctrl, list_bundle, assets)
    assert ok.predicted_expression.shape == (4,)


def test_build_prompt_rejects_malformed_mean_deltas() -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2"),
        expression=np.array([1.0, 2.0], dtype=np.float32),
    )
    pert = GeneticPerturbation("G1", kg_sentence="G1 sentence")

    # Regression: bool/string mean-deltas were silently converted via
    # float(), and NumPy complex values were cast to real discarding
    # imaginary parts (ComplexWarning only).
    for bad_value, match in [
        (True, "got bool for gene 'G1'"),
        (np.bool_(True), "got bool for gene 'G1'"),
        ("0.5", "got str for gene 'G1'"),
        ("x", "got str for gene 'G1'"),
        (None, "got NoneType for gene 'G1'"),
        ([0.5], "got list for gene 'G1'"),
        (0.5 + 2j, "got complex for gene 'G1'"),
        (np.complex128(0.5 + 2j), "got complex for gene 'G1'"),
    ]:
        with pytest.raises(TypeError, match=match):
            build_prompt(ctrl, pert, {"G1": bad_value, "G2": 0.0})  # type: ignore[dict-item]

    for bad_mapping in (None, "G1G2", [("G1", 0.1), ("G2", 0.0)]):
        with pytest.raises(TypeError, match="mean_deltas must be a mapping"):
            build_prompt(ctrl, pert, bad_mapping)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="control must be a ControlCellState"):
        build_prompt("ctrl", pert, {"G1": 0.1, "G2": 0.0})  # type: ignore[arg-type]

    # Regression: an invalid perturbation previously failed late inside
    # format_perturbation_block — or, with incomplete mean_deltas, behind a
    # misleading missing-mean-delta KeyError. It must fail upfront.
    for bad_pert, tn in [(None, "NoneType"), (123, "int"), ("x", "str"), ([], "list")]:
        with pytest.raises(TypeError, match=f"perturbation must be a .* got {tn}"):
            build_prompt(ctrl, bad_pert, {"G1": 0.0, "G2": 0.0})  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"perturbation must be a .* got {tn}"):
            build_prompt(ctrl, bad_pert, {})  # type: ignore[arg-type]

    # Genuine real numerics still work, including NumPy scalars/Decimal.
    from decimal import Decimal
    from fractions import Fraction

    for good, expected in (
        (0.5, 0.5),
        (1, 1.0),
        (np.float64(0.5), 0.5),
        (np.int64(1), 1.0),
        (Decimal("0.5"), 0.5),
        (Fraction(1, 2), 0.5),
    ):
        bundle = build_prompt(ctrl, pert, {"G1": good, "G2": 0.0})
        assert bundle.mean_shift_vec[0] == pytest.approx(expected)


def test_genetic_perturbation_validates_and_normalizes_mode() -> None:
    # Valid modes normalize like gene symbols: case/whitespace-insensitive.
    assert GeneticPerturbation("G2", mode="KNOCKDOWN", kg_sentence="s").mode == "knockdown"
    assert GeneticPerturbation("G2", mode=" CytOkInE ", kg_sentence="s").mode == "cytokine"
    assert GeneticPerturbation("G2", mode=np.str_("knockdown"), kg_sentence="s").mode == "knockdown"
    assert GeneticPerturbation("G2", kg_sentence="s").mode == "knockdown"

    # Regression: non-string modes failed with a misleading ValueError
    # from the membership check instead of a clear type error.
    for bad_mode, match in [
        (1, "mode must be a string, got int"),
        (True, "mode must be a string, got bool"),
        (None, "mode must be a string, got NoneType"),
        (b"knockdown", "mode must be a string, got bytes"),
        (["knockdown"], "mode must be a string, got list"),
    ]:
        with pytest.raises(TypeError, match=match):
            GeneticPerturbation("G2", mode=bad_mode, kg_sentence="s")  # type: ignore[arg-type]

    for bad_mode in ("overexpression", "", "  ", "knock-down"):
        with pytest.raises(ValueError, match="mode must be 'knockdown' or 'cytokine'"):
            GeneticPerturbation("G2", mode=bad_mode, kg_sentence="s")

    # Normalized modes drive prompt formatting as before.
    knockdown = GeneticPerturbation("G2", mode="KNOCKDOWN", kg_sentence="G2 sentence")
    assert format_perturbation_block(knockdown) == "Gene knockdown: G2 sentence"
    cytokine = GeneticPerturbation("G2", mode=" Cytokine ", kg_sentence="G2 promotes growth")
    assert format_perturbation_block(cytokine) == "G2 promotes growth"


def test_build_prompt_rejects_nonboolean_allow_missing_flag() -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    sparse = {"G1": 0.1}

    # Regression: truthy non-bool flags ("no", [1], 1.0, ...) silently
    # enabled missing-mean-delta tolerance instead of failing clearly.
    for bad_flag, match in [
        ("yes", "allow_missing_mean_delta_zero must be a boolean, got str"),
        ("no", "allow_missing_mean_delta_zero must be a boolean, got str"),
        ("", "allow_missing_mean_delta_zero must be a boolean, got str"),
        (1, "allow_missing_mean_delta_zero must be a boolean, got int"),
        (0, "allow_missing_mean_delta_zero must be a boolean, got int"),
        (1.0, "allow_missing_mean_delta_zero must be a boolean, got float"),
        ([1], "allow_missing_mean_delta_zero must be a boolean, got list"),
        (None, "allow_missing_mean_delta_zero must be a boolean, got NoneType"),
    ]:
        with pytest.raises(TypeError, match=match):
            build_prompt(
                ctrl, pert, sparse,
                allow_missing_mean_delta_zero=bad_flag,  # type: ignore[arg-type]
            )

    # Genuine booleans (incl. NumPy scalars) keep their semantics.
    bundle = build_prompt(
        ctrl, pert, sparse, allow_missing_mean_delta_zero=np.bool_(True)
    )
    assert bundle.missing_mean_delta_genes == ("G2", "G3", "G4")

    with pytest.raises(KeyError, match="3 control genes missing"):
        build_prompt(ctrl, pert, sparse, allow_missing_mean_delta_zero=False)


def test_combinatorial_perturbation_rejects_invalid_items() -> None:
    valid = (
        GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown"),
        SmallMoleculePerturbation("Drug", "CCO", 1.0),
        ClinicalPerturbation("treatment"),
    )
    combo = CombinatorialPerturbation(valid)
    assert combo.format_prompt_block()
    assert combo.to_jsonable()["kind"] == "combinatorial"

    # A list is normalized to the declared tuple type.
    from_list = CombinatorialPerturbation(list(valid))
    assert isinstance(from_list.perturbations, tuple)

    # Regression: strings/ints/None used to construct successfully, then
    # fail late with AttributeError in format_prompt_block/to_jsonable.
    for bad in [("nope",), (7,), (None,), "nope", 7]:
        with pytest.raises(ValueError, match="CombinatorialPerturbation"):
            CombinatorialPerturbation(bad)  # type: ignore[arg-type]


def test_perturbation_string_fields_reject_non_strings() -> None:
    # Regression: GeneticPerturbation coerced None/123/True into the literal
    # gene symbols "NONE"/"123"/"TRUE"; sibling string fields crashed later
    # with raw AttributeError on .strip().
    for bad_symbol in (None, 123, True, ["G1"]):
        with pytest.raises(TypeError, match="gene_symbol must be a string"):
            GeneticPerturbation(bad_symbol)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="kg_sentence must be a string"):
        GeneticPerturbation("G1", kg_sentence=5)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="drug_name must be a string"):
        SmallMoleculePerturbation(5, "CCO", 1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="smiles must be a string"):
        SmallMoleculePerturbation("Drug", 5, 1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="unit must be a string"):
        SmallMoleculePerturbation("Drug", "CCO", 1.0, unit=5)  # type: ignore[arg-type]

    for bad_name in (5, ["treatment"], None):
        with pytest.raises(TypeError, match="treatment_name must be a string"):
            ClinicalPerturbation(bad_name)  # type: ignore[arg-type]


def test_perturbation_fields_normalize_numpy_and_real_numeric_values() -> None:
    import json
    from decimal import Decimal
    from fractions import Fraction

    # Regression: np.float32/int64, Decimal, and Fraction concentrations
    # were rejected (np.float64 slipped through only because it subclasses
    # float), while NumPy string fields were stored verbatim as np.str_.
    for good, expected in [
        (1.5, 1.5),
        (2, 2.0),
        (np.float64(1.5), 1.5),
        (np.float32(1.5), 1.5),
        (np.int64(2), 2.0),
        (np.int32(2), 2.0),
        (Decimal("1.5"), 1.5),
        (Fraction(3, 2), 1.5),
    ]:
        sm = SmallMoleculePerturbation("Drug", "CCO", good)
        assert sm.concentration == expected and type(sm.concentration) is float

    for bad, match in [
        (True, "concentration must be a real numeric value, got bool"),
        (np.bool_(True), "concentration must be a real numeric value, got bool"),
        ("1.5", "concentration must be a real numeric value, got str"),
        (None, "concentration must be a real numeric value, got NoneType"),
        ([1.5], "concentration must be a real numeric value, got list"),
        (1.5 + 0j, "concentration must be a real numeric value, got complex"),
        (np.complex128(1.5 + 0j), "concentration must be a real numeric value, got complex"),
    ]:
        with pytest.raises(TypeError, match=match):
            SmallMoleculePerturbation("Drug", "CCO", bad)  # type: ignore[arg-type]

    sm = SmallMoleculePerturbation(
        np.str_("Drug"), np.str_("CCO"), np.float64(2.0), unit=np.str_("uM")
    )
    assert type(sm.drug_name) is str and type(sm.smiles) is str and type(sm.unit) is str
    assert json.loads(json.dumps(sm.to_jsonable()))["concentration"] == 2.0

    clinical = ClinicalPerturbation(np.str_("DrugX"))
    assert type(clinical.treatment_name) is str

    genetic = GeneticPerturbation("G2", kg_sentence=np.str_(" G2 sentence "))
    assert type(genetic.kg_sentence) is str
    assert genetic.kg_sentence == " G2 sentence "


def test_prompt_formatting_rejects_malformed_perturbation_inputs() -> None:
    # Regression: non-perturbation objects fell through to a raw
    # AttributeError on .format_prompt_block().
    for bad in ("G1 knockdown", None, 7, object()):
        with pytest.raises(TypeError, match="perturbation must be a"):
            format_perturbation_block(bad)  # type: ignore[arg-type]

    genetic = GeneticPerturbation("G1")
    # Regression: non-mapping KG input and non-string KG sentences crashed
    # with raw AttributeError on .get()/.strip().
    with pytest.raises(TypeError, match="kg_sentences must be a mapping"):
        genetic.format_prompt_block(kg_sentences="nope")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a string, got int"):
        genetic.format_prompt_block(kg_sentences={"G1": 5})  # type: ignore[dict-item]
    with pytest.raises(KeyError, match="not found in kg_sentences"):
        genetic.format_prompt_block(kg_sentences={"G1": None})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="kg_sentences sentence for gene 'G1' must be non-empty"):
        genetic.format_prompt_block(kg_sentences={"G1": "   "})

    assert format_perturbation_block(
        genetic, kg_sentences={"G1": "G1 info"}
    ) == "Gene knockdown: G1 info"


def test_ensemble_functions_reject_malformed_prediction_sequences() -> None:
    # Regression: string/bytes/dict/non-sequence inputs crashed raw with
    # AttributeError/KeyError/TypeError, and non-PredictionBundle items
    # failed late on .control instead of at the ensemble boundary.
    preds = _wiener_preds()
    pred = preds[0]
    assets = _make_dummy_decoder_assets("k562")

    bad_sequences = [
        (None, "predictions must be a sequence of PredictionBundle objects, got NoneType"),
        ("pred", "predictions must be a sequence of PredictionBundle objects, got str"),
        (b"pred", "predictions must be a sequence of PredictionBundle objects, got bytes"),
        ({"p": pred}, "predictions must be a sequence of PredictionBundle objects, got dict"),
        (iter([pred]), "predictions must be a sequence of PredictionBundle objects, got list_iterator"),
        (7, "predictions must be a sequence of PredictionBundle objects, got int"),
    ]
    for bad, match in bad_sequences:
        with pytest.raises(TypeError, match=match):
            aggregate_ensemble(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=match):
            build_stage1_consensus_prediction(bad, assets)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=match):
            reconstruct_wiener_ensemble(bad)  # type: ignore[arg-type]

    bad_items = [
        ([7], "got int at index 0"),
        ([None], "got NoneType at index 0"),
        (["x"], "got str at index 0"),
        ((pred, 7), "got int at index 1"),
        ([{"control": pred.control}], "got dict at index 0"),
    ]
    for bad, match in bad_items:
        with pytest.raises(TypeError, match=match):
            aggregate_ensemble(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=match):
            build_stage1_consensus_prediction(bad, assets)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=match):
            reconstruct_wiener_ensemble(bad)  # type: ignore[arg-type]

    # Aligned list/tuple inputs still work through all three entry points.
    assert aggregate_ensemble(tuple(preds)).n_samples == len(preds)
    _, consensus = build_stage1_consensus_prediction(list(preds), assets)
    assert consensus.n_samples == len(preds)
    result = reconstruct_wiener_ensemble(tuple(preds))
    assert result.prediction.prediction_id.startswith("wiener_")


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

    with pytest.raises(ValueError, match="must not contain duplicates"):
        build_pseudobulk_control("k562", model_dir=tmp_path, cell_indices=[1, 1])


@pytest.mark.parametrize("cell_idx", [1.9, True, "1", float("nan"), None])
def test_load_control_sample_rejects_noninteger_cell_idx(tmp_path: Path, cell_idx) -> None:
    (tmp_path / "controls_sample.json").write_text(
        json.dumps(
            {
                "k562": {
                    "genes": ["G1", "G2"],
                    "cells": [
                        {"expression": [1.0, 2.0]},
                        {"expression": [3.0, 4.0]},
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    # Regression: 1.9/True/"1" used to silently select cell 1 (even yielding
    # cell_id "k562_True") instead of failing at the loader boundary.
    with pytest.raises(ValueError, match="cell_idx must be an integer"):
        load_control_sample("k562", cell_idx, tmp_path)


@pytest.mark.parametrize("cell_indices", [[1.9], [True], ["1"], [float("nan")], [None], [1, 1.9]])
def test_build_pseudobulk_control_rejects_noninteger_cell_indices(
    tmp_path: Path, cell_indices
) -> None:
    (tmp_path / "controls_sample.json").write_text(
        json.dumps(
            {
                "k562": {
                    "genes": ["G1", "G2"],
                    "cells": [
                        {"expression": [1.0, 2.0]},
                        {"expression": [3.0, 4.0]},
                        {"expression": [5.0, 6.0]},
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    # Regression: int(i) silently truncated/coerced 1.9, True, and "1" to
    # cell 1; [1, 1.9] was misreported as a duplicate selection.
    with pytest.raises(ValueError, match="cell_indices must contain integers"):
        build_pseudobulk_control("k562", model_dir=tmp_path, cell_indices=cell_indices)


def test_controls_loaders_reject_malformed_indices_before_file_access(tmp_path: Path) -> None:
    # Regression: index validation ran only after _load_controls_block(), so
    # a malformed index hit file/HF lookup (and could trigger a download)
    # before failing. With no controls file present, malformed indices must
    # still fail with the index errors, not FileNotFoundError.
    with pytest.raises(ValueError, match="cell_idx must be an integer"):
        load_control_sample("k562", 1.9, model_dir=tmp_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cell_idx must be an integer"):
        load_control_sample("k562", True, model_dir=tmp_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cell_indices must contain integers"):
        build_pseudobulk_control("k562", model_dir=tmp_path, cell_indices=["1"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cell_indices must not contain duplicates"):
        build_pseudobulk_control("k562", model_dir=tmp_path, cell_indices=[1, 1])
    with pytest.raises(ValueError, match="cell_indices must select at least one cell"):
        build_pseudobulk_control("k562", model_dir=tmp_path, cell_indices=[])
    with pytest.raises(TypeError, match="cell_indices must be a sequence of integers, got int"):
        build_pseudobulk_control("k562", model_dir=tmp_path, cell_indices=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cell_indices must be a sequence of integers, got str"):
        build_pseudobulk_control("k562", model_dir=tmp_path, cell_indices="1")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "payload,match",
    [
        ([1, 2], "must contain a JSON object mapping datasets"),
        ("hello", "must contain a JSON object mapping datasets"),
        (None, "must contain a JSON object mapping datasets"),
        ({"k562": [1, 2]}, "block must be a JSON object"),
        ({"k562": {"cells": [{"expression": [1.0]}]}}, "must contain 'genes' and 'cells'"),
        ({"k562": {"genes": ["G1"]}}, "must contain 'genes' and 'cells'"),
        (
            {"k562": {"genes": "G1", "cells": [{"expression": [1.0]}]}},
            "genes must be a list",
        ),
        (
            {"k562": {"genes": ["G1"], "cells": {"expression": [1.0]}}},
            "cells must be a list",
        ),
        (
            {"k562": {"genes": ["G1"], "cells": []}},
            "cells must be a non-empty list",
        ),
        (
            {"k562": {"genes": ["G1"], "cells": [[1.0]]}},
            "cells\\[0\\] must be a JSON object",
        ),
        (
            {"k562": {"genes": ["G1"], "cells": [{"cell_id": "c0"}]}},
            "cells\\[0\\] must contain 'expression'",
        ),
    ],
)
def test_control_loaders_reject_malformed_controls_payloads(
    tmp_path: Path, payload, match: str
) -> None:
    (tmp_path / "controls_sample.json").write_text(json.dumps(payload), encoding="utf-8")
    # Regression: malformed payloads surfaced misleading raw KeyError/TypeError
    # from deep indexing instead of naming the structural problem.
    with pytest.raises(ValueError, match=match):
        load_control_sample("k562", 0, model_dir=tmp_path)
    with pytest.raises(ValueError, match=match):
        build_pseudobulk_control("k562", model_dir=tmp_path)


@pytest.mark.parametrize(
    "genes,cells,match",
    [
        ([123, "G2"], [{"expression": [1.0, 2.0]}], r"genes\[0\] must be a string, got int"),
        ([None, "G2"], [{"expression": [1.0, 2.0]}], r"genes\[0\] must be a string, got NoneType"),
        (["  ", "G2"], [{"expression": [1.0, 2.0]}], r"genes\[0\] must be non-empty"),
        (["G1", "G2"], [{"expression": "12"}], r"cells\[0\] expression must be a list of real numbers, got str"),
        (["G1", "G2"], [{"expression": [1.0]}], r"cells\[0\] expression must have 2 values \(one per gene\), got 1"),
        (["G1", "G2"], [{"expression": [1.0, 2.0]}, {"expression": [3.0]}], r"cells\[1\] expression must have 2 values \(one per gene\), got 1"),
        (["G1", "G2"], [{"expression": ["1", "2"]}], r"cells\[0\] expression\[0\] must be a real numeric value, got str"),
        (["G1", "G2"], [{"expression": [True, False]}], r"cells\[0\] expression\[0\] must be a real numeric value, got bool"),
        (["G1", "G2"], [{"expression": [1, 2], "cell_id": 123}], r"cells\[0\] cell_id must be a string, got int"),
    ],
)
def test_control_loaders_reject_malformed_gene_and_expression_entries(
    tmp_path: Path, genes, cells, match: str
) -> None:
    payload = {"k562": {"genes": genes, "cells": cells}}
    (tmp_path / "controls_sample.json").write_text(json.dumps(payload), encoding="utf-8")
    # Regression: non-string genes were stringified ('NONE'/'123'), bool/string
    # expression values were cast silently, and non-string cell_ids coerced.
    with pytest.raises(ValueError, match=match):
        load_control_sample("k562", 0, model_dir=tmp_path)
    with pytest.raises(ValueError, match=match):
        build_pseudobulk_control("k562", model_dir=tmp_path)


def test_load_decoder_assets_rejects_duplicate_normalized_mean_delta_genes(tmp_path: Path) -> None:
    dec_dir = tmp_path / "decoders" / "k562"
    dec_dir.mkdir(parents=True)
    dec = ExpressionDecoder(12, [8])
    raw_sd = {k: v.clone() for k, v in dec.state_dict().items() if not k.startswith("mlp.0.")}
    safetensors.torch.save_file(raw_sd, str(dec_dir / "model.safetensors"))
    (dec_dir / "config.json").write_text(json.dumps({"input_dim": 12, "hidden_dims": [8]}), encoding="utf-8")
    (dec_dir / "mean_delta_global.json").write_text(
        json.dumps({"G1": 0.1, " g1 ": 0.9}), encoding="utf-8"
    )

    # Regression: keys differing only by case/whitespace used to collapse
    # silently, keeping only the last mean delta.
    with pytest.raises(ValueError, match="mean_delta_global.*duplicate gene 'G1'"):
        load_decoder_assets("k562", model_dir=tmp_path)


def test_load_kg_sentences_rejects_duplicate_normalized_genes(tmp_path: Path) -> None:
    (tmp_path / "kg_sentences.json").write_text(
        json.dumps({"G1": "first sentence", "g1": "second sentence"}), encoding="utf-8"
    )

    # Regression: duplicate normalized KG keys used to collapse silently,
    # keeping only the second sentence for the prompt.
    with pytest.raises(ValueError, match="kg_sentences.*duplicate gene 'G1'"):
        load_kg_sentences(model_dir=tmp_path)


@pytest.mark.parametrize(
    "payload,match",
    [
        ([1, 2], "must contain a JSON object"),
        ("hello", "must contain a JSON object"),
        (7, "must contain a JSON object"),
        (None, "must contain a JSON object"),
        ({"G1": 5}, "sentence for gene 'G1' must be a string, got int"),
        ({"G1": None}, "sentence for gene 'G1' must be a string, got NoneType"),
        ({"G1": ["x"]}, "sentence for gene 'G1' must be a string, got list"),
        ({"G1": ""}, "sentence for gene 'G1' must be non-empty"),
        ({"G1": "   "}, "sentence for gene 'G1' must be non-empty"),
        ({"": "x"}, "contains an empty gene key"),
        ({"  ": "x"}, "contains an empty gene key"),
    ],
)
def test_load_kg_sentences_rejects_malformed_payloads(
    tmp_path: Path, payload, match: str
) -> None:
    (tmp_path / "kg_sentences.json").write_text(json.dumps(payload), encoding="utf-8")
    # Regression: non-object JSON raised raw AttributeError, and non-string
    # values were silently coerced via str() into prompt sentences.
    with pytest.raises(ValueError, match=match):
        load_kg_sentences(model_dir=tmp_path)


@pytest.mark.parametrize("bad_mean_text", ['{"G1": NaN}', '{"G1": Infinity}', '{"G1": -Infinity}'])
def test_load_decoder_assets_rejects_nonfinite_mean_deltas(tmp_path: Path, bad_mean_text: str) -> None:
    dec_dir = tmp_path / "decoders" / "k562"
    dec_dir.mkdir(parents=True)
    dec = ExpressionDecoder(12, [8])
    raw_sd = {k: v.clone() for k, v in dec.state_dict().items() if not k.startswith("mlp.0.")}
    safetensors.torch.save_file(raw_sd, str(dec_dir / "model.safetensors"))
    (dec_dir / "config.json").write_text(json.dumps({"input_dim": 12, "hidden_dims": [8]}), encoding="utf-8")
    (dec_dir / "mean_delta_global.json").write_text(bad_mean_text, encoding="utf-8")

    with pytest.raises(ValueError, match="non-finite values for genes"):
        load_decoder_assets("k562", model_dir=tmp_path)


def test_load_decoder_assets_rejects_nonfinite_decoder_weights(tmp_path: Path) -> None:
    dec_dir = tmp_path / "decoders" / "k562"
    dec_dir.mkdir(parents=True)
    dec = ExpressionDecoder(12, [8])
    raw_sd = {k: v.clone() for k, v in dec.state_dict().items() if not k.startswith("mlp.0.")}
    weight_key = [k for k in raw_sd if k.endswith("weight")][2]
    poisoned = raw_sd[weight_key].clone()
    poisoned.flatten()[0] = float("nan")
    raw_sd[weight_key] = poisoned
    safetensors.torch.save_file(raw_sd, str(dec_dir / "model.safetensors"))
    (dec_dir / "config.json").write_text(json.dumps({"input_dim": 12, "hidden_dims": [8]}), encoding="utf-8")
    (dec_dir / "mean_delta_global.json").write_text(json.dumps({"G1": 0.1}), encoding="utf-8")

    # Regression: non-finite decoder weights used to load silently and poison
    # every Stage-2 reconstruction.
    with pytest.raises(ValueError, match="Decoder weights.*non-finite values"):
        load_decoder_assets("k562", model_dir=tmp_path)


@pytest.mark.parametrize(
    "cfg,mean,match",
    [
        ({"input_dim": 12, "hidden_dims": [8]}, [1, 2], "must contain a JSON object mapping genes to values"),
        ({"input_dim": 12, "hidden_dims": [8]}, {"G1": "0.5"}, "must be a real numeric value, got str"),
        ({"input_dim": 12, "hidden_dims": [8]}, {"G1": True}, "must be a real numeric value, got bool"),
        ({"input_dim": 12, "hidden_dims": [8]}, {"G1": None}, "must be a real numeric value, got NoneType"),
        ({"input_dim": 12, "hidden_dims": [8]}, {"  ": 1.0}, "empty gene key"),
        ({"hidden_dims": [8]}, {"G1": 0.5}, "missing required key 'input_dim'"),
        ({"input_dim": 12}, {"G1": 0.5}, "missing required key 'hidden_dims'"),
        ([1, 2], {"G1": 0.5}, "config.json must contain a JSON object"),
        ({"input_dim": 12.9, "hidden_dims": [8]}, {"G1": 0.5}, "input_dim must be a non-boolean integer, got float"),
        ({"input_dim": "12", "hidden_dims": [8]}, {"G1": 0.5}, "input_dim must be a non-boolean integer, got str"),
        ({"input_dim": True, "hidden_dims": [8]}, {"G1": 0.5}, "input_dim must be a non-boolean integer, got bool"),
        ({"input_dim": None, "hidden_dims": [8]}, {"G1": 0.5}, "input_dim must be a non-boolean integer, got NoneType"),
        ({"input_dim": 0, "hidden_dims": [8]}, {"G1": 0.5}, "input_dim must be positive"),
        ({"input_dim": -3, "hidden_dims": [8]}, {"G1": 0.5}, "input_dim must be positive"),
    ],
)
def test_load_decoder_assets_rejects_malformed_payloads(tmp_path: Path, cfg, mean, match: str) -> None:
    dec_dir = tmp_path / "decoders" / "k562"
    dec_dir.mkdir(parents=True)
    dec = ExpressionDecoder(12, [8])
    raw_sd = {k: v.clone() for k, v in dec.state_dict().items() if not k.startswith("mlp.0.")}
    safetensors.torch.save_file(raw_sd, str(dec_dir / "model.safetensors"))
    (dec_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (dec_dir / "mean_delta_global.json").write_text(json.dumps(mean), encoding="utf-8")

    # Regression: non-object payloads crashed raw, and string/bool mean values
    # were silently coerced through float().
    with pytest.raises((TypeError, ValueError), match=match):
        load_decoder_assets("k562", model_dir=tmp_path)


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


@pytest.mark.parametrize("bad_x0", [float("nan"), float("inf"), float("-inf")])
def test_biophysical_kd_delta_rejects_nonfinite_control_expression(bad_x0: float) -> None:
    # Regression: non-finite control values silently produced NaN deltas
    # instead of failing loudly.
    with pytest.raises(ValueError, match="control_expression must contain only finite values"):
        compute_biophysical_kd_delta(bad_x0, remaining_fraction=0.20)
    with pytest.raises(ValueError, match="control_expression must contain only finite values"):
        compute_biophysical_kd_delta(np.array([1.0, bad_x0]), remaining_fraction=0.20)


@pytest.mark.parametrize(
    "bad_fraction,match",
    [
        (True, "remaining_fraction must be a real numeric value, got bool"),
        (np.bool_(True), "remaining_fraction must be a real numeric value, got bool"),
        ("0.2", "remaining_fraction must be a real numeric value, got str"),
        (None, "remaining_fraction must be a real numeric value, got NoneType"),
        ([0.2], "remaining_fraction must be a real numeric value, got list"),
        (np.complex128(0.2 + 1j), "remaining_fraction must be a real numeric value, got complex"),
        (0.2 + 1j, "remaining_fraction must be a real numeric value, got complex"),
        (float("nan"), "remaining_fraction must be finite"),
        (-0.1, "remaining_fraction must be in \\[0, 1\\]"),
        (1.5, "remaining_fraction must be in \\[0, 1\\]"),
    ],
)
def test_biophysical_kd_delta_rejects_malformed_remaining_fraction(bad_fraction, match: str) -> None:
    # Regression: bool/string fractions were silently float()-converted and
    # NumPy complex fractions discarded their imaginary parts.
    with pytest.raises((TypeError, ValueError), match=match):
        compute_biophysical_kd_delta(2.0, remaining_fraction=bad_fraction)  # type: ignore[arg-type]

    from decimal import Decimal
    from fractions import Fraction

    for good in (0.2, 0, 1, np.float64(0.2), Decimal("0.2"), Fraction(1, 5)):
        assert compute_biophysical_kd_delta(2.0, remaining_fraction=good) <= 0.0


@pytest.mark.parametrize(
    "bad_x0,match",
    [
        (True, "control_expression must be a real numeric value or array, got bool"),
        (np.bool_(True), "control_expression must be a real numeric value or array, got bool"),
        ("2.0", "control_expression must be a real numeric value or array, got str"),
        (None, "control_expression must be real-valued"),
        (np.complex128(2 + 1j), "control_expression must be real-valued"),
        (1 + 2j, "control_expression must be real-valued"),
        (np.array([True, False]), "control_expression must be a real numeric value or array, got bool"),
        (np.array([1 + 2j, 0]), "control_expression must be real-valued"),
        (["1", "2"], "control_expression must be a real numeric value or array, got <U1 values"),
        (np.array(["1", "2"]), "control_expression must be a real numeric value or array, got <U1 values"),
    ],
)
def test_biophysical_kd_delta_rejects_malformed_control_expression(bad_x0, match: str) -> None:
    # Regression: bool/string/complex control values were silently cast,
    # discarding imaginary parts or treating True as 1.0.
    with pytest.raises(TypeError, match=match):
        compute_biophysical_kd_delta(bad_x0, remaining_fraction=0.20)  # type: ignore[arg-type]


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


@pytest.mark.parametrize(
    "bad_reference,match",
    [
        ("G1", "reference_genes must be a sequence of gene strings, got str"),
        (b"G1", "reference_genes must be a sequence of gene strings, got bytes"),
        (["G1", 5], "reference_genes must contain only strings, got int at index 1"),
        (["G1", None], "reference_genes must contain only strings, got NoneType at index 1"),
        (["G1", "  "], "reference_genes\\[1\\] must be a non-empty gene symbol"),
        # Regression: a non-iterable leaked a raw TypeError, and a dict/set
        # was silently iterated (unordered/wrong keys as genes).
        (123, "reference_genes must be a sequence of gene strings, got int"),
        ({"G1": 1}, "reference_genes must be a sequence of gene strings, got dict"),
        ({"G1"}, "reference_genes must be a sequence of gene strings, got set"),
    ],
)
def test_pseudobulk_from_mapping_rejects_malformed_reference_genes(
    bad_reference, match: str
) -> None:
    # Regression: a plain string was iterated character-by-character into
    # single-letter genes, and non-string entries were silently coerced.
    with pytest.raises((TypeError, ValueError), match=match):
        build_pseudobulk_from_mapping(
            "k562",
            {"G1": 1.0},
            reference_genes=bad_reference,  # type: ignore[arg-type]
        )


def test_pseudobulk_from_mapping_rejects_duplicate_normalized_genes() -> None:
    # Regression: keys differing only by case/whitespace used to collapse
    # silently, keeping only the last value.
    with pytest.raises(ValueError, match="duplicate gene 'G1'"):
        build_pseudobulk_from_mapping(
            "k562",
            {"G1": 1.0, " g1": 2.0},
            reference_genes=["G1", "G2"],
        )


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_pseudobulk_from_mapping_rejects_nonfinite_values(bad_value: float) -> None:
    # Regression: NaN/-inf used to be silently projected to 0.0 by max(0.0, x)
    # while still counting toward coverage.
    with pytest.raises(ValueError, match="non-finite values"):
        build_pseudobulk_from_mapping(
            "k562",
            {"G1": bad_value, "G2": 1.0},
            reference_genes=["G1", "G2"],
        )


@pytest.mark.parametrize(
    "bad_mapping,match",
    [
        ("G1", "expression_by_gene must be a mapping, got str"),
        (None, "expression_by_gene must be a mapping, got NoneType"),
        ([("G1", 1.0)], "expression_by_gene must be a mapping, got list"),
        ({5: 1.0}, "expression_by_gene keys must be strings, got int"),
        ({None: 1.0}, "expression_by_gene keys must be strings, got NoneType"),
        ({True: 1.0}, "expression_by_gene keys must be strings, got bool"),
        ({"": 1.0}, "expression_by_gene contains an empty gene key"),
        ({"   ": 1.0}, "expression_by_gene contains an empty gene key"),
        ({"G1": "1.5"}, "values must be real numeric values, got str for gene 'G1'"),
        ({"G1": "x"}, "values must be real numeric values, got str for gene 'G1'"),
        ({"G1": True}, "values must be real numeric values, got bool for gene 'G1'"),
        ({"G1": np.bool_(True)}, "values must be real numeric values, got bool for gene 'G1'"),
        ({"G1": None}, "values must be real numeric values, got NoneType for gene 'G1'"),
        ({"G1": [1.5]}, "values must be real numeric values, got list for gene 'G1'"),
        ({"G1": 1 + 2j}, "values must be real numeric values, got complex for gene 'G1'"),
        ({"G1": np.complex128(1 + 2j)}, "values must be real numeric values, got complex for gene 'G1'"),
    ],
)
def test_pseudobulk_from_mapping_rejects_malformed_keys_and_values(
    bad_mapping, match: str
) -> None:
    # Regression: non-mapping input crashed raw on .items(); non-string
    # keys were silently coerced (5/None/True -> "5"/"NONE"/"TRUE"); blank
    # keys were dropped; string/bool values were silently converted; and
    # NumPy complex values were cast to real, discarding imaginary parts.
    from decimal import Decimal
    from fractions import Fraction

    with pytest.raises((TypeError, ValueError), match=match):
        build_pseudobulk_from_mapping(
            "k562",
            bad_mapping,  # type: ignore[arg-type]
            reference_genes=["G1", "G2"],
        )

    # Genuine real numerics (incl. NumPy scalars, Decimal, Fraction) still work.
    for good in (1.5, 2, np.float64(2.5), np.int64(2), Decimal("1.5"), Fraction(3, 2)):
        ext = build_pseudobulk_from_mapping(
            "k562", {"G1": good}, reference_genes=["G1", "G2"]
        )
        assert ext.expression[0] > 0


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


def test_rank_top_genes_k_zero_and_negative() -> None:
    values = np.array([2.0, 1.0, 3.0])
    genes = ["A", "B", "C"]

    # Regression: k=0 used to crash with IndexError on selected[-1].
    ranked, telemetry = rank_top_genes(values, genes, k=0)
    assert ranked == ()
    assert telemetry.k == 0
    assert telemetry.positive_count == 3
    assert telemetry.emitted_count == 0
    assert telemetry.boundary_tie_count == 0

    # Negative k used to silently return wrong genes via negative slicing.
    with pytest.raises(ValueError, match="k must be non-negative"):
        rank_top_genes(values, genes, k=-1)


@pytest.mark.parametrize("bad_k", [1.9, True, False, "1", None, 1 + 0j, [1], np.float64(1.0)])
def test_rank_top_genes_rejects_noninteger_k(bad_k) -> None:
    values = np.array([2.0, 1.0, 3.0])
    genes = ["A", "B", "C"]

    # Regression: bool k sliced as 1/0, float/str/None/complex k crashed
    # late with raw slice/comparison TypeErrors.
    with pytest.raises(TypeError, match="k must be an integer"):
        rank_top_genes(values, genes, k=bad_k)  # type: ignore[arg-type]

    # NumPy integers are normalized to plain int in telemetry.
    ranked, telemetry = rank_top_genes(values, genes, k=np.int64(2))
    assert ranked == ("C", "A")
    assert telemetry.k == 2 and type(telemetry.k) is int


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_rank_top_genes_rejects_nonfinite_values(bad: float) -> None:
    values = np.array([2.0, bad, 1.0])
    genes = ["A", "B", "C"]

    # Regression: inf used to rank first, and NaN genes were silently
    # dropped from the positive set, corrupting prompt gene lists.
    with pytest.raises(ValueError, match="values must contain only finite values"):
        rank_top_genes(values, genes, k=2)


@pytest.mark.parametrize(
    "bad_values,match",
    [
        (np.array([1 + 2j, 0, 2j]), "values must be real-valued, got complex/object values"),
        (np.array([True, False, True]), "values must be a real numeric array, got dtype bool"),
        (np.array([1, None, 2], dtype=object), "values must be real-valued, got complex/object values"),
        (["a", "b", "c"], "values must be a real numeric array"),
        ("abc", "values must be a real numeric array, got str"),
        (None, "values must be a real numeric array, got NoneType"),
        (7, "values must be one-dimensional, got shape"),
        (np.array([[3.0, 1.0, 2.0]]), "values must be one-dimensional, got shape"),
    ],
)
def test_rank_top_genes_rejects_malformed_values(bad_values, match: str) -> None:
    # Regression: complex/bool ranking values were silently cast through
    # float(), discarding imaginary parts or treating True as 1.0, while
    # scalar/2-D/string inputs crashed with raw NumPy errors.
    with pytest.raises(TypeError, match=match):
        rank_top_genes(bad_values, ("G1", "G2", "G3"), k=2)  # type: ignore[arg-type]

    # Genuine real numeric sequences still rank correctly.
    ranked, _ = rank_top_genes([3.0, 1.0, 2.0], ("G1", "G2", "G3"), k=2)
    assert ranked == ("G1", "G3")


@pytest.mark.parametrize(
    "bad_genes,match",
    [
        ("G1G2G3", "genes must be a sequence of gene strings, got str"),
        (b"G1G2", "genes must be a sequence of gene strings, got bytes"),
        (None, "genes must be a sequence of gene strings, got NoneType"),
        ({"G1": 0, "G2": 1, "G3": 2}, "genes must be a sequence of gene strings, got dict"),
        (("G1", 5, "G3"), "genes must contain only strings, got int at index 1"),
        (("G1", None, "G3"), "genes must contain only strings, got NoneType at index 1"),
        (("G1", True, "G3"), "genes must contain only strings, got bool at index 1"),
        (("G1", ["G2"], "G3"), "genes must contain only strings, got list at index 1"),
    ],
)
def test_rank_top_genes_rejects_malformed_genes(bad_genes, match: str) -> None:
    # Regression: non-string gene labels were str()-coerced into bogus
    # symbols like "5"/"None"/"True", and a bare string was treated as a
    # character sequence.
    values = np.array([3.0, 1.0, 2.0])
    with pytest.raises(TypeError, match=match):
        rank_top_genes(values, bad_genes, k=2)  # type: ignore[arg-type]

    ranked, _ = rank_top_genes(values, ("G1", np.str_("G2"), "G3"), k=2)
    assert ranked == ("G1", "G3")


def test_rank_top_genes_ties_and_boundary_telemetry() -> None:
    values = np.array([5.0, 5.0, 5.0, 1.0])
    genes = ["B", "A", "C", "D"]

    ranked, telemetry = rank_top_genes(values, genes, k=2)
    assert ranked == ("A", "B")  # equal values break ties lexically
    assert telemetry.positive_count == 4
    assert telemetry.emitted_count == 2
    assert telemetry.ties_within_topk == 1
    assert telemetry.boundary_tie_count == 1  # C ties the boundary value 5.0


def test_ensemble_and_consensus_reject_negative_sizes() -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    preds = [
        PredictionBundle(
            prediction_id=f"p{i}",
            control=ctrl,
            perturbation=pert.to_jsonable(),
            prompt_bundle=bundle,
            raw_text="+G1 -G2 +G3",
            reconstruction=reconstruct_expression(
                "+G1 -G2 +G3", ctrl, bundle, assets, effective_len_floor=550
            ),
        )
        for i in range(2)
    ]

    # Regression: negative sizes used to slice from the end and return
    # silently wrong ensemble diagnostics / consensus gene lists.
    with pytest.raises(ValueError, match="top_k must be non-negative"):
        aggregate_ensemble(preds, top_k=-1)
    with pytest.raises(ValueError, match="max_up_genes must be non-negative"):
        build_stage1_consensus_prediction(preds, assets, max_up_genes=-1)
    with pytest.raises(ValueError, match="max_down_genes must be non-negative"):
        build_stage1_consensus_prediction(preds, assets, max_down_genes=-1)


@pytest.mark.parametrize(
    "bad_size",
    [1.9, True, False, "2", np.float64(2.0), 1 + 0j, [2]],
)
def test_ensemble_and_consensus_reject_noninteger_sizes(bad_size) -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    pred = PredictionBundle(
        prediction_id="p0",
        control=ctrl,
        perturbation=pert.to_jsonable(),
        prompt_bundle=bundle,
        raw_text="+G1 -G2",
        reconstruction=reconstruct_expression("+G1 -G2", ctrl, bundle, assets),
    )

    # Regression: bool sizes sliced as 1/0 while float/str/complex sizes
    # crashed late with raw slice/comparison TypeErrors.
    with pytest.raises(TypeError, match="top_k must be an integer"):
        aggregate_ensemble([pred], top_k=bad_size)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="max_up_genes must be an integer"):
        build_stage1_consensus_prediction([pred], assets, max_up_genes=bad_size)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="max_down_genes must be an integer"):
        build_stage1_consensus_prediction([pred], assets, max_down_genes=bad_size)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="min_vote_margin must be an integer"):
        build_stage1_consensus_prediction([pred], assets, min_vote_margin=bad_size)  # type: ignore[arg-type]

    # NumPy integers remain valid and normalize to plain ints.
    summary = aggregate_ensemble([pred], top_k=np.int64(2))
    assert summary.n_samples == 1
    _, consensus = build_stage1_consensus_prediction(
        [pred], assets, min_vote_margin=np.int64(1), max_up_genes=np.int64(2)
    )
    assert consensus.n_samples == 1


def test_reconstruct_expression_rejects_negative_effective_len_floor() -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)

    # Regression: a negative floor used to be silently treated as unset,
    # changing decoder length features with no signal.
    with pytest.raises(ValueError, match="effective_len_floor must be non-negative"):
        reconstruct_expression("+G1 -G2", ctrl, bundle, assets, effective_len_floor=-550)


@pytest.mark.parametrize(
    "bad_floor",
    [1.9, True, False, "550", np.float64(550.0), 550 + 0j, [550]],
)
def test_reconstruct_expression_rejects_noninteger_effective_len_floor(bad_floor) -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)

    # Regression: bool/float floors were silently int()-truncated into
    # decoder length features, while str/complex floors crashed late.
    with pytest.raises(TypeError, match="effective_len_floor must be an integer"):
        reconstruct_expression(
            "+G1 -G2", ctrl, bundle, assets, effective_len_floor=bad_floor  # type: ignore[arg-type]
        )

    # NumPy integers remain valid.
    result = reconstruct_expression(
        "+G1 -G2", ctrl, bundle, assets, effective_len_floor=np.int64(550)
    )
    assert result.predicted_expression.shape == (4,)


def test_wiener_and_consensus_reject_bool_and_complex_scalars() -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    preds = [
        PredictionBundle(
            prediction_id=f"p{i}",
            control=ctrl,
            perturbation=pert.to_jsonable(),
            prompt_bundle=bundle,
            raw_text="+G1 -G2",
            reconstruction=reconstruct_expression("+G1 -G2", ctrl, bundle, assets),
        )
        for i in range(2)
    ]

    # Regression: bool weights silently acted as 1.0/0.0, NumPy complex
    # values were cast to real discarding imaginary parts, and Decimal
    # logprob_beta crashed late on float multiplication.
    for field in ("residual_weight", "mean_shift_weight", "wiener_tau", "snr_eps"):
        with pytest.raises(TypeError, match=f"{field} must be a real numeric value, got bool"):
            reconstruct_wiener_ensemble(preds, **{field: True})  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"{field} must be a real numeric value, got complex"):
            reconstruct_wiener_ensemble(preds, **{field: np.complex128(0.5 + 2j)})  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="rrf_k must be a real numeric value, got bool"):
        build_stage1_consensus_prediction(preds, assets, rrf_k=np.bool_(True))
    with pytest.raises(TypeError, match="logprob_beta must be a real numeric value, got complex"):
        build_stage1_consensus_prediction(preds, assets, logprob_beta=np.complex128(0.5 + 2j))

    # Genuine numeric scalars (incl. Decimal) normalize to plain floats.
    from decimal import Decimal

    _, summary = build_stage1_consensus_prediction(
        preds, assets, rrf_k=Decimal("10.0"), logprob_beta=Decimal("0.25")
    )
    assert summary.n_samples == 2
    result = reconstruct_wiener_ensemble(preds, residual_weight=Decimal("0.5"))
    assert result.prediction.prediction_id.startswith("wiener_")


def test_reconstruct_expression_rejects_malformed_baseline() -> None:
    from dataclasses import replace

    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)

    # Regression: a mismatched, non-finite, or negative baseline used to flow
    # into decoding and return a corrupted reconstruction instead of failing.
    with pytest.raises(ValueError, match="baseline_mean_prediction and mean_shift_vec must have identical shapes"):
        replace(
            bundle,
            baseline_mean_prediction=np.array([2.0, 1.0], dtype=np.float32),
        )

    nan_bundle = replace(
        bundle,
        baseline_mean_prediction=np.array([2.0, np.nan, 0.5, 0.1], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="baseline_mean_prediction must contain only finite values"):
        reconstruct_expression("+G1 -G2", ctrl, nan_bundle, assets)

    negative_bundle = replace(
        bundle,
        baseline_mean_prediction=np.array([2.0, -1.0, 0.5, 0.1], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="baseline_mean_prediction must be non-negative"):
        reconstruct_expression("+G1 -G2", ctrl, negative_bundle, assets)


@pytest.mark.parametrize("rrf_k", [0.0, -1.0, -5.0, float("nan"), float("inf")])
def test_consensus_rejects_invalid_rrf_k(rrf_k: float) -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    preds = [
        PredictionBundle(
            prediction_id=f"p{i}",
            control=ctrl,
            perturbation=pert.to_jsonable(),
            prompt_bundle=bundle,
            raw_text="+G1 -G2 +G3",
            reconstruction=reconstruct_expression(
                "+G1 -G2 +G3", ctrl, bundle, assets, effective_len_floor=550
            ),
        )
        for i in range(2)
    ]

    # Regression: rrf_k=0/-1 used to crash with ZeroDivisionError (ranks are
    # 0-based), while rrf_k=-5/NaN silently returned an empty consensus.
    with pytest.raises(ValueError, match="rrf_k must be finite and positive"):
        build_stage1_consensus_prediction(preds, assets, rrf_k=rrf_k)


@pytest.mark.parametrize("beta", [float("nan"), float("inf"), float("-inf")])
def test_consensus_rejects_nonfinite_logprob_beta(beta: float) -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    preds = [
        PredictionBundle(
            prediction_id=f"p{i}",
            control=ctrl,
            perturbation=pert.to_jsonable(),
            prompt_bundle=bundle,
            raw_text="+G1 -G2 +G3",
            reconstruction=reconstruct_expression(
                "+G1 -G2 +G3", ctrl, bundle, assets, effective_len_floor=550
            ),
        )
        for i in range(2)
    ]

    with pytest.raises(ValueError, match="logprob_beta must be finite"):
        build_stage1_consensus_prediction(preds, assets, logprob_beta=beta)


@pytest.mark.parametrize("bad_lp", [float("nan"), float("inf"), float("-inf")])
def test_consensus_rejects_nonfinite_gene_token_logprobs(bad_lp: float) -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    preds = [
        PredictionBundle(
            prediction_id=f"p{i}",
            control=ctrl,
            perturbation=pert.to_jsonable(),
            prompt_bundle=bundle,
            raw_text="+G1 -G2",
            reconstruction=reconstruct_expression(
                "+G1 -G2", ctrl, bundle, assets, effective_len_floor=550
            ),
            telemetry={"gene_token_logprobs": {"+G1": bad_lp, "-G2": -0.5}},
        )
        for i in range(2)
    ]

    # Regression: NaN/+inf logprobs clamped to the same score as a missing
    # logprob, silently inflating that gene's consensus weight.
    with pytest.raises(ValueError, match="gene_token_logprobs.*must be finite"):
        build_stage1_consensus_prediction(preds, assets)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"residual_weight": float("nan")}, "residual_weight must be finite"),
        ({"residual_weight": float("inf")}, "residual_weight must be finite"),
        ({"mean_shift_weight": float("nan")}, "mean_shift_weight must be finite"),
        ({"wiener_tau": float("nan")}, "wiener_tau must be finite"),
        ({"wiener_tau": float("inf")}, "wiener_tau must be finite"),
        ({"snr_eps": float("nan")}, "snr_eps must be finite and positive"),
        ({"snr_eps": 0.0}, "snr_eps must be finite and positive"),
        ({"snr_eps": -1.0}, "snr_eps must be finite and positive"),
    ],
)
def test_wiener_ensemble_rejects_nonfinite_or_degenerate_parameters(kwargs: dict[str, float], match: str) -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    preds = [
        PredictionBundle(
            prediction_id=f"p{i}",
            control=ctrl,
            perturbation=pert.to_jsonable(),
            prompt_bundle=bundle,
            raw_text="+G1 -G2",
            reconstruction=reconstruct_expression(
                "+G1 -G2", ctrl, bundle, assets, effective_len_floor=550
            ),
        )
        for i in range(2)
    ]

    # Regression: non-finite weights/tau/epsilon used to produce non-finite
    # predictions silently, while snr_eps=0 could divide by zero for
    # identically zero residuals across the ensemble.
    with pytest.raises(ValueError, match=match):
        reconstruct_wiener_ensemble(preds, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"knockdown_target_gene": "G2"},
        {"knockdown_remaining_fraction": 0.20},
    ],
)
def test_wiener_ensemble_rejects_half_specified_knockdown_prior(kwargs: dict) -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    preds = [
        PredictionBundle(
            prediction_id=f"p{i}",
            control=ctrl,
            perturbation=pert.to_jsonable(),
            prompt_bundle=bundle,
            raw_text="+G1 -G2",
            reconstruction=reconstruct_expression(
                "+G1 -G2", ctrl, bundle, assets, effective_len_floor=550
            ),
        )
        for i in range(2)
    ]

    # Regression: supplying only the target gene or only the remaining
    # fraction used to silently skip the biophysical knockdown prior.
    with pytest.raises(
        ValueError,
        match="knockdown_target_gene and knockdown_remaining_fraction must be supplied together",
    ):
        reconstruct_wiener_ensemble(preds, **kwargs)


def _wiener_preds():
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.0, 0.5, 0.1], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    return [
        PredictionBundle(
            prediction_id=f"p{i}",
            control=ctrl,
            perturbation=pert.to_jsonable(),
            prompt_bundle=bundle,
            raw_text="+G1 -G2",
            reconstruction=reconstruct_expression("+G1 -G2", ctrl, bundle, assets),
        )
        for i in range(2)
    ]


@pytest.mark.parametrize(
    "bad_gene,match",
    [
        (5, "knockdown_target_gene must be a string, got int"),
        (True, "knockdown_target_gene must be a string, got bool"),
        (["G1"], "knockdown_target_gene must be a string, got list"),
        (("G1",), "knockdown_target_gene must be a string, got tuple"),
        (b"G1", "knockdown_target_gene must be a string, got bytes"),
        ("", "knockdown_target_gene must be a non-empty gene symbol"),
        ("   ", "knockdown_target_gene must be a non-empty gene symbol"),
    ],
)
def test_wiener_ensemble_rejects_malformed_knockdown_target_gene(bad_gene, match: str) -> None:
    # Regression: non-string/blank genes were str()-coerced, missed the
    # panel lookup, and silently skipped the prior with only a warning.
    with pytest.raises((TypeError, ValueError), match=match):
        reconstruct_wiener_ensemble(
            _wiener_preds(),
            knockdown_target_gene=bad_gene,  # type: ignore[arg-type]
            knockdown_remaining_fraction=0.20,
        )


@pytest.mark.parametrize(
    "bad_fraction,match",
    [
        (True, "knockdown_remaining_fraction must be a real numeric value, got bool"),
        (np.bool_(True), "knockdown_remaining_fraction must be a real numeric value, got bool"),
        ("0.2", "knockdown_remaining_fraction must be a real numeric value, got str"),
        (np.complex128(0.2 + 1j), "knockdown_remaining_fraction must be a real numeric value, got complex"),
        ([0.2], "knockdown_remaining_fraction must be a real numeric value, got list"),
        (float("nan"), "knockdown_remaining_fraction must be finite"),
        (-0.1, "knockdown_remaining_fraction must be in \\[0, 1\\]"),
        (1.5, "knockdown_remaining_fraction must be in \\[0, 1\\]"),
    ],
)
def test_wiener_ensemble_rejects_malformed_knockdown_fraction(bad_fraction, match: str) -> None:
    # Regression: bool/string fractions were silently float()-converted
    # and NumPy complex fractions discarded imaginary parts downstream.
    with pytest.raises((TypeError, ValueError), match=match):
        reconstruct_wiener_ensemble(
            _wiener_preds(),  # type: ignore[arg-type]
            knockdown_target_gene="G1",
            knockdown_remaining_fraction=bad_fraction,  # type: ignore[arg-type]
        )

    from decimal import Decimal

    for good in (0.2, 0, 1, np.float64(0.2), Decimal("0.2")):
        result = reconstruct_wiener_ensemble(
            _wiener_preds(),
            knockdown_target_gene="G1",
            knockdown_remaining_fraction=good,
        )
        assert result.prediction.reconstruction.predicted_lfc[0] <= 0.1 + 1e-6

def test_consensus_rejects_malformed_gene_token_logprobs_telemetry() -> None:
    # Regression: non-mapping gene_token_logprobs silently degraded to
    # weight 1.0, and string/bool values coerced via float(), instead of
    # failing as malformed telemetry.
    from dataclasses import replace as _replace

    assets = _make_dummy_decoder_assets("k562")

    def _mod(**tel):
        out = []
        for b in _wiener_preds():
            t = dict(b.telemetry); t.update(tel)
            out.append(_replace(b, telemetry=t))
        return out

    for bad, tn in [(None, "NoneType"), ([("+G1", -1.0)], "list"), ("+G1", "str"), (5, "int")]:
        with pytest.raises(TypeError, match=f"gene_token_logprobs.*must be a mapping, got {tn}"):
            build_stage1_consensus_prediction(_mod(gene_token_logprobs=bad), assets)  # type: ignore[arg-type]
    for bad, tn in [("-1.0", "str"), (True, "bool"), (1 + 1j, "complex"), (None, "NoneType")]:
        with pytest.raises(TypeError, match=rf"gene_token_logprobs\['\+G1'\].*got {tn}"):
            build_stage1_consensus_prediction(_mod(gene_token_logprobs={"+G1": bad}), assets)  # type: ignore[arg-type]
    # Genuine mapping still works.
    _, consensus = build_stage1_consensus_prediction(
        _mod(gene_token_logprobs={"+G1": -1.0, "-G2": -0.5}), assets
    )
    assert consensus.n_samples == 2


def test_wiener_ensemble_rejects_malformed_telemetry_aggregates() -> None:
    # Regression: int(telemetry.get(...) or 0) silently coerced '2'/2.9/True
    # and accepted negatives; str(outcome) turned 123 into '123'.
    from dataclasses import replace as _replace

    def _mod(**tel):
        out = []
        for b in _wiener_preds():
            t = dict(b.telemetry); t.update(tel)
            out.append(_replace(b, telemetry=t))
        return out

    for bad, tn in [("2", "str"), (2.9, "float"), (True, "bool"), (None, "NoneType"), ([1], "list")]:
        with pytest.raises(TypeError, match=f"vetoed_top1_steps.*got {tn}"):
            reconstruct_wiener_ensemble(_mod(vetoed_top1_steps=bad))
    with pytest.raises(ValueError, match=r"vetoed_top1_steps.*non-negative"):
        reconstruct_wiener_ensemble(_mod(vetoed_top1_steps=-1))
    for bad, tn in [(123, "int"), (["FAILED_CLOSED"], "list")]:
        with pytest.raises(TypeError, match=f"constraint_outcome.*got {tn}"):
            reconstruct_wiener_ensemble(_mod(constraint_outcome=bad))
    # Genuine values still aggregate.
    res = reconstruct_wiener_ensemble(_mod(vetoed_top1_steps=2, constraint_outcome="POST_VALIDATED"))
    assert res.prediction.telemetry["vetoed_top1_steps"] == 4
    assert res.prediction.telemetry["constraint_outcome"] == "POST_VALIDATED"


def test_perturbation_and_control_preserve_str_subclass_identity() -> None:
    # Regression: no-op str(self.x) copies silently downgraded str
    # subclasses to plain str, dropping subclass identity/attributes.
    class Tagged(str):
        pass

    def tagged(v):
        t = Tagged(v); t.marker = "kept"; return t

    from cellgemma_plus.types import ClinicalPerturbation, ControlCellState, GeneticPerturbation, SmallMoleculePerturbation
    gp = GeneticPerturbation("g1", kg_sentence=tagged("sent"))
    assert type(gp.kg_sentence) is Tagged and gp.kg_sentence.marker == "kept"  # type: ignore[attr-defined]
    assert gp.gene_symbol == "G1"
    cp = ClinicalPerturbation(tagged("Rx"))
    assert type(cp.treatment_name) is Tagged and cp.treatment_name.marker == "kept"  # type: ignore[attr-defined]
    sm = SmallMoleculePerturbation(tagged("Asp"), tagged("CC(O)=O"), 1.0, unit=tagged("uM"))  # type: ignore[arg-type]
    assert type(sm.drug_name) is Tagged and type(sm.smiles) is Tagged and type(sm.unit) is Tagged
    ctrl = ControlCellState(tagged("c0"), "k562", ("G1",), np.array([1.0]), provenance=tagged("caller_supplied"))  # type: ignore[arg-type]
    assert type(ctrl.cell_id) is Tagged and type(ctrl.provenance) is Tagged
    assert ctrl.cell_id.marker == "kept" and ctrl.provenance.marker == "kept"  # type: ignore[attr-defined]


def test_prompt_and_reconstruction_bundles_reject_malformed_fields() -> None:
    tel = RankingTelemetry(k=1, positive_count=1, emitted_count=1, ties_within_topk=0, boundary_tie_count=0)
    audit = ResidualParseAudit(raw_token_count=0, up_genes=(), down_genes=(), up_ranks={}, down_ranks={}, duplicate_emissions=(), sign_contradictions=(), out_of_dataset_genes=(), malformed_tokens=())
    pb = {"prompt": "p", "turn_wrapped_prompt": "t", "prompt_sha256": "a", "turn_prompt_sha256": "b", "perturbation_block": "x", "source_genes": ("G1",), "baseline_genes": ("G1",), "baseline_mean_prediction": np.array([1.0, 2.0], dtype=np.float32), "mean_shift_vec": np.array([0.0, 0.0], dtype=np.float32), "source_tie_telemetry": tel, "baseline_tie_telemetry": tel, "missing_mean_delta_genes": ()}
    rr = {"predicted_expression": np.array([1.0, 2.0], dtype=np.float32), "predicted_lfc": np.zeros(2, dtype=np.float32), "residual_from_mean": np.zeros(2, dtype=np.float32), "mean_shift_lfc": np.zeros(2, dtype=np.float32), "parse_audit": audit, "all_finite": True, "non_negative_expression": True, "max_additive_residual_error": 0.0}
    assert PromptBundle(**pb).baseline_mean_prediction.shape == (2,)
    assert ReconstructionResult(**rr).predicted_lfc.shape == (2,)
    with pytest.raises(ValueError, match="identical shapes"):
        PromptBundle(**{**pb, "baseline_mean_prediction": np.array([1.0])})
    with pytest.raises(TypeError, match="baseline_mean_prediction must be a real numeric array, got dtype bool"):
        PromptBundle(**{**pb, "baseline_mean_prediction": np.array([True, False])})
    with pytest.raises(TypeError, match="mean_shift_vec must be real-valued, got complex"):
        PromptBundle(**{**pb, "mean_shift_vec": np.array([0 + 1j, 0])})
    with pytest.raises(TypeError, match="prompt must be a string, got int"):
        PromptBundle(**{**pb, "prompt": 123})
    with pytest.raises(TypeError, match="source_genes must be a sequence of strings, got str"):
        PromptBundle(**{**pb, "source_genes": "G1"})
    with pytest.raises(TypeError, match="source_tie_telemetry must be a RankingTelemetry"):
        PromptBundle(**{**pb, "source_tie_telemetry": None})
    with pytest.raises(ValueError, match="identical shapes"):
        ReconstructionResult(**{**rr, "predicted_lfc": np.zeros(1)})
    with pytest.raises(TypeError, match="parse_audit must be a ResidualParseAudit"):
        ReconstructionResult(**{**rr, "parse_audit": None})
    with pytest.raises(TypeError, match="all_finite must be a bool, got str"):
        ReconstructionResult(**{**rr, "all_finite": "yes"})
    with pytest.raises(ValueError, match="max_additive_residual_error must be finite and non-negative"):
        ReconstructionResult(**{**rr, "max_additive_residual_error": -1.0})


def test_result_dataclasses_reject_malformed_fields() -> None:
    with pytest.raises(TypeError, match="k must be a non-negative integer, got bool"):
        RankingTelemetry(k=True, positive_count=1, emitted_count=1, ties_within_topk=0, boundary_tie_count=0)
    with pytest.raises(ValueError, match="ties_within_topk must be non-negative"):
        RankingTelemetry(k=1, positive_count=1, emitted_count=1, ties_within_topk=-1, boundary_tie_count=0)
    ok_tel = RankingTelemetry(k=np.int64(2), positive_count=1, emitted_count=1, ties_within_topk=0, boundary_tie_count=0)
    assert ok_tel.k == 2 and type(ok_tel.k) is int
    base = {"n_samples": 2, "mean_jaccard_topk": 0.5, "top_variable_genes": ({"gene": "G1"},), "expr_mean": np.zeros(2), "expr_std": np.ones(2), "lfc_mean": np.zeros(2), "lfc_std": np.ones(2)}
    assert EnsembleSummary(**base).expr_mean.shape == (2,)
    with pytest.raises(ValueError, match="identical shapes"):
        EnsembleSummary(**{**base, "lfc_std": np.ones(3)})
    with pytest.raises(TypeError, match="expr_mean must be a real numeric array, got dtype bool"):
        EnsembleSummary(**{**base, "expr_mean": np.array([True, False])})
    with pytest.raises(TypeError, match=r"top_variable_genes\[0\] must be a mapping"):
        EnsembleSummary(**{**base, "top_variable_genes": ("G1",)})
    with pytest.raises(TypeError, match="mean_jaccard_topk must be a real numeric value, got str"):
        EnsembleSummary(**{**base, "mean_jaccard_topk": "0.5"})
    cons = {"n_samples": 2, "consensus_up_count": 1, "consensus_down_count": 1, "filtered_contradictory_genes": 0, "mean_net_score_top10": 0.25}
    assert Stage1ConsensusSummary(**cons).n_samples == 2
    with pytest.raises(ValueError, match="consensus_up_count must be non-negative"):
        Stage1ConsensusSummary(**{**cons, "consensus_up_count": -1})
    with pytest.raises(TypeError, match="mean_net_score_top10 must be a real numeric value, got complex"):
        Stage1ConsensusSummary(**{**cons, "mean_net_score_top10": 0.25 + 1j})


def test_build_pseudobulk_from_mapping_rejects_malformed_scalars() -> None:
    mapping = {"G1": 1.0, "G2": 2.0}
    # Regression: dataset/provenance were stringified and max_missing_fraction
    # went through raw float(), so bool/string values silently became 1.0/0.5
    # and None became the literal provenance text 'None'.
    for bad, typename in [(123, "int"), (None, "NoneType"), (True, "bool"), (b"k562", "bytes"), (["k562"], "list")]:
        with pytest.raises(TypeError, match=f"dataset must be a string, got {typename}"):
            build_pseudobulk_from_mapping(bad, mapping, reference_genes=["G1", "G2"])  # type: ignore[arg-type]
    for bad, typename in [(123, "int"), (None, "NoneType"), (True, "bool"), (["x"], "list")]:
        with pytest.raises(TypeError, match=f"provenance must be a string, got {typename}"):
            build_pseudobulk_from_mapping("k562", mapping, reference_genes=["G1", "G2"], provenance=bad)  # type: ignore[arg-type]
    for bad in ["", "   "]:
        with pytest.raises(ValueError, match="provenance must be non-empty"):
            build_pseudobulk_from_mapping("k562", mapping, reference_genes=["G1", "G2"], provenance=bad)
    for bad, match in [
        ("0.5", "max_missing_fraction must be a real numeric value, got str"),
        (True, "max_missing_fraction must be a real numeric value, got bool"),
        (0.5 + 1j, "max_missing_fraction must be a real numeric value, got complex"),
        ([0.5], "max_missing_fraction must be a real numeric value, got list"),
        (float("nan"), "max_missing_fraction must be finite"),
        (2.0, "max_missing_fraction must be in \\[0, 1\\]"),
        (-0.1, "max_missing_fraction must be in \\[0, 1\\]"),
    ]:
        with pytest.raises((TypeError, ValueError), match=match):
            build_pseudobulk_from_mapping("k562", mapping, reference_genes=["G1", "G2"], max_missing_fraction=bad)  # type: ignore[arg-type]
    out = build_pseudobulk_from_mapping(
        " K562 ", mapping, reference_genes=["G1", "G2"], max_missing_fraction=0.5, provenance="test"
    )
    assert out.dataset == "k562"
    assert out.provenance == "test;coverage=2/2"


def test_dataset_loaders_reject_non_string_dataset(tmp_path: Path) -> None:
    for bad, typename in [(123, "int"), (None, "NoneType"), (True, "bool"), (1.5, "float"), (b"k562", "bytes"), (["k562"], "list")]:
        with pytest.raises(TypeError, match=f"dataset must be a string, got {typename}"):
            load_decoder_assets(bad, model_dir=tmp_path)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"dataset must be a string, got {typename}"):
            load_control_sample(bad, model_dir=tmp_path)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"dataset must be a string, got {typename}"):
            build_pseudobulk_control(bad, model_dir=tmp_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dataset must be non-empty"):
        load_decoder_assets("   ", model_dir=tmp_path)
    with pytest.raises(ValueError, match="dataset must be non-empty"):
        load_control_sample("", model_dir=tmp_path)


def test_path_helpers_reject_malformed_paths(tmp_path: Path) -> None:
    from cellgemma_plus.assets import resolve_model_dir, sha256_file

    target = tmp_path / "blob.bin"
    target.write_bytes(b"abc")
    import hashlib as _hashlib

    assert sha256_file(target) == _hashlib.sha256(b"abc").hexdigest()
    assert sha256_file(str(target)) == _hashlib.sha256(b"abc").hexdigest()
    assert resolve_model_dir(tmp_path) == tmp_path
    assert resolve_model_dir(str(tmp_path)) == tmp_path
    for bad, typename in [(123, "int"), (1.5, "float"), (True, "bool"), (b"x", "bytes"), (["x"], "list"), (object(), "object")]:
        with pytest.raises(TypeError, match=f"path must be a string or pathlib.Path, got {typename}"):
            sha256_file(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"model_source must be a string or pathlib.Path, got {typename}"):
            resolve_model_dir(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="path must be non-empty"):
        sha256_file("   ")
    with pytest.raises(ValueError, match="path must be a file, got directory"):
        sha256_file(tmp_path)
    with pytest.raises(ValueError, match="model_source must be non-empty"):
        resolve_model_dir("")


def test_default_model_source_strips_and_ignores_blank_env(monkeypatch) -> None:
    # Regression: CELLGEMMA_MODEL_DIR was returned verbatim, so a blank env
    # value made resolve_model_dir() resolve Path('') to the cwd ('.')
    # instead of the default repo, and padded values kept their whitespace.
    from cellgemma_plus.assets import default_model_source

    for blank in ("", "   "):
        monkeypatch.setenv("CELLGEMMA_MODEL_DIR", blank)
        assert default_model_source() == "google/cellgemma-e4b"
    monkeypatch.setenv("CELLGEMMA_MODEL_DIR", "  google/cellgemma-e4b  ")
    assert default_model_source() == "google/cellgemma-e4b"
    monkeypatch.setenv("CELLGEMMA_MODEL_DIR", "  E:\\models\\cellgemma-e4b  ")
    assert default_model_source() == "E:\\models\\cellgemma-e4b"


def test_json_asset_loaders_accept_utf8_bom(tmp_path: Path) -> None:
    # Regression: asset JSON written with a UTF-8 BOM (common on Windows
    # editors) failed every loader with a raw JSONDecodeError.
    import safetensors.torch

    dec_dir = tmp_path / "decoders" / "k562"
    dec_dir.mkdir(parents=True)
    dec = ExpressionDecoder(12, [8])
    raw_sd = {k: v.clone() for k, v in dec.state_dict().items() if not k.startswith("mlp.0.")}
    safetensors.torch.save_file(raw_sd, str(dec_dir / "model.safetensors"))
    (dec_dir / "config.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"input_dim": 12, "hidden_dims": [8]}).encode("utf-8"))
    (dec_dir / "mean_delta_global.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"G1": 0.1}).encode("utf-8"))
    (tmp_path / "kg_sentences.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"G1": "G1 info"}).encode("utf-8"))
    (tmp_path / "controls_sample.json").write_bytes(
        b"\xef\xbb\xbf"
        + json.dumps({"k562": {"genes": ["G1", "G2"], "cells": [{"cell_id": "c0", "expression": [1.0, 3.0]}]}}).encode("utf-8")
    )

    assert load_decoder_assets("k562", model_dir=tmp_path).dataset == "k562"
    assert load_kg_sentences(model_dir=tmp_path) == {"G1": "G1 info"}
    np.testing.assert_allclose(load_control_sample("k562", 0, model_dir=tmp_path).expression, [1.0, 3.0])
