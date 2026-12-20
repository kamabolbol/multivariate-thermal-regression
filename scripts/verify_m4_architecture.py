"""Vérification reproductible de l'architecture historique M4 CNN1D–GRU.

Ce script est en lecture seule sur les artefacts historiques : il charge le
checkpoint gelé sans l'écrire, vérifie sa compatibilité stricte avec la classe
``ThermalCNNGru`` et documente le contrat d'entrée/sortie ainsi que les
différences avec la publication de référence Kim et al. (2023).

Aucun batch ``Batchs/`` ni batch 35–40 n'est ouvert, listé ou haché. Le rapport
JSON est écrit dans ``docs/reports/finalization/m4_architecture_verification.json``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import yaml

from coenergy.data.schema import (
    HB_INDEX,
    HB_LABELS,
    IDX_HLC_EXT,
    IDX_HLC_MIT,
    INPUT_LABELS,
    OUTPUT_SLICES,
    TARGET_LABELS,
)
from coenergy.features.schema import FEATURE_COUNT, FEATURE_NAMES, FEATURE_VERSION
from coenergy.models.cnn_gru import ThermalCNNGru
from coenergy.training.checkpoint import load_checkpoint

ROOT = Path(".")
RUN_DIR = (
    ROOT
    / "reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports"
    / "381c3194a2ab4888a0fabe1de1938e45"
)
OUTPUT_PATH = ROOT / "docs/reports/finalization/m4_architecture_verification.json"
REFERENCE_CHECKPOINT_SHA256 = (
    "0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> dict:
    checkpoint_path = RUN_DIR / "best_model.pt"
    config_path = RUN_DIR / "config.yaml"
    normalization_path = RUN_DIR / "normalization.json"
    summary_path = RUN_DIR / "evaluation_summary.json"

    checkpoint_sha_before = sha256_file(checkpoint_path)
    payload = load_checkpoint(checkpoint_path, map_location="cpu")
    artifact_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
    evaluation_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    requested_kwargs = dict(artifact_config["model"]["requested_kwargs"])
    model = ThermalCNNGru(**requested_kwargs)
    architecture_from_class = model.architecture_config()
    checkpoint_model_config = payload["model_config"]
    artifact_architecture = artifact_config["model"]["architecture"]
    strict_load = model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()

    torch.manual_seed(42)
    synthetic = torch.randn(4, 2, 240)
    with torch.no_grad():
        outputs = model(synthetic)
        outputs_repeat = model(synthetic)
        cnn_features = model.encoder(synthetic)
        transposed = cnn_features.transpose(1, 2).contiguous()
        gru_output, _ = model.gru(transposed)
        representation = model.dropout_layer(gru_output[:, -1, :])

    # Vérification du rejet d'une entrée tabulaire à 30 features.
    rejects_30_features = False
    try:
        model(torch.zeros(2, 30))
    except ValueError:
        rejects_30_features = True

    state_dict_shapes = {
        name: list(tensor.shape) for name, tensor in payload["model_state_dict"].items()
    }
    state_dict_prefixes = sorted({name.split(".", 1)[0] for name in state_dict_shapes})
    total_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    hlc_identity_max_abs = float(
        (outputs["HLC"] - outputs["Hb"].sum(dim=1, keepdim=True)).abs().max().item()
    )
    deterministic = all(
        torch.equal(outputs[key], outputs_repeat[key]) for key in ("HLC", "Hb", "CDT")
    )
    positivity = all(bool((outputs[key] > 0).all()) for key in ("HLC", "Hb", "CDT"))
    finite = all(bool(torch.isfinite(outputs[key]).all()) for key in ("HLC", "Hb", "CDT"))

    checkpoint_sha_after = sha256_file(checkpoint_path)
    artifact_text = config_path.read_text(encoding="utf-8")
    checkpoint_text = json.dumps(
        {
            "config": payload.get("config", {}),
            "model_config": checkpoint_model_config,
            "normalization": payload.get("normalization", {}),
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    checks = {
        "checkpoint_sha_matches_reference": checkpoint_sha_before == REFERENCE_CHECKPOINT_SHA256,
        "checkpoint_unchanged_after_load": checkpoint_sha_before == checkpoint_sha_after,
        "architecture_class_equals_checkpoint_model_config": (
            architecture_from_class == checkpoint_model_config
        ),
        "architecture_checkpoint_equals_artifact_config": (
            checkpoint_model_config == artifact_architecture
        ),
        "artifact_requested_kwargs_equals_checkpoint_config": (
            requested_kwargs
            == payload.get("config", {}).get("model", {}).get("requested_kwargs")
        ),
        "strict_state_dict_load_without_missing_or_unexpected_keys": (
            not strict_load.missing_keys and not strict_load.unexpected_keys
        ),
        "single_stream_state_dict_prefixes": state_dict_prefixes
        == ["cdt_head", "encoder", "gru", "hb_head"],
        "parameters_equal_19557": total_parameters == 19557,
        "conv_weight_shape_32_2_5": state_dict_shapes.get("encoder.blocks.0.0.weight")
        == [32, 2, 5],
        "hb_head_shape_2": state_dict_shapes.get("hb_head.weight") == [2, 64],
        "cdt_head_shape_3": state_dict_shapes.get("cdt_head.weight") == [3, 64],
        "no_features_30_in_artifact_config": "features_30" not in artifact_text,
        "no_features_30_in_checkpoint_config": "features_30" not in checkpoint_text,
        "model_rejects_30_feature_vector": rejects_30_features,
        "cnn_encoder_output_shape": list(cnn_features.shape) == [4, 32, 240],
        "transposed_sequence_shape": list(transposed.shape) == [4, 240, 32],
        "gru_output_shape": list(gru_output.shape) == [4, 240, 64],
        "representation_shape": list(representation.shape) == [4, 64],
        "output_shapes_valid": list(outputs["HLC"].shape) == [4, 1]
        and list(outputs["Hb"].shape) == [4, 2]
        and list(outputs["CDT"].shape) == [4, 3],
        "deterministic_eval_repeat": deterministic,
        "positive_finite_outputs": positivity and finite,
        "hlc_identity_max_abs_zero": hlc_identity_max_abs == 0.0,
        "normalization_input_order": list(normalization["inputs"].keys())
        == list(INPUT_LABELS)
        == ["T_int", "U"],
        "normalization_target_order": list(normalization["targets"].keys())
        == list(TARGET_LABELS),
        "normalization_train_only": normalization["metadata"]["fit_on"] == "train_only"
        and normalization["metadata"]["batch_ids"] == list(range(1, 29))
        and normalization["metadata"]["n_rows_fit"] == 1_260_000,
        "normalization_matches_checkpoint": normalization == payload.get("normalization"),
        "target_order_schema": list(TARGET_LABELS)
        == ["HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"],
        "hb_order_schema": list(HB_LABELS) == ["HLC_mit", "HLC_ext"]
        and IDX_HLC_MIT == 0
        and IDX_HLC_EXT == 1,
        "output_slices_schema": OUTPUT_SLICES
        == {
            "HLC": ("HLC", None),
            "HLC_mit": ("Hb", 0),
            "HLC_ext": ("Hb", 1),
            "tau_b": ("CDT", 0),
            "tau_n": ("CDT", 1),
            "tau_inf": ("CDT", 2),
        },
        "features_30_contract_has_30_ordered_features": FEATURE_VERSION == "features_30_v002"
        and FEATURE_COUNT == 30
        and len(FEATURE_NAMES) == 30,
        "evaluation_summary_uses_canonical_target_order": list(
            evaluation_summary["per_target"].keys()
        )
        == list(TARGET_LABELS),
        "test_used_false": evaluation_summary.get("test_used") is False,
    }

    report = {
        "schema_version": "coenergy_m4_architecture_verification_v1",
        "generated_at": "2026-12-20T09:25:00+00:00",
        "scope": (
            "Vérification en lecture seule de l'architecture et du contrat M4 historique ; "
            "aucun batch Batchs/ ni 35–40 consulté, aucun entraînement/recalibrage."
        ),
        "source_run": {
            "run_id": "381c3194a2ab4888a0fabe1de1938e45",
            "run_dir": RUN_DIR.as_posix(),
            "checkpoint_sha256": checkpoint_sha_before,
            "checkpoint_sha256_after": checkpoint_sha_after,
            "checkpoint_unchanged": checkpoint_sha_before == checkpoint_sha_after,
            "checkpoint_epoch": payload.get("epoch"),
            "checkpoint_seed": payload.get("seed"),
            "git_commit": evaluation_summary.get("git_commit"),
            "git_available": evaluation_summary.get("git_available"),
            "source_tree_clean": evaluation_summary.get("source_tree_clean"),
            "git_dirty": evaluation_summary.get("git_dirty"),
            "provenance_source": evaluation_summary.get("provenance_source"),
        },
        "overall_status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "failures": [name for name, ok in checks.items() if not ok],
        "mission1_architecture": {
            "two_parallel_branches": False,
            "architecture_type": (
                "single-stream séquentiel CNN1D -> transposition (B,F,T)->(B,T,F) -> "
                "GRU -> dernier état caché -> têtes linéaires Hb(2)/CDT(3)"
            ),
            "cnn_input": "séries brutes T_int/U (B, 2, 240), layout NCT",
            "cnn_consumes_features_30_v002": False,
            "cnn_encoder": (
                "Conv1d(2,32,k=5,p=2) + BatchNorm1d(32) + ReLU ; pooling temporel [1] ; "
                "global_pooling_before_gru=false"
            ),
            "gru_input": "sortie CNN transposée (B, 240, 32), pas les séries brutes",
            "gru": "GRU(input=32, hidden=64, num_layers=1, batch_first=True)",
            "fusion": (
                "aucune fusion multimodale ni branche parallèle : enchaînement séquentiel "
                "unique CNN1D puis GRU ; têtes Hb et CDT sur le dernier état caché"
            ),
            "heads": {
                "Hb": "Linear(64, 2) + softplus",
                "CDT": "Linear(64, 3) + softplus",
                "HLC": "somme des deux composantes Hb",
            },
            "parameters": total_parameters,
            "state_dict_prefixes": state_dict_prefixes,
            "state_dict_shapes": state_dict_shapes,
            "cnn_output_shape": list(cnn_features.shape),
            "transposed_shape": list(transposed.shape),
            "gru_output_shape": list(gru_output.shape),
            "representation_shape": list(representation.shape),
            "checkpoint_model_config_equals_class": (
                architecture_from_class == checkpoint_model_config
            ),
            "checkpoint_model_config": checkpoint_model_config,
        },
        "mission2_reference_comparison": {
            "reference": {
                "citation": (
                    "Kim et al. (2023), The Design of the 1D CNN–GRU Network Based on the RCS "
                    "for Classification of Multiclass Missiles, Remote Sensing 15(3), 577"
                ),
                "doi": "10.3390/rs15030577",
                "chain": "CNN1D -> Global Average Pooling -> GRU -> classification",
            },
            "A_publication_chain": {
                "data": "signaux RCS (séries) pour classification de missiles multi-classes",
                "task": "classification supervisée multi-classes",
                "cnn_role": "extraction de caractéristiques locales",
                "pooling": "Global Average Pooling avant GRU (compression temporelle)",
                "gru_role": "dépendances temporelles sur les caractéristiques agrégées",
                "output": "scores de classes / classe prédite",
            },
            "B_hypothetical_coenergy_bimodal": {
                "exists_in_historical_m4": False,
                "description": (
                    "CNN1D(features_30_v002) + GRU(time_series T_int/U) -> fusion multimodale"
                ),
                "status": "hypothèse écartée par le code, la configuration et le checkpoint M4",
            },
            "actual_coenergy_m4": {
                "data": "séries thermiques T_int (°C) et U (W), 240 pas de 120 s (8 h)",
                "task": "régression multi-cibles (six indicateurs thermiques)",
                "chain": (
                    "CNN1D sans pooling global -> transpose -> GRU -> dernier état caché -> "
                    "têtes de régression Hb(2), CDT(3)"
                ),
                "output": "six cibles physiques positives, HLC = HLC_mit + HLC_ext",
            },
            "conclusion": (
                "M4 n'est pas une reproduction de Kim et al. (2023) : ni le pooling global, "
                "ni la tâche de classification, ni les données RCS ne sont reproduits ; "
                "la similarité est limitée à l'idée générale d'enchaîner CNN1D puis GRU. "
                "La variante B (deux branches parallèles + fusion multimodale) n'existe pas "
                "dans M4 historique."
            ),
        },
        "mission3_data_output_contract": {
            "features_30_v002": {
                "version": FEATURE_VERSION,
                "count": FEATURE_COUNT,
                "order": list(FEATURE_NAMES),
                "used_by_m4": False,
                "note": (
                    "Contrat tabulaire défini par src/coenergy/features/schema.py et "
                    "configs/features.yaml ; M4 ne le consomme pas."
                ),
            },
            "series_input": {
                "labels": list(INPUT_LABELS),
                "channel_order": {"0": "T_int (indoor_temperature)", "1": "U (indoor_U)"},
                "shape_per_sample": [2, 240],
                "layout": "NCT",
                "normalization": "standard (z-score) par canal, fit train-only batches 1–28",
                "n_rows_fit": 1_260_000,
                "input_stats": normalization["inputs"],
                "source": (
                    "src/coenergy/data/schema.py (INPUT_LABELS), "
                    "src/coenergy/data/series_dataset.py (extract_batch_arrays)"
                ),
            },
            "branch_dimensions": {
                "cnn_input": ["B", 2, 240],
                "cnn_output": ["B", 32, 240],
                "transposed_gru_input": ["B", 240, 32],
                "gru_output_sequence": ["B", 240, 64],
                "last_hidden_state": ["B", 64],
                "hb_output": ["B", 2],
                "cdt_output": ["B", 3],
                "hlc_output": ["B", 1],
            },
            "fusion": (
                "Aucune fusion de branches : un seul flux séquentiel CNN1D -> GRU ; "
                "les têtes Hb et CDT lisent le dernier état caché du GRU."
            ),
            "targets": {
                "canonical_order": list(TARGET_LABELS),
                "hb_order": list(HB_LABELS),
                "hb_index": HB_INDEX,
                "cdt_order": ["tau_b", "tau_n", "tau_inf"],
                "output_slices": {
                    key: [value[0], value[1]] for key, value in OUTPUT_SLICES.items()
                },
                "units": evaluation_summary.get("units"),
            },
            "normalization_targets_for_loss": {
                "fit_on": "train_only",
                "stats": normalization["targets"],
                "note": (
                    "Les cibles sont standardisées uniquement pour le calcul de la perte "
                    "SmoothL1 ; les sorties modèle restent en unités physiques."
                ),
            },
            "output_transformations": {
                "positivity": "softplus(.) avec clamp_min(SOFTPLUS_FLOOR) sur Hb et CDT",
                "hlc_reconstruction": "HLC = Hb[:, 0] + Hb[:, 1] = HLC_mit + HLC_ext",
                "physical_units": True,
                "identity_verified_synthetic_max_abs": hlc_identity_max_abs,
                "identity_verified_internal_archived_max_abs": evaluation_summary.get(
                    "hlc_consistency", {}
                ).get("max_abs_error"),
            },
            "checkpoint_compatibility": {
                "strict_load_ok": not strict_load.missing_keys
                and not strict_load.unexpected_keys,
                "missing_keys": list(strict_load.missing_keys),
                "unexpected_keys": list(strict_load.unexpected_keys),
                "architecture_equal": architecture_from_class == checkpoint_model_config,
                "artifact_architecture_equal": artifact_architecture == architecture_from_class,
                "parameters": total_parameters,
                "deterministic_eval_repeat": deterministic,
                "positive_finite": positivity and finite,
                "checkpoint_sha_unchanged": checkpoint_sha_before == checkpoint_sha_after,
            },
            "output_order_demonstration": {
                "code": [
                    "src/coenergy/data/schema.py: HB_LABELS=['HLC_mit','HLC_ext'], IDX_HLC_MIT=0, IDX_HLC_EXT=1, OUTPUT_SLICES",
                    "src/coenergy/data/series_dataset.py: Hb[:,0]->HLC_mit, Hb[:,1]->HLC_ext, CDT[:,0..2]->tau_b,tau_n,tau_inf",
                    "src/coenergy/training/loop.py: cible Hb empilée [HLC_mit, HLC_ext] ; _target_output via OUTPUT_SLICES",
                    "src/coenergy/models/cnn_gru.py: HLC = hb.sum(dim=1)",
                ],
                "config": [
                    "config.yaml/checkpoint config: hb_dim=2, cdt_dim=3, activations softplus, hlc_reconstruction",
                    "normalization.json: ordre inputs [T_int, U], ordre targets canonique",
                ],
                "artifacts": [
                    "validation_predictions.csv: colonnes true/pred HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf",
                    "evaluation_summary.json: per_target dans l'ordre canonique ; MAE recalculées identiques",
                    "artifact_manifest.json/checkpoint chiffrés et inchangés",
                ],
                "tests": [
                    "tests/test_schema.py: HB_LABELS et indices 0/1",
                    "tests/test_series_dataset.py: mapping Hb[:,0]/Hb[:,1] et somme HLC",
                    "tests/test_training_loop.py: ordre Hb et identité HLC",
                    "tests/test_cnn_gru_model.py: architecture, absence de pooling global, contrat, 19 557 paramètres, roundtrip",
                ],
                "assessment": (
                    "Ordre des sorties du modèle historique démontré de façon convergente par "
                    "le code, les configurations, les artefacts et les tests ; aucune incertitude "
                    "sur HLC_mit=Hb[:,0] et HLC_ext=Hb[:,1] dans le contrat exécutable."
                ),
            },
        },
        "mission4_g05_decision": {
            "status": "PASS_WITH_WARNINGS",
            "criterion": (
                "Les caractéristiques du modèle historique M4 sont démontrées par le code, "
                "les configurations, les artefacts et les tests ; l'ordre des sorties est "
                "établi. L'écart de libellé du protocole historique (features_30_v002, "
                "sorties Hb_ext/Hb_mit) est documenté et corrigé uniquement dans une "
                "proposition de manifeste non activée ; la provenance Git est limitée. "
                "G05 n'est donc pas PASS strict et demeure bloquant pour l'autorisation."
            ),
            "cross_reference": {
                "identity_reconciliation_json": "docs/reports/finalization/m4_identity_reconciliation.json",
                "identity_reconciliation_md": "docs/reports/finalization/m4_identity_reconciliation.md",
                "proposed_manifest": "configs/releases/coenergy_m4_release_v002_proposed.json",
                "proposed_manifest_status": "PROPOSED_NOT_ACTIVATED",
                "historical_manifest": "configs/releases/coenergy_m4_release_v001.json",
            },
            "warnings": [
                "Provenance Git non cryptographiquement vérifiable : git_available=false, source_tree_clean=false, git_dirty=unknown.",
                "Écart de libellé du protocole historique : features_30_v002/dimension 30 et HLC/Hb_ext/Hb_mit/... vs séries brutes (2,240) et HLC/HLC_mit/HLC_ext/... ; divergence de nommage et d'ordre, pas simple alias.",
                "La proposition de manifeste corrigé v002_proposed n'est pas activée ; le manifeste historique v001 reste intact.",
                "Le checkpoint seul ne contient pas de noms textuels de colonnes ; l'ordre est établi par le contrat exécutable et les artefacts cohérents.",
            ],
            "verified_facts": [
                "M4 est un CNN1D->GRU séquentiel mono-flux sur séries brutes (2,240), sans branches parallèles ni fusion multimodale.",
                "CNN1D ne consomme pas features_30_v002 ; GRU consomme la sortie CNN transposée (B,240,32), pas les séries brutes.",
                "Checkpoint compatible strictement avec ThermalCNNGru (aucune clé manquante/inattendue, 19 557 paramètres, hash inchangé).",
                "Ordre des entrées [T_int, U] et des cibles [HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf], Hb[:,0]=HLC_mit, Hb[:,1]=HLC_ext, CDT[:,0..2]=tau_b/tau_n/tau_inf.",
                "Sorties positives softplus et identité HLC = HLC_mit + HLC_ext vérifiées (0.0 synthétique ; 1.526e-05 archivé interne).",
            ],
            "hypotheses": [
                "La publication Kim et al. (2023) est une justification méthodologique générale, pas une preuve de reproduction exacte.",
                "La description initiale du prompt de release (features_30_v002, sorties Hb_ext avant Hb_mit) est une hypothèse de départ réfutée par les artefacts historiques.",
            ],
            "not_verifiable_from_available_artifacts": [
                "L'état exact du code source au moment de l'entraînement n'est pas archivé cryptographiquement : git_available=false, source_tree_clean=false, git_dirty=unknown.",
                "Le checkpoint seul ne contient pas de noms textuels de colonnes pour les têtes ; l'ordre est fixé par le contrat du code, les tests et les artefacts de prédiction cohérents.",
                "Aucune reproduction de l'entraînement ni évaluation sur les batches 35–40 n'est possible/autorisée dans cette mission.",
            ],
        },
        "limits_and_forbidden_actions": {
            "batchs_or_test_batches_accessed": False,
            "training_recalibration_checkpoint_replacement": False,
            "test_batches_35_40_accessed": False,
            "note": (
                "Vérification strictement en lecture seule ; le checkpoint et les artefacts "
                "historiques n'ont pas été modifiés."
            ),
        },
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": report["overall_status"], "failures": report["failures"]}))
    if report["failures"]:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()
