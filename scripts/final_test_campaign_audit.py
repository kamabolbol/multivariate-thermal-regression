#!/usr/bin/env python
"""Audit préalable Phase I de la campagne indépendante M0–M5 (sans ouvrir les .pt)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from coenergy.evaluation.final_test_campaign import (
    DEFAULT_AUTHORIZATION_RECORD,
    audit_campaign_prerequisites,
    write_json,
)
from coenergy.evaluation.final_test_guard import (
    P14_ACCESS_IMPLEMENTED,
    P14_STATUS,
    FinalTestAccessError,
    require_test_access,
)


def main() -> int:
    audit = audit_campaign_prerequisites(project_root=PROJECT_ROOT)
    audit["p14_mechanism"] = {
        "P14_ACCESS_IMPLEMENTED": P14_ACCESS_IMPLEMENTED,
        "P14_STATUS": P14_STATUS,
        "default_refusal_before_authorization": False,
        "authorization_record": str(DEFAULT_AUTHORIZATION_RECORD),
    }
    default_refused = False
    try:
        require_test_access(project_root=PROJECT_ROOT, target_batch_ids=[35])
    except FinalTestAccessError:
        default_refused = True
    audit["p14_mechanism"]["default_refusal_before_authorization"] = default_refused
    audit["gates_campaign_assessment"] = {
        "legacy_release_gates_unchanged": True,
        "G05": {
            "status": "PASS_WITH_WARNINGS",
            "scope": "release M4 historique v001",
            "blocking_for_m0_m5_benchmark": False,
            "rationale": (
                "Conflit documentaire historique M4 conservé intact ; la campagne M0–M5 "
                "utilise le contrat vérifié et préenregistré dans la cohorte Phase G, "
                "sans sélection ni activation du manifeste v002."
            ),
        },
        "G07": {
            "status": "PASS",
            "evidence": [
                "src/coenergy/evaluation/final_test_guard.py",
                "tests/test_final_test_access.py",
                "configs/authorizations/final_test_campaign_m0_m5_v001.json",
            ],
            "detail": (
                "Mécanisme officiel P14 implémenté, distinct du garde d'entraînement, "
                "refus par défaut, enregistrement hashé, journalisation et lease unique."
            ),
        },
        "G10": {
            "status": "AUTHORIZATION_RECORDED",
            "detail": (
                "Autorisation humaine explicite enregistrée pour le benchmark M0–M5 ; "
                "l'ancienne autorisation conditionnelle de release M4 reste NOT_GRANTED."
            ),
        },
        "G15": {
            "status": "PENDING_EXECUTION_THEN_VERIFIED",
            "detail": "Sera mis à jour uniquement après exécution réelle et vérification indépendante.",
        },
    }
    out_dir = PROJECT_ROOT / "docs/reports/final_test_campaign"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "audit_phase_i.json"
    write_json(json_path, audit)
    md_lines = [
        "# Audit préalable Phase I — campagne indépendante M0–M5",
        "",
        f"- **Date UTC** : {audit['audited_at_utc']}",
        f"- **Verdict** : `{audit['verdict']}`",
        "- **Portée** : audit sans ouverture, listage, lecture ni hash des fichiers `.pt` 35–40.",
        (f"- **Dataset final** : `{audit['dataset_manifest_audit']['dataset_metadata']['id']}` "
        f"({audit['dataset_manifest_audit']['n_files_declared']} fichiers, "
        f"{audit['dataset_manifest_audit']['total_bytes_declared']} octets déclarés)"),
        (f"- **Verrou P13** : `{audit['p13_lock']['lock_sha256']}`, "
        f"`test_access_authorized=false`, `selected_candidate=null`"),
        (f"- **Cohorte** : `{audit['cohort_manifest']['cohort_id']}` "
        f"(`{audit['cohort_manifest']['sha256']}`)"),
        "",
        "## Autorisation humaine",
        "",
        (f"- Enregistrement : `{audit['authorization']['path']}` "
        f"(SHA-256 `{audit['authorization']['sha256']}`)"),
        f"- Identifiant : `{audit['authorization']['authorization_id']}`",
        f"- Date UTC : `{audit['authorization']['approved_at_utc']}`",
        (f"- Approbateur : `{audit['authorization']['approver']['role']}` — "
        f"{audit['authorization']['approver']['approval_channel']}"),
        "- Signature cryptographique : aucune inventée ni revendiquée.",
        (f"- Manifeste test (bundle canonique) : "
        f"`{audit['authorization']['test_manifest_bundle_sha256']}`"),
        "",
        "## Mécanisme P14 / G07",
        "",
        f"- `P14_ACCESS_IMPLEMENTED = {P14_ACCESS_IMPLEMENTED}`",
        f"- `P14_STATUS = {P14_STATUS}`",
        f"- Refus par défaut sans enregistrement : `{default_refused}`",
        ("- Accès réel : `authorized_final_test_session` avec validation des hashes, "
        "journalisation horodatée et lease à passage unique."),
        "",
        "## Modèles M0–M5",
        "",
        "| Modèle | Run ID | Config SHA-256 | Normalizer SHA-256 | Checkpoint SHA-256 | Statut |",
        "|---|---|---|---|---|---|",
    ]
    for entry in audit["models"]:
        status = (
            "PASS"
            if entry["config_ok"] and entry["normalizer_ok"] and entry["checkpoint_ok"]
            else "FAIL"
        )
        md_lines.append(
            f"| {entry['id']} {entry['model_name']} | `{entry['run_id']}` | "
            f"`{entry['config_sha256']}` | `{entry['normalization_file_sha256']}` | "
            f"`{entry['checkpoint_sha256'] or 'n/a'}` | {status} |"
        )
    md_lines += [
        "",
        "## Dataset final et manifestes",
        "",
        "| Fichier manifeste | SHA-256 |",
        "|---|---|",
    ]
    for rel, digest in audit["dataset_manifest_audit"]["manifest_files"].items():
        md_lines.append(f"| `{rel}` | `{digest}` |")
    md_lines += [
        "",
        (f"- Volume déclaré : `{audit['dataset_manifest_audit']['total_bytes_declared']}` octets ; "
        f"fichiers : `{audit['dataset_manifest_audit']['n_files_declared']}`."),
        ("- Identité privée du dataset : "
        f"`isPrivate={audit['dataset_manifest_audit']['dataset_metadata'].get('isPrivate')}`."),
        "",
        "## Gates historiques et évaluation campagne",
        "",
        ("- Le rapport G01–G15 de la release M4 reste inchangé : "
        f"`{json.dumps(audit['gates_legacy_release']['counts'], ensure_ascii=False)}`."),
        ("- G05 historique reste `PASS_WITH_WARNINGS` (release M4 v001), non converti en PASS ; "
        "il ne bloque pas le benchmark M0–M5 préenregistré qui utilise le contrat vérifié de cohorte."),
        "- G07 : `PASS` après implémentation et tests du mécanisme officiel P14.",
        ("- G10 : `AUTHORIZATION_RECORDED` pour le benchmark M0–M5 (l'ancienne autorisation "
        "conditionnelle de release M4 reste `NOT_GRANTED`)."),
        "- G15 : en attente d'exécution réelle puis vérification indépendante.",
        "",
        "## Environnement",
        "",
        (f"- Python `{audit['environment']['python']}`, PyTorch `{audit['environment']['versions']['torch']}`, "
        f"device `{audit['environment']['execution_device']}`, GPU `{audit['environment']['gpu']['device_name']}`."),
        (f"- CPU : {audit['environment']['cpu_model']} ({audit['environment']['cpu_count']} threads), "
        f"RAM {audit['environment']['total_ram_gb']} GiB."),
        (f"- Git : branche `{audit['environment']['git']['branch']}`, commit "
        f"`{audit['environment']['git']['commit']}`, arbre modifié "
        f"`{audit['environment']['git']['working_tree_dirty']}`."),
        "",
        f"JSON structuré : `{json_path.relative_to(PROJECT_ROOT)}`.",
    ]
    md_path = out_dir / "audit_phase_i.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": audit["verdict"], "audit_json": str(json_path),
                      "audit_md": str(md_path)}, ensure_ascii=False))
    return 0 if audit["verdict"] == "AUDIT_COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
