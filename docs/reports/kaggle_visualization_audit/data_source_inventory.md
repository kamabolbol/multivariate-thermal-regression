# Inventaire des sources de données — Phase A

- **Date** : 2026-12-20
- **Périmètre** : métadonnées et petits fichiers agrégés uniquement. **Aucun accès, listage, lecture ou hash de `Batchs/` ni des batches 35–40.**
- **Convention importante** : les unités du dépôt sont conservées telles quelles : `HLC/HLC_mit/HLC_ext` en **W/K**, `tau_b/tau_n/tau_inf` en **heures (h)**. La table de mission mentionne « s » pour les constantes de temps ; le dépôt utilise **h** dans `configs/data.yaml`, les métriques et les model cards. Ne pas modifier cette convention sans décision humaine.

## 1. Données et contrats

| Chemin | Format | Taille | Dimensions / lignes | Colonnes / champs clés | Unités | Provenance / protocole | Run ID | Validation |
|---|---|---:|---|---|---|---|---|---|---|
| `configs/data.yaml` | YAML | ~2 Ko | — | `train_batch_ids 1–28`, `val_batch_ids 29–34` (historique), `test_batch_ids 35–40`, cibles, canaux | W/K, h, °C, W | Contrat de données historique ; le split de travail est `internal_v001` 1–28 | — | `PASS` (contrat lu) ; ne pas confondre `val 29–34` historique et validation interne 1–28 |
| `configs/splits/internal_v001.json` | JSON | < 5 Ko | 1 260 000 train / 140 000 val | `strategy=row_random`, `seed=42`, batches 1–28, clé `(batch_id,row)` | — | Split interne de travail ; normalisation hash `db16ab5c…` ; hash `c3f6d56e…` | — | `PASS` (hash et protocole) |
| `data/manifests/dataset_manifest.json` | JSON | ~82 Ko | 40 batchs listés, **34 inspectés** (1–34), 1 700 000 simulations inspectées | `aggregate_sha256=1a40d2e0…`, `n_timesteps=240`, 50 000 simulations/batch déclarées | — | Manifeste dataset ; batches 35–40 non inspectés (`not_run_test_locked`) | — | `PASS` métadonnées ; aucune lecture des `.pt` |
| `configs/features.yaml` | YAML | ~2 Ko | 30 features | 16 statistiques, 8 temporelles, 4 chauffage, 2 physiques (`features_30_v002`) | — | Contrat features | — | `PASS` (contrat) |
| `reports/sprint2/feature_schema.json` | JSON | ~8 Ko | 30 features | noms/types/domaines | — | Schéma features historique vérifié | — | `PASS` (30 features) |
| `reports/sprint2/feature_stats.csv` | CSV | 5,3 Ko | 30 lignes | `feature, count, mean, std, min, q25, median, q75, max, n_zero, outlier_rate_sample, is_constant` | — | Statistiques descriptives features (1,7 M lignes selon rapport historique) | — | `EXISTING_UNVERIFIED` (tableau existant, pas de hash par ligne) |
| `data/processed/normalization.json` | JSON | 5,6 Ko | — | normalisation standard train-only, cibles non normalisées (`targets_normalized=false`) | — | Pipeline données | — | `PASS` (hash `db16ab5c…` pour le split interne selon rapports) |
| `data/processed/features/features_30_v002/raw/part-batch_*.parquet` | Parquet | 34 partitions (~8,5 Mo chacune) | 1 700 000 lignes (rapport historique) | features brutes + cibles ; batches 1–34 | — | Features matérialisées ; **ne pas utiliser pour le test 35–40** | — | `PASS` (manifeste de features rapporté) ; non relu en détail en Phase A |
| `reports/final_comparison/final_comparison.json` | JSON | ~? Ko | 6 candidats × 6 cibles | MAE/RMSE/R²/biais/NMBE/CV/quantiles par cible | W/K, h | Comparaison interne 1–28, `descriptive_only=true`, `test_used=false` | M0–M5 | `PASS` (6/6 candidats non éligibles) |

## 2. Prédictions, résidus et calibration internes

| Artefact | Format | Taille | Lignes / colonnes | Colonnes clés | Unité | Run / provenance | Validation |
|---|---|---:|---|---|---|---|---|
| `validation_predictions.csv` (M0–M5, dossiers `reports/kaggle/raw/p*/output/coenergy_runs/reports/<run_id>/`) | CSV | ~24,7 Mo chacun | 140 000 lignes × 14 colonnes | `batch_id, row, true_<cible>, pred_<cible>` (6 cibles) | W/K, h | Split interne 1–28 ; prédictions physiques | `PASS` dans `final_validation_report` (recalcul métriques) |
| `validation_residuals.csv` (M0–M5) | CSV | ~13,5 Mo chacun | 140 000 lignes × 8 colonnes | `batch_id, row, residual_<cible>` ; convention `r = prédit − réel` | W/K, h | Dérivé des prédictions internes | `PASS` (contrôles internes) |
| `reports/final/calibration/M0..M5/calibration_summary.json` | JSON | ~112–114 Ko chacun | 140 000 lignes | `per_target`, `deciles`, `tails`, `batch_summary`, `hlc_accounting`, `posthoc_calibration_policy` | W/K, h | Prédictions internes 1–28 ; calibration post-hoc désactivée | `PASS` référencé dans `scientific_report` (`evidence_hashes`) ; **M0 : champs `evaluation_summary_split`/`test_used` absents** (warning) |
| `reports/final/calibration/M*/calibration_curves.png` | PNG | 0,15–0,33 Mo chacun | 6 figures | n/a | — | Courbes de calibration par modèle | `EXISTING_UNVERIFIED` (hash PNG non consigné) |
| `reports/analysis/science_diagnostic.json` | JSON | 6 Ko | — | faits/hypothèses, diagnostics | — | Analyse scientifique interne | `PASS` (référencé dans `scientific_report`) |
| `reports/analysis/hlc_mit_analysis.json` | JSON | 52 Ko | — | analyse spécifique `HLC_mit` | — | Analyse interne | `PASS` (référencé dans `scientific_report`) |

## 3. Mission 2

| Artefact | Format | Taille | Dimensions | Colonnes / contenu | Provenance / run | Validation |
|---|---|---:|---|---|---|---|
| `reports/kaggle/raw/p23_mission2_v6/output/mission2/mission2_analytic_table.parquet` | Parquet | 49,8 Mo | **140 000 × 44** | jointure `(batch_id,row)`, cibles, prédictions, features/erreurs | M3 GRU run `6a1a98273fd647479506680ffdc408e9` ; split interne 1–28 | `PASS` manifeste SHA `82ee3bff…`, `test_batches_accessed=false`, `causal_claim=false` |
| `reports/kaggle/raw/p23_mission2_m4_v001/mission2_analytic_table_m4.parquet` | Parquet | 49,8 Mo | — | table analytique M4 | M4 run `381c3194a2ab4888a0fabe1de1938e45` ; split interne 1–28 | `PASS` manifeste 42 fichiers, provenance vérifiée |
| `reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/` | CSV/JSON/MD/PNG | 31 fichiers (manifeste 30 fichiers + manifeste) | 140 000 lignes | analyses A–J, matrice features × erreurs, 6 figures | M3 v6, `internal_v001` | `PASS` 30/30 fichiers SHA vérifiés ; audit provenance `PASS_WITH_WARNINGS` (1 anomalie auto-référentielle historique documentée) |
| `reports/kaggle/raw/p23_mission2_m4_v001/` | CSV/JSON/MD/PNG | 43 fichiers (manifeste 42 + manifeste) | — | analyses A–J M4, 6 figures | M4, `internal_v001` | `PASS` (42/42 selon `mission2_final_report`) |
| `reports/mission2/mission2_report.json/.md` | JSON/MD | 33 Ko / 4 Ko | — | synthèse Mission 2 M3 | M3 v6 | `PASS` (sources hachées) |
| `reports/mission2/mission2_analytic_table_schema.json` | JSON | 5,4 Ko | 44 colonnes | schéma, hashes parquet/prédictions | M3 v6 | `PASS` |

## 4. Explicabilité

| Artefact | Format | Taille | Dimensions / contenu | Provenance | Validation |
|---|---|---|---:|---|---|---|
| `p29_explainability_v2/output/explainability/reports/attribution_summary.csv` | CSV | 224 Ko | 1 152 lignes × 15 colonnes | 3 modèles × 8 méthodes × 6 cibles × 8 échantillons agrégés ; `T_int_sum`, `U_sum`, `mean_abs`, etc. | Campagne p29 v2 (`device=cpu`, seed 42, sample_size 8) | `PASS` hash dans `report_hashes` (`3e9e2deb…`) ; résultats non causaux |
| `.../reports/campaign_report.json` | JSON | 126 Ko | 27 tentatives : 24 succès, **3 échecs `shap_deep`** | modèles M3/M4/M5, cibles, stabilité IG | p29 v2 | `PASS` archivé ; échecs documentés |
| `.../stores/**/*.npz` | NPZ | 1 248 fichiers (~300 o à ~? chacun) | `attribution` shape `(2, 240)` float32 | attributions par échantillon/cible/méthode | p29 v2 | `EXISTING_UNVERIFIED` (fichiers présents, pas de hash par fichier dans `report_hashes`) |
| `.../plots/*.png` | PNG | 21 figures | canaux temporels et distributions par modèle/cible | p29 v2 | `EXISTING_UNVERIFIED` (listés dans `artifacts`, pas hachés par figure) |
| `reports/explainability/p5_real_models_m3_m4_m5_v001/` | dossier | — | 27 tentatives : 15 succès, 12 échecs (p29 v1) | campagne p29 v1 | `PASS` archivé mais **partiel**, à séparer de p29 v2 |

## 5. Historiques d'entraînement et MLflow

- `training_history.csv` disponible pour M1–M5 (100, 95, 100, 100, 100 lignes) dans les dossiers de preuve ; **absent pour M0**.
- `mlflow.db` archivé par run dans `reports/kaggle/raw/p*/output/coenergy_runs/mlflow.db` ; requêtes en lecture seule (`mode=ro&immutable=1`) : M0 66 métriques finales step=0 ; M1–M5 métriques par époque (`step 0..100/95`), 105–108 clés.
- Aucune base MLflow n'a été modifiée.

## 6. Rapport historique à ne pas confondre avec le split interne

- `reports/m2_scientific_analysis/` contient une analyse historique de M2 sur **batches 29–34, 300 000 lignes** (15 figures, `audit_integrity.md` : 44/44 contrôles PASS). Ce n'est **pas** le split interne 1–28 et ce n'est **pas** le test indépendant.
- Toute réutilisation dans le notebook final doit porter un avertissement de protocole et ne pas être fusionnée avec les métriques internes M0–M5 sur 1–28.
