# Mission 2 — modèle d’erreur et analyse de sollicitation

- Statut d’exécution : `EXECUTED_REAL_INTERNAL_SPLIT` (Kernel Kaggle `boulbebabouchelliga/coenergy-mission2-error-analysis-v1`, version 6, `COMPLETE`).
- Split : validation interne `internal_v001` (batches 1–28 uniquement), `test_batches_accessed=false`, `historical_29_34_used_for_selection=false`.
- Modèle analysé : **M3 GRU** (`configs/models/m3_gru.yaml`), run `6a1a98273fd647479506680ffdc408e9`, checkpoint sha256 `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8`.
- Source des prédictions : dataset `boulbebabouchelliga/coenergy-m3-v4-artifacts-v1`, fichier `validation_predictions.csv` sha256 `276ddfd95d49fb2402bef3ce6cf7e4174dbdca8c2d33c52ecb799d0a95450564` (le plan `mission2_report.json` le confirme).
- **Correction documentaire (2026-12-19)** : le README et `mission2_analytic_table_schema.json` indiquaient auparavant par erreur M4 (`381c3194…` / `0b228228…`) ; cette attribution était contredite par le chemin d’entrée, le sha256 des prédictions et le dataset M3 v4 réellement consommés. Les sorties Kaggle hachées (`mission2_report.json`/`.md`) n’ont pas été modifiées.
- Table analytique : `140000` lignes × `44` colonnes ; clé de jointure composite `['batch_id', 'row']` (aucun doublon : `0` ; valeurs manquantes : `0`).
- Origine des lignes : `validation_sequence` (mapping batch/offsets issu du manifeste) ; prédictions sources sha256 `276ddfd95d49fb2402bef3ce6cf7e4174dbdca8c2d33c52ecb799d0a95450564`.
- Cohérence physique max |HLC_pred − (HLC_mit_pred + HLC_ext_pred)| : `1.526000005469541e-05`.
- Analyses : descriptif par quantiles T_int/U, corrélations, erreurs par batch, puis modèles d’erreur séparés par batches (fit 1–22, éval 23–28) pour `abs_error` et `signed_residual` par cible (baseline moyenne, ridge, hist_gradient_boosting). Aucune conclusion causale (`causal_claim=false`).
- Fichiers : `mission2_report.md` (sha256 `36205a331a4374b37cabb8573f869cc5ed5c47cec2f256a3523fd7407ae92c67`), `mission2_report.json` (sha256 `7157bc9caca33f06efaac415e0f92336956de08b2286d499ddf995a51b6e77ee`), `mission2_analytic_table_schema.json`.
- Table complète et échantillon : `reports/kaggle/raw/p23_mission2_v6/output/mission2/mission2_analytic_table.parquet` (sha256 `82ee3bffd49c9e5256f7b9d3d4d1d4ff49c276f2ede657e36f384dac9b9a7926`) et `mission2_analytic_table_sample.csv` (preuve Kaggle brute, non dupliquée ici).
- Limites : split interne seulement, pas de généralisation au test ; corrélations descriptives ; DuckDB non requis (140 000 lignes × 18 caractéristiques traitées avec pandas/NumPy/scikit-learn).
