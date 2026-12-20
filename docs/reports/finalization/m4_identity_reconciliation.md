# Réconciliation de l'identité historique du candidat M4

- **Date** : 2026-12-20 (mission de réconciliation en lecture seule)
- **Run audité** : `381c3194a2ab4888a0fabe1de1938e45` (`M4_CNNGru`, seed 42, epoch 95)
- **Portée** : **aucun `Batchs/` ni batch 35–40 listé, lu, haché, staté ou consulté** ; aucun entraînement, recalibrage, remplacement de checkpoint ou de candidat ; aucun artefact/résultat/manifeste historique modifié.
- **Conclusion d'identité** : **`M4_IDENTITY_CONFIRMED_WITH_WARNINGS`**
- **Synthèse finale de la mission** : **`WARNING`**
- **Statut release** : **`BLOCKED`** — autorisation **`NOT_GRANTED`** — intégration **`REPORT_INTEGRATION_BLOCKED`**
- **Statut des contrôles** : `55/55` `PASS`, `0` échec(s)
- **Livrable machine** : `docs/reports/finalization/m4_identity_reconciliation.json`
- **Proposition de manifeste corrigé (NON ACTIVÉE)** : `configs/releases/coenergy_m4_release_v002_proposed.json` — SHA-256 `a55bf639fa59ad6242e53716f5ce9f9264bf94fb3508eb0f8088d38a53a86923`
- **Manifeste historique préservé** : `configs/releases/coenergy_m4_release_v001.json` — SHA-256 `337d276217a18f9d399f0b8e3dcf54292a295a6cafe4d086b4febe23aa051894` (inchangé)

## 1. Réponse courte

L'identité historique du candidat M4 est **confirmée avec avertissements** : le run `381c3194...` est bien un **CNN1D–GRU séquentiel mono-flux** sur séries brutes `(B, 2, 240)` layout `NCT`, avec normalisation train-only, checkpoint strictement compatible (19 557 paramètres), sorties canoniques `["HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"]`, `HLC_mit = Hb[:, 0]`, `HLC_ext = Hb[:, 1]` et `HLC = Hb[:, 0] + Hb[:, 1]`.

Deux avertissements empêchent une confirmation sans réserve et un `PASS` :
1. la provenance Git n'est pas prouvée cryptographiquement (`git_available=false`, `source_tree_clean=false`, `git_dirty=unknown`) ;
2. la description initiale du protocole de release (`features_30_v002`, dimension 30, sorties `HLC/Hb_ext/Hb_mit/...`) est une **erreur de libellé documentaire** par rapport à l'artefact réel (séries brutes `(2, 240)`, sorties `HLC/HLC_mit/HLC_ext/...`, avec divergence de nommage **et** d'ordre `ext/mit`). Cet écart n'est pas un simple alias ; il est tracé et corrigé uniquement dans une proposition de manifeste **non activée**.

## 2. Schéma d'architecture réel

```text
Input (B, 2, 240)  [canal 0 = T_int, canal 1 = U ; layout NCT ; normalisation train-only]
  -> Conv1d(2, 32, kernel=5, padding=2) + BatchNorm1d(32) + ReLU   (pooling=1, aucun pooling global)
  -> sortie CNN (B, 32, 240)
  -> transposition (B, 32, 240) -> (B, 240, 32)
  -> GRU(input=32, hidden=64, num_layers=1, batch_first=True)
  -> dropout Identity (dropout=0.0)
  -> dernier état caché (B, 64)
  -> hb_head Linear(64 -> 2) + softplus + clamp_min(SOFTPLUS_FLOOR)  => Hb (B, 2)
  -> cdt_head Linear(64 -> 3) + softplus + clamp_min(SOFTPLUS_FLOOR) => CDT (B, 3)
  -> HLC = Hb[:, 0] + Hb[:, 1] = HLC_mit + HLC_ext                    (B, 1)
```

- Mono-flux séquentiel : **aucune branche parallèle, aucune fusion multimodale**.
- Le CNN ne consomme **pas** `features_30_v002` ; un tenseur `(N, 30)` est rejeté (`ValueError`).
- Le GRU consomme la sortie CNN transposée `(B, 240, 32)`, pas directement les séries brutes.
- Paramètres : **19 557** ; préfixes `state_dict` : `cdt_head, encoder, gru, hb_head`.

## 3. Matrice de preuves code / checkpoint / MLflow / artefacts / tests

| Dimension | Fait vérifié | Code | Checkpoint | MLflow | Artefacts | Tests | Statut |
|---|---|---|---|---|---|---|---|
| Architecture mono-flux CNN1D→GRU | Conv1d(2→32,k=5,p=2)+BN+ReLU, pooling=1, transpose, GRU(32→64), têtes Hb(2)/CDT(3) | `cnn_gru.py`, `m4_cnn_gru.yaml` | `model_config` = classe = config ; shapes `(32,2,5)`, `(192,32)`, `(192,64)`, `(2,64)`, `(3,64)` ; 19 557 paramètres | `architecture_config` identique ; modèle loggé lié au run | `config.yaml`, `model_summary.txt` | `test_cnn_gru_model.py` | `PASS` |
| Entrées séries brutes, pas `features_30_v002` | `T_int/U` canal 0/1, forme `(B,2,240)`, normalisation train-only batches 1–28 | `schema.py`, `series_dataset.py`, `cnn_gru.py` | `(N,30)` rejeté ; normalizer checkpoint = `normalization.json` | `input_layout=NCT`, `normalization_fit_on=train_only`, hashes | `normalization.json` SHA `729465ef...`, hash `db16ab5c...` | `test_schema.py`, `test_series_dataset.py` | `PASS` |
| Ordre canonique et mapping des sorties | `HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf` ; `Hb[:,0]=HLC_mit`, `Hb[:,1]=HLC_ext`, `CDT[:,0..2]` | `schema.py` (`HB_LABELS`, `OUTPUT_SLICES`), `series_dataset.py`, `loop.py`, `cnn_gru.py` | têtes 2/3 ; identité HLC `0.0` synthétique, `1.526e-05` archivé | clés `val_mae_HLC_mit`, `val_mae_HLC_ext`, ... ; aucun alias `Hb_*` | `validation_predictions.csv` en-tête canonique ; `evaluation_summary.json` ordre canonique | `test_schema.py`, `test_series_dataset.py`, `test_training_loop.py`, `test_cnn_gru_model.py` | `PASS` |
| Compatibilité checkpoint stricte | `model_config` == `architecture_config()` == `config.yaml` ; chargement strict sans clé manquante/inattendue ; hash inchangé | `cnn_gru.py`, `checkpoint.py` | `best_model.pt` SHA `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` avant/après | `checkpoint_sha256`, `n_parameters=19557`, architecture identique | `artifact_manifest.json` confirme SHA checkpoint | `test_cnn_gru_model.py`, `test_series_experiment.py` | `PASS` |
| Convergence MLflow / artefacts | Run `FINISHED`, 1 modèle loggé, métriques internes et hash identiques | `tracking.py`, `train_series.py` | artefact MLflow `best_model.pt` même SHA | run `381c3194a2ab4888a0fabe1de1938e45`, `best_epoch=95`, `best_val_loss=0.7505161259446825` | prédictions SHA `72c73add27e020b9c03070ccc4f361b5b204b90f5034cb051f6aa6bdb65ff37b` ; recalcul métriques écart `1.5063505998114124e-12` | `test_tracking_sqlite.py`, `test_release_m4.py` | `PASS` |
| Provenance | commit `5c13eaaa...` déclaré via snapshot manifest | `lineage.py` | métadonnées limitées au checkpoint | `git_available=false`, `source_tree_clean=false`, `git_dirty=unknown` | `lineage.json` : `provenance_source=snapshot_manifest` | — | `WARNING` |

### Preuves MLflow complémentaires

- Base lue en mode SQLite strictement lecture seule : `reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/mlflow.db` (`mode=ro`).
- Run `381c3194a2ab4888a0fabe1de1938e45` : statut `FINISHED`, nom `M4_CNNGru_internal_v001_seed42`, `63` paramètres, `46` tags, `108` métriques `latest_metrics`.
- Modèle loggé : `m-bf07d4d865d9499585f1d16c7c539285` (`model`), lié au run via `inputs` `RUN_OUTPUT -> MODEL_OUTPUT`, `63` paramètres loggés incluant `architecture_config`, `n_parameters=19557`, `input_layout=NCT`, `test_used=false`.
- Artefacts MLflow : `checkpoint/best_model.pt` SHA `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` et `reports/validation_predictions.csv` SHA `72c73add27e020b9c03070ccc4f361b5b204b90f5034cb051f6aa6bdb65ff37b` identiques aux artefacts archivés.
- Aucune occurrence de `Hb_ext`/`Hb_mit` dans les paramètres, tags, métriques MLflow ni dans les artefacts contractuels.

## 4. Rapport de compatibilité checkpoint

- **Statut** : **`COMPATIBLE_STRICT`** (`PASS`).
- Architecture classe == `model_config` checkpoint == `architecture` de `config.yaml` : `True`.
- `requested_kwargs` égaux à la configuration checkpoint : `True`.
- `load_state_dict(..., strict=True)` : clés manquantes `[]`, clés inattendues `[]`.
- Paramètres : **19557** ; préfixes `cdt_head, encoder, gru, hb_head`.
- Formes synthétiques `(4,2,240)` : CNN `[4, 32, 240]` → transposé `[4, 240, 32]` → GRU `[4, 240, 64]` → représentation `[4, 64]` → `HLC [4, 1]`, `Hb [4, 2]`, `CDT [4, 3]`.
- Déterminisme `eval()` : `True` ; positivité et finitude : `True` ; identité HLC max abs synthétique : `0.0`.
- SHA-256 checkpoint avant/après : `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` / `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` — inchangé : `True`.
- Rejet d'une entrée tabulaire `(N,30)` : `True` ; aucune trace de `features_30` dans `config.yaml` ni dans la configuration du checkpoint.

## 5. Rapport de vérification de l'ordre des sorties

| Rang | Cible canonique | Source modèle | Mapping |
|---:|---|---|---|
| 1 | `HLC` | `HLC` | `Hb[:,0] + Hb[:,1]` |
| 2 | `HLC_mit` | `Hb` | indice `0` |
| 3 | `HLC_ext` | `Hb` | indice `1` |
| 4 | `tau_b` | `CDT` | indice `0` |
| 5 | `tau_n` | `CDT` | indice `1` |
| 6 | `tau_inf` | `CDT` | indice `2` |

- Schéma : `HB_LABELS = ["HLC_mit", "HLC_ext"]`, `IDX_HLC_MIT = 0`, `IDX_HLC_EXT = 1`, `OUTPUT_SLICES` et `TARGET_LABELS` cohérents.
- Dataset et boucle : `extract_batch_arrays` mappe `hb[:,0]` vers `HLC_mit` et `hb[:,1]` vers `HLC_ext` ; la perte empile `[HLC_mit, HLC_ext]` ; `_target_output` passe par `OUTPUT_SLICES`.
- Checkpoint et modèle : `hb_head` `(2,64)`, `cdt_head` `(3,64)`, `HLC = hb.sum(dim=1)` ; identité HLC archivée interne `2.2889000035775098e-05` (vérité) / `1.52587890625e-05` (prédiction).
- Artefacts : en-tête `validation_predictions.csv` canonique ; `evaluation_summary.json` ordonné `['HLC', 'HLC_mit', 'HLC_ext', 'tau_b', 'tau_n', 'tau_inf']` ; métriques recalculées identiques (écart max `1.5063505998114124e-12`).
- MLflow : métriques par cible canoniques ; aucun alias `Hb_ext`/`Hb_mit`.
- **Divergence de protocole** : le prompt historique utilise `HLC/Hb_ext/Hb_mit/...` ; le contrat réel utilise `HLC/HLC_mit/HLC_ext/...`. Il s'agit d'une divergence de **nommage et d'ordre** (`ext`/`mit` inversés), pas d'un simple alias. L'inventaire code/config montre que `Hb_ext`/`Hb_mit` n'apparaissent que dans la définition du prompt à auditer (`release_m4.PROMPT_CANDIDATE_DEFINITION`) et un commentaire de vérification ; le contrat exécutable, les artefacts et MLflow n'utilisent que `HLC_mit` puis `HLC_ext`.
- **Conclusion ordre des sorties** : **`PASS_WITH_WARNINGS`** — ordre exécutable démontré sans ambiguïté ; divergence documentaire du libellé de protocole conservée et corrigée uniquement dans la proposition non activée.

## 6. Proposition de manifeste corrigé (non activée)

- Nouveau fichier : `configs/releases/coenergy_m4_release_v002_proposed.json` — SHA-256 `a55bf639fa59ad6242e53716f5ce9f9264bf94fb3508eb0f8088d38a53a86923`.
- Statut : **`PROPOSED_NOT_ACTIVATED`** ; `activation_performed=false`, `activation_requires_human_approval=true`.
- Il reprend les artefacts, hashes recalculés, architecture, contrat d'entrée séries brutes, ordre canonique des six sorties et normalisation train-only ; il documente l'écart historique de libellé sans le masquer et conserve le statut `BLOCKED`.
- Le manifeste historique `configs/releases/coenergy_m4_release_v001.json` reste **intact** (SHA `337d276217a18f9d399f0b8e3dcf54292a295a6cafe4d086b4febe23aa051894`), avec ses conflits historiques. Aucune activation ni substitution silencieuse.

## 7. Réévaluation G05 et cohérence des gates

- **G05** : `FAIL` → **`PASS_WITH_WARNINGS`** (identité confirmée avec avertissements ; proposition corrigée non activée ; provenance Git limitée).
- **G07** : **`FAIL`** inchangé — `P14_ACCESS_IMPLEMENTED=false`, garde en refus total, aucun mécanisme de déverrouillage modifié.
- **G10** : **`BLOCKED`** inchangé — autorisation conditionnelle non déclenchée (`NOT_GRANTED`).
- **G15** : **`NOT_EXECUTED`** inchangé — aucun accès 35–40, aucune métrique finale.
- **Release** : **`BLOCKED`** ; intégration : **`REPORT_INTEGRATION_BLOCKED`** ; aucune métrique finale produite ou simulée.

## 8. Faits vérifiés, hypothèses et éléments non vérifiables

**Faits vérifiés** :
- M4 est un flux séquentiel unique CNN1D -> transposition -> GRU -> têtes Hb/CDT, sans branches parallèles ni fusion multimodale.
- Le CNN consomme les séries brutes T_int/U de forme (B,2,240) layout NCT, pas features_30_v002 ; le GRU consomme la sortie CNN transposée (B,240,32).
- Le checkpoint est strictement compatible avec ThermalCNNGru : 19 557 paramètres, clés strictes sans manquante/inattendue, hash inchangé.
- L'ordre canonique est HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf ; HLC_mit=Hb[:,0], HLC_ext=Hb[:,1], CDT[:,0..2]=tau_b/tau_n/tau_inf.
- HLC = Hb[:,0] + Hb[:,1] ; identité vérifiée à 0.0 synthétique et 1.52587890625e-05 W/K archivé interne ; sorties positives et finies.
- Le run MLflow 381c... et son modèle loggé concordent avec les configurations, hashes et métriques des artefacts archivés.
- Le manifeste historique v001 est intact (SHA 337d2762...) ; une proposition v002 non activée est produite avec hashes recalculés.

**Hypothèses** :
- Kim et al. (2023) constitue une justification méthodologique générale de l'enchaînement CNN1D-GRU, pas une preuve de reproduction exacte.
- La description initiale du protocole de release (features_30_v002, sorties Hb_ext avant Hb_mit) est une erreur documentaire réfutée par les artefacts historiques.

**Non vérifiable à partir des artefacts disponibles** :
- L'état exact du code source au moment de l'entraînement n'est pas archivé cryptographiquement (git_available=false, source_tree_clean=false, git_dirty=unknown).
- Le checkpoint seul ne contient pas de noms textuels de colonnes ; l'ordre est établi par le contrat exécutable et les artefacts de prédiction cohérents.
- Aucune reproduction d'entraînement ni évaluation sur les batches 35–40 n'est possible/autorisée dans cette mission.

## 9. Avertissements et interdits respectés

- Provenance Git non cryptographiquement vérifiable : git_available=false, source_tree_clean=false, git_dirty=unknown, provenance_source=snapshot_manifest.
- Écart de libellé du protocole historique : features_30_v002/dim 30 et HLC/Hb_ext/Hb_mit/... vs séries brutes (2,240) et HLC/HLC_mit/HLC_ext/... ; divergence de nommage et d'ordre, pas simple alias.
- Le manifeste corrigé proposé n'est pas activé ; le manifeste historique v001 demeure inchangé avec ses conflits historiques.
- Le checkpoint seul ne porte pas de noms textuels de colonnes ; l'ordre est établi par le contrat exécutable et les artefacts cohérents.

- Aucun batch `Batchs/` ni 35–40 listé, lu, haché ou staté.
- Aucun entraînement, fine-tuning, recalibrage, nouveau seed, GPU, Optuna, `uv sync`, `uv lock`, `pip install` lors de cet audit initial (mise à jour ultérieure du 2026-12-20 : stack Jupyter du groupe `notebook` uniquement, verrou de protocole inchangé).
- Aucun artefact/résultat/manifeste historique modifié ; G07/P14 non modifiés ; release finale non lancée ; aucun commit, push ou staging.
