# Baseline expérimentale M0/M1 — référence gelée

> Référence : `baseline_v001`  
> Gelée le : **2026-12-13T21:34:01+00:00**  
> Batch canonique : **256**

## Runs de référence

| Rôle | Run ID | Nom | Statut | Métriques | Checkpoint |
|---|---|---|---:|---:|---|
| M0 | `1975f37cf7d9436094384bb64c8a1010` | S1_M0_MeanBaseline_seed42_v001 | FINISHED | 66 | non applicable (baseline sans paramètres) |
| M1 | `5d0dcf596daa48939b758095a3f1da72` | S1_M1_MLP_30features_seed42_v001 | FINISHED | 66 | `/home/stone/Bureau/DataCoEnergy/checkpoints/M1_MLP_seed42/5d0dcf596daa48939b758095a3f1da72/best_model.pt` |
| M1 historique | `ac2d5593d7b344c6a21a2081424ad625` | — | — | — | — |

## Hashs d'intégrité

| Élément | SHA-256 |
|---|---|
| Checkpoint M1 (`best_model.pt`) | `72537609564e4a6fa6707dedfa24363c25a326e593399eced90c581bae8d4876` |
| Normalisation `data/processed/normalization.json` | `62999c06f038fca41a352f2d1d146bde7200ded23407e754d050fdb1b8d9094a` |
| Dataset (`aggregate_sha256`) | `1a40d2e0ef7712f20db071b4b0314f0b7556f9ed532df2ecb927dc0f42518653` |

## Configuration canonique

```yaml
data:
  batch_size: 256
training:
  optimizer: AdamW
  lr: 0.001
  weight_decay: 0.0001
  epochs: 100
  patience: 10
  scheduler: ReduceLROnPlateau
loss:
  name: smooth_l1
  beta: 1.0
  weights: {HLC: 1.0, Hb: 1.0, CDT: 2.0}
```

## Environnement et lineage

- Python : `3.12.15`
- PyTorch : `2.6.0+cu124`
- MLflow : `3.18.1`
- Git commit : `6734a17c193d073d4e84c45d236acca3407e4333`
- Branche : `refactor/architecture-ml-platform`
- Arbre dirty : `True`
- SHA-256 du diff Git : `89319032e4c83176aefa521bff3c9fe32c2501d5e137175e70bc848ed1825515`

### Dépendances principales (environnement du run)

- `numpy` : `2.5.5`
- `pandas` : `3.1.2`
- `pyarrow` : `26.0.1`
- `scikit-learn` : `1.9.1`
- `torch` : `2.6.0+cu124`
- `mlflow` : `3.18.1`

### Lineage MLflow

| Rôle | Experiment ID | Artifact URI |
|---|---|---|
| M0 | `735640718809531063` | `file:///home/stone/Bureau/DataCoEnergy/mlruns/735640718809531063/1975f37cf7d9436094384bb64c8a1010/artifacts` |
| M1 | `640571743299727653` | `file:///home/stone/Bureau/DataCoEnergy/mlruns/640571743299727653/5d0dcf596daa48939b758095a3f1da72/artifacts` |

## Comparaison M1 — 48 métriques communes

| Métrique | Ancien M1 (`ac2d5593…`) | Nouveau M1 (`5d0dcf59…`) | Écart absolu |
|---|---:|---:|---:|
| `cv_rmse_HLC` | 16.40090564 | 16.40090564 | 0 |
| `mae_HLC` | 28.80671462 | 28.80671462 | 0 |
| `max_abs_error_HLC` | 149.5967407 | 149.5967407 | 0 |
| `nmbe_HLC` | 0.8926440839 | 0.8926440839 | 0 |
| `p90_abs_error_HLC` | 58.94915314 | 58.94915314 | 0 |
| `p95_abs_error_HLC` | 69.8345787 | 69.8345787 | 0 |
| `r2_HLC` | 0.3044632336 | 0.3044632336 | 0 |
| `rmse_HLC` | 35.86564665 | 35.86564665 | 0 |
| `cv_rmse_HLC_mit` | 24.84210566 | 24.84210566 | 0 |
| `mae_HLC_mit` | 21.42214297 | 21.42214297 | 0 |
| `max_abs_error_HLC_mit` | 100.8137207 | 100.8137207 | 0 |
| `nmbe_HLC_mit` | 1.486744959 | 1.486744959 | 0 |
| `p90_abs_error_HLC_mit` | 42.56064072 | 42.56064072 | 0 |
| `p95_abs_error_HLC_mit` | 50.17327232 | 50.17327232 | 0 |
| `r2_HLC_mit` | 0.06856099486 | 0.06856099486 | 0 |
| `rmse_HLC_mit` | 26.33078622 | 26.33078622 | 0 |
| `cv_rmse_HLC_ext` | 20.24731916 | 20.24731916 | 0 |
| `mae_HLC_ext` | 17.61303828 | 17.61303828 | 0 |
| `max_abs_error_HLC_ext` | 164.4512902 | 164.4512902 | 0 |
| `nmbe_HLC_ext` | 0.3338437055 | 0.3338437055 | 0 |
| `p90_abs_error_HLC_ext` | 38.90182266 | 38.90182266 | 0 |
| `p95_abs_error_HLC_ext` | 47.01360512 | 47.01360512 | 0 |
| `r2_HLC_ext` | 0.5283728674 | 0.5283728674 | 0 |
| `rmse_HLC_ext` | 22.81636411 | 22.81636411 | 0 |
| `cv_rmse_tau_b` | 19.4061662 | 19.4061662 | 0 |
| `mae_tau_b` | 21.35648566 | 21.35648566 | 0 |
| `max_abs_error_tau_b` | 193.1082153 | 193.1082153 | 0 |
| `nmbe_tau_b` | 0.7806366381 | 0.7806366381 | 0 |
| `p90_abs_error_tau_b` | 43.75464554 | 43.75464554 | 0 |
| `p95_abs_error_tau_b` | 54.49723053 | 54.49723053 | 0 |
| `r2_tau_b` | 0.3890694495 | 0.3890694495 | 0 |
| `rmse_tau_b` | 27.86127173 | 27.86127173 | 0 |
| `cv_rmse_tau_n` | 17.89446834 | 17.89446834 | 0 |
| `mae_tau_n` | 5.80320321 | 5.80320321 | 0 |
| `max_abs_error_tau_n` | 54.59018326 | 54.59018326 | 0 |
| `nmbe_tau_n` | 0.6240494186 | 0.6240494186 | 0 |
| `p90_abs_error_tau_n` | 11.95190964 | 11.95190964 | 0 |
| `p95_abs_error_tau_n` | 14.95029449 | 14.95029449 | 0 |
| `r2_tau_n` | 0.3665857407 | 0.3665857407 | 0 |
| `rmse_tau_n` | 7.586658118 | 7.586658118 | 0 |
| `cv_rmse_tau_inf` | 19.72829759 | 19.72829759 | 0 |
| `mae_tau_inf` | 19.67032689 | 19.67032689 | 0 |
| `max_abs_error_tau_inf` | 172.9637299 | 172.9637299 | 0 |
| `nmbe_tau_inf` | 0.776205647 | 0.776205647 | 0 |
| `p90_abs_error_tau_inf` | 40.28729858 | 40.28729858 | 0 |
| `p95_abs_error_tau_inf` | 50.20218849 | 50.20218849 | 0 |
| `r2_tau_inf` | 0.3921083035 | 0.3921083035 | 0 |
| `rmse_tau_inf` | 25.66223174 | 25.66223174 | 0 |

**Écart absolu maximal : 0**

## Confirmations

- [x] 66 métriques disponibles sur M1.
- [x] 48 métriques communes comparées entre l'ancien et le nouveau M1.
- [x] Aucun accès au test set pendant le gel (`test_used=false`).
- [x] Aucun accès aux batchs 35–40 (split train 1–28 / validation 29–34).
- [x] Aucun fichier `.pt` modifié.

> **Batch 64 conservé comme variante expérimentale pour les expériences post-M2.**
