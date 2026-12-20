# Rapport d'environnement Kaggle — Phase C

- **Date** : 2026-12-20
- **Statut** : `PASS_WITH_WARNINGS` pour la préparation locale ; **exécution Kaggle réelle `NOT_EXECUTED`** (aucun notebook poussé, aucune publication de dataset).

## 1. Environnement local de préparation (vérifié)

| Composant | Valeur |
|---|---|
| Python | `3.12.15` |
| PyTorch | `2.6.0+cu124` ; CUDA `12.4` ; `torch.cuda.is_available() = True` |
| GPU local | NVIDIA GeForce RTX 3050 6GB Laptop GPU (détecté, non utilisé pour la campagne finale) |
| CPU / RAM | 16 threads ; RAM totale ~7,47 GiB |
| NumPy / pandas / PyArrow | `1.26.4` / `3.0.6` / `18.1.0` |
| scikit-learn / matplotlib / seaborn | `1.9.1` / `3.11.2` / `0.13.2` |
| MLflow / Captum / SHAP / Optuna | `3.18.1` / `0.8.0` / `0.47.0` / `4.2.0` |
| Jupyter | `ipykernel 7.4.0`, `nbclient 0.11.0`, `nbconvert 7.18.0`, `nbformat 5.11.1`, `jupyter-client 8.10.0`, `jupyter-core 5.9.1` |
| uv | `uv lock --check` : `Resolved 177 packages` |
| Kaggle CLI | binaire présent localement ; **aucun jeton lu, affiché ou utilisé** ; aucun réseau Kaggle contacté |

## 2. Profil d'exécution Kaggle

Profil validé en lecture : `configs/execution/kaggle_v001.yaml` (`schema_version=coenergy_execution_profile_v1`, `environment=kaggle`, `check_only_no_parameter_change=true`).

- Chemins Kaggle centralisés : dataset développement privé `boulbebabouchelliga/coenergy-development` (train 1–28, validation 29–34, manifests), sorties `/kaggle/working/coenergy_runs/...`, MLflow SQLite et artefacts dans `/kaggle/working`.
- `require_cuda=false`, `min_ram_gb=4.0` ; contrôle ressources local `PASS` (RAM totale > 4 GiB ; CUDA disponible).
- Aucun hyperparamètre, seed, split, normalisation ou architecture n'est modifié par le profil (`parameters_modified=false`).
- Détection d'environnement prévue dans le notebook final : racine code locale ou bundle `/kaggle/input/.../coenergy_code`, avec variable d'override `COENERGY_CODE_ROOT` ; la présence de `/kaggle/working` distingue l'environnement Kaggle.

## 3. Environnements archivés de référence (rappel Phase A)

- M0/M1 : archives Kaggle CPU (`Python 3.13.18`, `torch 2.11.0+cpu`, `cuda_available=false`) ; libellé historique `local_cpu` à ne pas confondre avec un GPU.
- M2–M5 : Kaggle GPU Tesla T4 15,6 Go, Python `3.12.3`, `torch 2.6.0+cu124`, CUDA `12.4`.
- p29 v2 explicabilité : `device=cpu`.

## 4. Dépendances optionnelles et compatibilité

- Le notebook importe les modules cœur (`coenergy.config`, `coenergy.data.schema`, `coenergy.features.schema`, `coenergy.models.*`, `coenergy.execution`, `coenergy.utils.environment`, `coenergy.kaggle_integration`) ; il n'exige pas Captum/SHAP pour s'exécuter car il réutilise les **archives** p29 v2 (figures et JSON catalogués) sans relancer de campagne.
- `captum`, `shap`, `optuna` sont présents localement via les extras ; leur absence sur Kaggle ne bloque pas le notebook final (aucun appel de campagne), mais ils restent nécessaires pour toute ré-exécution future d'explicabilité/tuning.
- Les imports critiques sont validés par l'exécution locale du notebook avec kernel `ipykernel` (21/21 cellules, 0 erreur) et par `pytest tests/test_kaggle_integration.py` (`7 passed`).

## 5. Limites

- **Aucune exécution Kaggle réelle** n'a été effectuée ; aucune publication de dataset Kaggle n'a eu lieu.
- Le bundle a été testé dans un isolat local avec `COENERGY_CODE_ROOT` pointant le bundle (21/21 cellules, 0 erreur), ce qui ne remplace pas une validation sur un runner Kaggle distant.
- Les sorties `/kaggle/working` sont éphémères ; prévoir export/synchronisation des résultats et ne jamais attacher `coenergy-final-test` avant gates officielles.
