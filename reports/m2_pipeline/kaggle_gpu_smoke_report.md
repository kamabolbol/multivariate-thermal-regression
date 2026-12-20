# Rapport smoke test GPU Kaggle M2 CNN1D — 2026-12-16

> Branche : `experiment/m2-cnn1d-kaggle`
> Commit de référence du code : `ab14dcc51427ed6374972b1a311636c158f40479`
> `baseline-reference` : `d0f3fb6cabe35bad307fb0b6aa94ebb1604b8653`
> Dataset de développement : `boulbebabouchelliga/coenergy-development`
> Dataset de test final : **non attaché, non parcouru, UNTOUCHED**

## 0. Décision

**`SMOKE_TEST_PASSED`** — le smoke test GPU a été exécuté sur deux Tesla T4
réellement allouées, avec vérification indépendante des artefacts passée
(`VERIFY_RETURNCODE 0`).

Conséquences :

- les contrôles GPU essentiels (forward/backward CUDA, gradients finis, VRAM,
  checkpoints, artefacts MLflow, normalizer sauvegardé/rechargé) sont **validés** ;
- le **budget GPU** est mesuré séparément par un epoch représentatif sur les
  28 batches train complets (Phase C), pas extrapolé depuis ce smoke test ;
- le **budget GPU** est validé (`0,884 h` avec 20 % de marge, quota restant
  `29,74 h`) ;
- l'**entraînement complet reste non lancé** tant que la Phase D n'est pas
  explicitement autorisée ;
- le **test final 35–40 reste UNTOUCHED** et n'a jamais été attaché ;
- les métriques du smoke ne constituent **pas** une évaluation scientifique :
  une seule epoch, 64 lignes par batch (384 lignes de validation).

## 1. Statuts

| Élément | Statut | Preuve / limite |
|---|---|---|
| Pipeline M2 au commit `ab14dcc` | **IMPLEMENTED / TESTED** localement | 336 tests locaux passés ; aucun code d'entraînement modifié pendant la mission |
| Code disponible sur Kaggle au commit exact | **VALIDATED** | dataset privé `boulbebabouchelliga/coenergy-code-ab14dcc` ; `git rev-parse HEAD` = `ab14dcc…`, `git status` vide, `git diff` vide |
| Branche / commit / propreté locaux | **VALIDATED** | `experiment/m2-cnn1d-kaggle`, HEAD `ab14dcc`, arbre propre hors ce rapport |
| Dataset développement | **VALIDATED** (listing + dimensions) | 28 batches train `1..28`, 6 validation `29..34` |
| Absence de dataset final | **VALIDATED** | `FINAL_PRESENT False` à chaque exécution ; aucun accès |
| GPU Kaggle | **VALIDATED** | `nvidia-smi` opérationnel, 2 × `Tesla T4`, `device_count == 2`, `torch 2.6.0+cu124`, CUDA `12.4` |
| `uv sync --frozen` | **VALIDATED** | 123 paquets vérifiés, Python 3.12 + `torch 2.6.0+cu124` (PyTorch CPU préinstallé non utilisé) |
| Smoke test GPU Phase B | **EXECUTED / PASSED** | code retour 0, vérification indépendante 0 |
| Budget Phase C | **VALIDATED** | `T_epoch = 87,01 s` sur 1,4 M lignes ; `0,884 h` avec marge de 20 % |
| Entraînement complet Phase D | **NOT_EXECUTED** | budget validé, autorisation explicite en attente |
| Artefacts checkpoints / archive | **PRODUITS (smoke uniquement)** | `best_model.pt`, `last_model.pt`, normalizer JSON, 13 artefacts de run |
| Analyse scientifique M2 | **NOT_EXECUTED** | aucune conclusion de performance tirée du smoke |
| Test final `coenergy-final-test` | **UNTOUCHED** | jamais attaché, jamais listé, jamais ouvert |

## 2. Accès au code privé au commit `ab14dcc`

Le dépôt GitHub est privé. Aucun token n'a été placé dans un notebook, un
fichier Git ou une commande commitée. La solution retenue est un **dataset
Kaggle privé de code** :

| Élément | Valeur |
|---|---|
| Dataset | `boulbebabouchelliga/coenergy-code-ab14dcc` (privé) |
| Contenu | snapshot Git du dépôt (`git clone --depth 1` de la branche), `.git` inclus |
| Taille | 5,2 Mo (archive), aucun fichier `.pt`/`.pth`/`.ckpt`/`.bin` |
| Contrôles | `pyproject.toml`, `uv.lock`, `configs/models/m2_cnn1d.yaml`, `scripts/train_cnn1d.py`, `src/coenergy/training/cnn_experiment.py` présents ; aucun token/secret |
| Montage runtime | `/kaggle/input/datasets/boulbebabouchelliga/coenergy-code-ab14dcc/coenergy` |

Dans chaque kernel, le code est copié dans `/tmp/coenergy`, puis :

```text
GIT experiment/m2-cnn1d-kaggle ab14dcc51427ed6374972b1a311636c158f40479 DIRTY False
```

Le mode des fichiers n'étant pas conservé par l'archive Kaggle, le notebook
exécute `git config core.fileMode false` **dans la copie de travail** avant de
vérifier `git status --porcelain` vide et `git diff --quiet` (aucune
modification de contenu).

## 3. Phase A — Environnement Kaggle

### 3.1 Historique GPU

Les premiers kernels de contrôle (probe versions 1–3, kernel script versions
1–2) ont démarré sur des conteneurs **sans GPU** (`torch 2.11.0+cpu`,
`device_count == 0`, pas de `nvidia-smi`) malgré `enable_gpu=true` et
`machine_shape=NvidiaTeslaT4`. Le quota était alors intact
(`GPU used=0.00h / 30.00h`).

Après vérification du compte Kaggle, les exécutions suivantes ont bien reçu un
GPU. État observé (conteneur, pas seulement métadonnées) :

```text
GPU_PROBE {"torch": "2.6.0+cu124", "cuda": true, "cuda_version": "12.4",
           "device_count": 2, "devices": ["Tesla T4", "Tesla T4"]}
```

`nvidia-smi` affiche deux `Tesla T4` de 15 360 MiB, 0 MiB utilisés au départ.
`uv sync --frozen` a installé/vérifié 123 paquets en Python 3.12 : le PyTorch
CPU préinstallé du conteneur (`3.13`) n'est **pas** celui utilisé par
l'entraînement.

### 3.2 Dataset

Montage réel :

```text
/kaggle/input/datasets/boulbebabouchelliga/coenergy-development
```

(layout `train/` + `validation/`, et non `/kaggle/input/coenergy-development`).

| Partition | Fichiers | Contrôle |
|---|---|---|
| `train/` | `batch_1.pt` … `batch_28.pt` (28) | **OK** |
| `validation/` | `batch_29.pt` … `batch_34.pt` (6) | **OK** |
| `coenergy-final-test` | absent | `FINAL_PRESENT False` |

Les batches 35–40 n'ont jamais été listés, ouverts, désérialisés ni utilisés.
Les dimensions lues pendant le run (`n_rows = 384` en validation smoke, 64
lignes/batch) confirment que seuls 29–34 sont consommés en validation.

### 3.3 Support multi-GPU du script

Inspection du code au commit `ab14dcc` :

- `seed_everything` retourne un unique `torch.device("cuda")` (`cuda:0`) ;
- aucun `DataParallel`, DDP, `torchrun` ni répartition de batch ;
- `training.device` ne désigne qu'un périphérique.

**Conclusion** : deux T4 sont visibles, mais **un seul GPU est utilisé**. Aucun
chiffre de ce rapport ne doit être présenté comme du multi-GPU.

## 4. Phase B — Smoke test GPU

### 4.1 Commande exécutée

```text
uv run python scripts/train_cnn1d.py \
  --data-dir /kaggle/input/datasets/boulbebabouchelliga/coenergy-development \
  --smoke-test --device cuda --batch-size 128 --max-rows-per-batch 64 \
  --output-dir /kaggle/working/checkpoints_smoke \
  --normalization-path /kaggle/working/checkpoints_smoke/series_normalization.json \
  --run-name S2_M2_CNN1D_smoke_kaggle
```

Kernel privé : `boulbebabouchelliga/m2-cnn1d-smoke`, version 5 (COMPLETE),
datasets attachés : `coenergy-code-ab14dcc` + `coenergy-development`.

### 4.2 Résultats bruts

| Mesure | Valeur |
|---|---|
| Code retour | `0` |
| Run ID | `46d2157f047f4c73b5d90527dc027e22` |
| Epoch exécutée | 1 (`train=1.71979`, `val=1.68991`, `grad=0.130`) |
| `mean_epoch_seconds` | `9.36 s` (64 lignes/batch) |
| Durée commande (wall) | `70.34 s` (dont init dataset, normalizer, MLflow, artefacts) |
| RAM pic (max RSS) | `1 720,6 MiB` |
| VRAM pic | `1 061 MiB` (échantillonnage `nvidia-smi` 1 s, 140 points) |
| Normalizer | `fitted_train_only` puis `loaded:/kaggle/working/checkpoints_smoke/series_normalization.json` |
| Normalizer hash | `ca2798fc031b9e65b5636a0f1e99b89f5ff114cd8579340666503f82f0e102a6` |
| Checkpoint `best_model.pt` SHA-256 | `8b90edc5a7aaa3e14bf565c38b3dae01c82d7ede437580f77de48a6f393d95c8` |
| `last_model.pt` SHA-256 | `fc57096ab6367973284554f540fd5a9849c36be5491cdb0202eb9a2b0131a6d7` |
| Positivité des 6 sorties | `100 %` |
| Résidu HLC max / MAE | `7.629e-06` / `3.835e-06` (tolérance `1e-3`) |
| Cohérence HLC | `ok = True`, violation rate `0.0` |
| NaN | aucun (`nan_metrics = []`) |
| `test_used` | `False` |
| Device | `cuda` |

Artefacts produits dans le répertoire de run :

```text
best_model.pt, config.yaml, environment.json, evaluation_summary.json,
last_model.pt, lineage.json, metrics.json, model_summary.txt, normalization.json,
training_curves.png, training_history.csv, validation_predictions.csv,
validation_residuals.csv
```

### 4.3 Contrôles de la vérification indépendante

Script séparé (non réutilisé du pipeline), exécuté après l'entraînement,
code retour `0` :

| Contrôle | Résultat |
|---|---|
| Manifeste Git relu depuis `config.yaml` (`git_commit`) | `ab14dcc…` — OK |
| `git_dirty` | `False` — OK |
| `smoke_test` | `true` — OK |
| `test_batches_used` (config + data) | `False` — OK |
| Split `train_batch_ids` / `val_batch_ids` | `1..28` / `29..34` — OK |
| `max_rows_per_batch` | `64` — OK |
| Device dans la config | `cuda…` — OK |
| Hash du normalizer recalculé | identique au stocké — OK |
| Rechargement du normalizer | `loaded:<path>` — OK |
| `metadata.fit_on` | `train_only` — OK |
| `metadata.batch_ids` | `1..28` — OK |
| Nombre de métriques (`metrics.json`) | `74` (66 physiques + 8 M2) — OK |
| Métriques non finies | aucune — OK |
| Positivité (`pct_positive_*`) | 100 % pour les 6 cibles — OK |
| Résidu HLC `max_abs` | `< 1e-3` — OK |
| SHA-256 `best_model.pt` / `last_model.pt` | conformes à `evaluation_summary.json` — OK |
| `evaluation_ok`, `hlc_consistency.ok` | `True` — OK |

### 4.4 Incidents techniques rencontrés et corrigés (hors code d'entraînement)

| Incident | Cause | Correctif |
|---|---|---|
| `git status` non vide dans la copie Kaggle | bits exécutables non conservés par l'archive | `git config core.fileMode false` sur la copie de travail ; contenu inchangé, `git diff` vide |
| Erreur au démarrage de la commande | backend matplotlib forcé par Kaggle (`inline`) absent du venv | `MPLBACKEND=Agg` |
| Vérification indépendante en échec (`AssertionError`) | **bug du vérificateur** : test de la sous-chaîne `git_dirty: false` alors que le pipeline écrit la chaîne `'False'` (`cnn_experiment.py:398`) | parsing YAML + comparaison de valeur ; contrôles renforcés |

Aucun de ces incidents ne provient du pipeline M2 ; aucun fichier de
`src/`, `scripts/` ou `configs/` n'a été modifié.

### 4.5 Lecture scientifique — limites explicites

Les R² du smoke (`HLC ≈ 0.0006`, `HLC_mit ≈ -0.001`, `HLC_ext ≈ -0.004`,
`tau_b ≈ 0.005`, `tau_n ≈ -0.007`, `tau_inf ≈ 0.004`) correspondent à **une
seule epoch sur 64 lignes par batch**. Ils ne mesurent pas la qualité du
modèle, ne comparent rien à M0/M1 et ne doivent pas être cités comme résultats
M2. Les `100 %` de positivité et la cohérence HLC à `7.6e-06` sont des
propriétés de construction (softplus + reconstruction `HLC = HLC_mit + HLC_ext`),
pas des performances.

Le temps d'epoch smoke (`9,36 s`) **n'est pas** une base d'estimation du budget :
il porte sur 64 lignes/batch au lieu du train complet. Le budget est mesuré par
la Phase C.

## 5. Phase C — Budget GPU

**EXECUTED / BUDGET OK.** Kernel privé
`boulbebabouchelliga/m2-cnn1d-budget-probe` (version 1, COMPLETE), même
snapshot de code (`ab14dcc`) et même dataset que le smoke.

Méthode : un **epoch représentatif** exécuté sur le train complet
(`--epochs 1`, sans plafond de lignes, `batch_size = 128` de la config
canonique), précédé de la mesure du fit normalizer train-only sur toutes les
lignes `1..28`. Le budget n'est pas extrapolé du smoke test.

| Mesure | Valeur |
|---|---|
| Lignes train utilisées pour le normalizer | `1 400 000` (28 batches) |
| Durée fit normalizer | `37,68 s` |
| Durée epoch complet (train + validation) | **`87,01 s`** |
| Lignes de validation | `300 000` (6 batches) |
| Overhead run mesuré (`elapsed − epoch`) | `4,54 s` |
| Losses de l'epoch mesuré | `train = 1.56816`, `val = 1.55840` |
| VRAM pic | `499 MiB` |
| `evaluation_ok` | `True`, aucun NaN, cohérence HLC `1.53e-05` |
| Code retour | `0` |

Estimation pour la configuration canonique (30 epochs, patience 8) :

```text
T_epoch mesuré                       =    87,01 s
T_total = t_fit + 30 × T_epoch + overhead
        = 37,68 + 30 × 87,01 + 4,54
        = 2 652,7 s  (≈ 44,2 min)
Marge 20 %                           = 3 183,2 s  (≈ 53,1 min = 0,884 h)
```

Quota au moment de la mesure : `GPU remaining = 29,74 h / 30 h`.

**Conclusion budget** : `0,884 h` avec marge pour un run complet mono-GPU,
très inférieur au quota restant (≈ 3 %). Le budget est validé.

Note : le run complet peut s'arrêter avant 30 epochs (early stopping,
patience 8) ; la borne ci-dessus reste l'estimation de coût maximal.

### 5.1 Conséquence pour des modèles récurrents (M3 GRU / M4 CNN1D-GRU)

Les identifiants `M3 = gru` et `M4 = cnn_gru` sont déjà **réservés** dans
`configs/model_registry.toml`, mais déclarés sans implémentation. Leur ajout
éventuel nécessitera :

1. une implémentation `coenergy.models` + tests unitaires ;
2. un nouveau commit et un **nouveau snapshot** de code Kaggle (le dataset
   `coenergy-code-ab14dcc` restant figé sur `ab14dcc`) ;
3. un smoke test GPU puis un run complet par modèle, sur le même split
   `1–28` / `29–34`, sans toucher `35–40`.

Ordre de grandeur avec la marge observée : ≈ `0,9 h` par modèle et par run
complet (hors smoke). Trois modèles (M2, M3, M4) resteraient très en deçà du
quota de 30 h. La VRAM mesurée (`499 MiB` pour M2) laisse une large marge sur
une T4 de 15 360 MiB pour des GRU de taille modérée.

Aucun code M3/M4 n'a été ajouté : décision différée, conformément à la demande.

## 6. Phases D à F

| Phase | Statut | Condition |
|---|---|---|
| D — Entraînement complet (30 epochs max, patience 8, seed 42) | **NOT_EXECUTED** | budget validé ; autorisation explicite en attente |
| E — Persistance / archive des artefacts | **partielle (smoke)** | le run complet produira `m2_run/`, `checkpoints_m2/`, archive `.tar.gz` téléchargée hors Git |
| F — Analyse scientifique M2 | **NOT_EXECUTED** | dépend du run complet ; aucune comparaison M0/M1 inventée |

Kernels privés utilisés :

| Kernel | Type | Datasets | Usage | Statut |
|---|---|---|---|---|
| `m2-cnn1d-gpu-probe` | notebook | `coenergy-development` | contrôles environnement | COMPLETE (v4 ; `cuda_available=false`, périphériques visibles mais CUDA non exposé) |
| `m2-cnn1d-kaggle-training` | script | `coenergy-development` | contrôle runtime (avant GPU) | COMPLETE (CPU, v2) |
| `m2-cnn1d-smoke` | notebook | `coenergy-code-ab14dcc`, `coenergy-development` | smoke test GPU + vérification | **COMPLETE (GPU, v5)** |
| `m2-cnn1d-budget-probe` | notebook | idem | mesure budget 1 epoch | en cours |

Aucun de ces kernels ne référence `coenergy-final-test`. Aucun token n'y est
présent. Aucun `.pt` n'a été versionné dans Git.

## 7. Conclusion

| Question | Réponse |
|---|---|
| GPU réellement utilisé | **oui**, 2 × Tesla T4 visibles, **1 seul utilisée** (`cuda:0`) |
| Smoke test GPU | **PASSED** (code retour 0, vérification indépendante 0) |
| Checkpoints + normalizer | produits et hachés (SHA-256 vérifiés) |
| Artefacts MLflow | produits (run + modèle) |
| VRAM / RAM pic (smoke) | `1 061 MiB` / `1 720,6 MiB` |
| Budget GPU | `87,01 s`/epoch mesuré ; `0,884 h` estimées avec marge de 20 % — **validé** |
| Entraînement complet | non lancé — budget validé, autorisation explicite en attente |
| Métriques de validation | smoke uniquement, non exploitables scientifiquement |
| État du test final | **UNTOUCHED** |
