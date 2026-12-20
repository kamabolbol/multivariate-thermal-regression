# Audit global de l'état réel du projet CoEnergy — M2 CNN1D

> Date de l'audit : 2026-12-16 (UTC)
> Périmètre : dépôt local, runs MLflow locaux, kernels et datasets Kaggle
> Mode : **READ-ONLY** — aucun code, configuration, run MLflow, dataset ni
> permission modifié ; seul ce rapport est créé.
> Test final 35–40 : **jamais chargé, jamais désérialisé, jamais attaché**.

---

## A. Executive Summary

Le pipeline M2 CNN1D est **implémenté, testé localement et validé
techniquement sur GPU Kaggle**. Les preuves sont concordantes : code figé au
commit `ab14dcc`, arbre de travail propre (hors ce rapport non commité), suite
de tests locale verte (317 passés, 19 ignorés, 0 échec), smoke test GPU
`COMPLETE` sur deux Tesla T4 avec vérification indépendante en code retour 0,
et un epoch complet mesuré sur 1,4 M de lignes (87,01 s) pour un budget de
**0,884 h avec 20 % de marge**.

Les artefacts du smoke ont été **re-téléchargés depuis Kaggle pendant cet
audit** et contrôlés : SHA-256 des deux checkpoints conformes à
`evaluation_summary.json`, 74 métriques finies, positivité 100 %, résidu HLC
`7,63e-06`, `test_used = False`, normalizer `fit_on = train_only`, empreinte
dataset identique entre smoke et budget probe
(`525762b4…362585`).

En revanche :

- **aucun entraînement complet n'a été exécuté** ;
- **aucune évaluation scientifique de M2 n'existe** (le smoke n'est pas une
  performance : 1 epoch, 64 lignes/batch) ;
- **aucune comparaison M2 vs M0/M1 n'est défendable aujourd'hui** ;
- le run budget porte une **lineage `dirty: true`** (fichier d'aide écrit dans
  la copie de travail Kaggle) — sans impact sur le timing, mais à corriger
  avant le run complet ;
- le hash du normalizer inclut `created_at`, donc il **change entre deux fits
  identiques** ; l'identité de données doit être lue via
  `dataset_fingerprint`, pas via le hash.

**Décision : `READY_FOR_FULL_TRAINING`** — la phase D est techniquement
débloquée et budgétée, mais **reste non lancée** : elle attend une
autorisation explicite. Le blocage prioritaire n'est plus technique, il est
décisionnel.

---

## B. Tableau de maturité

| Domaine | État | Preuve | Risque | Action |
|---|---|---|---|---|
| Git | **VALIDATED** | `HEAD = ab14dcc`, branche `experiment/m2-cnn1d-kaggle`, `git diff --stat` vide, seul `?? reports/.../kaggle_gpu_smoke_report.md` | Faible : rapport non commité | Committer le rapport après validation |
| Pipeline M2 | **IMPLEMENTED** | `scripts/train_cnn1d.py`, `src/coenergy/training/cnn_experiment.py`, `src/coenergy/models/cnn1d.py`, config `m2_cnn1d.yaml` | Moyen : un seul run de validation GPU (smoke) | Exécuter le run complet |
| Tests | **TESTED (local)** | `317 passed, 19 skipped in 28.91s`, 0 échec, sur copie `git archive ab14dcc` | Faible : couverture non mesurée ; CUDA non couvert en CI | Ajouter un test d'intégration GPU optionnel |
| Normalizer | **VALIDATED** | fit train-only, `dataset_fingerprint` identique smoke/budget, rechargement `loaded:` vérifié, écriture atomique (`series_normalization.py:426-437`) | Faible : hash sensible à `created_at` | Documenter `dataset_fingerprint` comme identité |
| MLflow | **VALIDATED (smoke)** | `mlruns_smoke/743517616729240838/46d2157f047f4c73b5d90527dc027e22` + modèle loggé, artefacts présents | Faible : tracking local Kaggle non persisté hors export | Archiver `mlruns` avec le run complet |
| Kaggle GPU | **VALIDATED** | `GPU_PROBE {"torch": "2.6.0+cu124", "cuda": true, "device_count": 2, "devices": ["Tesla T4","Tesla T4"]}` | Faible : 1 GPU utilisé sur 2 | Documenter le mono-GPU |
| Smoke v4 | **COMPLETED / FAILED (vérificateur)** | statut `ERROR` observé à 01:03:37 ; log capturé : `assert "git_dirty: false" in config` → `AssertionError` | Nul sur le pipeline | Remplacé par v5 |
| Smoke v5 | **COMPLETED / PASSED** | `VERIFY_RETURNCODE 0`, `SMOKE_DECISION READY_FOR_FULL_TRAINING`, artefacts re-téléchargés et hachés | Faible : échantillon 64 lignes/batch | Sert uniquement de preuve technique |
| Budget C | **VALIDATED** | `fit 37,68 s`, `epoch 87,01 s`, `0,884 h` avec marge ; VRAM 499 MiB | Faible : overhead post-epoch sous-estimé (marge couvre) | Intégrer le coût post-run à la formule |
| Full training | **NOT_EXECUTED** | kernel `m2-cnn1d-full-training` inexistant sur Kaggle (`Permission denied`) | Moyen : code d'archivage non encore exécuté | Lancer après autorisation |
| Test final | **NOT_USED / UNTOUCHED** | aucun kernel n'attache `coenergy-final-test` (métadonnées vérifiées) ; `test_used = False` dans smoke et budget ; gardes `TEST_BATCHES` dans `series_dataset.py` | Nul à ce stade | Maintenir l'interdiction jusqu'au gel |

---

## C. Timeline réelle

| Date/heure (UTC sauf mention) | Événement | Preuve |
|---|---|---|
| 2026-12-13 18:36 | Run M0 `1975f37…` (validation 300 000 lignes) | `reports/1975f37…/evaluation_summary.json` |
| 2026-12-13 20:45 | Run M1 `5d0dcf5…` (`device = cuda`, 66 métriques) | `reports/5d0dcf5…/evaluation_summary.json` |
| 2026-12-15 11:13 (+0100) | Commit `d0f3fb6` (référence baseline) | `git log` |
| 2026-12-15 12:12 (+0100) | Commit `b9e3992` (publication datasets Kaggle) | `git log` |
| 2026-12-15 12:45 (+0100) | Commit `61991d7` (pipeline CNN1D) | `git log` |
| 2026-12-15 13:13 (+0100) | Commit `ab14dcc` (durcissement normalizer/reproductibilité/métriques) | `git log` |
| 2026-12-16 00:48 | Probe v4 : CUDA non exposé (`cuda_available=false`, `/dev/nvidia0-1` présents) | logs probe |
| 2026-12-16 00:49 | Création du dataset privé `coenergy-code-ab14dcc` (5,2 Mo) | `kaggle datasets files` |
| 2026-12-16 00:51 | Smoke v1 → `ERROR` (bits exécutables non conservés : `git status` non vide) | statut + logs |
| 2026-12-16 00:52 | Smoke v2 → `ERROR` (backend matplotlib `inline` absent) | logs |
| 2026-12-16 00:55 | Smoke v3 → `ERROR` (vérificateur `check=True` masquant l'assertion) | logs |
| 2026-12-16 00:59 | Smoke v4 → `ERROR` : `assert "git_dirty: false" in config` | log capturé |
| 2026-12-16 01:03:51 | Smoke v5 poussée (vérificateur YAML) | `Kernel version 5 successfully pushed` |
| 2026-12-16 01:07:03 | Smoke v5 → **COMPLETE**, `VERIFY_RETURNCODE 0` | statut + logs |
| 2026-12-16 01:07:24 | Budget probe v1 poussé | statut |
| 2026-12-16 01:12:43 | Budget probe → **COMPLETE** (`epoch 87,01 s`) | statut + `budget_estimate.json` |
| 2026-12-16 (audit) | Quota observé après les runs : `used 0,29 h`, `remaining 29,71 h` | `kaggle quota` |

---

## D. État des kernels

| Kernel | Version observée | État | GPU demandé / réel | Datasets attachés | Sorties |
|---|---|---|---|---|---|
| `m2-cnn1d-gpu-probe` | v4 (dernière) | **COMPLETE** | `enable_gpu=true`, `machine_shape=NvidiaTeslaT4` / CUDA **non exposé** (`cuda_available=false`, `torch 2.11.0+cpu`) | `coenergy-development` | logs seulement |
| `m2-cnn1d-kaggle-training` | v2 | **COMPLETE** | idem (CPU observé) | `coenergy-development` | logs seulement |
| `m2-cnn1d-smoke` | v5 (v1–v4 en échec) | **COMPLETE** | T4 x2 réels, `device_count = 2` | `coenergy-development`, `coenergy-code-ab14dcc` | run complet + checkpoints + normalizer + `mlruns` |
| `m2-cnn1d-budget-probe` | v1 | **COMPLETE** | T4 x2 réels | idem | run 1 epoch + `budget_estimate.json` + VRAM |
| `m2-cnn1d-full-training` | — | **NOT_EXECUTED** | — | — (kernel non poussé) | — |

Contrôles de métadonnées (téléchargées pendant l'audit) :

- tous les kernels sont `is_private = true` ;
- **aucun** ne déclare `coenergy-final-test` dans `dataset_sources`,
  `kernel_sources`, `model_sources` ou `competition_sources` ;
- `enable_tpu = false` partout.

### D.1 Diagnostic v4 / v5

- **v4** : `check=True` sur le sous-processus de vérification → le
  `CalledProcessError` était levé avant l'affichage des sorties capturées.
  Après passage en `check=False`, la cause exacte a été obtenue :

  ```text
  File "/tmp/coenergy/verify_smoke.py", line 53, in <module>
      assert "git_dirty: false" in config
  AssertionError
  ```

  Cause : `git_dirty = str(env["tags"]["git_dirty"])`
  (`src/coenergy/training/cnn_experiment.py:398`) produit la chaîne `"False"`,
  sérialisée en YAML `'False'`. Le contrôle textuel était **faux côté
  vérificateur** ; le pipeline n'était pas en cause.

- **v5** : vérificateur réécrit avec `yaml.safe_load(config)` et contrôles de
  valeurs (`git_commit`, `git_dirty`, `smoke_test`, `test_batches_used`,
  splits, `max_rows_per_batch`, device), plus les contrôles d'artefacts
  (hash normalizer, rechargement `loaded:`, 74 métriques finies, positivité,
  résidu HLC, SHA-256 des checkpoints).
  Preuve que la v5 poussée contient bien ces correctifs : le notebook
  téléchargé contient `parsed_config`, `yaml.safe_load`, `VERIFY_RETURNCODE`,
  et **plus** la chaîne fautive `git_dirty: false`.
  Exécution : `VERIFY_RETURNCODE 0`.

---

## E. Inventaire des artefacts

### E.1 Smoke v5 (Kaggle, commit `ab14dcc`)

| Artefact | Valeur / contrôle |
|---|---|
| Run ID | `46d2157f047f4c73b5d90527dc027e22` |
| `best_model.pt` SHA-256 | `8b90edc5a7aaa3e14bf565c38b3dae01c82d7ede437580f77de48a6f393d95c8` (= `evaluation_summary.checkpoint_sha256`) |
| `last_model.pt` SHA-256 | `fc57096ab6367973284554f540fd5a9849c36be5491cdb0202eb9a2b0131a6d7` |
| Normalizer | `ca2798fc…e102a6`, `fit_on=train_only`, `n_rows_fit=1792`, `max_rows_per_batch=64`, `dataset_fingerprint=525762b4…362585` |
| Métriques | 74 (`metrics.json`) = 66 physiques + 8 M2 |
| Positivité | 100 % sur les 6 cibles |
| Résidu HLC | `max_abs = 7,629e-06`, `mae = 3,835e-06` (tolérance `1e-3`) |
| NaN / Inf | aucun |
| Device | `cuda` (GPU `Tesla T4`, `torch 2.6.0+cu124`, Python 3.12.3) |
| Rows validation | 384 (6 batches × 64) |
| `test_used` | `False` |
| Lineage | `dirty: false`, `n_dirty_files: 0`, commit `ab14dcc` |
| MLflow | expérience `743517616729240838`, run `46d2157f…`, modèle `m-ca15a74f34554f97aecafd435898e2f3` |
| Fichiers de run | 13 artefacts standard (`config.yaml`, `metrics.json`, `evaluation_summary.json`, `lineage.json`, `environment.json`, `normalization.json`, `model_summary.txt`, `training_history.csv`, `validation_predictions.csv`, `validation_residuals.csv`, `training_curves.png`, `best_model.pt`, `last_model.pt`) |

### E.2 Budget probe (Kaggle, commit `ab14dcc`, lineage dirty)

| Artefact | Valeur |
|---|---|
| `best_model.pt` SHA-256 | `ccc6d3164f65e19bcd0b8b1dbfb2ca2949ef15597bff524ddc404d2bffd01aff` |
| `epoch_seconds` | `87,01447576 s` (1 epoch, 1,4 M lignes train) |
| Fit normalizer | `37,6839 s`, `n_rows_fit = 1 400 000`, `max_rows_per_batch = None` |
| Empreinte dataset | identique au smoke : `525762b4…362585` |
| Validation | 300 000 lignes, `evaluation_ok = True`, HLC `1,53e-05` |
| VRAM pic | `499 MiB` (échantillonnage 1 s, 276 points) |
| Wall | `138,589 s` ; `elapsed_seconds = 91,558 s` |
| Lineage | `dirty: true`, `dirty_files: ["fit_normalizer.py"]` |

### E.3 Runs locaux historiques

| Run | Modèle | Device | Lignes val. | Métriques | Remarque |
|---|---|---|---|---|---|
| `1975f37…` | M0 MeanBaseline | — | 300 000 | 66 | référence M0, intacte |
| `5d0dcf5…` | M1 MLP | `cuda` | 300 000 | 66 | checkpoint SHA `725376…4876` **conforme** à la référence |
| `84ff412…` | M1 MLP | `cuda` | 300 000 | 66 | variante antérieure, non utilisée |
| `ac2d559…` | M1 MLP | `cuda` | 300 000 | 48 | format ancien |
| `a99872c…` | M2 CNN1D | `cpu` | 96 | 74 | smoke local antérieur à `ab14dcc` (commit `b9e3992`, dirty) — **non probant** pour le code actuel |
| `ceea1b7…` | M0 MeanBaseline | — | 300 000 | 48 | format ancien |

Aucun checkpoint, dataset ou secret n'est versionné : `git ls-tree` ne contient
aucun `.pt/.pth/.ckpt/.bin/.parquet/.zip`.

---

## F. Problèmes et incohérences

### F1. Lineage `dirty: true` du budget probe — gravité **faible**

- **Preuve** : `budget_run/lineage.json` → `"dirty": true`,
  `"dirty_files": ["fit_normalizer.py"]` ; `config.yaml` →
  `git_dirty: 'True'`.
- **Cause** : le kernel écrit son script d'aide `fit_normalizer.py` **dans**
  la copie de travail `/tmp/coenergy` avant l'appel d'entraînement, donc
  `git status` le voit.
- **Impact** : les mesures de temps restent valides (le fichier n'influence
  pas le modèle), mais la provenance du run n'est pas « propre ».
- **Correction recommandée** : écrire les scripts d'aide hors du dépôt
  (`/tmp/helpers/…`) ou les supprimer avant `run_cnn1d.py`. Le kernel de run
  complet ne crée aucun fichier dans le dépôt : il produira une lineage
  propre (à vérifier dans `lineage.json`).

### F2. Hash du normalizer non stable entre fits identiques — gravité **faible**

- **Preuve** : smoke v4 `096f5fce…`, smoke v5 `ca2798fc…` ; le payload
  contient `metadata.created_at` ; recalcul sur la copie téléchargée :
  `normalization_hash(payload) == stored` et **modifier `created_at` change le
  hash**.
- **Impact** : impossible de comparer deux normalizers par leur hash ; les
  `dataset_fingerprint` sont, eux, identiques (`525762b4…362585`).
- **Correction recommandée** : exclure `created_at` du corps haché (ou
  documenter le fingerprint comme identité officielle). Ne pas modifier le
  format sans version explicite.

### F3. Formule de budget : coût post-epoch sous-compté — gravité **faible**

- **Preuve** : `wall = 138,589 s` vs `fit + 1 epoch = 124,699 s` → 13,89 s
  hors formule ; `elapsed_seconds − epoch_seconds = 4,54 s` ne couvre que
  checkpoints + logging par epoch, pas l'évaluation finale (300 000 lignes),
  l'écriture des artefacts ni `log_model`.
  `epoch_seconds` **inclut** la validation (`trainer.py:141-172`) mais **pas**
  la sauvegarde des checkpoints ni le logging (effectués après la ligne
  `epoch_seconds`).
- **Impact** : estimation initiale `2 652,7 s` (44,2 min) ; recalcul audit
  `37,684 + 30×87,014 + 13,890 = 2 663,0 s` (44,4 min) ; avec 20 % :
  `3 195,6 s` = **0,888 h**. Écart négligeable, absorbé par la marge.
- **Correction recommandée** : mesurer `t_post` explicitement dans les futurs
  probes et l'inclure dans la formule.

### F4. Mono-GPU alors que deux T4 sont allouées — gravité **informationnelle**

- **Preuve** : `device_count = 2` mais `seed_everything` retourne
  `torch.device("cuda")` ; aucun DDP/DataParallel/torchrun.
- **Impact** : aucun sur la validité scientifique ; temps d'epoch ~2× plus
  long qu'un run bi-GPU optimisé.
- **Correction recommandée** : aucune dans l'immédiat ; documenter
  « mono-GPU » dans tout rapport de résultat.

### F5. Pas de reprise d'entraînement — gravité **faible**

- **Preuve** : aucun `--resume` dans `scripts/` ni `src/coenergy/training/` ;
  `load_checkpoint` existe mais n'est utilisé que pour l'évaluation finale.
- **Impact** : une interruption de session Kaggle impose de relancer les
  epochs depuis zéro (coût max ~53 min).
- **Correction recommandée** : hors périmètre immédiat ; acceptable vu le
  budget.

### F6. Dataset final privé avec 9 téléchargements — gravité **informationnelle**

- **Preuve** : `coenergy-final-test` → `isPrivate = true`,
  `totalDownloads = 9` ; aucun kernel du projet ne l'attache.
- **Impact** : l'origine de ces téléchargements n'est pas vérifiable depuis
  cet environnement ; aucune preuve d'utilisation par le pipeline M2.
- **Correction recommandée** : vérifier l'historique du compte Kaggle si
  nécessaire ; maintenir l'interdiction d'attachement.

### F7. Rapport de smoke non commité — gravité **informationnelle**

- **Preuve** : `?? reports/m2_pipeline/kaggle_gpu_smoke_report.md`.
- **Impact** : la preuve documentaire n'est pas dans Git.
- **Correction recommandée** : commit dédié (documentation uniquement) après
  validation.

### F8. Anciens runs M2 locaux non probants — gravité **faible**

- **Preuve** : `a99872c…` (commit `b9e3992`, dirty, CPU, 96 lignes) et
  `ac2d559…` (M1, 48 métriques, format ancien).
- **Impact** : risque de les citer comme résultats M2 actuels.
- **Correction recommandée** : ne jamais agréger ces runs avec les preuves
  `ab14dcc` ; le préciser dans tout rapport scientifique.

---

## G. Risques scientifiques

| Risque | Constat | Niveau |
|---|---|---|
| Leakage train/validation | normalizer ajusté sur `1..28` uniquement ; validation `29..34` normalisée avec les statistiques train ; `dataset_fingerprint` couvre exactement 28 fichiers train | **Faible** |
| Leakage test | `TEST_BATCHES = 35..40` refusés avant accès disque (`series_dataset.py:103-110`) ; `test_used=False` ; dataset final jamais attaché | **Faible** |
| Optimisme de validation | early stopping et sélection du meilleur checkpoint sur la validation 29–34 (usage standard, mais la validation sert à la sélection) | **Moyen** (à expliciter) |
| Comparabilité M0/M1/M2 | split identique et métriques physiques identiques ; mais M1 = features + 100 epochs, M0 = moyenne, M2 = séries brutes + 30 epochs max : budgets d'entraînement différents | **Moyen** |
| Variance inter-seed | un seul seed (42) ; aucune estimation d'intervalle de confiance | **Moyen** |
| Reproductibilité bit-à-bit | `torch.use_deterministic_algorithms(True, warn_only=True)` : pas de garantie stricte. Indice fort : v4 et v5 (runs indépendants) donnent des métriques identiques au 5ᵉ chiffre (`val_loss 1.68991`, `MAE HLC 34.7791`, `R² 0.00059`) | **Moyen** (à confirmer sur run complet) |
| Cohérence physique | softplus + reconstruction `HLC = HLC_mit + HLC_ext` ; résidu `7,6e-06` (smoke), `1,5e-05` (budget) | **Faible** |
| Stabilité numérique | perte non finie → `FloatingPointError` ; `nan_metrics` vide sur smoke et budget | **Faible** |
| Reproductibilité du hash normalizer | voir F2 | **Faible** |
| Interprétation des résultats | aucune analyse de résidus par batch, courbes d'apprentissage réelles, stabilité, importance des canaux n'existe encore | **Élevé pour la phase F** |

Analyses encore nécessaires : courbes d'apprentissage sur 30 epochs, métriques
par cible, erreurs par batch de validation, résidus vs amplitude, stabilité
inter-seed (si budget), comparaison M0/M1/M2 sur le même protocole.

Outils à envisager **après** le gel du protocole : Optuna (recherche
d'hyperparamètres, à ne pas lancer maintenant), Captum/SHAP (interprétabilité
des canaux `T_int`/`U`), MLflow (déjà en place), analyse de sensibilité.

---

## H. Prochaines étapes

1. **Corriger F1** (hygiène de provenance) : aucun script d'aide dans le
   dépôt Kaggle ; vérifier `lineage.json → dirty: false` avant d'accepter le
   run complet.
2. **Autoriser la phase D** puis pousser le kernel de run complet
   (30 epochs max, patience 8, seed 42, `device=cuda`, VRAM monitorée).
   Commande exacte :

   ```bash
   cd /tmp/opencode/kfull
   kaggle kernels push -p . --accelerator NvidiaTeslaT4 --timeout 14400
   ```

3. **Contrôler le run complet** : `lineage.json` propre, `test_used=False`,
   74 métriques finies, hash des checkpoints, `best_epoch`, VRAM, durée vs
   budget (`0,888 h` avec marge).
4. **Télécharger et archiver** `m2_run/`, `checkpoints_m2/`, `mlruns`,
   `vram_full.csv` (archive hors Git, sans données sources ni secret).
5. **Rédiger** `reports/m2_pipeline/m2_full_training_report.md` avec les
   métriques réelles de validation (29–34), sans toucher 35–40.
6. **Phase F** : analyse scientifique (résidus, par batch, courbes), puis
   comparaison M0/M1/M2 à protocole explicité.
7. **Décider M3/M4** (GRU / CNN1D-GRU) : implémentation, nouveau commit,
   nouveau snapshot Kaggle, smoke + budget par modèle. Aucun code M3/M4
   n'existe aujourd'hui (registre : `implemented = false`).

---

## I. Décision finale

**`READY_FOR_FULL_TRAINING`**

Justification factuelle :

- smoke GPU **COMPLETE** avec vérification indépendante `0` sur le commit
  exact `ab14dcc` ;
- budget mesuré sur un epoch complet (`87,01 s`), soit `0,884 h` avec 20 % de
  marge, pour un quota restant de `29,71 h` ;
- artefacts du smoke re-téléchargés et contrôlés (hashs, métriques, splits,
  absence de test) ;
- aucun défaut bloquant du pipeline identifié ; les anomalies relevées (F1–F8)
  sont documentaires ou d'hygiène, sans impact sur la validité du run à venir.

Le statut ne signifie **pas** que M2 est scientifiquement validé : il signifie
que rien n'empêche techniquement le run complet. Son lancement reste soumis à
autorisation explicite.

---

## Réponses directes (section 12)

**Périmètre et méthode des pourcentages** — périmètre = « pipeline M2 CNN1D
livrable », décomposé en 12 composants vérifiables : (1) architecture CNN1D,
(2) dataset lazy + garde test, (3) normalizer train-only + persistance,
(4) boucle d'entraînement, (5) checkpoints, (6) métriques 66 + 8, (7) MLflow,
(8) CLI, (9) configuration, (10) seeds/déterminisme, (11) tests, (12) rapports.
Méthode = checklist de preuves dans le code/config/tests, pas une estimation.

1. **Implémentation réelle : 100 % du périmètre M2** (12/12 composants
   présents et localisés). En revanche **0 % pour M3/M4** : déclarés dans le
   registre mais sans `module`/`class`.
2. **Testé : 317 tests passés / 19 ignorés / 0 échec** (336 cas, 28,91 s,
   `git archive ab14dcc`). Couverture de lignes : **NON MESURABLE** (aucun
   rapport de couverture produit). Les chemins CUDA et l'échelle complète ne
   sont pas couverts par la CI locale : validés uniquement par le smoke et le
   probe Kaggle.
3. **Validé scientifiquement : 0 %.** Définition retenue : run complet
   (30 epochs) + évaluation sur 29–34 + artefacts reproductibles + comparaison
   à M0/M1. Aucun de ces éléments n'existe (smoke = 1 epoch sur 64 lignes/batch).
4. **Dernier commit vérifié :** `ab14dcc51427ed6374972b1a311636c158f40479`
   (branche `experiment/m2-cnn1d-kaggle`), arbre propre hors rapport non
   commité ; `baseline-reference = d0f3fb6`.
5. **Dernier run Kaggle réellement terminé :**
   `m2-cnn1d-budget-probe` v1, `COMPLETE` à 01:12:43 UTC le 2026-12-16
   (`epoch 87,01 s`) ; juste avant, `m2-cnn1d-smoke` v5 `COMPLETE` à
   01:07:03 UTC.
6. **Smoke test validé : oui**, `VERIFY_RETURNCODE 0`, `SMOKE_DECISION
   READY_FOR_FULL_TRAINING`, artefacts hachés et conformes.
7. **Phase C exécutée : oui**, `0,884 h` avec 20 % de marge (recalcul audit
   `0,888 h` en incluant le coût post-run mesuré) ; VRAM 499 MiB.
8. **Full training autorisé :** techniquement **oui** (`READY_FOR_FULL_TRAINING`),
   mais **non lancé** : autorisation explicite requise.
9. **Blocage prioritaire :** décisionnel (feu vert pour la phase D), plus une
   action d'hygiène F1 (lineage propre). Aucun blocage technique ni GPU.
10. **Prochaine action exacte :** corriger F1 (aucun script d'aide dans la
    copie de travail), puis, après votre autorisation :

    ```bash
    cd /tmp/opencode/kfull
    kaggle kernels push -p . --accelerator NvidiaTeslaT4 --timeout 14400
    ```

    puis vérifier `FULL_RETURNCODE 0`, `lineage.dirty == false`,
    `test_used == false` et les hashs avant d'archiver les artefacts.

---

### Annexe — commandes de vérification exécutées pendant l'audit

```bash
git branch --show-current; git rev-parse HEAD; git status --porcelain; git diff --stat
git ls-tree -r --name-only HEAD | grep -E '\.(pt|pth|ckpt|bin|h5|parquet|zip|tar|gz)$'
git archive ab14dcc | tar -x -C /tmp/opencode/audit_tree
PYTHONPATH=/tmp/opencode/audit_tree/src <venv>/bin/python -m pytest -q -p no:cacheprovider
kaggle kernels status boulbebabouchelliga/<kernel>
kaggle kernels pull boulbebabouchelliga/<kernel> -p <tmp> -m
kaggle kernels output boulbebabouchelliga/m2-cnn1d-smoke -p <tmp>
kaggle kernels output boulbebabouchelliga/m2-cnn1d-budget-probe -p <tmp>
kaggle datasets metadata boulbebabouchelliga/<dataset> -p <tmp>
sha256sum best_model.pt last_model.pt
kaggle quota
```

Toutes les valeurs citées proviennent de ces sorties ou des fichiers
téléchargés. Les éléments non accessibles sont explicitement signalés ; aucun
statut, log ou chiffre n'a été fabriqué.
