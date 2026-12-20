# Audit pré-entraînement M2 — normalizer, reproductibilité, métriques et exploitabilité Kaggle

> Date : 2026-12-15.
> Branche : `experiment/m2-cnn1d-kaggle`, HEAD initial `61991d7`,
> `baseline-reference` = `d0f3fb6`.
> Périmètre : audit ciblé du pipeline M2 CNN1D avant le premier entraînement
> GPU complet, avec corrections limitées au périmètre M2 et tests synthétiques.
>
> Contraintes respectées : aucun batch 35–40 ouvert ; `coenergy-final-test` non
> attaché ; aucun entraînement complet lancé ; `baseline-reference`, runs et
> artefacts M0/M1 non modifiés ; données sources non modifiées.
>
> Note de cadrage : le texte de mission transmis était tronqué après
> « Vérifier particulièrement : - positivité ; - ». Les volets normalizer,
> reproductibilité, métriques (définitions, unités, agrégation, NaN,
> dénominateurs proches de zéro, cohérence M0/M1, positivité, résidus) et
> exploitabilité Kaggle ont donc été couverts de bout en bout.

## 1. Synthèse et verdicts

| Volet | Verdict | Points clés |
|---|---|---|
| Persistance / intégrité du normalizer | **OK après corrections** | Écriture atomique, validation complète du schéma et des valeurs finies, hash SHA-256, empreinte de contenu des batchs, contrôles `load_or_fit`, test indépendant en processus neuf |
| Reproductibilité | **OK avec limites explicites** | Seeds Python/NumPy/PyTorch fixées ; `training.deterministic` effectivement honoré ; ordre des batches/validation déterministe ; provenance Git/dataset/hyperparamètres/checkpoints complète ; **pas de reprise d'entraînement** ; déterminisme GPU non garanti bit-à-bit (`warn_only=True`) |
| Métriques physiques | **OK avec conventions documentées** | 66 métriques (11 × 6 cibles) en unités physiques + 8 métriques M2 ; positivité stricte `> 0` corrigée ; unités explicitées dans `evaluation_summary.json` ; politique NaN et dénominateurs quasi nuls documentée ; aucune MAPE ; M0/M1 intacts |
| Checkpoints best/last | **OK après corrections** | `save_last` réellement consommé ; `last_model.pt` copié dans les artefacts et MLflow avec hash ; `best_model.pt` reste le modèle évalué ; état de reprise incomplet documenté |
| Exploitabilité Kaggle | **Données prêtes, notebook à créer hors audit** | Datasets privés v1 `ready`, 34/34 et 6/6 SHA-256 vérifiés ; layout `train/` + `validation/` compatible CLI ; pas de notebook existant ; points de vigilance installation, I/O et persistance MLflow |
| M0/M1 et `baseline-reference` | **Intacts** | Aucune modification des runs historiques, configs M0/M1 ou artefacts ; adaptations partagées rétrocompatibles |

Validation finale : `uv run pytest -q` → **336 passed** ;
`uv run ruff check src tests scripts` → **All checks passed!** ;
`uv run ruff format --check src tests scripts` → **130 files already formatted**.
Aucun entraînement complet n'a été lancé pendant l'audit.

## 2. Corrections appliquées

| Fichier | Correction | Justification / preuve |
|---|---|---|
| `src/coenergy/data/series_normalization.py` | Validation complète du schéma (`version`, sections, labels exacts, `std > 0`, nombres finis), des métadonnées et du hash ; erreurs de sérialisation converties en `NormalizationError` ; écriture atomique via fichier temporaire unique + `os.replace` avec nettoyage | Un normalizer corrompu ou incomplet ne peut plus être chargé ni écrit silencieusement ; aucun fichier partiel en cas d'échec |
| `src/coenergy/data/series_normalization.py` | `dataset_fingerprint` hache désormais le **contenu** (SHA-256 de chaque batch) en plus du chemin et de la taille ; `load_or_fit` contrôle aussi `ddof`, `epsilon`, `max_rows_per_batch`, `source_layout` et l'empreinte du dataset | Détecte un batch modifié à taille constante et empêche de réutiliser un normalizer incompatible avec la configuration ou le layout courant |
| `src/coenergy/data/series_normalization.py` | Durcissement des types de paramètres (`ddof`, `epsilon`, `max_rows_per_batch`, `batch_ids`) et rejet des valeurs non finies | Évite les validations permissives (`bool`, `NaN`, `Inf`) |
| `src/coenergy/training/seeding.py` | `random.seed(seed)` ajouté ; paramètre `deterministic` transmis et appliqué (`True` : cudnn déterministe + `use_deterministic_algorithms(True, warn_only=True)` ; `False` : désactivation explicite) ; limites documentées dans la docstring | La documentation promettait Python/NumPy/PyTorch : c'est désormais effectif ; le drapeau de configuration n'est plus ignoré |
| `src/coenergy/training/trainer.py` | `TrainingResult.last_checkpoint_path`, paramètre `save_last=True` (défaut rétrocompatible), sauvegarde de `last_model.pt` conditionnée à `save_last` | Cohérence entre configuration et comportement ; M1 garde son comportement par défaut |
| `src/coenergy/training/cnn_experiment.py` | `deterministic=training.deterministic` transmis ; `save_last` transmis, `last_model.pt` obligatoire et copié si activé ; hash et chemins best/last journalisés (résumé, params/tags MLflow, artefacts `checkpoint/`) | Supprime un écart silencieux entre configuration et run ; dernier checkpoint désormais auditable |
| `src/coenergy/training/cnn_experiment.py` | Validation complète du payload normalizer et cohérence `ddof`/`epsilon` avec la configuration ; vérification que train ⊆ 1–28 et validation ⊆ 29–34 ; `evaluation_ok` et `units` ajoutés à `evaluation_summary.json` | Défense en profondeur hors du seul chemin CLI ; séparation train/validation explicite ; unités lisibles dans les artefacts |
| `src/coenergy/training/cnn_experiment.py` | `pct_positive_<cible>` compte strictement `> 0` et renvoie `NaN` si valeurs non finies ou vides | Un zéro n'est plus présenté comme « positif » ; aucune positivité artificielle sur NaN |
| `scripts/train_cnn1d.py` | `parse_args(None)` conserve `sys.argv[1:]` dans `args.argv` | La commande enregistrée dans `config.yaml` et MLflow n'est plus tronquée à `[]` lors d'un lancement CLI réel |
| `docs/reproducibility.md` | Mise à jour des faits : seeds, `deterministic`, normalizer M2, absence de reprise, chargement de checkpoint de confiance, M2 implémenté | Documentation alignée sur le code |
| `tests/test_series_normalization_persistence.py` | Nouveaux tests indépendants de persistance : JSON strict, rechargement en sous-processus Python neuf, atomique/non-écrasement sur erreur, JSON/schéma/valeurs invalides, altération de hash, métadonnées hors train, changement de contenu de batch, incompatibilités `ddof`/`epsilon`/`max_rows` | Test sauvegarde/rechargement indépendant du pipeline d'entraînement |
| `tests/test_reproducibility_m2.py` | Tests seeds Python/NumPy/PyTorch + flags de déterminisme, `deterministic=False`, conservation de `argv` CLI | Verrouille les corrections de reproductibilité |
| `tests/test_cnn_training.py` | Attentes M2 mises à jour : positivité stricte (`75 %` avec un zéro), NaN, zéros, `last_model.pt` + hash + artefact MLflow, résumé `units`/`evaluation_ok`, test `save_last=false` | Documente l'évolution du contrat M2 ; `save_last` couvert dans les deux sens |

Aucun test historique M0/M1 n'a été modifié. Seul un test M2 créé au lot
précédent (`test_extra_metrics_positivity_and_hlc_residual`) a vu son attente
corrigée : il validait auparavant qu'un zéro soit compté positif.

## 3. Audit du normalizer temporel M2

### 3.1 Chemin réellement utilisé

- Configuration : `configs/models/m2_cnn1d.yaml` déclare
  `checkpointing.root: checkpoints/M2_CNN1D_seed42`.
  `load_m2_config` résout un chemin relatif contre `PROJECT_ROOT`
  (`src/coenergy/data/paths.py`), pas contre le répertoire courant.
- Chemin canonique par défaut (hors smoke) :
  `<PROJECT_ROOT>/checkpoints/M2_CNN1D_seed42/series_normalization.json`.
- Si `--output-dir` est fourni, il remplace `checkpoint_root` et le normalizer
  par défaut est écrit sous `<output-dir>/series_normalization.json`.
- Si `--normalization-path` est fourni, un chemin relatif est résolu contre
  `PROJECT_ROOT` ; le fichier est rechargé/vérifié s'il existe, ou ajusté sur
  le train puis sauvegardé sinon.
- En mode `--smoke-test` sans `--normalization-path`, le chemin vaut `None` :
  le normalizer est ajusté en mémoire et **n'écrit pas** le chemin canonique.
  Avec `--normalization-path` explicite, le fichier est bien écrit/rechargé
  (comportement à connaître avant un smoke sur un emplacement partagé).
- `--data-dir` reste interprété comme un chemin CLI standard (relatif au
  répertoire courant), tandis que `--config` et `normalization-path` suivent
  les conventions ci-dessus.

### 3.2 Répertoires et permissions

- `save_series_normalization` crée les parents (`mkdir(parents=True,
  exist_ok=True)`), écrit un fichier temporaire dans le même répertoire puis
  remplace atomiquement la destination. En cas d'échec, le temporaire est
  supprimé et la destination précédente reste intacte (testé).
- Aucun secret n'est stocké ; les permissions suivent l'umask du processus
  (aucun `chmod` spécifique). `checkpoints/` est ignoré par Git ; le
  normalizer n'est pas suivi dans le dépôt.
- Le fit n'ouvre que les batchs demandés (sous-ensemble trié de 1–28) ; la
  validation n'est jamais lue pour les statistiques. Un batch 29–34 lève
  `NormalizationError`, un batch 35–40 lève `PermissionError` avant disque.
  Même avec `validate_train_only=False`, le payload final est revalidé
  train-only et rejeté s'il contient un batch hors 1–28 : il n'existe pas de
  porte de sortie vers une normalisation non train-only.

### 3.3 Sérialisation, schéma et hash

Le JSON contient :

- `version` : `series_standard_v001` ;
- `metadata` : `method=standard`, `fit_on=train_only`, `ddof`, `epsilon`,
  `batch_ids` triés sans doublon, `n_rows_fit`, `n_series_values =
  n_rows_fit × 240`, `input_channels=["T_int","U"]`, `sequence_length=240`,
  `max_rows_per_batch`, `dataset_fingerprint`, `source_layout`
  (`flat` ou `train_validation`), `created_at` UTC ;
- `inputs` : `T_int`, `U` avec `{mean, std}` finis, `std > 0` ;
- `targets` : les 6 cibles avec `{mean, std}` finis, `std > 0` ;
- `hash` : SHA-256 canonique (`sort_keys`, séparateurs compacts,
  `ensure_ascii=True`, `allow_nan=False`) du payload sans la clé `hash`.

`load_series_normalization` vérifie l'existence, le JSON/UTF-8, le schéma
complet, l'absence de booléens déguisés en nombres, la finitude, la positivité
des écarts-types, l'ordre et l'appartenance train-only des `batch_ids`, la
cohérence `n_series_values`, la forme du fingerprint, le layout et le hash.
Toute violation lève `NormalizationError` (ou `FileNotFoundError` si absent).

`load_or_fit_series_normalization` ajoute, lors d'un rechargement : égalité
exacte de `batch_ids`, `ddof`, `epsilon`, `max_rows_per_batch`, `source_layout`
et `dataset_fingerprint` recalculé sur les fichiers courants. En cas d'écart,
il exige un `--refit-normalization` explicite après vérification.

**Point d'attention documenté** : `created_at` fait partie du payload haché.
Deux fits sur les mêmes octets produisent les mêmes statistiques mais des hash
différents si l'horodatage diffère. Le hash est une empreinte d'intégrité du
document, pas un identifiant déterministe des seules statistiques. L'empreinte
du dataset, elle, est déterministe et fondée sur le contenu (SHA-256 de chaque
fichier, chemin relatif, taille).

**Coût de l'empreinte** : le calcul SHA-256 parcourt intégralement les batchs
de fit (1–28, soit ~2,79 Gio d'après le rapport de publication Kaggle) avant
chaque rechargement/validation. Sur Kaggle, cela ajoute une lecture complète
du train au démarrage (et une seconde passe lors d'un fit initial, après la
lecture des batchs pour les statistiques). C'est un compromis assumé
intégrité/coût, sans accès aux batchs 35–40.

### 3.4 Test de sauvegarde/rechargement indépendant

`tests/test_series_normalization_persistence.py` :

1. ajuste un normalizer synthétique sur batches 1–2 seulement ;
2. le sauvegarde dans un sous-répertoire neuf et vérifie l'absence de
   temporaires, le JSON strict et l'égalité du hash ;
3. lance un **interpréteur Python neuf** (`subprocess`) qui recharge le fichier
   via `load_series_normalization`, recalcule `normalization_hash` et restitue
   inputs/targets/métadonnées ; le test compare les valeurs au processus
   parent ;
4. vérifie qu'un payload invalide n'écrase pas un fichier existant, qu'un JSON
   malformé, un schéma incomplet, un `std` non fini/nul, un hash altéré ou des
   `batch_ids` hors train sont rejetés ;
5. vérifie qu'une modification du contenu du batch 1 (même ID, même nombre de
   lignes) change `dataset_fingerprint` et fait échouer le rechargement avec
   message « empreinte » ;
6. vérifie les incompatibilités explicites `ddof`, `epsilon`,
   `max_rows_per_batch`.

Résultat ciblé : **15 passed** sur ce fichier et les tests M2 de
reproductibilité/entraînement, puis **336 passed** sur la suite complète.

## 4. Audit de reproductibilité

| Exigence | Garantie effective après audit | Option configurée / preuve | Limites ou points de vigilance |
|---|---|---|---|
| Seeds Python/NumPy/PyTorch | `random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all` appelés avec `training.seed` | `seed_everything(seed, device, deterministic)` ; test comparant deux tirages successifs identiques | `PYTHONHASHSEED` n'affecte que les sous-processus Python, pas le hachage du processus déjà démarré |
| Déterminisme GPU | `training.deterministic: true` transmis ; `CUBLAS_WORKSPACE_CONFIG=:4096:8` posé par `setdefault` avant les opérations cuBLAS ; cudnn déterministe, benchmark désactivé | `cnn_experiment.py` passe le drapeau ; `deterministic: false` désactive explicitement les algorithmes déterministes (testé) | `torch.use_deterministic_algorithms(True, warn_only=True)` **avertit** au lieu d'échouer : pas de garantie bit-à-bit sur tous les noyaux/GPU ; aucun run CUDA réel n'a été lancé dans cet audit ; un `CUBLAS_WORKSPACE_CONFIG` préexistant n'est pas écrasé |
| Ordre fichiers/batches | `validate_allowed_batch_ids` trie et déduplique ; layout plat ou `train/`+`validation/` ; validation itérée sans shuffle ; entraînement mélangé via `torch.Generator` CPU initialisé avec `seed` | `SeriesSimulationDataset` ; `iter_batches` ; `--num-workers` refuse toute valeur ≠ 0 | L'état du générateur de shuffle et l'ordre inter-epoch ne sont pas sauvegardés dans un checkpoint (voir reprise) |
| Séparation train/validation | Config M2 impose exactement train 1–28 / validation 29–34 / test 35–40 ; `_validate_splits` vérifie disjointude, plages train/val, absence de test, `metadata.batch_ids == train`, `fit_on=train_only` ; `run_cnn_experiment` revalide le payload complet | `configs/models/m2_cnn1d.yaml`, `cnn_experiment.py`, tests sentinelle `batch_35.pt` | Aucune fuite de normalisation : fit exclusivement sur les batches train, validation seulement transformée |
| Normalisation sans fuite | Statistiques train-only ; validation transformée avec les stats train ; rechargement contrôlé par hash + empreinte de contenu | `fit_series_normalization`, `load_or_fit_series_normalization`, test validation décalée à +1000 | Le normalizer fit complet 1–28 et un smoke sous-échantillonné restent deux artefacts distincts : ne pas réutiliser un normalizer fit sur un autre `max_rows_per_batch` sans `--refit` (contrôlé par `load_or_fit`) |
| Hyperparamètres | `config.yaml` contient modèle/architecture, data/splits, training (seed, batch, epochs, patience, optimizer, lr, weight_decay, scheduler, grad_clip, device, deterministic), loss/beta/poids, normalisation, mode smoke, provenance | `cnn_experiment.py` : écriture `config.yaml` + paramètres MLflow + `config` dans le checkpoint | Les overrides CLI sont reflétés ; `config_source` indique le YAML chargé |
| Provenance Git / dirty | Tags `git_commit`, `git_branch`, `git_dirty` ; `lineage.json` (commit, branche, liste dirty, SHA-256 du diff) ; `git_diff.patch` | `collect_environment`, `tracking`, `lineage` | Un run sur arbre sale reste possible et marqué `git_dirty=true` ; `git diff HEAD` n'inclut pas les fichiers non suivis, donc `git_diff.patch` ne couvre pas les untracked ; pour un run de référence, partir d'un commit propre. Le smoke antérieur `a99872cc…` était sur arbre sale (`git_dirty=true`) et n'a pas été modifié |
| Version/hash dataset | Tags/params `dataset_id`, `dataset_version`, `split_name`, `dataset_hash` = empreinte de contenu des batchs de fit ; `n_train_batches`, `n_val_batches`, `n_train_rows`, `n_val_rows`, `max_rows_per_batch` | `normalization.metadata.dataset_fingerprint` ; publication Kaggle `boulbebabouchelliga/coenergy-development` v1 | L'empreinte est celle des batchs train de fit ; elle ne prétend pas hacher les manifests Kaggle ni les batchs de validation |
| Meilleur checkpoint | `best_model.pt` sauvegardé à chaque amélioration stricte de `val_loss` ; modèle rechargé depuis ce fichier puis prédictions/evaluation physiques ; copié dans les artefacts et `checkpoint/` MLflow, SHA-256 dans le résumé/params/tags | `Trainer.fit`, `cnn_experiment.py` | Le meilleur checkpoint correspond à la meilleure epoch du critère `val_loss` normalisée, pas nécessairement au meilleur MAE physique |
| Dernier checkpoint | `last_model.pt` sauvegardé à chaque epoch ; copié dans les artefacts et MLflow `checkpoint/` avec SHA-256 quand `save_last=true` ; aucun `last_model.pt` exigé/copié si `save_last=false` (testé) | `Trainer.save_last`, `cnn_experiment.py` | Le comportement est désormais cohérent avec `checkpointing.save_last` |
| Contenu des checkpoints | Modèle (`state_dict`), optimiseur, scheduler, config d'exécution, normalisation, normalisation de cibles, `model_config`, seed, commit Git, `best_val_loss`, epoch | `src/coenergy/training/checkpoint.py` | **Ne contient pas** : état RNG global, état du générateur de shuffle dataset, compteur d'epochs/historique complet, état `EarlyStopping`/`best_epoch`/`stopped_epoch` dans un format de reprise. `load_checkpoint` utilise `weights_only=False` (pickle) : ne charger que des checkpoints de confiance |
| Reprise d'entraînement | **Non supportée** : pas de fonction/CLI `--resume`, pas de restauration modèle+optimiseur+scheduler+early stopping+générateur à une epoch | Audit du code `Trainer`, `cnn_experiment.py`, `scripts/train_cnn1d.py` | `last_model.pt` est un artefact de reprise potentielle/récupération, pas une reprise complète exploitable aujourd'hui. Une réexécution repart de l'epoch 1 avec la graine configurée. Implémenter et tester une reprise (états RNG, itérateur, early stopping, historique) avant de s'appuyer dessus |
| Reproductibilité du run | Même code commit, mêmes données/normalizer/seed/config, même périphérique et noyaux déterministes attendus → ordre et initialisation reproductibles | Seeds + ordre des données + modèle initialisé après seeding | Temps d'epoch/durée varient naturellement ; déterminisme GPU non strict ; `auto` choisit CUDA si disponible et le périphérique effectif est journalisé |

## 5. Audit des métriques

### 5.1 Définitions, formules et unités

Source unique : `src/coenergy/evaluation/metrics.py` (réexportée par
`coenergy.training.metrics` pour compatibilité historique). Les 66 métriques
sont calculées sur des valeurs **physiques** (prédictions du modèle en unités
physiques et cibles physiques dénormalisées), jamais sur l'espace normalisé.
Soit `y` la vérité, `ŷ` la prédiction, `r = y - ŷ` et `e = |r|`.

| Métrique | Définition | Unité | Cas indéfini (retour `NaN`) |
|---|---|---|---|
| `mae` | `mean(|y - ŷ|)` | unité de la cible | tableau vide |
| `rmse` | `sqrt(mean((y - ŷ)²))` | unité de la cible | tableau vide |
| `r2` | `1 - sum((y-ŷ)²) / sum((y-mean(y))²)` | sans unité | vide ou `ss_tot <= 1e-12` (cible constante/quasi constante) |
| `cv_rmse` | `100 * rmse / |mean(y)|` | **%** | vide ou `|mean(y)| <= 1e-12` |
| `nmbe` | `100 * sum(y - ŷ) / sum(y)` | **%** | vide ou `|sum(y)| <= 1e-12` |
| `bias` | `mean(ŷ - y)` | unité de la cible | tableau vide |
| `residual_std` | `std(ŷ - y, ddof=0)` | unité de la cible | tableau vide |
| `p90_abs_error` | percentile 90 de `|y-ŷ|` (`np.percentile`, interpolation linéaire par défaut) | unité de la cible | tableau vide |
| `p95_abs_error` | percentile 95 de `|y-ŷ|` | unité de la cible | tableau vide |
| `p99_abs_error` | percentile 99 de `|y-ŷ|` | unité de la cible | tableau vide |
| `max_abs_error` | `max(|y-ŷ|)` | unité de la cible | tableau vide |

Unités des cibles (`TARGET_UNITS`, désormais aussi recopiées dans
`evaluation_summary.json` sous `units`) :

- `HLC`, `HLC_mit`, `HLC_ext` : **W/K** (somme cohérente : `HLC = HLC_mit +
  HLC_ext`) ;
- `tau_b`, `tau_n`, `tau_inf` : **h**.

Conventions de signe : `NMBE > 0` correspond à une sous-estimation moyenne
(`y > ŷ`) ; `bias` est de signe opposé (`ŷ - y`). `NMBE` n'applique pas de
correction de degrés de liberté. `R²` peut être négatif (modèle moins bon que
la moyenne de la validation), ce n'est pas une anomalie de calcul. Aucune MAPE
n'est calculée (instable près de zéro).

### 5.2 Agrégation et périmètre

- Les 6 cibles sont toujours dans l'ordre canonique `HLC`, `HLC_mit`,
  `HLC_ext`, `tau_b`, `tau_n`, `tau_inf`.
- `evaluate_all` produit exactement 11 × 6 = 66 clés
  `<métrique>_<cible>` ; `evaluate_predictions` vérifie le nombre attendu.
- L'agrégation est **globale par cible sur l'ensemble des lignes de
  validation concaténées** (batchs 29–34), pas une moyenne de métriques par
  batch. Les prédictions/truths sont collectées par `predict_physical` en
  float64 sur tout le split validation, dans l'ordre déterministe des batchs
  et des lignes (sans shuffle).
- `residual_statistics` et les CSV `validation_predictions.csv` /
  `validation_residuals.csv` utilisent le même signe `prédiction - vérité`.
- Les pertes d'entraînement (`train_loss`, `val_loss`) sont des Smooth L1 en
  espace **normalisé** : elles ne sont pas comparables numériquement aux
  métriques physiques ci-dessus.
- M2 ajoute 8 métriques au total journalisé (74 dans `metrics.json`) :
  - `pct_positive_<cible>` × 6 : pourcentage strict de valeurs `> 0` ;
  - `hlc_residual_max_abs = max |HLC - HLC_mit - HLC_ext|` ;
  - `hlc_residual_mae = mean(|HLC - HLC_mit - HLC_ext|)`.

### 5.3 Valeurs nulles, NaN et dénominateurs proches de zéro

- Chaque fonction de métrique renvoie `NaN` sur tableau vide ; les cas
  indéfinis (`r2` cible constante, `cv_rmse` moyenne quasi nulle, `nmbe` somme
  quasi nulle) renvoient `NaN` sans exception, avec un seuil
  `ZERO_TOLERANCE = 1e-12`.
- Un seuil de `1e-12` évite la division par zéro exacte mais ne protège pas
  contre une **instabilité numérique** si moyenne/somme réelle est très petite
  mais supérieure à `1e-12` : `cv_rmse` et `nmbe` peuvent alors devenir très
  grands ou sensibles au bruit. C'est particulièrement à surveiller pour
  `tau_*` si une politique de prédiction les rapprochait de zéro ; les cibles
  thermiques positives du jeu rendent le risque faible en pratique. Il n'y a
  pas de plancher arbitraire supplémentaire ni de MAPE.
- `evaluate_predictions` rejette avant calcul : cibles manquantes ou en trop,
  longueurs de cibles incohérentes, toute valeur non finie (NaN/Inf) dans
  truths ou prédictions, prédictions strictement négatives (`< 0`).
  Les métriques fonctionnelles propagent naturellement un NaN si appelées
  directement hors évaluateur.
- `EvaluationResult.nan_metrics` liste les 66 métriques non finies ;
  `EvaluationResult.ok = hlc_consistency.ok and not nan_metrics`.
  `evaluation_summary.json` expose désormais `nan_metrics`, `hlc_consistency`
  et `evaluation_ok`. Dans `metrics.json`, une valeur non finie est écrite
  `null` (`json_number`), et MLflow ne journalise que les métriques finies.
  **Point de vigilance** : le run peut se terminer avec
  `artifact_status=complete` même si une métrique physique est indéfinie
  (`nan_metrics` non vide, `evaluation_ok=false`) ; l'absence de NaN doit être
  vérifiée dans le résumé/`metrics.json`, pas seulement via le statut du run.
- Cas limite : `evaluate_predictions` sur des tableaux vides n'est pas bloqué
  par une exception dédiée (retourne `n_rows=0`, 66 NaN, `ok=false`) ; les
  splits/configurations non vides et le contrôle « aucune ligne » de
  l'entraînement empêchent ce cas dans le pipeline normal, mais un appel
  direct doit inspecter `ok`/`nan_metrics`.

### 5.4 Cohérence M0/M1 et positivité / HLC

- **M0/M1** : `scripts/train_baseline.py` et `scripts/train_mlp.py` passent par
  `evaluate_predictions` et la même source `coenergy.evaluation.metrics` ; les
  artefacts historiques M0/M1 inspectés contiennent bien 66 métriques, aucune
  valeur `null`, `hlc_consistency.ok=true`. Aucun de ces fichiers n'a été
  modifié. La réexport `coenergy.training.metrics` ne duplique aucune formule.
- **Positivité** : le CNN1D applique `Softplus` + plancher `1e-6` sur `Hb` et
  `CDT`, donc les sorties modèle sont strictement positives ; `HLC =
  sum(Hb)` est exact par construction. Le contrat `validate_model_output`
  accepte `>= 0` (rejette seulement `< 0`) et l'évaluateur physique fait de
  même (`< 0` rejeté). La métrique `pct_positive` est désormais stricte
  `> 0` : un zéro éventuel serait accepté par le contrat numérique mais
  compté comme **non positif** dans le taux. Les NaN produisent `NaN`, jamais
  un pourcentage artificiel.
- **Cohérence HLC** : `check_hlc_consistency` compare
  `HLC - HLC_mit - HLC_ext` en float64 avec les valeurs du modèle en float32 ;
  tolérance absolue `1e-3` (`CONSTRAINT_TOLERANCE`), `ok = max < tolerance`,
  `violation_rate` sur `erreur >= tolérance`. Les résidus `hlc_residual_*`
  donnent l'erreur max et la MAE sans seuil. Le smoke antérieur observait un
  résidu max de `7,629e-06`, cohérent avec l'arrondi float32.

### 5.5 Tableau récapitulatif des points de vigilance métriques

| Point | État |
|---|---|
| Définitions documentées et centralisées | OK (`metrics.py` + docstrings) |
| Unités explicites | OK dans `evaluation_summary.json` (`units`) ; `metrics.json` ne porte que les clés `<métrique>_<cible>` |
| Agrégation globale sur lignes de validation | OK, pas de moyenne de métriques par batch |
| Valeurs nulles / NaN | OK politique explicite et `nan_metrics`/`evaluation_ok` ; vérifier le résumé, `complete` ≠ toutes métriques finies |
| Dénominateurs quasi nuls | Seuil `1e-12`, pas de division par zéro ; instabilité résiduelle possible juste au-dessus du seuil |
| Cohérence M0/M1 | OK, source unique commune, artefacts historiques intacts |
| Positivité | Softplus + plancher `1e-6` ; évaluateur rejette `<0` ; `pct_positive` strict `>0` |
| Cohérence HLC | Exacte par construction, tolérance numérique `1e-3`, métriques résidu max/MAE |
| MAPE | Absente (choix documenté) |

## 6. Exploitabilité Kaggle

### 6.1 État vérifié des données

D'après `reports/kaggle_preparation/publication_report.md` (publication
antérieure, non modifiée par cet audit) :

- `boulbebabouchelliga/coenergy-development` version 1 `ready`, privé :
  37 fichiers (34 `.pt` + 3 manifestes), 3 386 505 405 octets, layouts
  `train/batch_1..28.pt` et `validation/batch_29..34.pt`, 34/34 SHA-256
  vérifiés ;
- `boulbebabouchelliga/coenergy-final-test` version 1 `ready`, privé :
  6 `.pt` (batches 35–40) + 3 manifestes, 6/6 SHA-256 vérifiés, aucun
  attachement notebook ;
- aucun notebook M2 n'existe actuellement (`notebooks/` vide) ; le notebook
  d'évaluation final doit rester séparé et ne jamais attacher
  `coenergy-final-test` au notebook de développement ;
- réserve connue conservée : licence `CC0-1.0` des datasets, à valider.

### 6.2 Compatibilité pipeline / dataset

- `SeriesSimulationDataset` et `fit_series_normalization` détectent
  automatiquement le layout `train/` + `validation/` ; `--data-dir` doit
  pointer sur la racine décompressée contenant ces deux sous-répertoires
  (`/kaggle/input/coenergy-development` après téléchargement/décompression).
- Les fichiers `manifests/` ne gênent pas la détection ; seuls les batchs
  1–34 sont ouverts. La garde refuse 35–40 avant toute construction de chemin/
  lecture.
- `scripts/kaggle/download_dataset.sh` télécharge dans un répertoire vide avec
  repli fichier par fichier ; `prepare_datasets.sh` copie/hache sans
  désérialiser et n'uploade pas ; `upload_development.sh` exige confirmation
  explicite ; `upload_final_test.sh` ne publie que le dataset et n'attache
  aucun notebook. Aucun script Python Kaggle n'existe dans `scripts/kaggle/`
  (scripts shell uniquement).

### 6.3 Points de vigilance opérationnels Kaggle

1. **Installation de l'environnement** : le dépôt s'appuie sur `uv` et
   `pyproject.toml` (`torch==2.6.0` via source CUDA). Un notebook Kaggle devra
   installer le paquet et ses dépendances (ou exposer `src/` via `PYTHONPATH`)
   sans casser le PyTorch CUDA fourni par l'environnement Kaggle. Cette
   installation n'a pas été exécutée ni validée à distance dans cet audit.
2. **Racine du projet** : `PROJECT_ROOT` est calculé depuis
   `src/coenergy/data/paths.py` (`parents[3]`). Le code doit être présent dans
   une arborescence de type dépôt (clone/archive extrait) ; les sorties par
   défaut (`reports/`, `checkpoints/`) sont relatives à cette racine. Sur
   Kaggle, utiliser des chemins explicites et persistants :
   `--data-dir /kaggle/input/coenergy-development`,
   `--output-dir /kaggle/working/...`, et ne compter que sur les artefacts
   MLflow/checkpoints copiés dans `/kaggle/working` ou téléchargés.
3. **Volume et I/O** : le design lazy conserve un seul batch normalisé en
   cache par partition, donc chaque epoch relit les 28 batchs train
   (~2,79 Gio) et les 6 batchs validation (~0,60 Gio) depuis le dataset
   monté, puis renormalise les séries ; l'évaluation finale relit la
   validation. À cela s'ajoute le hachage d'intégrité du normalizer
   (~2,79 Gio) au démarrage. C'est fonctionnel et maîtrisé en RAM (pic de
   l'ordre de quelques centaines de Mo pour un batch + cache), mais le débit
   disque/CPU peut devenir un facteur de durée sur 30 epochs ; à mesurer lors
   du premier run réel avant toute optimisation (pré-cache de partitions
   normalisées, etc.).
4. **MLflow sur Kaggle** : le store de référence est un file store local
   `mlruns/` résolu contre `PROJECT_ROOT` ; il est éphémère selon le contexte
   d'exécution Kaggle. Prévoir une sauvegarde/téléchargement des artefacts et
   checkpoints utiles. L'avertissement local antérieur `Malformed experiment
   '1'` vient d'un répertoire historique `mlruns/1/` du dépôt local et n'est
   pas lié au pipeline M2.
5. **Déterminisme GPU** : le run Kaggle doit partir d'un commit propre et
   consigner `git_commit`/`git_dirty` ; rappeler que le déterminisme GPU reste
   soumis à `warn_only=True` et aux noyaux CUDA utilisés.
6. **Séparation du test final** : ne jamais attacher `coenergy-final-test` au
   notebook de développement ; réserver un notebook/run dédié à l'évaluation
   finale avec le dataset test séparé.

## 7. Vérifications exécutées et intégrité du dépôt

- `uv run pytest -q` : **336 passed** (47,87 s lors de l'exécution complète
  finale après l'ajout du champ `evaluation_ok` ; aucune régression).
- `uv run ruff check src tests scripts` : **All checks passed!**
- `uv run ruff format --check src tests scripts` : **130 files already
  formatted**.
- Tests M2 spécifiques exécutés après corrections : modèle, dataset,
  normalisation, persistance indépendante, seeding, CLI, entraînement MLflow
  best/last, métriques et expérience complète synthétique.
- Aucun batch 35–40 ouvert : les fixtures sentinelles `batch_35.pt` restent
  intactes et les gardes `PermissionError` sont exercées.
- Aucun fichier `.pt`, aucun secret, aucun dataset Kaggle ajouté au dépôt.
- `baseline-reference` reste `d0f3fb6` ; fichiers M0/M1, runs historiques
  `reports/1975f…`/`5d0dcf…` et données sources non modifiés.
- Fichiers modifiés/créés par cet audit : `series_normalization.py`,
  `seeding.py`, `trainer.py`, `cnn_experiment.py`, `scripts/train_cnn1d.py`,
  `docs/reproducibility.md`, tests M2 (`test_cnn_training.py`,
  `test_series_normalization_persistence.py`,
  `test_reproducibility_m2.py`), et le présent rapport.

## 8. Recommandations avant le premier entraînement GPU complet

1. Committer ce lot d'audit sur `experiment/m2-cnn1d-kaggle`, vérifier
   `git status` propre, puis lancer le run complet depuis ce commit propre
   (pas depuis un arbre sale) afin que `git_dirty=false` et que
   `git_diff.patch` soit vide.
2. Sur Kaggle, préparer le notebook de développement avec le seul dataset
   `coenergy-development` (layout `train/` + `validation/`), installer le code
   et vérifier que `--device auto` sélectionne bien CUDA et que le log indique
   le périphérique attendu.
3. Lancer le run de référence M2 (30 epochs, patience 8, seed 42) avec des
   sorties sous `/kaggle/working`, puis vérifier : `evaluation_summary.json`
   (`evaluation_ok=true`, `nan_metrics=[]`, `hlc_consistency.ok=true`,
   `units`, hashes best/last), `metrics.json` (74 clés), `normalization.json`
   rechargeable et empreinte, `git_commit`/`git_dirty`, temps par epoch et
   pic mémoire/disque.
4. Avant d'exploiter une reprise sur incident, implémenter une vraie reprise
   (RNG global, générateur de shuffle, early stopping, historique, epoch) ou
   repartir d'un run complet reproductible ; ne pas considérer
   `last_model.pt` comme une reprise complète.
5. Comparer M2 à M0/M1 sur les 66 métriques physiques de validation 29–34
   uniquement, en gardant à l'esprit les conventions de signe NMBE/bias, les
   pourcentages `cv_rmse`/`nmbe`, l'absence de MAPE et les cas NaN.
6. Réserver l'évaluation finale 35–40 à une étape dédiée avec le dataset
   `coenergy-final-test` isolé ; confirmer ou remplacer la licence `CC0-1.0`
   selon la politique de données.
