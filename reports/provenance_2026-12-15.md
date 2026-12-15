# Provenance expérimentale et état Git propre — 2026-12-15

> Opération de sécurisation de la provenance avant M2.
> Aucun entraînement lancé. Aucun batch 35–40 accédé. Aucun modèle, checkpoint,
> run MLflow ou donnée modifié. Seuls des fichiers de documentation, de
> configuration de provenance et `.gitignore` ont été ajoutés/modifiés.

## 1. Audit avant commit

### 1.1 État Git observé

| Contrôle | Résultat |
|---|---|
| Branche courante | `baseline-reference` |
| HEAD avant opération | `53c60236774bdaf566f34827113fd3ae112cdbfb` |
| Synchronisation | `baseline-reference` à jour avec `origin/baseline-reference` |
| Modifications suivies | aucune (`git diff` et `git diff --cached` vides) |
| Fichiers non suivis | `plannn`, `reports/global_audit/` |
| Stash | aucun |

### 1.2 Fichiers non suivis examinés

- `plannn` : fichier texte local UTF-8 (72 Ko, lignes longues), jamais suivi
  dans l'historique Git, hors périmètre du projet. Il n'était pas couvert par
  `.gitignore` car le motif existant `plannn/` ne vise que les répertoires.
- `reports/global_audit/` : 9 livrables d'audit (Markdown/CSV), texte UTF-8,
  aucun binaire, aucune donnée `.pt`, aucun secret réel (le mot « secret » n'y
  apparaît que comme constat d'absence).

### 1.3 Exclusions explicites

- `plannn` : exclu par ajout de `/plannn` dans `.gitignore`.
- Données `.pt`, partitions Parquet, checkpoints, `mlruns/`, `data/processed/`,
  `artifacts/` : déjà exclus par `.gitignore` et non ajoutés.
- Secrets et fichiers locaux (`.env`, `*.bak`, `*.log`) : déjà exclus.

### 1.4 Aucune modification de code métier

`git diff` était vide avant l'opération : le refactoring, la CI et le gel de la
baseline sont déjà commités (`c4ff627`, `0db9df5`, `53c6023`). Il n'y avait
donc aucune modification de code en attente. Le commit de cette opération ne
contient que de la documentation, l'enregistrement de provenance et
l'exclusion de `plannn`.

## 2. Commit

Contenu ajouté explicitement, fichier par fichier (sans `git add -A`) :

| Fichier | Nature |
|---|---|
| `.gitignore` | exclusion explicite de `/plannn` |
| `configs/provenance_status.json` | statut de provenance machine |
| `reports/provenance_2026-12-15.md` | ce rapport |
| `reports/global_audit/*` | livrables de l'audit global (documentation) |

Le commit de provenance ne contient aucun code source, aucun modèle, aucune
donnée, aucun checkpoint, aucun run MLflow.

Le hash exact du commit de provenance est obtenu par :

```bash
git rev-parse HEAD
```

Il n'est pas auto-référencé dans ce fichier pour éviter une dépendance
circulaire (le hash dépend du contenu du fichier). Le commit de contenu de
référence reste `53c6023`.

## 3. Provenance MLflow

### 3.1 Principe respecté

Les runs M0/M1 historiques **n'ont pas été modifiés** et **ne sont pas
réattribués** au nouveau commit. Leurs tags MLflow conservent leur provenance
d'origine : `git_commit=6734a17`, `git_dirty=True`, `reference=baseline_v001`,
`frozen_at=2026-12-13T21:34:01+00:00`, `n_metrics=66`,
`regression_check=passed`, `batch_size=256` (M1).

### 3.2 Propriétés distinctes

| Propriété | Valeur | Signification |
|---|---|---|
| `source_commit_verified` | `false` | Le code source exact du run n'est pas un commit : le run porte `git_dirty=true` sur la base `6734a17` ; les fichiers non suivis au moment du run ne sont pas tous capturés par `git_diff.patch`. |
| `reproduced_from_commit` | `false` | Aucune reproduction n'a été exécutée depuis un commit. |
| `experiment_reference` | `null` | Aucune nouvelle référence d'expérience n'est créée : l'association code ↔ expérience n'est pas démontrée. |

Ces deux booléens ne sont **pas interchangeables** : un commit peut exister
(`source_commit_verified`) sans qu'aucune reproduction n'ait été exécutée
(`reproduced_from_commit`), et inversement. Ici, les deux sont faux.

### 3.3 Nouvelle métadonnée créée

`configs/provenance_status.json` enregistre :

- la baseline historique `baseline_v001` et son manifeste (hash inchangé) ;
- les runs M0/M1, leurs hashes et leur provenance d'origine ;
- l'état Git propre (commit de contenu `53c6023`, branche `baseline-reference`) ;
- les politiques appliquées (aucune réattribution, aucune reproduction, aucun
  entraînement, aucun accès test, aucune modification de checkpoint) ;
- les limites de reproductibilité.

## 4. Vérifications

### 4.1 Baseline historique intacte

| Élément | Hash observé | Statut |
|---|---|---|
| `configs/baseline_reference.json` | `2db02a494b6e686b5a429b288a5783fdc446d82871fc8da086e1882fd87f1a22` | inchangé |
| `data/processed/normalization.json` | `62999c06f038fca41a352f2d1d146bde7200ded23407e754d050fdb1b8d9094a` | inchangé |
| `data/manifests/dataset_manifest.json` | `bbdfd9be18bd893475176b90180a62b62b85db5d290d6d7671f2cf8657586984` | inchangé |
| Métriques M0 | `08b6e6d061a74426d0b68f26d27fb78d924c1f7830ae584f15e286650dee6b42` | inchangé |
| Métriques M1 | `40cf7f8151c5219523379d73853510a4edda60311b91537042802768b44cc7ba` | inchangé |
| Checkpoint M1 | `72537609564e4a6fa6707dedfa24363c25a326e593399eced90c581bae8d4876` | inchangé |

### 4.2 Tags historiques préservés

Les tags MLflow des runs M0/M1 sont inchangés (lecture seule). Aucun tag Git
n'existe dans le dépôt ; aucun tag n'a été créé ou déplacé.

### 4.3 Absence d'accès et d'entraînement

- Aucun batch 35–40 chargé, inspecté ou statistiqué.
- Aucun entraînement M0/M1/M2 lancé.
- Aucun checkpoint lu en écriture ni modifié.
- Aucun run MLflow créé, modifié ou supprimé.

### 4.4 État final

- Commit de provenance créé sur `baseline-reference`.
- Arbre de travail propre après commit (hors `plannn`, désormais ignoré).
- Branche poussée sur `origin/baseline-reference`.
- HEAD, hash et synchronisation vérifiés après push.

## 5. Limites de reproductibilité

1. Les runs M0/M1 portent `git_dirty=true` : le code exact n'est pas un commit.
   Le commit `53c6023` contient le refactoring/CI/gel, mais l'égalité avec
   l'état source du run n'est pas prouvée.
2. Aucune reproduction n'a été exécutée : `reproduced_from_commit=false`.
3. Le déterminisme GPU n'est pas strict (`warn_only=True`) : une reproduction
   future devra être comparée avec tolérance.
4. La provenance est désormais **documentée et honnête**, mais elle reste
   **non vérifiée** : c'est un préalable à M2, pas une preuve de
   reproductibilité.

## 6. Conclusion

L'état Git est propre et poussé. La baseline historique `baseline_v001` est
intacte (manifeste, hashes, checkpoint, tags). Les runs M0/M1 conservent leur
provenance d'origine et ne sont pas artificiellement associés au nouveau
commit. La nouvelle métadonnée `configs/provenance_status.json` indique
explicitement :

```
source_commit_verified=false
reproduced_from_commit=false
experiment_reference=null
```

Aucune nouvelle référence d'expérience n'est créée tant qu'une reproduction
réelle depuis un commit n'aura pas été exécutée.
