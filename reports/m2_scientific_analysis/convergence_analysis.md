# Phase F1 — Diagnostic de convergence M2 CNN1D

> Run `4c078872c82a4a88bf669e44cb1bb0d0`, commit `ab14dcc`, 30 epochs,
> patience 8, seed 42. Aucun nouvel entraînement.
> Source : `training_history.csv`, `evaluation_summary.json`,
> `metrics.json`, logs. Figures :
> [13_convergence_losses.png](figures/13_convergence_losses.png),
> [14_convergence_lr_gradnorm.png](figures/14_convergence_lr_gradnorm.png).
> Table enrichie : [convergence_history_enriched.csv](tables/convergence_history_enriched.csv).

## 1. Faits observés

| Élément | Valeur |
|---|---|
| Epochs exécutés / maximum | 30 / 30 |
| Epoch 1 : train loss / val loss | 1,568162 / 1,558396 |
| Dernière epoch (30) : train / val | 1,051261 / 1,045791 |
| Meilleure epoch | **30** (`val_loss = 1,0457907`) |
| Early stopping (patience 8) | **non déclenché** |
| Écart final val − train | `−0,005470` |
| Nouvelles meilleures epochs | 13 : 1,2,3,4,5,8,12,16,21,26,27,29,30 |
| Moyenne / écart-type de `val_loss` | 1,38078 / 0,37527 |
| Pics de `val_loss` | epoch 13 : 2,864 ; epoch 18 : 2,127 ; epoch 20 : 1,788 ; epoch 10 : 1,700 ; epoch 9 : 1,626 |
| Changements de LR | epoch 20 : `5e-4` ; epoch 25 : `2,5e-4` |
| Norme de gradient | max 28,70 (epoch 6), finale 16,62, moyenne 5 dernières 16,17 |
| Durée par epoch | moyenne 85,31 s ; min 84,44 s ; max 86,65 s |
| Dernière progression val | epoch 27→30 : `1,057470 → 1,045791` (`−0,01168`, −1,10 %) |
| Moyenne val 10 dernières epochs | 1,10699 |

## 2. Lecture de la convergence

### 2.1 Perte d'entraînement

La perte d'entraînement décroît de façon **monotone** sur les 30 epochs
(1,568 → 1,051), sans plateau net. La norme de gradient augmente jusqu'à
l'epoch 6 (28,70), puis diminue globalement jusqu'à ~16–17 en fin de run,
avec des fluctuations.

### 2.2 Perte de validation

La perte de validation est **beaucoup plus bruitée** que la perte
d'entraînement : elle alterne baisses et pics isolés importants (jusqu'à
2,864 à l'epoch 13 alors que la perte d'entraînement continue de baisser).
Malgré ce bruit, elle atteint son minimum à l'epoch 30, avec une amélioration
sur les 3 dernières epochs (`−0,01168`).

### 2.3 Learning rate et ReduceLROnPlateau

Le learning rate reste à `1e-3` jusqu'à l'epoch 19, puis passe à `5e-4` à
l'epoch 20 et `2,5e-4` à l'epoch 25. Les réductions coïncident avec des
périodes de `val_loss` élevée ; après chaque réduction, la validation reprend
une tendance baissière. Cela est cohérent avec le rôle régulateur de
`ReduceLROnPlateau` (factor 0,5, patience 3).

### 2.4 Sélection du checkpoint

Le run a enregistré 13 améliorations successives du meilleur `val_loss`.
Comme la dernière amélioration survient à l'epoch 30, `best_model.pt` et
`last_model.pt` sont tous deux l'epoch 30 et leurs poids sont identiques
(vérifié). Il n'y a donc pas eu de sélection d'un checkpoint antérieur plus
stable : le « meilleur » modèle est simplement le dernier.

## 3. Budget de 30 epochs : suffisant ou insuffisant ?

**Fait :** la meilleure epoch est la 30/30, l'early stopping (patience 8) n'a
jamais été déclenché, et la validation s'améliorait encore sur les dernières
epochs. Le plafond de 30 epochs était une contrainte de configuration
approuvée et budgétée, pas le résultat d'une courbe de convergence observée.

**Hypothèse raisonnable :** le budget d'epochs est **probablement insuffisant
ou au mieux juste** ; le modèle n'avait pas atteint son plateau de validation
en fin de run (sous-entraînement possible). Cela reste une hypothèse : un
run unique, un seul seed, une validation bruitée et aucune courbe au-delà de
30 epochs ne permettent pas de garantir qu'un entraînement plus long
améliorerait la performance de généralisation.

**Élément rassurant :** il n'y a **pas de signe franc de surapprentissage**
en fin de run : l'écart val − train final est négatif (`−0,00547`) et la
perte d'entraînement continue de décroître. Le risque principal identifié
est donc plutôt le sous-entraînement / budget saturé que l'overfitting.

## 4. Recommandations (sans lancer de nouvel entraînement)

1. Pour une future phase d'entraînement **autorisée et pré-enregistrée**,
   envisager un plafond d'epochs plus élevé (par exemple 50–80) avec la même
   patience ou une patience adaptée, en gardant le même split et le même seed
   pour la comparabilité.
2. Surveiller le bruit de validation : envisager un lissage ou une règle de
   sélection du meilleur checkpoint plus robuste (par ex. moyenne mobile) —
   à décider avant tout nouveau run, pas a posteriori.
3. Ne pas modifier les hyperparamètres du run actuel : le run `4c078872…`
   reste la référence avec 30 epochs maximum.
4. Conserver le suivi `ReduceLROnPlateau` et de la norme de gradient pour
   détecter d'éventuelles instabilités.

## 5. Conclusion

La convergence est **réelle mais incomplète** : la perte d'entraînement
diminue régulièrement, la validation atteint son minimum à la dernière epoch
malgré un bruit marqué, et l'early stopping n'a pas eu l'occasion de se
déclencher. Le run est techniquement valide, mais le budget de 30 epochs
n'a pas permis d'observer un plateau de généralisation. Toute prolongation
doit faire l'objet d'une décision et d'une configuration explicites hors de
cette phase F1.
