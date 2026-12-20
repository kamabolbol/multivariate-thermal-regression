# Décision P12 — Physics-informed learning conditionnel

- Date : 2026-12-16
- Statut : **désactivé par décision documentée** (`no_approved_extra_constraint`)
- Référence : `configs/protocols/physics_informed_v001.yaml`

## Constat

Les seules contraintes physiques validées et déjà imposées par le contrat modèle sont :

1. la positivité de toutes les sorties ;
2. l'identité exacte `HLC = HLC_mit + HLC_ext`.

Aucune relation physique supplémentaire (par exemple une loi de bilan thermique
paramétrique, une monotonie ou une contrainte de dérivée) n'a été proposée avec
unités, domaine de validité, hypothèses et impact attendu dans les documents
scientifiques validés.

## Décision

Aucune pénalité supplémentaire n'est implémentée ni activée. Le module
`src/coenergy/training/physics_regularizers.py` n'expose qu'un portail de refus :
toute demande de régulariseur est rejetée tant qu'aucune contrainte n'est
approuvée. Les modèles, pertes et sorties restent inchangés.

## Condition de réouverture

Toute réouverture exige : (i) une proposition scientifique écrite précisant la
relation, les unités, les hypothèses et la validité ; (ii) une décision humaine
explicite ; (iii) une ablation isolée sur le split interne 1–28 (jamais 29–34
pour la sélection, jamais 35–40).
