"""Exploration des données de base — aucune transformation."""
from pathlib import Path
import torch
import numpy as np
from scipy.stats import skew, kurtosis
from util_assessement import load_single_batch

# ============================================================
# 1. CHARGER UN BATCH
# ============================================================
b = load_single_batch("batch_1.pt")

print("=" * 70)
print("1. STRUCTURE D'UN BATCH")
print("=" * 70)
print(f"N simulations     : {b.HLC.shape[0]}")
print(f"T pas temporels   : {b.indoor_temperature.shape[1]}")
print(f"HLC               : {tuple(b.HLC.shape)}  dtype={b.HLC.dtype}")
print(f"Hb                : {tuple(b.Hb.shape)}  dtype={b.Hb.dtype}")
print(f"CDT               : {tuple(b.CDT.shape)}  dtype={b.CDT.dtype}")
print(f"indoor_temperature: {tuple(b.indoor_temperature.shape)}")
print(f"indoor_U          : {tuple(b.indoor_U.shape)}")
print(f"solicitation      : {tuple(b.solicitation.shape)}")
print(f"\nHb_labels : {b.Hb_labels}")

# ============================================================
# 2. UNE SIMULATION CONCRÈTE
# ============================================================
i = 0
print("\n" + "=" * 70)
print(f"2. SIMULATION {i} — VALEURS BRUTES")
print("=" * 70)
print(f"HLC      = {b.HLC[i].item():.2f} W/K")
print(f"HLC_mit  = {b.Hb[i, 0].item():.2f} W/K  (Hb[:, 0])")
print(f"HLC_ext  = {b.Hb[i, 1].item():.2f} W/K  (Hb[:, 1])")
print(f"tau_b    = {b.CDT[i, 0].item():.2f} h")
print(f"tau_n    = {b.CDT[i, 1].item():.2f} h")
print(f"tau_inf  = {b.CDT[i, 2].item():.2f} h")
print(f"\nVérification : {b.Hb[i, 0].item():.2f} + {b.Hb[i, 1].item():.2f} "
      f"= {b.Hb[i].sum().item():.2f}  (HLC = {b.HLC[i].item():.2f})")

print(f"\nT_int[:10] : {[f'{x:.1f}' for x in b.indoor_temperature[i, :10].tolist()]}")
print(f"U[:10]     : {[f'{x:.1f}' for x in b.indoor_U[i, :10].tolist()]}")

# ============================================================
# 3. STATISTIQUES SUR LES 6 CIBLES
# ============================================================
print("\n" + "=" * 70)
print("3. STATISTIQUES DES 6 CIBLES (sur 50 000 simulations)")
print("=" * 70)
print(f"{'Cible':10s} {'min':>10s} {'max':>10s} {'mean':>10s} {'std':>10s} "
      f"{'median':>10s} {'skew':>8s} {'kurt':>8s}")
targets = [
    ("HLC", b.HLC),
    ("HLC_mit", b.Hb[:, 0]),
    ("HLC_ext", b.Hb[:, 1]),
    ("tau_b", b.CDT[:, 0]),
    ("tau_n", b.CDT[:, 1]),
    ("tau_inf", b.CDT[:, 2]),
]
for name, t in targets:
    arr = t.numpy()
    print(f"{name:10s} {arr.min():10.2f} {arr.max():10.2f} {arr.mean():10.2f} "
          f"{arr.std():10.2f} {np.median(arr):10.2f} {skew(arr):8.3f} {kurtosis(arr):8.3f}")

# ============================================================
# 4. CONTRAINTE PHYSIQUE
# ============================================================
print("\n" + "=" * 70)
print("4. CONTRAINTE PHYSIQUE : HLC = HLC_mit + HLC_ext")
print("=" * 70)
ecart = (b.HLC - b.Hb.sum(dim=1)).abs()
print(f"Écart max    : {ecart.max().item():.6e}")
print(f"Écart moyen  : {ecart.mean().item():.6e}")
print(f"Écart médian : {ecart.median().item():.6e}")
if ecart.max().item() < 1e-3:
    print("→ CONTRAINTE EXACTE (bruit numérique float32)")
else:
    print("→ CONTRAINTE APPROXIMATIVE")

# ============================================================
# 5. POSITIVITÉ ET NaN
# ============================================================
print("\n" + "=" * 70)
print("5. POSITIVITÉ ET NaN")
print("=" * 70)
print(f"Hb min  : {b.Hb.min().item():.6f}")
print(f"CDT min : {b.CDT.min().item():.6f}")
print(f"HLC min : {b.HLC.min().item():.6f}")
print(f"Hb max  : {b.Hb.max().item():.2f}")
print(f"CDT max : {b.CDT.max().item():.2f}")
for name, t in [("HLC", b.HLC), ("Hb", b.Hb), ("CDT", b.CDT),
                ("T_int", b.indoor_temperature), ("U", b.indoor_U)]:
    print(f"{name:6s}: NaN={torch.isnan(t).sum().item()}, Inf={torch.isinf(t).sum().item()}")

# ============================================================
# 6. DISTRIBUTION DES ENTRÉES
# ============================================================
print("\n" + "=" * 70)
print("6. DISTRIBUTION DES ENTRÉES (T_int, U)")
print("=" * 70)
T_all = b.indoor_temperature.numpy().flatten()
U_all = b.indoor_U.numpy().flatten()
print(f"T_int : min={T_all.min():.2f}  max={T_all.max():.2f}  "
      f"mean={T_all.mean():.2f}  std={T_all.std():.2f}  "
      f"median={np.median(T_all):.2f}")
print(f"U     : min={U_all.min():.2f}  max={U_all.max():.2f}  "
      f"mean={U_all.mean():.2f}  std={U_all.std():.2f}  "
      f"median={np.median(U_all):.2f}")
print(f"\nU = 0 (OFF) : {100 * (U_all == 0).mean():.1f}% des pas")
print(f"U > 0 (ON)  : {100 * (U_all > 0).mean():.1f}% des pas")
print(f"Valeurs uniques de U : {len(np.unique(U_all))}")

# ============================================================
# 7. LES 4 PARAMÈTRES ACTIFS
# ============================================================
print("\n" + "=" * 70)
print("7. LES 4 PARAMÈTRES DE SOLICITATION ACTIFS")
print("=" * 70)
for i, name in enumerate(b.solicitation_field_names):
    col = b.solicitation[:, i]
    if col.std().item() > 1e-6:
        print(f"[{i:2d}] {name:30s}: min={col.min():10.3f}  max={col.max():10.3f}  "
              f"mean={col.mean():10.3f}  std={col.std():10.3f}")

# ============================================================
# 8. CORRÉLATIONS ENTRE CIBLES
# ============================================================
print("\n" + "=" * 70)
print("8. CORRÉLATIONS ENTRE CIBLES")
print("=" * 70)
names = ["HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"]
import pandas as pd
df = pd.DataFrame({n: t.numpy() for n, t in targets})
corr = df.corr()
print(corr.round(3).to_string())

# ============================================================
# 9. EXEMPLE DE 3 SIMULATIONS DIFFÉRENTES
# ============================================================
print("\n" + "=" * 70)
print("9. EXEMPLE DE 3 SIMULATIONS (min, median, max de HLC)")
print("=" * 70)
idx_min = b.HLC.argmin().item()
idx_med = b.HLC.argsort()[len(b.HLC)//2].item()
idx_max = b.HLC.argmax().item()
for label, idx in [("MIN", idx_min), ("MED", idx_med), ("MAX", idx_max)]:
    print(f"\n--- {label} (sim {idx}) ---")
    print(f"  HLC={b.HLC[idx]:.1f}  HLC_mit={b.Hb[idx,0]:.1f}  HLC_ext={b.Hb[idx,1]:.1f}")
    print(f"  tau_b={b.CDT[idx,0]:.1f}  tau_n={b.CDT[idx,1]:.1f}  tau_inf={b.CDT[idx,2]:.1f}")
    print(f"  T_int[:5]={[f'{x:.1f}' for x in b.indoor_temperature[idx,:5].tolist()]}")
    print(f"  U[:5]    ={[f'{x:.0f}' for x in b.indoor_U[idx,:5].tolist()]}")

print("\n" + "=" * 70)
print("EXPLORATION TERMINÉE")
print("=" * 70)
