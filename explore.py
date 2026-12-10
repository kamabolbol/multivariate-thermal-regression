"""
Exploration visuelle et statistique d'un batch coEnergy.
Produit des figures dans figures/ et affiche les stats clés.
"""
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from util_assessement import load_single_batch

# Configuration
plt.style.use("seaborn-v0_8")
sns.set_palette("husl")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

# ============================================================
# 1. CHARGER UN BATCH
# ============================================================
batch_file = Path("batch_1.pt")
print(f"Chargement de {batch_file}...")
b = load_single_batch(batch_file)

N = b.HLC.shape[0]
T = b.indoor_temperature.shape[1]
print(f"N = {N}, T = {T}\n")

# Noms lisibles
targets = {
    "HLC": b.HLC.numpy(),
    "HLC_mit": b.Hb[:, 0].numpy(),
    "HLC_ext": b.Hb[:, 1].numpy(),
    "tau_b": b.CDT[:, 0].numpy(),
    "tau_n": b.CDT[:, 1].numpy(),
    "tau_inf": b.CDT[:, 2].numpy(),
}

# ============================================================
# 2. STATISTIQUES DESCRIPTIVES
# ============================================================
print("=" * 70)
print("STATISTIQUES DESCRIPTIVES DES 6 CIBLES")
print("=" * 70)
print(f"{'Cible':10s} {'min':>10s} {'max':>10s} {'mean':>10s} {'std':>10s} "
      f"{'median':>10s} {'skew':>10s} {'kurt':>10s}")
for name, arr in targets.items():
    from scipy.stats import skew, kurtosis
    print(f"{name:10s} {arr.min():10.3f} {arr.max():10.3f} {arr.mean():10.3f} "
          f"{arr.std():10.3f} {np.median(arr):10.3f} {skew(arr):10.3f} {kurtosis(arr):10.3f}")

# ============================================================
# 3. FIGURE 1 — HISTOGRAMMES DES 6 CIBLES
# ============================================================
print("\n→ Figure 1 : histogrammes des cibles...")
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (name, arr) in zip(axes.flat, targets.items()):
    ax.hist(arr, bins=60, edgecolor="black", alpha=0.7)
    ax.set_title(f"Distribution de {name}")
    ax.set_xlabel(f"{name} ({'W/K' if 'HLC' in name else 'h'})")
    ax.set_ylabel("Nombre de simulations")
    ax.axvline(arr.mean(), color="red", linestyle="--", label=f"mean={arr.mean():.2f}")
    ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "01_histogrammes_cibles.png", dpi=150)
plt.close()

# ============================================================
# 4. FIGURE 2 — SÉRIES TEMPORELLES (5 simulations)
# ============================================================
print("→ Figure 2 : séries temporelles...")
fig, axes = plt.subplots(5, 2, figsize=(15, 12), sharex=True)
time = np.arange(T) * 2 / 60  # en heures (Δt = 2 min)
for i in range(5):
    axes[i, 0].plot(time, b.indoor_temperature[i].numpy(), color="tab:blue")
    axes[i, 0].set_ylabel("T_int (°C)")
    axes[i, 0].set_title(f"Sim {i} — HLC={targets['HLC'][i]:.1f} W/K")
    axes[i, 0].grid(alpha=0.3)

    axes[i, 1].plot(time, b.indoor_U[i].numpy(), color="tab:orange")
    axes[i, 1].set_ylabel("U (W)")
    axes[i, 1].set_title(f"Sim {i} — U(t)")
    axes[i, 1].grid(alpha=0.3)
axes[-1, 0].set_xlabel("Temps (h)")
axes[-1, 1].set_xlabel("Temps (h)")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_series_temporelles.png", dpi=150)
plt.close()

# ============================================================
# 5. FIGURE 3 — MATRICE DE CORRÉLATION
# ============================================================
print("→ Figure 3 : matrice de corrélation...")
import pandas as pd
df = pd.DataFrame(targets)
# Ajouter les 12 paramètres de sollicitation
for i, name in enumerate(b.solicitation_field_names):
    df[name] = b.solicitation[:, i].numpy()

corr = df.corr()
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, ax=ax,
            cbar_kws={"label": "Corrélation de Pearson"})
ax.set_title("Matrice de corrélation — cibles + 12 paramètres de sollicitation")
plt.tight_layout()
plt.savefig(FIG_DIR / "03_matrice_correlation.png", dpi=150)
plt.close()

# Corrélations avec les cibles (top 5 par cible)
print("\n--- Corrélations avec les cibles ---")
for target in ["HLC", "tau_b", "tau_n", "tau_inf"]:
    top = corr[target].drop(target).abs().sort_values(ascending=False).head(5)
    print(f"\n{target} :")
    for feat, val in top.items():
        print(f"  {feat:30s} : {corr[target][feat]:+.3f}")

# ============================================================
# 6. FIGURE 4 — CONTRAINTE PHYSIQUE : HLC vs sum(Hb)
# ============================================================
print("\n→ Figure 4 : contrainte physique...")
hb_sum = targets["HLC_mit"] + targets["HLC_ext"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(targets["HLC"], hb_sum, s=1, alpha=0.3)
axes[0].plot([targets["HLC"].min(), targets["HLC"].max()],
             [targets["HLC"].min(), targets["HLC"].max()], "r--", label="y=x")
axes[0].set_xlabel("HLC (W/K)")
axes[0].set_ylabel("HLC_mit + HLC_ext (W/K)")
axes[0].set_title("Contrainte physique : HLC vs sum(Hb)")
axes[0].legend()

ecart = np.abs(targets["HLC"] - hb_sum)
axes[1].hist(ecart, bins=100, edgecolor="black")
axes[1].set_xlabel("|HLC - sum(Hb)| (W/K)")
axes[1].set_ylabel("Nombre de simulations")
axes[1].set_title(f"Écart — max={ecart.max():.2e}, mean={ecart.mean():.2e}")
axes[1].set_yscale("log")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_contrainte_physique.png", dpi=150)
plt.close()

print(f"Écart max HLC vs sum(Hb) : {ecart.max():.6e}")
print(f"Écart moyen              : {ecart.mean():.6e}")

# ============================================================
# 7. FIGURE 5 — BOXPLOTS DES 12 PARAMÈTRES
# ============================================================
print("\n→ Figure 5 : boxplots des 12 paramètres de sollicitation...")
fig, axes = plt.subplots(3, 4, figsize=(18, 10))
for i, (ax, name) in enumerate(zip(axes.flat, b.solicitation_field_names)):
    ax.boxplot(b.solicitation[:, i].numpy(), vert=True)
    ax.set_title(f"[{i}] {name}")
    ax.set_ylabel("Valeur")
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "05_boxplots_solicitation.png", dpi=150)
plt.close()

# Stats des 12 paramètres
print("\n--- Stats des 12 paramètres de sollicitation ---")
print(f"{'#':>2s} {'Nom':30s} {'min':>10s} {'max':>10s} {'mean':>10s} {'std':>10s}")
for i, name in enumerate(b.solicitation_field_names):
    col = b.solicitation[:, i]
    print(f"{i:2d} {name:30s} {col.min():10.3f} {col.max():10.3f} "
          f"{col.mean():10.3f} {col.std():10.3f}")

# ============================================================
# 8. FIGURE 6 — HLC vs paramètres clés
# ============================================================
print("\n→ Figure 6 : HLC vs paramètres de sollicitation...")
key_params = ["max_power_wat", "prbs_min_duration_hours",
              "prbs_max_duration_hours", "prbs_probability_on",
              "start_amplitude_wat", "end_amplitude_wat",
              "start_period_hours", "end_period_hours"]
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
param_to_idx = {name: i for i, name in enumerate(b.solicitation_field_names)}
for ax, pname in zip(axes.flat, key_params):
    if pname not in param_to_idx:
        ax.axis("off")
        continue
    idx = param_to_idx[pname]
    ax.scatter(b.solicitation[:, idx].numpy(), targets["HLC"], s=1, alpha=0.2)
    ax.set_xlabel(pname)
    ax.set_ylabel("HLC (W/K)")
    ax.set_title(f"HLC vs {pname}")
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "06_hlc_vs_solicitation.png", dpi=150)
plt.close()

# ============================================================
# 9. RÉSUMÉ FINAL
# ============================================================
print("\n" + "=" * 70)
print("RÉSUMÉ")
print("=" * 70)
print(f"Figures sauvegardées dans {FIG_DIR.resolve()}")
for f in sorted(FIG_DIR.glob("*.png")):
    print(f"  - {f.name}")
print("\nProchaine étape : ouvrir les figures et interpréter.")
