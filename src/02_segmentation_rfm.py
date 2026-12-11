
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. Définition des chemins
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "online_retail_clean.csv"
OUTPUT_PATH = ROOT / "data" / "processed"
FIGURES_PATH = ROOT / "results" / "figures"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
FIGURES_PATH.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. Chargement des données nettoyées
# ==========================================

print("Chargement des données nettoyées...")

df = pd.read_csv(DATA_PATH)

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["CustomerID"] = df["CustomerID"].astype(int)

print("Dimensions :", df.shape)
print("Nombre de clients :", df["CustomerID"].nunique())

# ==========================================
# 3. Définition de la date de référence
# ==========================================

# On prend le lendemain de la dernière transaction
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

print("\nDate de référence :", reference_date)

# ==========================================
# 4. Calcul des indicateurs RFM
# ==========================================

rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate",
             lambda dates: (reference_date - dates.max()).days),

    Frequency=("InvoiceNo", "nunique"),

    Monetary=("TotalPrice", "sum")
)

# Arrondir les montants
rfm["Monetary"] = rfm["Monetary"].round(2)

# ==========================================
# 5. Exploration du tableau RFM
# ==========================================

print("\n--- Aperçu du tableau RFM ---")
print(rfm.head(10))

print("\n--- Statistiques descriptives RFM ---")
print(rfm.describe())

print("\n--- Vérification des valeurs manquantes ---")
print(rfm.isnull().sum())

print("\nNombre de clients dans le tableau RFM :", len(rfm))

# ==========================================
# 6. Enregistrement du tableau RFM
# ==========================================

rfm_path = OUTPUT_PATH / "customer_rfm.csv"

rfm.to_csv(rfm_path)

print("\nTableau RFM enregistré :", rfm_path)

# ==========================================
# 7. Visualisation des variables RFM
# ==========================================

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

sns.histplot(rfm["Recency"], bins=30, ax=axes[0])
axes[0].set_title("Distribution de Recency")

sns.histplot(rfm["Frequency"], bins=30, ax=axes[1])
axes[1].set_title("Distribution de Frequency")

sns.histplot(rfm["Monetary"], bins=30, ax=axes[2])
axes[2].set_title("Distribution de Monetary")

plt.tight_layout()
plt.savefig(FIGURES_PATH / "distributions_rfm.png")
plt.close()

print("\nGraphique RFM enregistré.")

print("\n================================")
print("CONSTRUCTION RFM TERMINÉE !")
print("================================")
