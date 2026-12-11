
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. DEFINITION DES CHEMINS
# ==========================================

# Chemin racine du projet
ROOT = Path(__file__).resolve().parent.parent

# Chemins des fichiers
DATA_PATH = ROOT / "data" / "raw" / "Online Retail.xlsx"
OUTPUT_PATH = ROOT / "data" / "processed"
FIGURES_PATH = ROOT / "results" / "figures"

# Creation des dossiers s'ils n'existent pas
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
FIGURES_PATH.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. VERIFICATION ET CHARGEMENT DES DONNEES
# ==========================================

print("=" * 50)
print("EXPLORATION ET NETTOYAGE DES DONNEES")
print("=" * 50)

# Verifier l'existence du fichier Excel
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {DATA_PATH}"
    )

print("\nChargement du dataset...")

df = pd.read_excel(DATA_PATH)

print("\nDataset charge avec succes !")
print("Dimensions initiales :", df.shape)

# Verifier la presence des colonnes necessaires
required_columns = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes dans le dataset : {missing_columns}"
    )


# ==========================================
# 3. EXPLORATION INITIALE
# ==========================================

print("\n--- Apercu des donnees ---")
print(df.head())

print("\n--- Informations generales ---")
df.info()

print("\n--- Statistiques descriptives ---")
print(df.describe(include="all"))

print("\n--- Valeurs manquantes ---")
print(df.isnull().sum())

print("\n--- Nombre de doublons ---")
print(df.duplicated().sum())

print("\n--- Noms des colonnes ---")
print(df.columns.tolist())


# ==========================================
# 4. NETTOYAGE DES DONNEES
# ==========================================

df_clean = df.copy()

# Supprimer les doublons
df_clean = df_clean.drop_duplicates()

# Supprimer les lignes sans identifiant client
df_clean = df_clean.dropna(subset=["CustomerID"])

# Supprimer les factures annulees
df_clean = df_clean[
    ~df_clean["InvoiceNo"].astype(str).str.startswith("C")
]

# Supprimer les quantites negatives ou nulles
df_clean = df_clean[df_clean["Quantity"] > 0]

# Supprimer les prix negatifs ou nuls
df_clean = df_clean[df_clean["UnitPrice"] > 0]

# Convertir les dates
df_clean["InvoiceDate"] = pd.to_datetime(
    df_clean["InvoiceDate"]
)


# ==========================================
# 5. FEATURE ENGINEERING
# ==========================================

# Calculer le montant total de chaque ligne
df_clean["TotalPrice"] = (
    df_clean["Quantity"] * df_clean["UnitPrice"]
)

# Extraire le mois et l'annee
df_clean["Year"] = df_clean["InvoiceDate"].dt.year
df_clean["Month"] = df_clean["InvoiceDate"].dt.month


# ==========================================
# 6. DETECTION DES VALEURS EXTREMES
# ==========================================

Q1 = df_clean["TotalPrice"].quantile(0.25)
Q3 = df_clean["TotalPrice"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df_clean[
    (df_clean["TotalPrice"] < lower_bound) |
    (df_clean["TotalPrice"] > upper_bound)
]

print("\n--- Detection des outliers ---")
print("Nombre de valeurs extremes :", len(outliers))
print("Borne inferieure :", lower_bound)
print("Borne superieure :", upper_bound)

# Les outliers sont detectes mais conserves.
# Les grosses commandes peuvent etre des achats reels.


# ==========================================
# 7. ANALYSE EXPLORATOIRE
# ==========================================

print("\n--- Resume apres nettoyage ---")

print("Dimensions finales :", df_clean.shape)
print("Nombre de clients :", df_clean["CustomerID"].nunique())
print("Nombre de factures :", df_clean["InvoiceNo"].nunique())

total_sales = df_clean["TotalPrice"].sum()

print("Chiffre d'affaires total :", total_sales)

# Chiffre d'affaires par pays
sales_country = (
    df_clean.groupby("Country")["TotalPrice"]
    .sum()
    .sort_values(ascending=False)
)

print("\n--- Top 10 des pays ---")
print(sales_country.head(10))


# ==========================================
# 8. VISUALISATIONS
# ==========================================

# Graphique : Top 10 des pays
plt.figure(figsize=(10, 6))

sales_country.head(10).plot(kind="bar")

plt.title("Top 10 des pays par chiffre d'affaires")
plt.xlabel("Pays")
plt.ylabel("Chiffre d'affaires")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    FIGURES_PATH / "top_10_pays.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# Graphique : Distribution des montants
plt.figure(figsize=(10, 6))

sns.histplot(
    df_clean["TotalPrice"],
    bins=50,
    kde=True
)

plt.title("Distribution des montants des ventes")
plt.xlabel("Montant total")
plt.tight_layout()

plt.savefig(
    FIGURES_PATH / "distribution_ventes.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 9. ENREGISTREMENT DES RESULTATS
# ==========================================

clean_path = OUTPUT_PATH / "online_retail_clean.csv"

df_clean.to_csv(
    clean_path,
    index=False
)

sales_country.to_csv(
    OUTPUT_PATH / "ventes_par_pays.csv"
)


# ==========================================
# 10. VERIFICATION FINALE
# ==========================================

print("\n" + "=" * 50)
print("VERIFICATION FINALE")
print("=" * 50)

print("Nombre de lignes :", len(df_clean))
print("Nombre de clients :", df_clean["CustomerID"].nunique())
print("Nombre de factures :", df_clean["InvoiceNo"].nunique())
print("Chiffre d'affaires :", round(total_sales, 2), "GBP")

print("\nDataset nettoye :", clean_path)
print("Graphiques enregistres :", FIGURES_PATH)

print("\nTRAITEMENT TERMINE AVEC SUCCES !")
print("=" * 50)
