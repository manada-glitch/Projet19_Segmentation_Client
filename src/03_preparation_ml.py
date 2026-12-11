
from pathlib import Path
import pandas as pd

# ============================================================
# 1. DEFINITION DES CHEMINS DU PROJET
# ============================================================

# Chemin du dossier principal du projet
ROOT = Path(__file__).resolve().parent.parent

# Fichier contenant les données nettoyées
DATA_PATH = ROOT / "data" / "processed" / "online_retail_clean.csv"

# Fichier qui contiendra le dataset destiné au Machine Learning
OUTPUT_PATH = ROOT / "data" / "processed" / "dataset_ml.csv"


# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

print("Chargement des données nettoyées...")

# Vérifier que le fichier existe
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {DATA_PATH}"
    )

# Lire le fichier CSV
df = pd.read_csv(DATA_PATH)

# Convertir InvoiceDate en format date
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Convertir les identifiants en chaînes de caractères
df["CustomerID"] = df["CustomerID"].astype(int).astype(str)
df["InvoiceNo"] = df["InvoiceNo"].astype(str)

print("Dimensions des données :", df.shape)
print("Nombre total de clients :", df["CustomerID"].nunique())


# ============================================================
# 3. DEFINITION DES PERIODES D'OBSERVATION ET DE PREDICTION
# ============================================================

# La période d'observation sert à calculer les caractéristiques
# des clients à partir de leur comportement passé.

date_debut = pd.Timestamp("2010-12-01")
date_observation_fin = pd.Timestamp("2011-11-09")

# La période de prédiction sert à déterminer le comportement futur.
# Le 9 décembre est exclu pour conserver une fenêtre de 30 jours.
date_prediction_fin = pd.Timestamp("2011-12-09")

# Sélection des transactions de la période d'observation :
# du 01/12/2010 au 08/11/2011 inclus.

observation = df[
    (df["InvoiceDate"] >= date_debut) &
    (df["InvoiceDate"] < date_observation_fin)
].copy()

# Sélection des transactions de la période de prédiction :
# du 09/11/2011 au 08/12/2011 inclus.

prediction = df[
    (df["InvoiceDate"] >= date_observation_fin) &
    (df["InvoiceDate"] < date_prediction_fin)
].copy()

print("\n--- PERIODES UTILISEES ---")

print(
    "Observation :",
    observation["InvoiceDate"].min(),
    "au",
    observation["InvoiceDate"].max()
)

print(
    "Prédiction :",
    prediction["InvoiceDate"].min(),
    "au",
    prediction["InvoiceDate"].max()
)

print("\nNombre de transactions d'observation :", len(observation))
print("Nombre de transactions de prédiction :", len(prediction))


# ============================================================
# 4. CREATION DES CARACTERISTIQUES DES CLIENTS (FEATURES)
# ============================================================

print("\nCalcul des caractéristiques des clients...")

# Date de référence utilisée pour calculer la récence.
# Elle correspond au début de la période de prédiction.

reference_date = date_observation_fin

# Regrouper les transactions par client et calculer les indicateurs.

features = observation.groupby("CustomerID").agg(

    # Recency : nombre de jours depuis le dernier achat
    Recency=(
        "InvoiceDate",
        lambda dates: (reference_date - dates.max()).days
    ),

    # Frequency : nombre de factures distinctes
    Frequency=("InvoiceNo", "nunique"),

    # Monetary : montant total dépensé pendant l'observation
    Monetary=("TotalPrice", "sum"),

    # TotalQuantity : quantité totale de produits achetés
    TotalQuantity=("Quantity", "sum"),

    # UniqueProducts : nombre de produits différents achetés
    UniqueProducts=("StockCode", "nunique"),

    # ActiveDays : nombre de jours pendant lesquels le client a acheté
    ActiveDays=("InvoiceDate", lambda dates: dates.dt.date.nunique())

).reset_index()

# AvgOrderValue : montant moyen dépensé par facture
features["AvgOrderValue"] = (
    features["Monetary"] / features["Frequency"]
)

# Arrondir les montants à deux décimales
features["Monetary"] = features["Monetary"].round(2)
features["AvgOrderValue"] = features["AvgOrderValue"].round(2)

print("\nNombre de clients avec des caractéristiques :", len(features))
print("\nAperçu des caractéristiques :")
print(features.head())


# ============================================================
# 5. CREATION DES VARIABLES CIBLES (TARGETS)
# ============================================================

print("\nCalcul des variables cibles...")

# Regrouper les transactions futures par client.
# Ces informations serviront uniquement à créer les cibles.

targets = prediction.groupby("CustomerID").agg(

    # Achat_30j : nombre de factures pendant les 30 jours futurs
    Achat_30j=("InvoiceNo", "nunique"),

    # Montant_30j : montant total dépensé pendant les 30 jours futurs
    Montant_30j=("TotalPrice", "sum")

).reset_index()


# ============================================================
# 6. FUSION DES CARACTERISTIQUES ET DES CIBLES
# ============================================================

# Associer les informations passées et futures de chaque client.
# La jointure left conserve tous les clients de la période
# d'observation, même ceux qui n'ont pas acheté ensuite.

dataset = features.merge(
    targets,
    on="CustomerID",
    how="left"
)

# Classification :
# 1 = le client a effectué au moins un achat dans les 30 jours
# 0 = le client n'a effectué aucun achat dans les 30 jours

dataset["Achat_30j"] = (
    dataset["Achat_30j"].fillna(0) > 0
).astype(int)

# Régression :
# Le montant futur des clients sans achat est égal à zéro.

dataset["Montant_30j"] = (
    dataset["Montant_30j"].fillna(0).round(2)
)


# ============================================================
# 7. VERIFICATION DU DATASET FINAL
# ============================================================

print("\n========================================")
print("VERIFICATION DU DATASET MACHINE LEARNING")
print("========================================")

# Afficher les dimensions du dataset
print("\nDimensions du dataset :", dataset.shape)

# Vérifier le nombre de clients
print("\nNombre de clients :", dataset["CustomerID"].nunique())

# Vérifier les doublons de clients
print(
    "Nombre de doublons clients :",
    dataset["CustomerID"].duplicated().sum()
)

# Vérifier les valeurs manquantes
print("\nValeurs manquantes par colonne :")
print(dataset.isnull().sum())

# Afficher la répartition de la variable de classification
print("\nRépartition de la classification :")
print(dataset["Achat_30j"].value_counts())

# Afficher les statistiques du montant futur
print("\nStatistiques du montant futur :")
print(dataset["Montant_30j"].describe())

# Afficher un aperçu du dataset
print("\nAperçu du dataset final :")
print(dataset.head())


# ============================================================
# 8. ENREGISTREMENT DU DATASET FINAL
# ============================================================

# Enregistrer le dataset dans le dossier data/processed
dataset.to_csv(OUTPUT_PATH, index=False)

print("\nDataset enregistré avec succès :")
print(OUTPUT_PATH)

print("\n========================================")
print("PREPARATION ML TERMINEE AVEC SUCCES !")
print("========================================")
