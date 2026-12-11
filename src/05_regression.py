
# ============================================================
# PROJET 19 : SEGMENTATION CLIENT ET ANALYSE COMPORTEMENTALE
# PARTIE 3 : REGRESSION SUPERVISEE
#
# Objectif :
# Predire le montant total des achats d'un client
# durant les 30 prochains jours.
#
# Modeles utilises :
# 1. Regression lineaire simple
# 2. Regression lineaire multiple
# 3. Regression polynomiale
#
# Methodes d'evaluation :
# - Separation Train / Test
# - Validation croisee (KFold)
# - Optimisation des hyperparametres (GridSearchCV)
#
# Metriques :
# - MAE
# - MSE
# - RMSE
# - R2
# ============================================================


# ============================================================
# 1. IMPORTATION DES BIBLIOTHEQUES
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Outils pour separer les donnees et effectuer
# la validation croisee et l'optimisation
from sklearn.model_selection import (
    train_test_split,
    KFold,
    GridSearchCV
)

# Pipeline permettant d'enchainer plusieurs traitements
from sklearn.pipeline import Pipeline

# Transformation des variables pour la regression polynomiale
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Algorithme de regression lineaire
from sklearn.linear_model import LinearRegression

# Metriques pour evaluer les modeles de regression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 2. DEFINITION DES CHEMINS
# ============================================================

# Recuperation du chemin principal du projet
ROOT = Path(__file__).resolve().parent.parent

# Chemin du dataset prepare precedemment
DATA_PATH = ROOT / "data" / "processed" / "dataset_ml.csv"

# Dossier de sauvegarde des resultats
RESULTS_PATH = ROOT / "results"

# Creation du dossier results s'il n'existe pas
RESULTS_PATH.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. CHARGEMENT ET PREPARATION DES DONNEES
# ============================================================

print("Chargement du dataset...")

# Verification de l'existence du fichier
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Le fichier dataset est introuvable : {DATA_PATH}"
    )

# Lecture du fichier CSV
df = pd.read_csv(DATA_PATH)

# Verification des colonnes necessaires
required_columns = [
    "CustomerID",
    "Achat_30j",
    "Montant_30j",
    "Monetary"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes dans le dataset : {missing_columns}"
    )

# Variable cible :
# Montant total des achats du client pendant les 30 jours suivants
y = df["Montant_30j"]

# Variables explicatives :
# On exclut CustomerID car il s'agit d'un identifiant.
# On exclut aussi les deux variables cibles.
X = df.drop(
    columns=["CustomerID", "Achat_30j", "Montant_30j"]
)

# Verification des valeurs manquantes
if X.isnull().any().any() or y.isnull().any():
    raise ValueError(
        "Le dataset contient des valeurs manquantes. "
        "Verifier le fichier de preparation ML."
    )

print("Dataset charge avec succes.")
print("Nombre de clients :", len(df))
print("Nombre de variables explicatives :", X.shape[1])
print("Variables :", list(X.columns))

# Affichage de quelques statistiques sur le montant a predire
print("\nStatistiques de Montant_30j :")
print(y.describe())


# ============================================================
# 4. SEPARATION DES DONNEES : TRAIN / TEST
# ============================================================

print("\nSeparation des donnees...")

# 80 % des donnees pour l'entrainement
# 20 % des donnees pour le test
#
# random_state=42 permet de reproduire la meme separation.
#
# Les donnees de test ne seront pas utilisees pour choisir
# les hyperparametres ou le meilleur modele.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Clients pour l'entrainement :", len(X_train))
print("Clients pour le test :", len(X_test))


# ============================================================
# 5. VALIDATION CROISEE
# ============================================================

# KFold divise les donnees d'entrainement en 5 parties.
#
# A chaque iteration :
# - 4 parties servent a entrainer le modele.
# - 1 partie sert a le valider.
#
# Le processus est repete 5 fois afin que chaque partie
# soit utilisee une fois pour la validation.
#
# KFold est adapte ici car la variable cible est numerique.
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# 6. DEFINITION DES TROIS MODELES
# ============================================================

# On choisit Monetary comme variable unique pour
# la regression simple et la regression polynomiale.
#
# La regression multiple utilise toutes les variables
# explicatives disponibles.

models = {

    # --------------------------------------------------------
    # MODELE 1 : REGRESSION LINEAIRE SIMPLE
    # --------------------------------------------------------

    "Regression lineaire simple": {

        # Une seule variable explicative : Monetary
        "features": ["Monetary"],

        # La regression lineaire apprend une relation
        # de la forme : Y = beta0 + beta1 * X
        "pipeline": Pipeline([
            ("model", LinearRegression())
        ]),

        # On teste les deux possibilites pour l'ordonnee
        # a l'origine (intercept).
        "params": {
            "model__fit_intercept": [True, False]
        }
    },


    # --------------------------------------------------------
    # MODELE 2 : REGRESSION LINEAIRE MULTIPLE
    # --------------------------------------------------------

    "Regression lineaire multiple": {

        # Utilisation de toutes les variables explicatives
        "features": list(X.columns),

        # Le modele apprend une relation entre plusieurs
        # variables et la variable cible.
        #
        # Forme generale :
        # Y = beta0 + beta1*X1 + beta2*X2 + ... + betaN*XN
        "pipeline": Pipeline([
            ("model", LinearRegression())
        ]),

        # Recherche du meilleur choix pour fit_intercept
        "params": {
            "model__fit_intercept": [True, False]
        }
    },


    # --------------------------------------------------------
    # MODELE 3 : REGRESSION POLYNOMIALE
    # --------------------------------------------------------

    "Regression polynomiale": {

        # On utilise Monetary comme variable de depart.
        "features": ["Monetary"],

        # Le pipeline effectue trois operations :
        # 1. Transformation polynomiale de la variable.
        # 2. Standardisation des variables transformees.
        # 3. Application de la regression lineaire.
        "pipeline": Pipeline([

            # Ajout des puissances de la variable.
            # Par exemple, pour le degre 2 :
            # X devient X et X^2.
            ("poly", PolynomialFeatures(
                include_bias=False
            )),

            # Standardisation des variables transformees
            ("scaler", StandardScaler()),

            # Apprentissage de la regression lineaire
            ("model", LinearRegression())
        ]),

        # GridSearchCV teste les degres 2 et 3
        # ainsi que les deux possibilites d'intercept.
        "params": {
            "poly__degree": [2, 3],
            "model__fit_intercept": [True, False]
        }
    }
}


# ============================================================
# 7. ENTRAINEMENT ET OPTIMISATION DES MODELES
# ============================================================

# Liste qui va contenir les resultats de chaque modele
results = []

# Dictionnaire pour conserver les meilleurs modeles
best_models = {}

# Variables permettant de conserver les predictions
# du meilleur modele selon la MAE de validation croisee.
best_cv_mae = float("inf")
best_model_name = None
best_y_test = None
best_y_pred = None


# Parcours des trois modeles
for name, config in models.items():

    print("\n" + "=" * 60)
    print("MODELE :", name)
    print("=" * 60)

    # Selection des variables propres au modele actuel
    X_train_model = X_train[config["features"]]
    X_test_model = X_test[config["features"]]

    # GridSearchCV teste les combinaisons d'hyperparametres.
    #
    # La validation croisee KFold est utilisee pour
    # comparer les differentes configurations.
    #
    # scoring="neg_mean_absolute_error" :
    # GridSearchCV maximise le score negatif de la MAE.
    # Cela revient a rechercher la MAE la plus faible.
    search = GridSearchCV(
        estimator=config["pipeline"],
        param_grid=config["params"],
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        verbose=1
    )

    # Entrainement et recherche des meilleurs parametres
    search.fit(X_train_model, y_train)

    # Recuperation du meilleur modele
    best_model = search.best_estimator_

    # Conservation du modele optimise
    best_models[name] = best_model

    # --------------------------------------------------------
    # PREDICTIONS SUR LES DONNEES DE TEST
    # --------------------------------------------------------

    # Prediction des montants d'achat sur les donnees test
    y_pred = best_model.predict(X_test_model)

    # --------------------------------------------------------
    # CALCUL DES METRIQUES DE REGRESSION
    # --------------------------------------------------------

    # MAE : moyenne des erreurs absolues.
    # Plus elle est faible, meilleur est le modele.
    mae = mean_absolute_error(y_test, y_pred)

    # MSE : moyenne des erreurs au carre.
    # Elle penalise davantage les grandes erreurs.
    mse = mean_squared_error(y_test, y_pred)

    # RMSE : racine carree de la MSE.
    # Elle s'exprime dans la meme unite que la cible.
    rmse = np.sqrt(mse)

    # R2 : coefficient de determination.
    # Plus il est proche de 1, meilleur est le modele.
    # Il peut etre negatif si les predictions sont mauvaises.
    r2 = r2_score(y_test, y_pred)

    # Le score de GridSearchCV est negatif.
    # On change son signe pour obtenir une MAE positive.
    cv_mae = -search.best_score_

    # --------------------------------------------------------
    # ENREGISTREMENT DES RESULTATS
    # --------------------------------------------------------

    results.append({
        "Modele": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "CV_MAE": cv_mae
    })

    # Affichage des meilleurs hyperparametres
    print("\nMeilleurs parametres :")
    print(search.best_params_)

    print("\nMeilleure MAE en validation croisee :",
          round(cv_mae, 4))

    print("\nResultats sur le jeu de test :")
    print("MAE  :", round(mae, 4))
    print("MSE  :", round(mse, 4))
    print("RMSE :", round(rmse, 4))
    print("R2   :", round(r2, 4))

    # --------------------------------------------------------
    # IDENTIFICATION DU MEILLEUR MODELE
    # --------------------------------------------------------

    # On choisit le modele qui possede la MAE moyenne
    # la plus faible en validation croisee.
    #
    # Le jeu de test n'intervient donc pas dans ce choix.
    if cv_mae < best_cv_mae:

        best_cv_mae = cv_mae
        best_model_name = name
        best_y_test = y_test.copy()
        best_y_pred = y_pred.copy()


# ============================================================
# 8. COMPARAISON DES TROIS MODELES
# ============================================================

# Transformation de la liste des resultats en DataFrame
results_df = pd.DataFrame(results)

# Classement des modeles selon la MAE de validation croisee.
# Le modele avec la CV_MAE la plus faible apparait en premier.
results_df = results_df.sort_values(
    by="CV_MAE",
    ascending=True
)

print("\n" + "=" * 60)
print("COMPARAISON DES MODELES DE REGRESSION")
print("=" * 60)

# Affichage du tableau comparatif
print(results_df.to_string(index=False))

# Sauvegarde du tableau de comparaison
results_df.to_csv(
    RESULTS_PATH / "comparaison_regression.csv",
    index=False
)


# ============================================================
# 9. VISUALISATION DES ERREURS
# ============================================================

# Comparaison graphique de la MAE et de la RMSE
results_df.set_index("Modele")[
    ["MAE", "RMSE"]
].plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Comparaison des erreurs des modeles de regression")
plt.ylabel("Erreur")
plt.xlabel("Modele")
plt.xticks(rotation=15)
plt.tight_layout()

# Sauvegarde du graphique
plt.savefig(
    RESULTS_PATH / "comparaison_regression_erreurs.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 10. VISUALISATION : VALEURS REELLES ET PREDITES
# ============================================================

# Affichage du meilleur modele selon la validation croisee
print("\n" + "=" * 60)
print("MEILLEUR MODELE DE REGRESSION")
print("=" * 60)

print("Modele :", best_model_name)
print("Meilleure CV_MAE :", round(best_cv_mae, 4))

# Creation d'un graphique comparant les valeurs reelles
# et les valeurs predites par le meilleur modele.
plt.figure(figsize=(9, 6))

plt.scatter(
    best_y_test,
    best_y_pred,
    alpha=0.5
)

# Calcul des limites du graphique
minimum = min(best_y_test.min(), best_y_pred.min())
maximum = max(best_y_test.max(), best_y_pred.max())

# La diagonale represente les predictions parfaites :
# valeur predite = valeur reelle.
plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title(f"Valeurs reelles vs predites - {best_model_name}")
plt.xlabel("Montants reels")
plt.ylabel("Montants predits")
plt.tight_layout()

# Sauvegarde du graphique
plt.savefig(
    RESULTS_PATH / "reel_vs_predit_regression.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 11. FIN DU PROGRAMME
# ============================================================

print("\nREGRESSION TERMINEE AVEC SUCCES !")
print("Les resultats sont disponibles dans le dossier results.")
