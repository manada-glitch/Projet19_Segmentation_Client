
# ============================================================
# PROJET 19 : SEGMENTATION CLIENT ET ANALYSE COMPORTEMENTALE
# PARTIE 2 : CLASSIFICATION SUPERVISEE
#
# Objectif :
# Predire si un client va effectuer au moins un achat
# durant les 30 prochains jours.
#
# Algorithmes :
# 1. Decision Tree (Arbre de decision)
# 2. KNN (K plus proches voisins)
#
# Methodes :
# - Separation Train / Test
# - Validation croisee a 5 folds
# - Optimisation GridSearchCV
#
# Metrique de selection : F1-score
# ============================================================


# ============================================================
# 1. IMPORTATION DES BIBLIOTHEQUES
# ============================================================

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# 2. DEFINITION DES CHEMINS DU PROJET
# ============================================================

# Recuperer le chemin du dossier principal du projet
ROOT = Path(__file__).resolve().parent.parent

# Chemin du dataset prepare precedemment
DATA_PATH = ROOT / "data" / "processed" / "dataset_ml.csv"

# Dossier de sauvegarde des resultats
RESULTS_PATH = ROOT / "results"

# Creer le dossier results s'il n'existe pas
RESULTS_PATH.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. CHARGEMENT ET VERIFICATION DES DONNEES
# ============================================================

print("Chargement du dataset...")

# Verifier l'existence du fichier
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset introuvable : {DATA_PATH}"
    )

# Charger les donnees
df = pd.read_csv(DATA_PATH)

# Verifier la presence des colonnes necessaires
required_columns = [
    "CustomerID",
    "Recency",
    "Frequency",
    "Monetary",
    "TotalQuantity",
    "UniqueProducts",
    "ActiveDays",
    "AvgOrderValue",
    "Achat_30j",
    "Montant_30j"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes dans le dataset : {missing_columns}"
    )

# Verifier l'absence de valeurs manquantes
if df[required_columns].isnull().any().any():
    raise ValueError(
        "Le dataset contient des valeurs manquantes."
    )

# Verifier que les deux classes sont presentes
if df["Achat_30j"].nunique() != 2:
    raise ValueError(
        "La variable Achat_30j doit contenir les deux classes 0 et 1."
    )

# X contient les variables explicatives.
# CustomerID est exclu car c'est un identifiant.
# Les deux variables cibles sont egalement exclues.
X = df.drop(
    columns=["CustomerID", "Achat_30j", "Montant_30j"]
)

# y contient la variable cible de classification.
# 0 = aucun achat pendant les 30 jours futurs.
# 1 = au moins un achat pendant les 30 jours futurs.
y = df["Achat_30j"]

print("\nDimensions du dataset :", df.shape)
print("Nombre de clients :", len(df))
print("Nombre de variables explicatives :", X.shape[1])

print("\nVariables explicatives :")
print(list(X.columns))

print("\nDistribution de la variable cible :")
print(y.value_counts())


# ============================================================
# 4. SEPARATION DES DONNEES : TRAIN / TEST
# ============================================================

print("\nSeparation des donnees...")

# 80 % des donnees pour l'entrainement.
# 20 % des donnees pour le test final.
#
# random_state garantit la reproductibilite.
# stratify conserve la proportion des classes.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Taille de l'ensemble d'entrainement :", len(X_train))
print("Taille de l'ensemble de test :", len(X_test))

print("\nDistribution des classes dans Train :")
print(y_train.value_counts())

print("\nDistribution des classes dans Test :")
print(y_test.value_counts())


# ============================================================
# 5. VALIDATION CROISEE A 5 FOLDS
# ============================================================

# StratifiedKFold divise les donnees d'entrainement
# en 5 sous-ensembles en conservant la proportion des classes.
#
# A chaque iteration :
# - 4 folds servent a l'entrainement.
# - 1 fold sert a la validation.
#
# Cette operation est repetee 5 fois.

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# 6. DEFINITION DES MODELES ET HYPERPARAMETRES
# ============================================================

models = {

    # --------------------------------------------------------
    # MODELE 1 : DECISION TREE
    # --------------------------------------------------------

    "Decision Tree": {

        # Pipeline contenant le modele Arbre de decision.
        "pipeline": Pipeline([
            ("model", DecisionTreeClassifier(
                random_state=42,
                class_weight="balanced"
            ))
        ]),

        # Parametres testes par GridSearchCV.
        "params": {

            # Critere de division des noeuds
            "model__criterion": ["gini", "entropy"],

            # Profondeur maximale de l'arbre
            "model__max_depth": [None, 5, 10, 20],

            # Nombre minimum d'echantillons pour diviser un noeud
            "model__min_samples_split": [2, 5, 10],

            # Nombre minimum d'echantillons dans une feuille
            "model__min_samples_leaf": [1, 2, 4]
        }
    },


    # --------------------------------------------------------
    # MODELE 2 : KNN
    # --------------------------------------------------------

    "KNN": {

        # Pipeline :
        # 1. Standardisation des variables.
        # 2. Classification avec KNN.
        #
        # La standardisation est placee dans le Pipeline
        # pour eviter toute fuite de donnees pendant la
        # validation croisee.

        "pipeline": Pipeline([

            ("scaler", StandardScaler()),

            ("model", KNeighborsClassifier())
        ]),

        # Hyperparametres testes par GridSearchCV.
        "params": {

            # Nombre de voisins
            "model__n_neighbors": [3, 5, 7, 9, 11, 15],

            # Poids des voisins
            "model__weights": ["uniform", "distance"],

            # Methode de calcul de distance
            "model__metric": ["euclidean", "manhattan"]
        }
    }
}


# ============================================================
# 7. ENTRAINEMENT ET OPTIMISATION DES MODELES
# ============================================================

# Liste des resultats de chaque modele
results = []

# Dictionnaire des meilleurs modeles optimises
best_models = {}

# Parcourir les deux algorithmes
for name, config in models.items():

    print("\n" + "=" * 60)
    print("MODELE :", name)
    print("=" * 60)

    # GridSearchCV teste toutes les combinaisons
    # d'hyperparametres avec une validation croisee.
    #
    # scoring="f1" signifie que le meilleur modele est
    # selectionne selon son F1-score moyen.
    #
    # n_jobs=-1 utilise les coeurs disponibles du processeur.

    search = GridSearchCV(
        estimator=config["pipeline"],
        param_grid=config["params"],
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        verbose=1
    )

    # Entrainement et recherche des meilleurs parametres
    search.fit(X_train, y_train)

    # Recuperer le meilleur modele
    best_model = search.best_estimator_

    # Conserver le modele optimise
    best_models[name] = best_model

    # Afficher les meilleurs parametres
    print("\nMeilleurs parametres :")
    print(search.best_params_)

    # Afficher le meilleur score de validation croisee
    print(
        "\nMeilleur F1-score en validation croisee :",
        round(search.best_score_, 4)
    )


    # ========================================================
    # 8. EVALUATION FINALE SUR LES DONNEES DE TEST
    # ========================================================

    # Le modele est maintenant evalue sur les donnees de test,
    # qui n'ont pas servi a choisir ses hyperparametres.

    # Prediction des classes
    y_pred = best_model.predict(X_test)

    # Probabilite d'appartenir a la classe 1
    y_proba = best_model.predict_proba(X_test)[:, 1]

    # Calcul des metriques

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(y_test, y_proba)

    # Ajouter les resultats a la liste
    results.append({
        "Modele": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": auc,
        "CV_F1": search.best_score_
    })

    # Afficher les resultats de test
    print("\n--- Resultats sur les donnees de test ---")

    print("Accuracy :", round(accuracy, 4))
    print("Precision :", round(precision, 4))
    print("Recall :", round(recall, 4))
    print("F1-score :", round(f1, 4))
    print("ROC-AUC :", round(auc, 4))

    # Rapport de classification
    print("\nRapport de classification :")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Sans achat", "Avec achat"],
            zero_division=0
        )
    )


    # ========================================================
    # 9. MATRICE DE CONFUSION
    # ========================================================

    # Comparer les classes reelles et les classes predites
    cm = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Sans achat", "Avec achat"]
    )

    display.plot()

    plt.title(f"Matrice de confusion - {name}")
    plt.tight_layout()

    # Creer un nom de fichier adapte
    filename = name.lower().replace(" ", "_")

    # Sauvegarder le graphique
    plt.savefig(
        RESULTS_PATH / f"matrice_confusion_{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "\nMatrice de confusion enregistree :",
        f"matrice_confusion_{filename}.png"
    )


# ============================================================
# 10. COMPARAISON DES MODELES
# ============================================================

# Transformer les resultats en DataFrame
results_df = pd.DataFrame(results)

# Trier les modeles selon leur F1-score de validation croisee.
# Ce classement repose sur les performances observees pendant
# la validation, et non sur les donnees de test.

results_df = results_df.sort_values(
    by="CV_F1",
    ascending=False
)

print("\n" + "=" * 60)
print("COMPARAISON DES MODELES")
print("=" * 60)

print(results_df.to_string(index=False))

# Enregistrer le tableau comparatif en CSV
comparison_path = RESULTS_PATH / "comparaison_classification.csv"

results_df.to_csv(
    comparison_path,
    index=False
)

print("\nTableau comparatif enregistre :", comparison_path)


# ============================================================
# 11. IDENTIFICATION DU MEILLEUR MODELE
# ============================================================

# Le meilleur modele est celui qui possede le meilleur
# F1-score moyen en validation croisee.

best_model_name = results_df.iloc[0]["Modele"]
best_cv_f1 = results_df.iloc[0]["CV_F1"]

print("\nMeilleur modele selon la validation croisee :", best_model_name)
print("Meilleur CV F1-score :", round(best_cv_f1, 4))


# ============================================================
# 12. VISUALISATION DES PERFORMANCES
# ============================================================

# Comparaison graphique des metriques sur le test.
# Le CV_F1 n'est pas inclus ici car il provient de la
# validation croisee et non de l'evaluation finale.

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC"
]

results_df.set_index("Modele")[metrics].plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Comparaison des performances des modeles")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

# Enregistrer le graphique comparatif
plt.savefig(
    RESULTS_PATH / "comparaison_classification.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 13. FIN DU PROGRAMME
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION TERMINEE AVEC SUCCES !")
print("=" * 60)

print("\nFichiers generes dans le dossier results :")
print("- comparaison_classification.csv")
print("- comparaison_classification.png")
print("- matrice_confusion_decision_tree.png")
print("- matrice_confusion_knn.png")
