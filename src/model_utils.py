"""
Module d'utilitaires de modélisation pour le projet de prédiction de l'ICH.
Auteur : Anguilet Joan-Yves Darys
Master 2 Data Science - 2024/2025
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Chemins
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


def diviser_donnees(df, features, target, test_size=0.2, random_state=42):
    """
    Divise les données en ensembles d'entraînement et de test.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame contenant les données.
    features : list
        Liste des noms de features.
    target : str
        Nom de la colonne cible.
    test_size : float
        Proportion des données pour le test.
    random_state : int
        Graine aléatoire pour la reproductibilité.
    
    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state
    )
    
    print(f"Ensemble d'entraînement : {len(X_train)} échantillons")
    print(f"Ensemble de test : {len(X_test)} échantillons")
    
    return X_train, X_test, y_train, y_test


def diviser_donnees_temporelles(df, features, target, date_col='Annee', 
                                  date_split=2018):
    """
    Divise les données en respects de la chronologie temporelle.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame avec données temporelles.
    features : list
        Liste des noms de features.
    target : str
        Nom de la colonne cible.
    date_col : str
        Nom de la colonne de date/année.
    date_split : int
        Année de séparation train/test.
    
    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    df_train = df[df[date_col] < date_split]
    df_test = df[df[date_col] >= date_split]
    
    X_train = df_train[features]
    y_train = df_train[target]
    X_test = df_test[features]
    y_test = df_test[target]
    
    print(f"Division temporelle (split={date_split}) :")
    print(f"  Train : {len(X_train)} échantillons ({df_train[date_col].min()}-{df_train[date_col].max()})")
    print(f"  Test : {len(X_test)} échantillons ({df_test[date_col].min()}-{df_test[date_col].max()})")
    
    return X_train, X_test, y_train, y_test


def evaluer_modele(model, X_train, X_test, y_train, y_test, model_name='Model'):
    """
    Évalue un modèle avec plusieurs métriques.
    
    Paramètres
    ----------
    model : sklearn estimator
        Modèle entraîné.
    X_train, X_test : pd.DataFrame
        Features d'entraînement et de test.
    y_train, y_test : pd.Series
        Cibles d'entraînement et de test.
    model_name : str
        Nom du modèle pour l'affichage.
    
    Returns
    -------
    dict
        Dictionnaire des métriques.
    """
    # Prédictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Métriques
    metrics = {
        'Model': model_name,
        'Train_R2': r2_score(y_train, y_train_pred),
        'Test_R2': r2_score(y_test, y_test_pred),
        'Train_RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred)),
        'Test_RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred)),
        'Train_MAE': mean_absolute_error(y_train, y_train_pred),
        'Test_MAE': mean_absolute_error(y_test, y_test_pred),
    }
    
    # Détection surapprentissage
    metrics['Overfitting_Ratio'] = metrics['Train_R2'] / max(metrics['Test_R2'], 0.001)
    
    return metrics


def valider_croisee(model, X, y, cv=5, scoring='r2'):
    """
    Effectue une validation croisée k-fold.
    
    Paramètres
    ----------
    model : sklearn estimator
        Modèle à évaluer.
    X : pd.DataFrame
        Features.
    y : pd.Series
        Cible.
    cv : int
        Nombre de folds.
    scoring : str
        Métrique de scoring.
    
    Returns
    -------
    dict
        Résultats de la validation croisée.
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    
    resultats = {
        'CV_Mean': scores.mean(),
        'CV_Std': scores.std(),
        'CV_Folds': scores.tolist()
    }
    
    print(f"Validation croisée ({cv} folds) - {scoring}: {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    return resultats


def tester_modeles_base(X_train, X_test, y_train, y_test):
    """
    Teste plusieurs modèles de base pour établir un benchmark.
    
    Paramètres
    ----------
    X_train, X_test : pd.DataFrame
        Données d'entraînement et de test.
    y_train, y_test : pd.Series
    Returns
    -------
    pd.DataFrame
        Tableau comparatif des modèles.
    """
    # Définition des modèles
    modeles = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=0.01),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    }
    
    resultats = []
    
    for nom, model in modeles.items():
        # Entraînement
        model.fit(X_train, y_train)
        
        # Évaluation
        metrics = evaluer_modele(model, X_train, X_test, y_train, y_test, nom)
        resultats.append(metrics)
    
    df_resultats = pd.DataFrame(resultats)
    df_resultats = df_resultats.sort_values('Test_R2', ascending=False)
    
    return df_resultats


def optimiser_hyperparametres(model, param_grid, X_train, y_train, cv=3, n_iter=20):
    """
    Optimise les hyperparamètres par recherche aléatoire.
    
    Paramètres
    ----------
    model : sklearn estimator
        Modèle à optimiser.
    param_grid : dict
        Grille de paramètres.
    X_train, y_train : Données d'entraînement.
    cv : int
        Nombre de folds pour la validation croisée.
    n_iter : int
        Nombre d'itérations.
    
    Returns
    -------
    best_model, best_params
    """
    from sklearn.model_selection import RandomizedSearchCV
    
    search = RandomizedSearchCV(
        model, 
        param_grid, 
        n_iter=n_iter, 
        cv=cv, 
        scoring='r2',
        random_state=42,
        n_jobs=-1
    )
    
    search.fit(X_train, y_train)
    
    print(f"Meilleurs paramètres : {search.best_params_}")
    print(f"Meilleur score CV : {search.best_score_:.4f}")
    
    return search.best_estimator_, search.best_params_


def get_feature_importance(model, feature_names, top_n=20):
    """
    Extrait et trie l'importance des features.
    
    Paramètres
    ----------
    model : sklearn estimator
        Modèle entraîné avec attribut feature_importances_.
    feature_names : list
        Noms des features.
    top_n : int
        Nombre de features à afficher.
    
    Returns
    -------
    pd.DataFrame
        DataFrame des importances.
    """
    importances = model.feature_importances_
    
    df_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    # Normalisation en pourcentage
    df_importance['Importance_Pct'] = df_importance['Importance'] / df_importance['Importance'].sum() * 100
    
    # Top N
    df_importance_top = df_importance.head(top_n)
    
    return df_importance, df_importance_top


def predire_nouvelles_donnees(model, nouvelles_donnees, features_order):
    """
    Effectue des prédictions sur de nouvelles données.
    
    Paramètres
    ----------
    model : sklearn estimator
        Modèle entraîné.
    nouvelles_donnees : pd.DataFrame
        Nouvelles données avec les features.
    features_order : list
        Ordre attendu des features.
    
    Returns
    -------
    np.array
        Prédictions.
    """
    # Réordonnage des colonnes
    X_new = nouvelles_donnees[features_order]
    
    # Prédiction
    predictions = model.predict(X_new)
    
    return predictions


def sauvegarder_modele(model, nom_fichier):
    """
    Sauvegarde le modèle entraîné.
    
    Paramètres
    ----------
    model : sklearn estimator
        Modèle à sauvegarder.
    nom_fichier : str
        Nom du fichier (sans extension).
    """
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
    
    chemin = os.path.join(MODELS_DIR, f"{nom_fichier}.pkl")
    joblib.dump(model, chemin)
    
    print(f"Modèle sauvegardé : {chemin}")


def charger_modele(nom_fichier):
    """
    Charge un modèle sauvegardé.
    
    Paramètres
    ----------
    nom_fichier : str
        Nom du fichier (sans extension).
    
    Returns
    -------
    sklearn estimator
        Modèle chargé.
    """
    chemin = os.path.join(MODELS_DIR, f"{nom_fichier}.pkl")
    
    if os.path.exists(chemin):
        model = joblib.load(chemin)
        print(f"Modèle chargé : {chemin}")
        return model
    else:
        print(f"Modèle non trouvé : {chemin}")
        return None


def creer_pipeline_complet(df, features, target, model_type='random_forest', 
                           test_size=0.2, random_state=42):
    """
    Crée un pipeline complet d'entraînement et d'évaluation.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame complet.
    features : list
        Features à utiliser.
    target : str
        Colonne cible.
    model_type : str
        Type de modèle.
    test_size : float
        Proportion test.
    random_state : int
        Graine aléatoire.
    
    Returns
    -------
    model, metrics, importance_df
    """
    # Division des données
    X_train, X_test, y_train, y_test = diviser_donnees(
        df, features, target, test_size, random_state
    )
    
    # Sélection du modèle
    modeles = {
        'random_forest': RandomForestRegressor(n_estimators=100, random_state=random_state),
        'gradient_boosting': GradientBoostingRegressor(n_estimators=100, random_state=random_state),
        'linear_regression': LinearRegression(),
    }
    
    model = modeles.get(model_type, RandomForestRegressor(n_estimators=100, random_state=random_state))
    
    # Entraînement
    model.fit(X_train, y_train)
    
    # Évaluation
    metrics = evaluer_modele(model, X_train, X_test, y_train, y_test, model_type)
    
    # Importance des features (si applicable)
    importance_df = None
    if hasattr(model, 'feature_importances_'):
        _, importance_df = get_feature_importance(model, features)
    
    return model, metrics, importance_df


if __name__ == "__main__":
    # Test du module
    print("=== Test du module model_utils ===")
    
    # Création de données de test
    np.random.seed(42)
    n = 500
    
    test_data = {
        'GDP_Per_Capita': np.random.uniform(1000, 20000, n),
        'Life_Expectancy': np.random.uniform(55, 80, n),
        'Edu_Expenditure': np.random.uniform(2, 10, n),
        'Health_Expenditure': np.random.uniform(50, 500, n),
        'HCI': np.random.uniform(0.3, 0.7, n),
    }
    
    df_test = pd.DataFrame(test_data)
    
    # Ajout de bruit corrélé
    df_test['HCI'] = (0.3 * df_test['GDP_Per_Capita'] / 20000 + 
                      0.4 * df_test['Life_Expectancy'] / 80 + 
                      0.2 * df_test['Edu_Expenditure'] / 10 + 
                      np.random.normal(0, 0.05, n))
    df_test['HCI'] = df_test['HCI'].clip(0.2, 0.8)
    
    features = ['GDP_Per_Capita', 'Life_Expectancy', 'Edu_Expenditure', 'Health_Expenditure']
    target = 'HCI'
    
    # Test du pipeline
    model, metrics, importance = creer_pipeline_complet(df_test, features, target)
    
    print(f"\nMétriques du modèle :")
    for key, value in metrics.items():
        if key != 'Model':
            print(f"  {key}: {value:.4f}")
    
    print("\nModule model_utils chargé avec succès.")
