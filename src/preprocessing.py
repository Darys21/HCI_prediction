"""
Module de prétraitement des données pour le projet de prédiction de l'ICH.
Auteur : Anguilet Joan-Yves Darys
Master 2 Data Science - 2024/2025
"""

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')


def analyser_valeurs_manquantes(df):
    """
    Analyse les valeurs manquantes dans le DataFrame.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame à analyser.
    
    Returns
    -------
    pd.DataFrame
        DataFrame avec les statistiques de valeurs manquantes.
    """
    # Calcul des statistiques
    manquantes = pd.DataFrame({
        'Nom_Colonne': df.columns,
        'Nb_Manquantes': df.isnull().sum().values,
        'Pct_Manquantes': (df.isnull().sum().values / len(df) * 100).round(2),
        'Type': df.dtypes.values
    })
    
    # Classement par pourcentage de valeurs manquantes
    manquantes = manquantes.sort_values('Pct_Manquantes', ascending=False)
    
    return manquantes


def interpolation_lineaire(df, colonnes=None, max_gap=3):
    """
    Applique l'interpolation linéaire pour combler les valeurs manquantes.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame à traiter.
    colonnes : list
        Liste des colonnes à interpoler (toutes si None).
    max_gap : int
        Taille maximale du gap à interpoler.
    
    Returns
    -------
    pd.DataFrame
        DataFrame avec valeurs interpolées.
    """
    df_interpole = df.copy()
    
    if colonnes is None:
        colonnes = df.columns
    
    for col in colonnes:
        if col in df_interpole.columns:
            # Interpolation linéaire
            df_interpole[col] = df_interpole.groupby('Code_Pays')[col].transform(
                lambda x: x.interpolate(method='linear', limit=max_gap)
            )
            
            # Remplissage des valeurs restantes aux extrémités avec forward/backward fill
            df_interpole[col] = df_interpole.groupby('Code_Pays')[col].transform(
                lambda x: x.ffill().bfill()
            )
    
    return df_interpole


def imputation_knn(df, colonnes=None, n_neighbors=5):
    """
    Impute les valeurs manquantes par K-Nearest Neighbors.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame à traiter.
    colonnes : list
        Liste des colonnes à imputer (toutes numériques si None).
    n_neighbors : int
        Nombre de voisins pour l'imputation.
    
    Returns
    -------
    pd.DataFrame
        DataFrame avec valeurs imputées.
    """
    df_impute = df.copy()
    
    # Sélection des colonnes numériques
    if colonnes is None:
        colonnes = df_impute.select_dtypes(include=[np.number]).columns.tolist()
    
    # Colonnes à exclure (identifiants)
    colonnes_exclues = ['Code_Pays', 'Annee', 'country']
    colonnes_imputer = [col for col in colonnes if col not in colonnes_exclues]
    
    # Préparation des données pour KNN
    donnees_imputer = df_impute[colonnes_imputer].copy()
    
    # Application de KNNImputer
    imputer = KNNImputer(n_neighbors=n_neighbors)
    donnees_imputees = imputer.fit_transform(donnees_imputer)
    
    # Mise à jour du DataFrame
    df_impute[colonnes_imputer] = donnees_imputees
    
    # Vérification
    manquantes_restantes = df_impute[colonnes_imputer].isnull().sum().sum()
    print(f"Valeurs manquantes restantes après imputation KNN : {manquantes_restantes}")
    
    return df_impute


def supprimer_lignes_incompletes(df, seuil_completude=0.5):
    """
    Supprime les lignes avec trop de valeurs manquantes.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame à traiter.
    seuil_completude : float
        Seuil de complétude minimum (0.5 = 50%).
    
    Returns
    -------
    pd.DataFrame
        DataFrame filtré.
    """
    # Calcul du taux de complétude par ligne
    taux_completude = df.notna().mean(axis=1)
    
    # Filtrage
    df_filtre = df[taux_completude >= seuil_completude].copy()
    
    print(f"Lignes supprimées : {len(df) - len(df_filtre)} ({len(df) - len(df_filtre)/len(df)*100:.1f}%)")
    print(f"Lignes conservées : {len(df_filtre)}")
    
    return df_filtre


def detecter_outliers_zscore(df, colonnes=None, seuil=3):
    """
    Détecte les outliers par la méthode du Z-score.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame à analyser.
    colonnes : list
        Liste des colonnes à vérifier (toutes numériques si None).
    seuil : float
        Seuil du Z-score pour la détection.
    
    Returns
    -------
    pd.DataFrame
        DataFrame avec indicateur d'outliers.
    """
    if colonnes is None:
        colonnes = df.select_dtypes(include=[np.number]).columns.tolist()
    
    df_outliers = df.copy()
    
    for col in colonnes:
        if col in df_outliers.columns:
            # Calcul du Z-score
            moyenne = df_outliers[col].mean()
            ecart_type = df_outliers[col].std()
            
            if ecart_type > 0:
                z_scores = np.abs((df_outliers[col] - moyenne) / ecart_type)
                df_outliers[f'{col}_Outlier'] = z_scores > seuil
    
    return df_outliers


def traiter_outliers(df, colonnes=None, method='winsorization', limits=(0.05, 0.95)):
    """
    Traite les outliers par winsorization ou imputation.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame à traiter.
    colonnes : list
        Liste des colonnes à traiter.
    method : str
        Méthode de traitement ('winsorization', 'imputation').
    limits : tuple
        Limites pour la winsorization.
    
    Returns
    -------
    pd.DataFrame
        DataFrame avec outliers traités.
    """
    df_traite = df.copy()
    
    if colonnes is None:
        colonnes = df_traite.select_dtypes(include=[np.number]).columns.tolist()
    
    for col in colonnes:
        if col in df_traite.columns:
            if method == 'winsorization':
                # Winsorization
                df_traite[col] = df_traite[col].clip(
                    lower=df_traite[col].quantile(limits[0]),
                    upper=df_traite[col].quantile(limits[1])
                )
            elif method == 'imputation':
                # Imputation par la médiane
                mediane = df_traite[col].median()
                q1 = df_traite[col].quantile(0.25)
                q3 = df_traite[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                
                # Remplacement des outliers
                df_traite[col] = df_traite[col].where(
                    (df_traite[col] >= lower_bound) & (df_traite[col] <= upper_bound),
                    mediane
                )
    
    return df_traite


def creer_variables_temporelles(df, target_col='HCI', lags=[1, 2, 3]):
    """
    Crée des variables de décalage temporel (lags).
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame avec données temporelles.
    target_col : str
        Colonne cible pour les lags.
    lags : list
        Liste des décalages à créer.
    
    Returns
    -------
    pd.DataFrame
        DataFrame avec nouvelles variables temporelles.
    """
    df_temps = df.copy()
    
    for lag in lags:
        df_temps[f'{target_col}_Lag_{lag}'] = df_temps.groupby('Code_Pays')[target_col].shift(lag)
    
    # Création des variations annuelles
    df_temps[f'{target_col}_Variation'] = df_temps.groupby('Code_Pays')[target_col].diff()
    
    return df_temps


def creer_variables_derivees(df):
    """
    Crée des variables dérivées à partir des variables existantes.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame de base.
    
    Returns
    -------
    pd.DataFrame
        DataFrame avec nouvelles variables.
    """
    df_derive = df.copy()
    
    # Ratio efficacité éducative (qualité / dépenses)
    if 'PASEC_Score' in df_derive.columns and 'Edu_Expenditure' in df_derive.columns:
        df_derive['Education_Efficiency'] = df_derive['PASEC_Score'] / (df_derive['Edu_Expenditure'] + 0.1)
    
    # Indice de développement santé
    if 'Life_Expectancy' in df_derive.columns and 'Health_Expenditure_Capita' in df_derive.columns:
        df_derive['Health_Index'] = (df_derive['Life_Expectancy'] / 80) * \
                                     (df_derive['Health_Expenditure_Capita'] / df_derive['Health_Expenditure_Capita'].mean())
    
    # Score composite capital humain (si données disponibles)
    if all(col in df_derive.columns for col in ['Life_Expectancy', 'PASEC_Score', 'GDP_Per_Capita']):
        # Normalisation simple
        le_norm = (df_derive['Life_Expectancy'] - 50) / 30  # Normalisation espérance de vie
        pasec_norm = (df_derive['PASEC_Score'] - 300) / 300  # Normalisation score PASEC
        gdp_norm = df_derive['GDP_Per_Capita'] / df_derive['GDP_Per_Capita'].max()
        
        df_derive['Composite_HCI'] = (le_norm + pasec_norm + gdp_norm) / 3
    
    # Ratio chômage jeune / chômage total
    if 'Youth_Unemployment' in df_derive.columns and 'Unemployment_Rate' in df_derive.columns:
        df_derive['Youth_Unemployment_Ratio'] = df_derive['Youth_Unemployment'] / (df_derive['Unemployment_Rate'] + 0.1)
    
    # Variable d'interaction Education-Santé
    if 'Edu_Expenditure' in df_derive.columns and 'Health_Expenditure_Capita' in df_derive.columns:
        df_derive['Edu_Health_Interaction'] = df_derive['Edu_Expenditure'] * df_derive['Health_Expenditure_Capita'] / 1000
    
    return df_derive


def normaliser_variables(df, colonnes=None, method='standard'):
    """
    Normalise les variables numériques.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame à traiter.
    colonnes : list
        Liste des colonnes à normaliser.
    method : str
        Méthode ('standard' pour StandardScaler, 'minmax' pour MinMaxScaler).
    
    Returns
    -------
    pd.DataFrame, scaler
        DataFrame normalisé et objet scaler pour inversion ultérieure.
    """
    df_norm = df.copy()
    
    if colonnes is None:
        colonnes = df_norm.select_dtypes(include=[np.number]).columns.tolist()
    
    # Exclusion des identifiants
    colonnes_exclues = ['Code_Pays', 'Annee']
    colonnes_norm = [col for col in colonnes if col not in colonnes_exclues]
    
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError("Méthode de normalisation non supportée")
    
    df_norm[colonnes_norm] = scaler.fit_transform(df_norm[colonnes_norm])
    
    return df_norm, scaler


def filtrer_pays_cible(df, pays_cible='GAB', exclure_pays=None):
    """
    Filtre ou segmente les données pour le pays cible.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame complet.
    pays_cible : str
        Code ISO-3 du pays cible.
    exclure_pays : list
        Liste des pays à exclure (pour création ensemble test).
    
    Returns
    -------
    pd.DataFrame
        DataFrame filtré.
    """
    if exclure_pays is None:
        exclure_pays = []
    
    df_filtre = df[~df['Code_Pays'].isin(exclure_pays)].copy()
    
    print(f"Données filtrées : {len(df_filtre)} lignes")
    print(f"Pays inclus : {df_filtre['Code_Pays'].nunique()}")
    
    return df_filtre


def preparer_pour_modelisation(df, target_col='HCI', features=None):
    """
    Prépare le dataset final pour la modélisation.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame prétraité.
    target_col : str
        Nom de la colonne cible.
    features : list
        Liste des features à utiliser (toutes si None).
    
    Returns
    -------
    pd.DataFrame, list
        DataFrame prêt pour modélisation et liste des features.
    """
    df_model = df.copy()
    
    # Colonnes à exclure
    cols_exclure = ['Code_Pays', 'Annee', 'country', target_col]
    
    if features is None:
        # Sélection automatique des features numériques
        features = df_model.select_dtypes(include=[np.number]).columns.tolist()
        features = [f for f in features if f not in cols_exclure]
    
    # Suppression des lignes avec cible manquante
    df_model = df_model.dropna(subset=[target_col])
    
    # Vérification des features
    features_disponibles = [f for f in features if f in df_model.columns]
    features_manquantes = [f for f in features if f not in df_model.columns]
    
    if features_manquantes:
        print(f"Features non disponibles : {features_manquantes}")
    
    print(f"Features utilisées : {len(features_disponibles)}")
    print(f"Échantillons pour modélisation : {len(df_model)}")
    
    return df_model, features_disponibles


if __name__ == "__main__":
    # Test du module
    print("=== Test du module preprocessing ===")
    
    # Création d'un DataFrame de test
    np.random.seed(42)
    n = 1000
    
    test_data = {
        'Code_Pays': np.random.choice(['GAB', 'SEN', 'MAR', 'THA', 'VNM'], n),
        'Annee': np.random.randint(2010, 2020, n),
        'HCI': np.random.uniform(0.3, 0.7, n),
        'GDP_Per_Capita': np.random.uniform(1000, 20000, n),
        'Life_Expectancy': np.random.uniform(55, 80, n),
    }
    
    df_test = pd.DataFrame(test_data)
    
    # Introduction de valeurs manquantes
    df_test.loc[np.random.choice(n, 100), 'GDP_Per_Capita'] = np.nan
    df_test.loc[np.random.choice(n, 50), 'Life_Expectancy'] = np.nan
    
    print(f"Valeurs manquantes initiales :\n{analyser_valeurs_manquantes(df_test)}")
    
    # Test interpolation
    df_interpole = interpolation_lineaire(df_test, colonnes=['GDP_Per_Capita', 'Life_Expectancy'])
    
    print("Module preprocessing chargé avec succès.")
