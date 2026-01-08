"""
Module de chargement des données pour le projet de prédiction de l'ICH.
Auteur : Anguilet Joan-Yves Darys
Master 2 Data Science - 2024/2025
"""

import pandas as pd
import numpy as np
import wbdata
import wbgapi as wb
import os
from datetime import datetime

# Configuration des chemins
DATA_RAW = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
DATA_PROCESSED = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
DATA_EXTERNAL = os.path.join(os.path.dirname(__file__), '..', 'data', 'external')


def importer_donnees_banque_monde(indicateurs, pays=None, date_debut=2010, date_fin=2020):
    """
    Importe des indicateurs de la Banque Mondiale via l'API wbdata.
    
    Paramètres
    ----------
    indicateurs : dict
        Dictionnaire des indicateurs avec leurs codes API et noms de colonnes.
        Exemple: {'NY.GDP.PCAP.PP.CD': 'GDP_Per_Capita', 'HD.HCI.OVRL': 'HCI'}
    pays : str ou list, optional
        Code pays ou liste de codes pays. 'all' pour tous les pays.
    date_debut : int
        Année de début de la série temporelle.
    date_fin : int
        Année de fin de la série temporelle.
    
    Returns
    -------
    pd.DataFrame
        DataFrame avec les données harmonisées.
    """
    try:
        # Configuration de la plage temporelle
        plage_dates = (datetime(date_debut, 1, 1), datetime(date_fin, 12, 31))
        
        # Import des données via wbdata
        if pays is None:
            pays = 'all'
        
        df = wbdata.get_dataframe(
            indicateurs,
            country=pays,
            data_date=plage_dates,
            convert_date=True
        )
        
        # Réinitialisation de l'index pour obtenir les colonnes pays et date
        df = df.reset_index()
        
        # Conversion de la colonne date en entier (année)
        df['Annee'] = df['date'].dt.year
        
        # Suppression de la colonne date originale
        df = df.drop(columns=['date'])
        
        print(f"Données Banque Mondiale importées : {len(df)} lignes")
        print(f"Pays uniques : {df['country'].nunique()}")
        print(f"Période : {df['Annee'].min()} - {df['Annee'].max()}")
        
        return df
        
    except Exception as e:
        print(f"Erreur lors de l'importation des données Banque Mondiale : {e}")
        return pd.DataFrame()


def importer_donnees_wbgapi(indicateurs, economie=None, date_debut=2010, date_fin=2020):
    """
    Alternative d'import via wbgapi (plus récent).
    
    Paramètres
    ----------
    indicateurs : list
        Liste des codes indicateurs.
    economie : str ou list
        Code(s) pays ISO-3.
    date_debut : int
        Année de début.
    date_fin : int
        Année de fin.
    
    Returns
    -------
    pd.DataFrame
        DataFrame des données.
    """
    try:
        # Récupération de la liste des pays si non spécifiée
        if economie is None:
            economie = wb.economy.list()
        
        # Construction de la requête
        df = wb.data.DataFrame(
            indicateurs,
            economy=economie,
            time=range(date_debut, date_fin + 1),
            labels=False
        )
        
        # Réorganisation du DataFrame (format long)
        df = df.reset_index()
        df.columns = ['Indicateur', 'Code_Pays'] + [str(annee) for annee in range(date_debut, date_fin + 1)]
        
        # Melt vers le format long
        id_vars = ['Indicateur', 'Code_Pays']
        value_vars = [str(annee) for annee in range(date_debut, date_fin + 1)]
        
        df_long = df.melt(id_vars=id_vars, value_vars=value_vars, 
                          var_name='Annee', value_name='Valeur')
        
        # Pivot pour obtenir une colonne par indicateur
        df_final = df_long.pivot_table(
            index=['Code_Pays', 'Annee'],
            columns='Indicateur',
            values='Valeur',
            aggfunc='first'
        ).reset_index()
        
        df_final.columns.name = None
        
        print(f"Données wbgapi importées : {len(df_final)} lignes")
        return df_final
        
    except Exception as e:
        print(f"Erreur lors de l'importation via wbgapi : {e}")
        return pd.DataFrame()


def importer_donnees_locales(fichier, sep=',', encoding='utf-8'):
    """
    Importe des données depuis des fichiers locaux (CSV, Excel).
    
    Paramètres
    ----------
    fichier : str
        Chemin du fichier à importer.
    sep : str
        Délimiteur pour les fichiers CSV.
    encoding : str
        Encodage du fichier.
    
    Returns
    -------
    pd.DataFrame
        DataFrame importé.
    """
    try:
        # Détection du format
        if fichier.endswith('.csv'):
            df = pd.read_csv(fichier, sep=sep, encoding=encoding)
        elif fichier.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(fichier)
        else:
            raise ValueError("Format de fichier non supporté")
        
        print(f"Données locales importées : {fichier}")
        print(f"Shape : {df.shape}")
        
        return df
        
    except Exception as e:
        print(f"Erreur lors de l'importation du fichier {fichier} : {e}")
        return pd.DataFrame()


def harmoniser_codes_pays(df, colonne_pays='country'):
    """
    Harmonise les codes pays vers la nomenclature ISO-3.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame contenant une colonne pays.
    colonne_pays : str
        Nom de la colonne contenant les codes pays.
    
    Returns
    -------
    pd.DataFrame
        DataFrame avec codes pays harmonisés.
    """
    # Mapping des codes pays vers ISO-3
    mapping_pays = {
        'Congo, Dem. Rep.': 'COD',
        'Congo, Rep.': 'COG',
        "Cote d'Ivoire": 'CIV',
        'Egypt, Arab Rep.': 'EGY',
        'Gabon': 'GAB',
        'Ghana': 'GHA',
        'Kenya': 'KEN',
        'Morocco': 'MAR',
        'Nigeria': 'NGA',
        'Senegal': 'SEN',
        'South Africa': 'ZAF',
        'Tanzania': 'TZA',
        'Thailand': 'THA',
        'Vietnam': 'VNM',
        'Sub-Saharan Africa (all income levels)': 'SSA',
        'Low income': 'LIC',
        'Lower middle income': 'LMC',
        'Upper middle income': 'UMC',
    }
    
    # Application du mapping
    df['Code_Pays'] = df[colonne_pays].map(lambda x: mapping_pays.get(x, x))
    
    # Nettoyage des codes pays (suppression des espaces, standardisation)
    df['Code_Pays'] = df['Code_Pays'].str.strip()
    
    # Vérification des pays non mappés
    pays_non_mappes = df[df['Code_Pays'].isna()][colonne_pays].unique()
    if len(pays_non_mappes) > 0:
        print(f"Attention : {len(pays_non_mappes)} pays non mappés vers ISO-3")
        print(pays_non_mappes[:10])  # Afficher les 10 premiers
    
    return df


def fusionner_datasets(df_principal, df_secondaire, 
                       cle_fusion=['Code_Pays', 'Annee'], 
                       how='left'):
    """
    Fusionne deux DataFrames sur les clés de fusion spécifiées.
    
    Paramètres
    ----------
    df_principal : pd.DataFrame
        DataFrame principal.
    df_secondaire : pd.DataFrame
        DataFrame à fusionner.
    cle_fusion : list
        Liste des colonnes pour la fusion.
    how : str
        Type de fusion ('left', 'inner', 'outer').
    
    Returns
    -------
    pd.DataFrame
        DataFrame fusionné.
    """
    df_fusionne = pd.merge(
        df_principal,
        df_secondaire,
        on=cle_fusion,
        how=how
    )
    
    print(f"Fusion effectuée : {len(df_fusionne)} lignes")
    print(f"Colonnes ajoutées : {set(df_fusionne.columns) - set(df_principal.columns)}")
    
    return df_fusionne


def sauvegarder_donnees(df, fichier, format='csv'):
    """
    Sauvegarde les données dans un fichier.
    
    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame à sauvegarder.
    fichier : str
        Nom du fichier (sans extension).
    format : str
        Format de sauvegarde ('csv', 'excel').
    """
    if format == 'csv':
        chemin_complet = os.path.join(DATA_PROCESSED, f"{fichier}.csv")
        df.to_csv(chemin_complet, index=False)
    elif format == 'excel':
        chemin_complet = os.path.join(DATA_PROCESSED, f"{fichier}.xlsx")
        df.to_excel(chemin_complet, index=False)
    
    print(f"Données sauvegardées : {chemin_complet}")


def charger_donnees_traitees(fichier):
    """
    Charge les données traitées précédemment sauvegardées.
    
    Paramètres
    ----------
    fichier : str
        Nom du fichier à charger (sans extension).
    
    Returns
    -------
    pd.DataFrame
        DataFrame chargé.
    """
    chemin_csv = os.path.join(DATA_PROCESSED, f"{fichier}.csv")
    chemin_excel = os.path.join(DATA_PROCESSED, f"{fichier}.xlsx")
    
    if os.path.exists(chemin_csv):
        return pd.read_csv(chemin_csv)
    elif os.path.exists(chemin_excel):
        return pd.read_excel(chemin_excel)
    else:
        print(f"Fichier {fichier} non trouvé dans {DATA_PROCESSED}")
        return pd.DataFrame()


if __name__ == "__main__":
    # Test du module
    print("=== Test du module data_loader ===")
    
    # Définition des indicateurs principaux
    indicateurs_principaux = {
        'HD.HCI.OVRL': 'HCI',  # Indice de Capital Humain
        'NY.GDP.PCAP.PP.CD': 'GDP_Per_Capita',  # PIB par habitant PPA
        'SP.DYN.LE00.IN': 'Life_Expectancy',  # Espérance de vie
        'SE.XPD.TOTL.GD.ZS': 'Edu_Expenditure',  # Dépenses éducation (% PIB)
        'SH.XPD.CHEX.PC.CD': 'Health_Expenditure_Capita',  # Dépenses santé par habitant
        'SL.UEM.TOTL.ZS': 'Unemployment_Rate',  # Taux de chômage
    }
    
    # Import des données (commenté pour éviter l'exécution longue)
    # df_wb = importer_donnees_banque_monde(indicateurs_principaux, pays='all')
    # df_wb = harmoniser_codes_pays(df_wb)
    # sauvegarder_donnees(df_wb, 'donnees_banque_monde')
    
    print("Module data_loader chargé avec succès.")
