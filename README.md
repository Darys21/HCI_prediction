# 🧬 Gabon HCI Predictor : Prédiction et Simulation de l'Indice de Capital Humain

## 🎓 Projet de Mémoire - Master 2 Data Science

Ce projet vise à modéliser et prédire l'**Indice de Capital Humain (ICH)** du Gabon en utilisant des techniques avancées de Machine Learning. Il combine des données multi-sources (Banque Mondiale, PASEC, DHS/MICS, Afrobarometer) pour offrir un outil d'aide à la décision capable de simuler l'impact des politiques publiques.

---

## 🏗️ Architecture du Projet

![Architecture Technique](figures/architecture_technique_hci.png)

---

## 📊 Analyse Exploratoire des Données (EDA)

L'analyse a révélé des corrélations fortes entre le développement économique et les indicateurs sociaux.

### 1. Évolution de l'ICH et Comparaisons

![Évolution de l'ICH](figures/eda_hci_evolution.png)
*Visualisation de la trajectoire de l'ICH sur la dernière décennie comparée aux moyennes régionales.*

### 2. Corrélations Clés

![Matrice de Corrélation](figures/eda_correlation_matrix.png)
*Interdépendances entre le PIB, l'éducation, la santé et l'indice final.*

### 3. Distribution des Variables

![Distribution des Variables](figures/eda_variables_distributions.png)
*Analyse de la dispersion des principaux indicateurs socio-économiques du dataset.*

---

## 🤖 Modélisation et Performances

Nous avons utilisé **LazyPredict** pour évaluer plus de 40 algorithmes, avant d'affiner les modèles les plus performants.

### Comparaison des Modèles

![Comparaison des Modèles](figures/modeling_comparison.png)
*Le modèle **Random Forest** a été sélectionné pour sa robustesse et sa précision (R² > 0.90).*

### Importance des Caractéristiques

Le modèle identifie les leviers prioritaires pour améliorer l'ICH au Gabon :

1. **Espérance de vie** (Santé globale)
2. **Qualité de l'apprentissage (Scores PASEC)**
3. **Dépenses de santé par habitant**

---

## 🇬🇦 Focus sur le Gabon : Projections et Sensibilité

### Projections à l'horizon 2030

![Projections Gabon](figures/gabon_projections.png)
*Simulation de la trajectoire de l'ICH selon différents scénarios (Optimiste, Statu Quo, Pessimiste).*

### Analyse de Sensibilité

![Analyse de Sensibilité](figures/gabon_sensitivity.png)
*Impact unitaire de chaque variable sur la prédiction finale de l'ICH pour le Gabon.*

---

## 🚀 Interface de Simulation (Gradio)

Une application interactive a été développée pour permettre aux décideurs de simuler l'impact de leurs politiques en temps réel.

![Interface Gradio](figures/hci_gradiosim1.png)

**Fonctionnalités :**

- Curseurs interactifs pour ajuster les indicateurs.
- Prédiction instantanée de l'ICH.
- Génération automatique d'un **rapport PDF** détaillé de la simulation.

---

## 🛠️ Arborescence du Workspace

```text
Gabon_HCI_Predictor_M2/
├── data/
│   ├── raw/                  # Données brutes (CSV sources externes)
│   ├── processed/            # Données nettoyées et fusionnées
│   └── external/             # Cache API Banque Mondiale
├── figures/                  # Visualisations générées (utilisées dans ce README)
├── notebooks/
│   ├── 01_Data_Collection_ETL.ipynb     # Collecte et nettoyage des données
│   ├── 02_EDA_Visualization.ipynb       # Analyse exploratoire
│   ├── 03_Modeling_LazyPredict.ipynb    # Modélisation et évaluation
│   └── 04_Gabon_Prediction.ipynb        # Projections et analyses spécifiques
├── src/
│   ├── data_loader.py        # Moteur d'importation
│   ├── preprocessing.py      # Pipeline de traitement
│   ├── model_utils.py        # Outils de prédiction
│   └── app.py                # Interface Gradio & Rapport PDF
├── models/
│   └── best_hci_model.pkl    # Modèle Random Forest entraîné
├── requirements.txt          # Dépendances du projet
└── README.md                 # Documentation
```

---

## 💻 Installation

1. Cloner le dépôt :

   ```bash
   git clone https://github.com/Darys21/HCI_prediction.git
   cd Gabon_HCI_Predictor_M2
   ```

2. Installer les dépendances :

   ```bash
   pip install -r requirements.txt
   ```

3. Lancer l'interface de simulation :

   ```bash
   python src/app.py
   ```

---

## 📧 Contact

**Auteur** : Anguilet Joan-Yves Darys  
**Mémoire de Master 2 Data Science** - 2024/2025
