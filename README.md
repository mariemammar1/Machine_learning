# Analyse Comportementale Clientèle - Machine Learning
## 📌 Description

Ce projet vise à analyser le comportement des clients d’un e-commerce de cadeaux
afin de mieux comprendre leurs habitudes d’achat et de prédire le churn (départ client).

L’objectif est d’appliquer l’ensemble de la chaîne de traitement d’un projet
Machine Learning : exploration, nettoyage, feature engineering,
modélisation et déploiement via Flask.
<## 🎯 Objectifs

- Comprendre le comportement des clients
- Identifier les facteurs influençant le churn
- Construire un modèle de prédiction du churn
- Déployer le modèle via une API Flask
## 📂 Structure du projet

projet_ml_retail/
│-- data/
│   │-- raw/              # Données brutes
│   │-- processed/        # Données nettoyées
│   └-- train_test/       # Données train/test
│-- notebooks/            # Exploration et analyses
│-- src/                  # Scripts Python
│   │-- preprocessing.py
│   │-- train_model.py
│   │-- predict.py
│   └-- utils.py
│-- models/               # Modèles sauvegardés
│-- app/                  # Application Flask
│-- reports/              # Visualisations et résultats
│-- requirements.txt
│-- README.md
## ⚙️ Installation

1. Cloner le projet :
git clone <url_du_repo>

2. Créer un environnement virtuel :
python -m venv venv

3. Activer l’environnement :
Windows : venv\Scripts\activate

4. Installer les dépendances :
pip install -r requirements.txt
## 🧹 Préparation des données

Les données subissent les étapes suivantes :

- Nettoyage des valeurs manquantes
- Suppression des variables inutiles
- Parsing des dates
- Encodage des variables catégorielles
- Normalisation des variables numériques
- Séparation train/test
## 🤖 Modélisation

Le projet utilise des algorithmes de Machine Learning
pour prédire le churn client.

Modèles testés :
- Random Forest
- Logistic Regression
- KNN

Les performances sont évaluées via :
- Accuracy
- Precision
- Recall
- F1-score
## 🚀 Déploiement

Une API Flask a été développée afin de permettre
la prédiction du churn pour un nouveau client.

Lancer l'application :
python app.py
## 📊 Conclusion

Le modèle permet d’identifier les clients à risque
et d’optimiser les stratégies marketing.

Des améliorations futures pourraient inclure :
- Hyperparameter tuning avancé
- Feature selection automatique
- Déploiement sur cloud