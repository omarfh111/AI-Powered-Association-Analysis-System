# 🇫🇷 Tableau de Bord BI - République Française

> Dashboard Business Intelligence pour l'analyse des associations françaises avec intégration ML

![Django](https://img.shields.io/badge/Django-5.2-green?logo=django)
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-ML%20API-teal?logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📋 Description

Application web de Business Intelligence permettant d'explorer et analyser les données des associations françaises. Le projet intègre des modèles de Machine Learning pour la prédiction via une API hébergée sur Hugging Face Spaces.

## ✨ Fonctionnalités

### 📊 Tableau de Bord
- **Vue Globale** - KPIs principaux, répartition par secteur, évolution temporelle
- **Typologie & Secteurs** - Analyse par type d'activité et secteur
- **Territoires** - Carte interactive avec répartition géographique (Leaflet.js)
- **Dynamique Temporelle** - Évolution des créations dans le temps
- **Détails Localisation** - Tableau complet avec recherche et pagination

### 🤖 Machine Learning (7 Modèles)
- **🔴 Classification** - Prédiction de la classe d'employés (RandomForest)
- **🟢 Régression** - Prédiction des revenus d'autres sources
- **🟣 Binaire** - Classification binaire du range de dons
- **🟠 XGBoost** - Prédiction du revenu brut (Gross Income)
- **💗 Donations** - Prédiction des revenus de dons (XGBoost + ColumnTransformer)
- **🏆 Stacking** - Ensemble stacking pour classification des bénévoles (XGBoost + KNN + AdaBoost → LogisticRegression)
- **🌌 Clustering** - Segmentation non-supervisée (KMeans) avec visualisation interactive 2D (Plotly)

### 🧠 Explainable AI (XAI)
Chaque prédiction est accompagnée d'une explication détaillée :
- **💡 Explications Narratives** - Générées par **GPT-4o-mini** (OpenAI) pour interpréter le résultat en langage naturel.
- **📊 Feature Importance** - Visualisation des facteurs clés contribuant à la décision (Heuristique d'alignement pour KMeans, Feature Importances pour Tree-based models).
- **📈 Transparence** - Affichage clair du "pourquoi" de chaque décision algorithmique directement dans l'interface.

### 🎨 Design
- Interface premium avec thème République Française
- Animation 3D WebGL (Three.js) en arrière-plan
- Splash screen cinématique
- Tooltips interactifs (Tippy.js)
- Design responsive

## 🛠️ Technologies

| Couche | Technologies |
|--------|--------------|
| **Backend** | Django 5.2, Python 3.12 |
| **Frontend** | Bootstrap 5, Chart.js, Plotly.js, Leaflet.js, Three.js |
| **ML API** | FastAPI, scikit-learn, XGBoost, OpenAI API |
| **Hébergement ML** | Hugging Face Spaces |
| **Base de données** | SQLite (Django) / Supabase PostgreSQL (Logs, Clustering Data) |

## 🚀 Installation

### Prérequis
- Python 3.10+
- pip

### Étapes

1. **Cloner le repository**
```bash
git clone <repository-url>
cd "projet bi integ"
```

2. **Créer un environnement virtuel**
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac
```

3. **Installer les dépendances**
```bash
pip install -r requirements.txt
```

4. **Appliquer les migrations**
```bash
cd BI
python manage.py migrate
```

5. **Charger les données (optionnel)**
```bash
python manage.py load_data --csv path/to/final1.csv
```

6. **Lancer le serveur**
```bash
python manage.py runserver
```

7. **Accéder à l'application**
```
http://127.0.0.1:8000/
```

## 📁 Structure du Projet

```
projet bi integ/
├── BI/                          # Projet Django
│   ├── BI/                      # Configuration Django
│   │   ├── settings.py
│   │   ├── urls.py
│   │   └── wsgi.py
│   ├── dashboard/               # Application principale
│   │   ├── templates/dashboard/ # Templates HTML
│   │   ├── management/commands/ # Commandes Django
│   │   ├── models.py            # Modèle Association
│   │   ├── views.py             # Vues et API
│   │   └── urls.py              # Routes
│   └── manage.py
├── models/                      # Modèles ML (.pkl)
├── app_refactored.py            # API FastAPI principale (Prod)
├── updated_app.py               # API FastAPI (Dev/Legacy)
├── supabase_schema.sql          # Schéma SQL pour le monitoring
├── test_models.py               # Tests API
├── requirements.txt             # Dépendances Python
├── .gitignore
└── README.md
```

## 🔗 API ML (Hugging Face Spaces)

L'API ML est hébergée sur Hugging Face Spaces :

**URL de base** : `https://shiverdeath-biproject.hf.space`

### Endpoints

| Méthode | Endpoint | Description | Target |
|---------|----------|-------------|--------|
| GET | `/` | Statut de l'API | - |
| GET | `/models` | Liste des modèles | - |
| GET | `/health` | Health check | - |
| GET | `/metrics` | Prometheus metrics | - |
| GET | `/stats` | Statistiques des prédictions | - |
| GET | `/logs` | Logs récents | - |
| GET | `/clustering/data` | Données pour visualisations | Cluster Assignments |
| POST | `/predict/randomforest` | Classification | Employee Class |
| POST | `/predict_regression/regression_other_sources` | Régression | Income: Other Sources |
| POST | `/predict_binary/donation_range` | Binaire | Donation Range |
| POST | `/predict_xgboost/xgboost_gross_income` | XGBoost | Gross Income |
| POST | `/predict_donations/xgboost_donations` | Donations | Income: Donations |
| POST | `/predict_stacking/stacking_volunteer` | Stacking | Volunteer Class |
| POST | `/clustering/predict` | Clustering | Cluster Assignment (KMeans) |

### Exemple d'utilisation

```python
import requests

# Test Classification
response = requests.post(
    "https://shiverdeath-biproject.hf.space/predict/randomforest",
    json={
        "surplus_deficit": -137699000.0,
        "cash_at_hand": 331570000.0,
        "start_season": "winter",
        "end_season": "winter",
        # ... autres champs
    }
)
print(response.json())

# Test Stacking
response = requests.post(
    "https://shiverdeath-biproject.hf.space/predict_stacking/stacking_volunteer",
    json={
        "surplus_deficit": -137699000.0,
        "start_season": 3,  # Label encoded
        "number_employees_class_reduced": 3,
        # ... autres champs
    }
)
print(response.json())
```

## 📸 Captures d'écran

### Page d'accueil
- Splash screen animé avec logo République Française
- Grille de navigation avec cartes interactives
- Animation 3D en arrière-plan

### Pages ML
- Interface professionnelle avec switch entre modèles
- Formulaires organisés en cartes
- Résultats avec probabilités et confiance

## 📊 Monitoring & Observabilité

### Prometheus Metrics
L'API expose un endpoint `/metrics` compatible Prometheus pour la collecte de métriques :
- `http_requests_total` - Nombre total de requêtes HTTP
- `http_request_duration_seconds` - Durée des requêtes
- `ml_predictions_total` - Nombre de prédictions par modèle
- `ml_prediction_latency_seconds` - Latence des prédictions ML
- `ml_models_loaded_total` - Nombre de modèles chargés

### Dashboard de Monitoring Django
Accédez au dashboard intégré à `/ml-monitoring/` pour :
- 📊 Statistiques en temps réel (prédictions totales, latence moyenne)
- 🤖 Statistiques par modèle avec graphiques
- 📋 Logs des prédictions récentes
- 🔄 Actualisation automatique toutes les 30 secondes

### API de Stats
```bash
# Obtenir les statistiques
curl https://shiverdeath-biproject.hf.space/stats

# Obtenir les logs récents
curl https://shiverdeath-biproject.hf.space/logs?limit=10
```

### Stockage des Logs
Les logs de monitoring sont stockés de manière persistante sur **Supabase** (PostgreSQL) pour assurer la durabilité et permettre des analyses historiques avancées.

## 🔍 Assistant de Recommandation (IA)

Un **Assistant Intelligent** 🤖 est intégré au tableau de bord pour aider les utilisateurs à trouver des associations pertinentes via la recherche sémantique.

### Fonctionnalités
- **Recherche en langage naturel** : "club de foot pour enfants", "aide aux devoirs", etc.
- **Moteur Vectoriel** : Utilise **Pinecone** pour l'indexation et la recherche vectorielle.
- **Embeddings** : Modèle `all-MiniLM-L6-v2` via **SentenceTransformers**.
- **UI Interactive** : Chatbot flottant accessible sur toutes les pages avec métadonnées au survol.



## 📄 License

MIT License - Libre d'utilisation et modification.


