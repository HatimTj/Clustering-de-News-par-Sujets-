# Clustering-de-News-par-Sujets-


> **Projet  — Stratégies d'Exploration de Données**   
> Réalisé par : **Hatim Tajimi**

---

## Aperçu

Ce projet implémente un pipeline complet de **clustering non supervisé d'articles de presse** en anglais. À partir du dataset public *20 Newsgroups*, il regroupe automatiquement des articles selon cinq grandes thématiques, sans utiliser leurs labels pendant l'apprentissage.

| Thème | Catégorie source | Articles |
|---|---|---|
| Sport | rec.sport.hockey | 902 |
| Science | sci.space | 906 |
| Santé | sci.med | 920 |
| Technologie | comp.graphics | 881 |
| Politique | talk.politics.misc | 709 |
| **Total** | | **4 318** |

---

## Structure du projet

```
projet Clustering_News/
├── Projet_Clustering_News_HatimTajimi.ipynb   # Notebook d'analyse complet
├── train_model.py                              # Entraînement et sauvegarde du pipeline
├── app.py                                     # Application Streamlit interactive
├── requirements.txt                           # Dépendances Python
├── model/                                     # Modèles sérialisés (générés par train_model.py)
│   ├── tfidf_vectorizer.joblib
│   ├── svd_model.joblib
│   ├── kmeans_model.joblib
│   ├── cluster_to_theme.joblib
│   ├── tfidf_norm.joblib
│   ├── cleaned_texts.joblib
│   ├── dataframe.pkl
│   ├── cluster_labels.npy
│   ├── tsne_coords.npy
│   └── tsne_sample_idx.npy
├── A_distribution.png    # Distribution des catégories et longueurs
├── C_bow.png             # Visualisation Bag of Words
├── D_tfidf.png           # Visualisation TF-IDF
├── E_elbow.png           # Méthode Elbow (choix de K)
├── F_evaluation.png      # Comparaison des métriques
├── H_tsne.png            # Projection t-SNE 2D
├── I_wordclouds.png      # WordClouds par cluster
└── I_heatmap.png         # Heatmap clusters vs catégories réelles
```

---

## Pipeline technique

```
20 Newsgroups  →  Prétraitement  →  TF-IDF     →  SVD (LSA)  →  K-Means  →  5 Clusters
(5 catégories)    stopwords          5 000 feat     100 dim       K = 5       thèmes
                  lemmatisation      sublinear      L2 normalize  n_init=10
                  NLTK               min_df=2
```

### Étapes détaillées

| Étape | Méthode | Détail |
|---|---|---|
| **Chargement** | `fetch_20newsgroups` (sklearn) | `remove=(headers, footers, quotes)`, textes > 100 caractères |
| **Prétraitement** | NLTK | Minuscules → suppression chiffres/ponctuation → stopwords → lemmatisation |
| **Vectorisation** | `TfidfVectorizer` | 5 000 features, `sublinear_tf=True`, `min_df=2`, `max_df=0.95` |
| **Réduction dim.** | `TruncatedSVD` (LSA) | 5 000D → 100D, atténue la malédiction de la dimensionnalité |
| **Normalisation** | L2 normalize | Rend les vecteurs comparables indépendamment de la longueur des articles |
| **Clustering** | `KMeans` | K=5, `n_init=10`, `random_state=42` |
| **Visualisation** | t-SNE | 50D → 2D sur 500 articles échantillonnés, `perplexity=30` |

---

## Résultats d'évaluation

| Méthode | Silhouette | ARI | Homogeneity |
|---|---|---|---|
| BoW + K-Means | 0.0471 | 0.2046 | 0.2603 |
| **TF-IDF + K-Means** | **0.0374** | **0.5544** | **0.5969** |
| TF-IDF + Agglomératif | 0.0347 | 0.3303 | 0.4205 |

**TF-IDF + K-Means** obtient les meilleurs scores d'ARI et d'Homogeneity. DBSCAN a été testé mais classe 94 % des points comme bruit en raison de la haute dimensionnalité des vecteurs textuels.

### Mots dominants par cluster

| Cluster | Thème détecté | Mots-clés principaux |
|---|---|---|
| 0 | Sport | game, team, hockey, player, playoff, play, season |
| 1 | Science | space, orbit, launch, shuttle, earth, nasa, moon |
| 2 | Santé | doctor, patient, disease, cause, effect, gordon |
| 3 | Politique | people, would, one, think, like, right, say |
| 4 | Technologie | thanks, file, graphic, image, please, anyone |

---

## Installation et lancement

### Prérequis

- Python 3.8+

### 1. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 2. Entraîner le modèle (une seule fois)

```bash
python train_model.py
```

Ce script charge le dataset, effectue tout le pipeline (prétraitement → TF-IDF → SVD → K-Means → t-SNE) et sauvegarde les artefacts dans le dossier `model/`.

### 3. Lancer l'application Streamlit

```bash
streamlit run app.py
```

L'application s'ouvre automatiquement dans le navigateur sur `http://localhost:8501`.

---

## Application interactive

L'interface Streamlit propose six pages :

| Page | Contenu |
|---|---|
| **Accueil** | KPIs du corpus, cartes thématiques, pipeline résumé, comparaison des représentations |
| **Prédire un Article** | Saisie libre ou exemples prédéfinis — classifie un nouvel article et affiche des articles similaires |
| **Visualisation t-SNE** | Scatter plot interactif 2D, filtrable par nombre de points et colorable par catégorie réelle ou cluster prédit |
| **WordClouds** | Nuages de mots par cluster K-Means et par catégorie réelle |
| **Statistiques** | Distribution des classes, longueurs des articles, métriques d'évaluation, heatmap clusters/catégories |
| **À propos** | Architecture technique, métriques, instructions de lancement |

---

## Notebook d'analyse

Le notebook `Projet_Clustering_News_HatimTajimi.ipynb` couvre l'intégralité de l'étude académique en dix parties :

- **A** — Chargement et exploration des données (distribution, longueurs)
- **B** — Prétraitement textuel (stopwords, lemmatisation NLTK)
- **C** — Représentation Bag of Words
- **D** — Représentation TF-IDF
- **E** — Clustering non supervisé (K-Means, Agglomératif, DBSCAN) + méthode Elbow
- **F** — Évaluation comparative (Silhouette, ARI, Homogeneity)
- **G** — Embeddings contextuels ELMo / Word2Vec (fallback si TensorFlow indisponible)
- **H** — Visualisation t-SNE (TF-IDF vs ELMo)
- **I** — Analyse des clusters (mots dominants, WordClouds, heatmap)
- **J** — Discussion scientifique (applications, multilingue, nouveaux thèmes, embeddings modernes)

---

## Dépendances

```
streamlit>=1.28.0
scikit-learn>=1.0.0
nltk>=3.7
matplotlib>=3.5.0
seaborn>=0.12.0
wordcloud>=1.9.0
pandas>=1.5.0
numpy>=1.21.0
joblib>=1.2.0
plotly>=5.0.0
```

---

## Choix techniques justifiés

| Composant | Choix | Justification |
|---|---|---|
| Vectorisation | TF-IDF | Pénalise les mots fréquents génériques, valorise les termes thématiques discriminants |
| Réduction | TruncatedSVD 100D | Atténue la malédiction de la dimensionnalité, accélère K-Means |
| Normalisation | L2 | Rend la distance euclidienne équivalente à la similarité cosinus |
| Clustering | K-Means (K=5) | Rapide, efficace sur espaces vectoriels normalisés — confirmé par la méthode Elbow |
| Visualisation | t-SNE | Préserve la structure locale pour révéler les clusters en 2D |
| Interface | Streamlit | Déploiement rapide de démos ML en Python pur |

---

## Licence

Projet académique — EMSI Rabat, 2024-2025. Usage pédagogique uniquement.
