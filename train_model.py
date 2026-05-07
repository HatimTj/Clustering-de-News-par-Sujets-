"""
train_model.py — Entraînement et sauvegarde du pipeline
Projet 3 : Clustering de News par Sujets — EMSI Rabat

Exécutez ce script UNE FOIS avant de lancer l'application :
    python train_model.py
"""

import os
import re
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

# ── Vérification des dépendances ────────────────────────────
import subprocess, sys
deps = {'sklearn': 'scikit-learn', 'nltk': 'nltk',
        'joblib': 'joblib', 'numpy': 'numpy', 'pandas': 'pandas'}
for imp, pip in deps.items():
    try:
        __import__(imp)
    except ImportError:
        print(f'Installation de {pip}...')
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', pip, '-q'])

import nltk
for r in ['stopwords', 'punkt', 'punkt_tab', 'wordnet', 'omw-1.4']:
    try:
        nltk.download(r, quiet=True)
    except Exception:
        pass

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.manifold import TSNE
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import sklearn

# ── Configuration ───────────────────────────────────────────
MODEL_DIR = 'model'
os.makedirs(MODEL_DIR, exist_ok=True)

CATEGORIES = [
    'rec.sport.hockey',
    'talk.politics.misc',
    'sci.med',
    'comp.graphics',
    'sci.space',
]

CATEGORY_TO_THEME = {
    'rec.sport.hockey':   'Sport',
    'talk.politics.misc': 'Politique',
    'sci.med':            'Sante',
    'comp.graphics':      'Technologie',
    'sci.space':          'Science',
}

N_CLUSTERS = 5

# ── Prétraitement ───────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    tokens = [
        lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok not in stop_words and len(tok) > 2
    ]
    return ' '.join(tokens)

# ── Chargement des données ───────────────────────────────────
print('\n[1/6] Chargement du dataset 20 Newsgroups...')
newsgroups = fetch_20newsgroups(
    subset='all',
    categories=CATEGORIES,
    remove=('headers', 'footers', 'quotes'),
    random_state=42,
)
df = pd.DataFrame({
    'text':     newsgroups.data,
    'label':    newsgroups.target,
    'category': [newsgroups.target_names[t] for t in newsgroups.target],
})
df = df[df['text'].str.strip().str.len() > 100].reset_index(drop=True)
print(f'     {len(df)} documents charges ({N_CLUSTERS} categories)')

# ── Prétraitement ───────────────────────────────────────────
print('\n[2/6] Preprocessing des textes...')
cleaned_texts = []
for i, text in enumerate(df['text']):
    cleaned_texts.append(preprocess(text))
    if (i + 1) % 500 == 0:
        print(f'     {i+1}/{len(df)} traites...')
print(f'     {len(df)} documents preprocesses')

# ── TF-IDF ──────────────────────────────────────────────────
print('\n[3/6] Vectorisation TF-IDF...')
tfidf = TfidfVectorizer(max_features=5000, min_df=2, max_df=0.95, sublinear_tf=True)
tfidf_matrix = tfidf.fit_transform(cleaned_texts)
print(f'     Matrice TF-IDF : {tfidf_matrix.shape}')

# ── SVD + normalisation ─────────────────────────────────────
print('\n[4/6] Reduction SVD (100 dimensions)...')
svd = TruncatedSVD(n_components=100, random_state=42)
tfidf_reduced = svd.fit_transform(tfidf_matrix)
tfidf_norm    = normalize(tfidf_reduced)
print(f'     Matrice normalisee : {tfidf_norm.shape}')

# ── K-Means ─────────────────────────────────────────────────
print('\n[5/6] Entrainement K-Means (K=5)...')
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(tfidf_norm)

# Déterminer le thème dominant de chaque cluster
cluster_to_theme = {}
for c in range(N_CLUSTERS):
    mask = cluster_labels == c
    if not mask.any():
        cluster_to_theme[c] = f'Cluster {c}'
        continue
    theme_counts = df['category'][mask].map(CATEGORY_TO_THEME).value_counts()
    cluster_to_theme[c] = theme_counts.index[0]

print('     Mapping clusters -> themes :')
for c, t in cluster_to_theme.items():
    n = int((cluster_labels == c).sum())
    print(f'       Cluster {c} -> {t:<15} ({n} docs)')

# ── t-SNE ───────────────────────────────────────────────────
print('\n[6/6] Calcul t-SNE (sous-ensemble 500 docs)...')
np.random.seed(42)
n_sample   = min(500, len(cleaned_texts))
sample_idx = np.random.choice(len(cleaned_texts), n_sample, replace=False)

skv = tuple(int(x) for x in sklearn.__version__.split('.')[:2])
iter_param = 'max_iter' if skv >= (1, 2) else 'n_iter'

svd50    = TruncatedSVD(n_components=50, random_state=42)
tfidf_50 = svd50.fit_transform(tfidf_matrix[sample_idx])

tsne     = TSNE(n_components=2, random_state=42, perplexity=30,
                learning_rate='auto', **{iter_param: 1000})
coords_2d = tsne.fit_transform(tfidf_50)
print(f'     t-SNE termine : {coords_2d.shape}')

# ── Sauvegarde ───────────────────────────────────────────────
print('\nSauvegarde des modeles...')
joblib.dump(tfidf,             f'{MODEL_DIR}/tfidf_vectorizer.joblib')
joblib.dump(svd,               f'{MODEL_DIR}/svd_model.joblib')
joblib.dump(kmeans,            f'{MODEL_DIR}/kmeans_model.joblib')
joblib.dump(cluster_to_theme,  f'{MODEL_DIR}/cluster_to_theme.joblib')
joblib.dump(cleaned_texts,     f'{MODEL_DIR}/cleaned_texts.joblib')
joblib.dump(tfidf_norm,        f'{MODEL_DIR}/tfidf_norm.joblib')
np.save(f'{MODEL_DIR}/cluster_labels.npy',  cluster_labels)
np.save(f'{MODEL_DIR}/tsne_coords.npy',     coords_2d)
np.save(f'{MODEL_DIR}/tsne_sample_idx.npy', sample_idx)
df.to_pickle(f'{MODEL_DIR}/dataframe.pkl')

print('\n' + '='*55)
print('  Modeles sauvegardes dans le dossier model/')
print('  Lancez maintenant : streamlit run app.py')
print('='*55 + '\n')
