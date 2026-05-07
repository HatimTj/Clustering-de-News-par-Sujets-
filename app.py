"""
app.py — Application Streamlit : Clustering de News par Sujets
Projet 3 — Stratégies d'Exploration de Données — EMSI Rabat
Encadré par : Pr. Idriss BARBARA

Lancement :
    streamlit run app.py
"""

import os
import re
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import joblib
import nltk
import streamlit as st
from sklearn.preprocessing import normalize
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go

# ── Page config (doit être le 1er appel Streamlit) ──────────
st.set_page_config(
    page_title='News Clustering — EMSI',
    page_icon='📰',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ── Constantes visuelles ────────────────────────────────────
THEME_COLORS = {
    'Sport':       '#2196F3',
    'Politique':   '#4CAF50',
    'Sante':       '#FF9800',
    'Technologie': '#E91E63',
    'Science':     '#9C27B0',
}
THEME_ICONS = {
    'Sport':       '⚽',
    'Politique':   '🏛️',
    'Sante':       '🏥',
    'Technologie': '💻',
    'Science':     '🔭',
}
CATEGORY_TO_THEME = {
    'rec.sport.hockey':   'Sport',
    'talk.politics.misc': 'Politique',
    'sci.med':            'Sante',
    'comp.graphics':      'Technologie',
    'sci.space':          'Science',
}

# ── CSS global ──────────────────────────────────────────────
st.markdown("""
<style>
/* Carte thème dans la page Accueil */
.theme-card {
    border-radius: 14px;
    padding: 22px 10px;
    text-align: center;
    color: white;
    margin-bottom: 8px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
}
.theme-card .icon  { font-size: 2.4em; }
.theme-card .name  { font-size: 1.15em; font-weight: 700; margin-top: 4px; }
.theme-card .count { font-size: 0.85em; opacity: 0.88; }

/* Résultat de prédiction */
.pred-box {
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    color: white;
    margin: 14px 0;
    box-shadow: 0 6px 20px rgba(0,0,0,0.18);
}
.pred-box .p-icon  { font-size: 3em; }
.pred-box .p-label { font-size: 1.1em; opacity: 0.9; margin-top: 4px; }
.pred-box .p-theme { font-size: 2em; font-weight: 800; }

/* Article similaire */
.sim-card {
    border-radius: 0 10px 10px 0;
    padding: 12px 16px;
    background: #f8f9fa;
    margin: 7px 0;
}
.sim-badge {
    display: inline-block;
    padding: 2px 12px;
    border-radius: 12px;
    color: white;
    font-size: 0.78em;
    font-weight: 600;
}
.sim-score { float: right; color: #888; font-size: 0.85em; }
.sim-text  { margin: 7px 0 0; color: #333; font-size: 0.88em; line-height: 1.5; }

/* Masquer le menu hamburger streamlit */
#MainMenu {visibility: hidden;}
footer     {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── NLTK downloads (silencieux) ─────────────────────────────
for _r in ['stopwords', 'punkt', 'punkt_tab', 'wordnet', 'omw-1.4']:
    try:
        nltk.download(_r, quiet=True)
    except Exception:
        pass

from nltk.corpus import stopwords as _sw
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

_lemmatizer = WordNetLemmatizer()
_stop_words  = set(_sw.words('english'))

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    return ' '.join(
        _lemmatizer.lemmatize(t)
        for t in tokens
        if t not in _stop_words and len(t) > 2
    )

# ── Chargement des modèles (mis en cache) ───────────────────
@st.cache_resource(show_spinner='Chargement des modeles...')
def load_models():
    d = 'model'
    return {
        'tfidf':          joblib.load(f'{d}/tfidf_vectorizer.joblib'),
        'svd':            joblib.load(f'{d}/svd_model.joblib'),
        'kmeans':         joblib.load(f'{d}/kmeans_model.joblib'),
        'c2t':            joblib.load(f'{d}/cluster_to_theme.joblib'),
        'cleaned_texts':  joblib.load(f'{d}/cleaned_texts.joblib'),
        'tfidf_norm':     joblib.load(f'{d}/tfidf_norm.joblib'),
        'cluster_labels': np.load(f'{d}/cluster_labels.npy'),
        'tsne_coords':    np.load(f'{d}/tsne_coords.npy'),
        'tsne_idx':       np.load(f'{d}/tsne_sample_idx.npy').astype(int),
        'df':             pd.read_pickle(f'{d}/dataframe.pkl'),
    }

# ── Vérification du modèle ──────────────────────────────────
if not os.path.exists('model/kmeans_model.joblib'):
    st.error('### Modele introuvable')
    st.markdown("""
    Le dossier `model/` est absent. Entraînez d'abord le modèle :
    ```bash
    python train_model.py
    ```
    Puis relancez l'application.
    """)
    st.stop()

M = load_models()
tfidf          = M['tfidf']
svd            = M['svd']
kmeans         = M['kmeans']
c2t            = M['c2t']
cleaned_texts  = M['cleaned_texts']
tfidf_norm     = M['tfidf_norm']
cluster_labels = M['cluster_labels']
tsne_coords    = M['tsne_coords']
tsne_idx       = M['tsne_idx']
df             = M['df']

# ── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📰 News Clustering")
    st.markdown("**EMSI Rabat — IA & Data Science**")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🏠  Accueil",
         "🔍  Prédire un Article",
         "🗺️  Visualisation t-SNE",
         "☁️  WordClouds",
         "📊  Statistiques",
         "ℹ️  À propos"],
        label_visibility='collapsed',
    )
    st.markdown("---")
    st.caption("Pr. Idriss BARBARA")
    st.caption(f"Corpus : {len(df):,} articles · 5 thèmes")

# ════════════════════════════════════════════════════════════
# PAGE 1 — ACCUEIL
# ════════════════════════════════════════════════════════════
if page == "🏠  Accueil":
    st.title("📰 Clustering de News par Sujets")
    st.markdown("**Stratégies d'Exploration de Données · 4ème Année IA & Data Science · EMSI Rabat**")
    st.markdown("---")

    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Documents", f"{len(df):,}")
    k2.metric("Thèmes", "5")
    k3.metric("Vocabulaire TF-IDF", "5 000")
    k4.metric("Algorithme", "K-Means")

    st.markdown("---")
    st.subheader("Thèmes détectés automatiquement")

    cols = st.columns(5)
    for col, (theme, color) in zip(cols, THEME_COLORS.items()):
        count = int(np.sum([c2t.get(int(l), '') == theme for l in cluster_labels]))
        icon  = THEME_ICONS[theme]
        col.markdown(
            f"<div class='theme-card' style='background:{color}'>"
            f"<div class='icon'>{icon}</div>"
            f"<div class='name'>{theme}</div>"
            f"<div class='count'>{count} articles</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Pipeline complet")
    st.markdown("""
    ```
    20 Newsgroups  →  Prétraitement  →  TF-IDF     →  SVD       →  K-Means  →  5 Clusters
    (5 catégories)    stopwords          5 000 feat     100 dim      K = 5       thèmes
                      lemmatisation      sublinear      normalize    n_init=10
    ```
    """)

    st.subheader("Représentations textuelles comparées")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.info("**Bag of Words**\nComptage brut des mots. Matrice creuse. Ignore le contexte et l'importance relative des termes.")
    with r2:
        st.success("**TF-IDF**\nPénalise les mots trop fréquents. Valorise les termes discriminants par thème. **Meilleure performance.**")
    with r3:
        st.warning("**ELMo / Word2Vec**\nEmbeddings contextuels. Capture la sémantique. Coût computationnel élevé.")

# ════════════════════════════════════════════════════════════
# PAGE 2 — PRÉDIRE UN ARTICLE
# ════════════════════════════════════════════════════════════
elif page == "🔍  Prédire un Article":
    st.title("🔍 Prédire le Thème d'un Article")
    st.markdown("Collez n'importe quel article de presse en anglais pour identifier son thème automatiquement.")
    st.markdown("---")

    EXAMPLES = {
        "— Choisir un exemple —": "",
        "Sport (hockey)": (
            "The team won the championship after a spectacular game last night. "
            "The goalie made incredible saves throughout the playoffs and the crowd went wild. "
            "The coach praised the entire roster for their dedication during the season."
        ),
        "Politique": (
            "The senator announced new legislation regarding healthcare funding. "
            "Congress is debating the controversial bill this week amid protests. "
            "The president urged both parties to reach a bipartisan agreement before the deadline."
        ),
        "Santé (médecine)": (
            "Researchers discovered a new treatment for type 2 diabetes that could help millions of patients. "
            "The clinical trial showed a significant reduction in blood sugar levels after six months. "
            "The drug is expected to receive FDA approval by next year."
        ),
        "Technologie (informatique)": (
            "The new graphics card supports ray tracing and delivers twice the performance of previous generation hardware. "
            "Developers can now render complex 3D scenes in real time using the latest GPU drivers. "
            "The chip uses an advanced 4nm process to improve power efficiency."
        ),
        "Science (espace)": (
            "NASA confirmed the discovery of water ice deposits near the moon south pole. "
            "This finding opens new possibilities for future crewed lunar missions and permanent bases. "
            "Scientists believe the ice could be used to produce oxygen and rocket fuel."
        ),
    }

    col_ex, _ = st.columns([2, 3])
    with col_ex:
        choice = st.selectbox("Exemple prédéfini :", list(EXAMPLES.keys()))

    article_input = st.text_area(
        "Texte de l'article :",
        value=EXAMPLES[choice],
        height=180,
        placeholder="Collez ici un article de presse en anglais...",
    )

    predict_btn = st.button("Analyser et prédire", type="primary", use_container_width=True)

    if predict_btn:
        if not article_input.strip():
            st.warning("Veuillez saisir un texte avant de lancer la prédiction.")
        else:
            with st.spinner("Analyse en cours..."):
                cleaned   = preprocess(article_input)
                vec       = tfidf.transform([cleaned])
                vec_svd   = svd.transform(vec)
                vec_norm  = normalize(vec_svd)
                cluster   = int(kmeans.predict(vec_norm)[0])
                theme     = c2t.get(cluster, f'Cluster {cluster}')
                color     = THEME_COLORS.get(theme, '#666666')
                icon      = THEME_ICONS.get(theme, '📰')

                # Distances à chaque centroïde → score de proximité
                dists       = np.linalg.norm(kmeans.cluster_centers_ - vec_norm, axis=1)
                raw_scores  = 1.0 / (1.0 + dists)
                scores_norm = raw_scores / raw_scores.sum()

            st.markdown("---")
            left, right = st.columns([1, 2])

            with left:
                st.markdown(
                    f"<div class='pred-box' style='background:{color}'>"
                    f"<div class='p-icon'>{icon}</div>"
                    f"<div class='p-theme'>{theme}</div>"
                    f"<div class='p-label'>Cluster {cluster} identifié</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                # Mots-clés de l'article
                words = cleaned.split()
                if words:
                    st.markdown("**Mots-clés extraits :**")
                    kw_html = ' '.join(
                        f"<span style='background:{color}22;border:1px solid {color};"
                        f"border-radius:10px;padding:2px 9px;font-size:0.82em;"
                        f"color:{color};margin:2px;display:inline-block'>{w}</span>"
                        for w in words[:18]
                    )
                    st.markdown(kw_html, unsafe_allow_html=True)

            with right:
                # Graphique de proximité
                theme_labels = [c2t.get(i, f'C{i}') for i in range(5)]
                fig_conf = px.bar(
                    x=theme_labels,
                    y=scores_norm,
                    color=theme_labels,
                    color_discrete_map=THEME_COLORS,
                    labels={'x': 'Thème', 'y': 'Score de proximité'},
                    title="Proximité aux centroïdes de chaque thème",
                    text=[f"{v:.1%}" for v in scores_norm],
                )
                fig_conf.update_traces(textposition='outside')
                fig_conf.update_layout(showlegend=False, height=320,
                                       plot_bgcolor='white',
                                       yaxis=dict(tickformat='.0%'))
                st.plotly_chart(fig_conf, use_container_width=True)

            # Articles similaires
            st.markdown("---")
            st.subheader("Articles les plus similaires dans le corpus")
            sims    = np.dot(tfidf_norm, vec_norm.T).flatten()
            top_idx = sims.argsort()[-6:][::-1]

            for idx in top_idx[:5]:
                sim_score = float(sims[idx])
                sim_cluster = int(cluster_labels[idx])
                sim_theme   = c2t.get(sim_cluster, '?')
                sim_color   = THEME_COLORS.get(sim_theme, '#666')
                excerpt     = df['text'].iloc[idx][:220].strip().replace('\n', ' ')
                st.markdown(
                    f"<div class='sim-card' style='border-left:4px solid {sim_color}'>"
                    f"<span class='sim-badge' style='background:{sim_color}'>{sim_theme}</span>"
                    f"<span class='sim-score'>Similarité cosinus : {sim_score:.3f}</span>"
                    f"<div class='sim-text'>{excerpt}…</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

# ════════════════════════════════════════════════════════════
# PAGE 3 — VISUALISATION t-SNE
# ════════════════════════════════════════════════════════════
elif page == "🗺️  Visualisation t-SNE":
    st.title("🗺️ Visualisation t-SNE des Articles")
    st.markdown(
        "Projection 2D de l'espace TF-IDF (100 dimensions → 2D via t-SNE). "
        "Chaque point représente un article. Les points proches partagent un vocabulaire similaire."
    )
    st.markdown("---")

    c_opt, s_opt = st.columns([2, 3])
    with c_opt:
        color_by = st.radio("Colorier par :", ["Catégorie réelle", "Cluster K-Means"], horizontal=True)
    with s_opt:
        show_n = st.slider("Nombre de points affichés :", 100, len(tsne_idx), min(400, len(tsne_idx)), 50)

    idx_plot = tsne_idx[:show_n]

    sample_themes_real = [CATEGORY_TO_THEME.get(df['category'].iloc[i], '?') for i in idx_plot]
    sample_themes_pred = [c2t.get(int(cluster_labels[i]), '?')              for i in idx_plot]
    excerpts           = [df['text'].iloc[i][:90].replace('\n', ' ') + '…'  for i in idx_plot]

    color_col  = sample_themes_real if color_by == "Catégorie réelle" else sample_themes_pred
    title_suf  = "Catégories réelles" if color_by == "Catégorie réelle" else "Clusters K-Means prédits"

    plot_df = pd.DataFrame({
        'x':      tsne_coords[:show_n, 0],
        'y':      tsne_coords[:show_n, 1],
        'theme':  color_col,
        'apercu': excerpts,
    })

    fig_tsne = px.scatter(
        plot_df, x='x', y='y',
        color='theme',
        color_discrete_map=THEME_COLORS,
        hover_data={'apercu': True, 'x': False, 'y': False},
        title=f"t-SNE — {title_suf}  ({show_n} articles)",
        labels={'theme': 'Thème'},
    )
    fig_tsne.update_traces(marker=dict(size=6, opacity=0.78))
    fig_tsne.update_layout(
        height=580,
        xaxis=dict(showticklabels=False, title=''),
        yaxis=dict(showticklabels=False, title=''),
        plot_bgcolor='#fafafa',
        legend=dict(title='Thème', font=dict(size=12)),
    )
    st.plotly_chart(fig_tsne, use_container_width=True)

    st.info(
        "**Comment lire ce graphique :** Les articles sémantiquement proches sont "
        "groupés ensemble. Une bonne séparation des couleurs indique que le modèle "
        "TF-IDF + K-Means a bien identifié les thèmes."
    )

# ════════════════════════════════════════════════════════════
# PAGE 4 — WORDCLOUDS
# ════════════════════════════════════════════════════════════
elif page == "☁️  WordClouds":
    st.title("☁️ WordClouds par Cluster")
    st.markdown("Nuages de mots générés à partir des termes les plus fréquents dans chaque groupe.")
    st.markdown("---")

    tab_clus, tab_real = st.tabs(["Par cluster K-Means", "Par catégorie réelle"])

    CMAPS = ['Blues', 'Greens', 'Oranges', 'RdPu', 'Purples']

    def make_wordcloud(texts_list, cmap):
        combined = ' '.join(texts_list)
        if not combined.strip():
            return None
        return WordCloud(
            width=460, height=280,
            background_color='white',
            max_words=60,
            colormap=cmap,
            prefer_horizontal=0.85,
        ).generate(combined)

    with tab_clus:
        cols = st.columns(3)
        for c in range(5):
            mask         = cluster_labels == c
            texts_clus   = [cleaned_texts[i] for i in range(len(cleaned_texts)) if mask[i]]
            theme        = c2t.get(c, f'Cluster {c}')
            color        = THEME_COLORS.get(theme, '#666')
            wc           = make_wordcloud(texts_clus, CMAPS[c])
            if wc is None:
                continue
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.imshow(wc, interpolation='bilinear')
            ax.axis('off')
            ax.set_title(
                f"Cluster {c}  —  {theme}  ({int(mask.sum())} articles)",
                fontsize=11, fontweight='bold', color=color,
            )
            plt.tight_layout(pad=0.3)
            with cols[c % 3]:
                st.pyplot(fig)
            plt.close(fig)

    with tab_real:
        cols2 = st.columns(3)
        for j, (cat, theme) in enumerate(CATEGORY_TO_THEME.items()):
            mask2      = (df['category'] == cat).values
            texts_real = [cleaned_texts[i] for i in df.index[mask2]]
            color      = THEME_COLORS.get(theme, '#666')
            wc2        = make_wordcloud(texts_real, CMAPS[j])
            if wc2 is None:
                continue
            fig2, ax2 = plt.subplots(figsize=(5, 3))
            ax2.imshow(wc2, interpolation='bilinear')
            ax2.axis('off')
            ax2.set_title(
                f"{theme}  ({int(mask2.sum())} articles)",
                fontsize=11, fontweight='bold', color=color,
            )
            plt.tight_layout(pad=0.3)
            with cols2[j % 3]:
                st.pyplot(fig2)
            plt.close(fig2)

# ════════════════════════════════════════════════════════════
# PAGE 5 — STATISTIQUES
# ════════════════════════════════════════════════════════════
elif page == "📊  Statistiques":
    st.title("📊 Statistiques du Corpus et Évaluation")
    st.markdown("---")

    df['nb_mots'] = df['text'].apply(lambda x: len(x.split()))
    df['theme']   = df['category'].map(CATEGORY_TO_THEME)

    # ── Ligne 1 : distribution ──────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        counts_real = df['theme'].value_counts().reset_index()
        counts_real.columns = ['Theme', 'Count']
        fig1 = px.bar(
            counts_real, x='Theme', y='Count',
            color='Theme', color_discrete_map=THEME_COLORS,
            title="Distribution des catégories réelles",
            text='Count',
        )
        fig1.update_traces(textposition='outside')
        fig1.update_layout(showlegend=False, height=360, plot_bgcolor='white')
        st.plotly_chart(fig1, use_container_width=True)

    with col_b:
        theme_pred  = pd.Series([c2t.get(int(l), '?') for l in cluster_labels])
        counts_pred = theme_pred.value_counts().reset_index()
        counts_pred.columns = ['Theme', 'Count']
        fig2 = px.pie(
            counts_pred, names='Theme', values='Count',
            color='Theme', color_discrete_map=THEME_COLORS,
            title="Répartition des clusters K-Means prédits",
            hole=0.35,
        )
        fig2.update_layout(height=360)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Ligne 2 : longueurs ─────────────────────────────────
    fig3 = px.box(
        df, x='theme', y='nb_mots',
        color='theme', color_discrete_map=THEME_COLORS,
        title="Distribution des longueurs d'articles par thème (en mots)",
        labels={'nb_mots': 'Nombre de mots', 'theme': 'Thème'},
        points='outliers',
    )
    fig3.update_layout(showlegend=False, height=380, plot_bgcolor='white')
    st.plotly_chart(fig3, use_container_width=True)

    # ── Métriques d'évaluation ──────────────────────────────
    st.markdown("---")
    st.subheader("Métriques d'évaluation — TF-IDF + K-Means")

    from sklearn.metrics import (adjusted_rand_score,
                                  homogeneity_score,
                                  silhouette_score)

    with st.spinner("Calcul des métriques en cours..."):
        true_lbls = df['label'].values
        ari  = adjusted_rand_score(true_lbls, cluster_labels)
        homo = homogeneity_score(true_lbls, cluster_labels)
        sil  = silhouette_score(tfidf_norm, cluster_labels,
                                sample_size=1000, random_state=42)

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Silhouette Score", f"{sil:.4f}",
        delta="Cohésion interne" if sil > 0.05 else "Faible séparation",
        help="Entre -1 et +1. Plus proche de 1 = clusters bien séparés.",
    )
    m2.metric(
        "ARI (Adjusted Rand Index)", f"{ari:.4f}",
        delta="Accord avec labels réels",
        help="Compare les clusters prédits aux catégories réelles. 1 = parfait.",
    )
    m3.metric(
        "Homogeneity Score", f"{homo:.4f}",
        delta="Pureté des clusters",
        help="Chaque cluster ne contient qu'un seul thème réel. 1 = parfait.",
    )

    # ── Heatmap correspondance ──────────────────────────────
    st.markdown("---")
    st.subheader("Correspondance : Clusters prédits vs Catégories réelles")

    theme_order   = list(THEME_COLORS.keys())
    correspondence = np.zeros((5, 5), dtype=int)
    true_lbls_arr  = df['label'].values
    for pred_l, true_l in zip(cluster_labels, true_lbls_arr):
        c_name = c2t.get(int(pred_l), '?')
        if c_name in theme_order:
            ci = theme_order.index(c_name)
            true_cat = df['category'].iloc[
                np.where(true_lbls_arr == true_l)[0][0]
            ]
            true_theme = CATEGORY_TO_THEME.get(true_cat, '?')
            if true_theme in theme_order:
                ri = theme_order.index(true_theme)
                correspondence[ci, ri] += 1

    fig_heat, ax_heat = plt.subplots(figsize=(8, 5))
    import seaborn as sns
    sns.heatmap(
        correspondence, annot=True, fmt='d', cmap='YlOrRd',
        xticklabels=theme_order, yticklabels=theme_order,
        ax=ax_heat, linewidths=0.5,
    )
    ax_heat.set_xlabel('Catégorie réelle',  fontsize=11)
    ax_heat.set_ylabel('Cluster prédit',    fontsize=11)
    ax_heat.set_title('Heatmap : Clusters K-Means vs Catégories 20 Newsgroups',
                      fontsize=12, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig_heat)
    plt.close(fig_heat)

# ════════════════════════════════════════════════════════════
# PAGE 6 — À PROPOS
# ════════════════════════════════════════════════════════════
elif page == "ℹ️  À propos":
    st.title("ℹ️ À propos du Projet")
    st.markdown("---")

    st.markdown("""
    ## Projet 3 : Clustering de News par Sujets

    | Champ | Détail |
    |---|---|
    | **Module** | Stratégies d'Exploration de Données |
    | **Niveau** | 4ème Année — Intelligence Artificielle & Sciences des Données |
    | **École** | EMSI Rabat |
    | **Encadrant** | Pr. Idriss BARBARA |

    ---

    ## Architecture technique

    | Composant | Choix | Justification |
    |---|---|---|
    | Dataset | 20 Newsgroups (sklearn) | Standard, 5 catégories claires |
    | Prétraitement | NLTK — stopwords + lemmatisation | Réduction du bruit lexical |
    | Vectorisation | TF-IDF (5 000 features) | Meilleure discrimination thématique que BoW |
    | Réduction | TruncatedSVD → 100D | Accélère le clustering, réduit la malédiction dimensionnelle |
    | Normalisation | L2 normalize | Rend les vecteurs comparables en longueur |
    | Clustering | K-Means (K=5, n_init=10) | Rapide, adapté aux espaces vectoriels normalisés |
    | Visualisation | t-SNE → 2D | Préserve la structure locale pour l'affichage |
    | Interface | Streamlit | Idéal pour les démos ML en Python |

    ---

    ## Métriques utilisées

    | Métrique | Rôle |
    |---|---|
    | **Silhouette Score** | Cohésion interne des clusters (entre -1 et +1) |
    | **ARI** | Comparaison avec les vrais labels (robuste aux permutations) |
    | **Homogeneity** | Pureté de chaque cluster par rapport aux catégories réelles |

    ---

    ## Lancer l'application

    ```bash
    # 1. Installer les dépendances
    pip install -r requirements.txt

    # 2. Entraîner le modèle (une seule fois)
    python train_model.py

    # 3. Lancer l'application
    streamlit run app.py
    ```
    """)
