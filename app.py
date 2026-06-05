"""RoadSign AI - Streamlit demonstration and model analysis dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.constants import ARTIFACTS_DIR, CLASS_NAMES, PROJECT_ROOT
from src.data import prepare_uploaded_image

st.set_page_config(
    page_title="RoadSign AI",
    page_icon="R",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODEL_COMPARISON = [
    {
        "Modèle": "CNN simple",
        "Accuracy": 0.9606492478226445,
        "Macro F1": 0.9456714586381594,
        "Paramètres": "116k",
        "Fichier": "simple_cnn.keras",
        "Décision": "Retenu",
    },
    {
        "Modèle": "EfficientNetB0 fine-tuné",
        "Accuracy": 0.7350752177355503,
        "Macro F1": 0.6538185306783568,
        "Paramètres": "4M+",
        "Fichier": "gtsrb_best.keras",
        "Décision": "Écarté",
    },
]


def inject_style() -> None:
    css = (PROJECT_ROOT / "assets" / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def load_json(name: str) -> dict | list | None:
    path = ARTIFACTS_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_dataset_frame(split: str) -> pd.DataFrame | None:
    path = DATA_DIR / f"{split}.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    frame["Classe"] = frame["ClassId"].map(lambda index: CLASS_NAMES[int(index)])
    frame["Split"] = split
    frame["Surface"] = frame["Width"] * frame["Height"]
    frame["Ratio"] = frame["Width"] / frame["Height"]
    return frame


@st.cache_resource
def load_model():
    metadata = load_json("model_selection.json") or {}
    model_file = metadata.get("model_file", "gtsrb_best.keras")
    model_path = ARTIFACTS_DIR / model_file
    if not model_path.exists():
        return None
    import tensorflow as tf

    return tf.keras.models.load_model(model_path)


def metric_card(label: str, value: str, hint: str) -> None:
    st.markdown(
        f"""<div class="metric-card">
        <div class="label">{label}</div><div class="value">{value}</div>
        <div class="hint">{hint}</div></div>""",
        unsafe_allow_html=True,
    )


def info_card(title: str, body: str) -> None:
    st.markdown(
        f'<div class="info-card"><h3>{title}</h3><p>{body}</p></div>',
        unsafe_allow_html=True,
    )


def model_comparison_frame() -> pd.DataFrame:
    artifact = load_json("model_comparison.json")
    if isinstance(artifact, list):
        return pd.DataFrame(artifact)
    return pd.DataFrame(DEFAULT_MODEL_COMPARISON)


def render_sidebar() -> str:
    st.sidebar.markdown(
        '<div class="brand"><span class="brand-mark">R</span> RoadSign AI</div>',
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Navigation",
        [
            "Vue d'ensemble",
            "Visualisation des données",
            "Scanner un panneau",
            "Comparaison des modèles",
            "Performances détaillées",
            "Méthodologie",
        ],
        label_visibility="collapsed",
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("Projet Deep Learning · Master 2")
    metadata = load_json("model_selection.json") or {}
    model_file = metadata.get("model_file", "gtsrb_best.keras")
    model_ready = (ARTIFACTS_DIR / model_file).exists()
    status = "Modèle prêt" if model_ready else "Poids à entraîner"
    st.sidebar.info(f"**Statut**\n\n{status}")
    if metadata:
        st.sidebar.caption(f"Modèle sélectionné : {metadata.get('model_name', model_file)}")
    return page


def overview() -> None:
    metrics = load_json("metrics.json") or {}
    selected = metrics.get("model", "CNN simple")
    accuracy = metrics.get("accuracy")
    score_text = f"{accuracy:.2%}" if isinstance(accuracy, float) else "à entraîner"
    st.markdown(
        f"""<section class="hero">
        <span class="eyebrow">Computer vision · Sécurité routière</span>
        <h1>Comprendre la route,<br><strong>un panneau à la fois.</strong></h1>
        <p>RoadSign AI classe 43 panneaux GTSRB, compare un CNN spécialisé
        à EfficientNetB0 et transforme les résultats en démonstration claire.</p>
        </section>""",
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    values = [
        ("Classes", "43", "Panneaux GTSRB"),
        ("Images", "50k+", "Train + test"),
        ("Modèle retenu", selected, "Choisi sur le test"),
        ("Accuracy test", score_text, "Résultat réel exporté"),
    ]
    for col, (label, value, hint) in zip(cols, values):
        with col:
            metric_card(label, value, hint)

    st.markdown("## Parcours de démonstration")
    left, middle, right = st.columns(3)
    with left:
        info_card(
            "01 · Explorer",
            "Observer l'équilibre des classes, les tailles d'images et quelques exemples représentatifs.",
        )
    with middle:
        info_card(
            "02 · Comparer",
            "Comprendre pourquoi le CNN simple surpasse le transfert dans cette exécution.",
        )
    with right:
        info_card(
            "03 · Prédire",
            "Charger une image et obtenir la classe probable avec les deux alternatives principales.",
        )


def data_visualization() -> None:
    st.markdown('<span class="eyebrow">Dataset GTSRB</span>', unsafe_allow_html=True)
    st.title("Visualisation des données")
    train = load_dataset_frame("Train")
    test = load_dataset_frame("Test")
    if train is None or test is None:
        st.warning(
            "Les fichiers `data/Train.csv` et `data/Test.csv` sont nécessaires pour afficher cet onglet."
        )
        return

    total = len(train) + len(test)
    cols = st.columns(4)
    values = [
        ("Train", f"{len(train):,}".replace(",", " "), "Images d'entraînement"),
        ("Test", f"{len(test):,}".replace(",", " "), "Images de test"),
        ("Classes", f"{train['ClassId'].nunique()}", "Catégories distinctes"),
        ("Taille médiane", f"{int(train['Width'].median())}×{int(train['Height'].median())}", f"{total:,} images".replace(",", " ")),
    ]
    for col, (label, value, hint) in zip(cols, values):
        with col:
            metric_card(label, value, hint)

    tab_distribution, tab_geometry, tab_gallery = st.tabs(
        ["Répartition des classes", "Taille des images", "Galerie"]
    )

    with tab_distribution:
        counts = (
            train.groupby(["ClassId", "Classe"])
            .size()
            .reset_index(name="Images")
            .sort_values("Images", ascending=False)
        )
        fig = px.bar(
            counts,
            x="Classe",
            y="Images",
            color="Images",
            color_continuous_scale=["#dbeafe", "#1677ff", "#0755c9"],
            title="Nombre d'images par classe dans le train",
        )
        fig.update_layout(height=520, xaxis_tickangle=-65, margin=dict(l=0, r=0, t=50, b=180))
        st.plotly_chart(fig, width="stretch")

        c1, c2, c3 = st.columns(3)
        imbalance = counts["Images"].max() / counts["Images"].min()
        with c1:
            metric_card("Classe la plus fréquente", str(counts.iloc[0]["Images"]), counts.iloc[0]["Classe"])
        with c2:
            metric_card("Classe la plus rare", str(counts.iloc[-1]["Images"]), counts.iloc[-1]["Classe"])
        with c3:
            metric_card("Ratio déséquilibre", f"{imbalance:.1f}×", "Max / min")

    with tab_geometry:
        sample = pd.concat([train.sample(min(6000, len(train)), random_state=42), test])
        fig = px.scatter(
            sample,
            x="Width",
            y="Height",
            color="Split",
            opacity=0.38,
            marginal_x="histogram",
            marginal_y="histogram",
            title="Variabilité des tailles d'images avant resize",
            color_discrete_map={"Train": "#1677ff", "Test": "#0755c9"},
        )
        fig.update_layout(height=580, margin=dict(l=0, r=0, t=50, b=0))
        st.plotly_chart(fig, width="stretch")

        fig2 = px.box(
            train,
            x="ClassId",
            y="Surface",
            color_discrete_sequence=["#1677ff"],
            title="Surface des images par classe",
        )
        fig2.update_layout(height=420, margin=dict(l=0, r=0, t=50, b=0))
        st.plotly_chart(fig2, width="stretch")

    with tab_gallery:
        class_id = st.selectbox(
            "Classe à visualiser",
            options=sorted(train["ClassId"].unique()),
            format_func=lambda index: f"{index} · {CLASS_NAMES[int(index)]}",
        )
        rows = train[train["ClassId"] == class_id].sample(
            min(8, (train["ClassId"] == class_id).sum()), random_state=7
        )
        gallery_cols = st.columns(4)
        for idx, (_, row) in enumerate(rows.iterrows()):
            image_path = DATA_DIR / row["Path"]
            with gallery_cols[idx % 4]:
                if image_path.exists():
                    st.image(str(image_path), caption=f"{row['Width']}×{row['Height']}", width="stretch")
        st.caption("Ces images illustrent la variété de cadrage, luminosité et résolution du dataset.")


def scanner() -> None:
    st.markdown('<span class="eyebrow">Laboratoire de prédiction</span>', unsafe_allow_html=True)
    st.title("Scanner un panneau")
    st.caption("Formats acceptés : JPG, JPEG et PNG. Une image centrée donne de meilleurs résultats.")
    uploaded = st.file_uploader("Déposez une image ici", type=["jpg", "jpeg", "png"])

    if uploaded is None:
        info_card(
            "Prêt pour une image",
            "Le modèle présentera la classe la plus probable, deux alternatives et un niveau de confiance.",
        )
        return

    try:
        image = Image.open(uploaded)
        display_image, batch = prepare_uploaded_image(image)
    except Exception:
        st.error("Cette image ne peut pas être lue. Essayez un autre fichier.")
        return

    image_col, result_col = st.columns([0.9, 1.1], gap="large")
    with image_col:
        st.image(display_image, caption="Image analysée", width="stretch")

    model = load_model()
    with result_col:
        if model is None:
            st.warning(
                "Le modèle entraîné n'est pas encore disponible. Exécutez le notebook puis placez le fichier `.keras` sélectionné dans `artifacts/`."
            )
            st.markdown(
                '<div class="disclaimer">Aucune prédiction fictive n’est affichée : la confiance doit venir du modèle réellement entraîné.</div>',
                unsafe_allow_html=True,
            )
            return

        probabilities = model.predict(batch, verbose=0)[0]
        top_indices = np.argsort(probabilities)[-3:][::-1]
        confidence = float(probabilities[top_indices[0]])
        st.markdown(
            f"""<div class="prediction"><div class="label">Prédiction principale</div>
            <div class="class-name">{CLASS_NAMES[top_indices[0]]}</div>
            <div class="confidence">{confidence:.1%}</div></div>""",
            unsafe_allow_html=True,
        )
        if confidence < 0.65:
            st.warning("Confiance faible : une validation humaine est recommandée.")

        chart_data = pd.DataFrame(
            {
                "Classe": [CLASS_NAMES[index] for index in top_indices][::-1],
                "Confiance": [float(probabilities[index]) for index in top_indices][::-1],
            }
        )
        fig = px.bar(
            chart_data,
            x="Confiance",
            y="Classe",
            orientation="h",
            range_x=[0, 1],
            color="Confiance",
            color_continuous_scale=["#dbeafe", "#1677ff", "#0755c9"],
        )
        fig.update_layout(height=280, margin=dict(l=0, r=0, t=20, b=0), coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            '<div class="disclaimer">Prototype académique : ne pas utiliser comme système autonome de conduite.</div>',
            unsafe_allow_html=True,
        )


def model_comparison() -> None:
    st.markdown('<span class="eyebrow">CNN vs Transfer Learning</span>', unsafe_allow_html=True)
    st.title("Comparaison des modèles")
    comparison = model_comparison_frame()
    selected = comparison.sort_values("Accuracy", ascending=False).iloc[0]
    runner_up = comparison.sort_values("Accuracy", ascending=False).iloc[1]

    cols = st.columns(4)
    gap_accuracy = selected["Accuracy"] - runner_up["Accuracy"]
    gap_f1 = selected["Macro F1"] - runner_up["Macro F1"]
    values = [
        ("Modèle gagnant", selected["Modèle"], selected["Fichier"]),
        ("Gain accuracy", f"+{gap_accuracy:.2%}", "Par rapport au transfert"),
        ("Gain macro F1", f"+{gap_f1:.2%}", "Meilleur équilibre par classe"),
        ("Décision", selected["Décision"], "Utilisé dans Streamlit"),
    ]
    for col, (label, value, hint) in zip(cols, values):
        with col:
            metric_card(label, value, hint)

    st.markdown("## Résultats test")
    display = comparison.copy()
    display["Accuracy"] = display["Accuracy"].map(lambda value: f"{value:.2%}")
    display["Macro F1"] = display["Macro F1"].map(lambda value: f"{value:.2%}")
    st.dataframe(display, width="stretch", hide_index=True)

    long = comparison.melt(
        id_vars="Modèle",
        value_vars=["Accuracy", "Macro F1"],
        var_name="Métrique",
        value_name="Score",
    )
    fig = px.bar(
        long,
        x="Métrique",
        y="Score",
        color="Modèle",
        barmode="group",
        range_y=[0, 1],
        text_auto=".2%",
        color_discrete_map={
            "CNN simple": "#1677ff",
            "EfficientNetB0 fine-tuné": "#8bbcff",
        },
        title="Scores sur le jeu de test",
    )
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=50, b=0))
    st.plotly_chart(fig, width="stretch")

    st.markdown("## Lecture data science")
    c1, c2 = st.columns(2)
    with c1:
        info_card(
            "Pourquoi le CNN gagne ?",
            "GTSRB contient de petites images très structurées. Les panneaux reposent sur des formes, couleurs et pictogrammes répétitifs : un CNN léger peut apprendre directement ces motifs.",
        )
    with c2:
        info_card(
            "Pourquoi EfficientNet déçoit ici ?",
            "Le pré-entraînement ImageNet aide souvent, mais son domaine est généraliste. Sur des images 64×64 très spécifiques, le transfert n'apporte pas forcément l'avantage attendu.",
        )

    st.markdown("## Décision finale")
    st.markdown(
        '<div class="disclaimer"><strong>Choix retenu :</strong> le CNN simple est utilisé pour la démo car il obtient '
        "le meilleur score test et le meilleur macro F1. Cette conclusion est empirique : elle vient de la comparaison réelle des deux modèles.</div>",
        unsafe_allow_html=True,
    )


def detailed_performance() -> None:
    st.markdown('<span class="eyebrow">Évaluation reproductible</span>', unsafe_allow_html=True)
    st.title("Performances détaillées")
    metrics = load_json("metrics.json")
    if metrics is None:
        st.info("Les métriques seront alimentées automatiquement après entraînement.")
    else:
        cols = st.columns(4)
        values = [
            ("Accuracy test", f"{metrics['accuracy']:.2%}", metrics["model"]),
            ("Macro F1", f"{metrics['macro_f1']:.2%}", "Poids égal par classe"),
            ("Weighted F1", f"{metrics['weighted_f1']:.2%}", "Pondéré par support"),
            ("Meilleure validation", f"{metrics['best_val_accuracy']:.2%}", "Pendant l'entraînement"),
        ]
        for col, (label, value, hint) in zip(cols, values):
            with col:
                metric_card(label, value, hint)

    report = load_json("classification_report.json")
    if isinstance(report, dict):
        rows = []
        for label, scores in report.items():
            if isinstance(scores, dict) and "f1-score" in scores and label in CLASS_NAMES:
                rows.append(
                    {
                        "Classe": label,
                        "Precision": scores["precision"],
                        "Recall": scores["recall"],
                        "F1": scores["f1-score"],
                        "Support": int(scores["support"]),
                    }
                )
        if rows:
            per_class = pd.DataFrame(rows).sort_values("F1")
            st.markdown("## Classes les plus difficiles")
            fig = px.bar(
                per_class.head(12).sort_values("F1", ascending=True),
                x="F1",
                y="Classe",
                orientation="h",
                color="F1",
                range_x=[0, 1],
                color_continuous_scale=["#f8fbff", "#93c5fd", "#1677ff"],
            )
            fig.update_layout(height=500, margin=dict(l=0, r=0, t=20, b=0), coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")
            st.dataframe(
                per_class.assign(
                    Precision=lambda df: df["Precision"].map(lambda value: f"{value:.2%}"),
                    Recall=lambda df: df["Recall"].map(lambda value: f"{value:.2%}"),
                    F1=lambda df: df["F1"].map(lambda value: f"{value:.2%}"),
                ),
                width="stretch",
                hide_index=True,
            )

    matrix_path = ARTIFACTS_DIR / "confusion_matrix.npy"
    if matrix_path.exists():
        st.markdown("## Matrice de confusion")
        matrix = np.load(matrix_path)
        fig = px.imshow(
            matrix,
            color_continuous_scale=["#ffffff", "#93c5fd", "#0755c9"],
            labels={"x": "Classe prédite", "y": "Classe réelle", "color": "Images"},
            aspect="auto",
        )
        fig.update_layout(height=650, margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig, width="stretch")


def methodology() -> None:
    st.markdown('<span class="eyebrow">De la donnée à la décision</span>', unsafe_allow_html=True)
    st.title("Méthodologie")
    st.markdown(
        """
        ### 1. Préparer sans dénaturer
        Les images sont redimensionnées en **64 × 64**, converties en RGB et augmentées
        avec rotation légère, zoom, translation et contraste. Aucun retournement horizontal :
        il pourrait inverser le sens d'un panneau.

        ### 2. Construire une référence
        Le **CNN simple obligatoire** combine trois blocs convolution, batch normalization,
        max pooling et dropout. Il sert de baseline robuste, lisible et peu coûteuse.

        ### 3. Tester le transfer learning
        **EfficientNetB0** démarre avec ses poids ImageNet. Sa tête est entraînée,
        puis les dernières couches sont affinées à faible taux d'apprentissage.

        ### 4. Choisir par les preuves
        Le modèle retenu n'est pas choisi par préférence théorique mais par comparaison
        sur le jeu de test : accuracy, macro F1, rapport par classe et matrice de confusion.
        """
    )
    st.markdown(
        '<div class="disclaimer"><strong>Choix responsable :</strong> les prédictions à faible confiance sont signalées et l’application rappelle ses limites.</div>',
        unsafe_allow_html=True,
    )


inject_style()
selected_page = render_sidebar()
PAGES = {
    "Vue d'ensemble": overview,
    "Visualisation des données": data_visualization,
    "Scanner un panneau": scanner,
    "Comparaison des modèles": model_comparison,
    "Performances détaillées": detailed_performance,
    "Méthodologie": methodology,
}
PAGES[selected_page]()
