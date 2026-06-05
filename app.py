"""RoadSign AI - polished Streamlit demonstration application."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from src.constants import ARTIFACTS_DIR, CLASS_NAMES, NUM_CLASSES, PROJECT_ROOT
from src.data import prepare_uploaded_image

st.set_page_config(
    page_title="RoadSign AI",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_style() -> None:
    css = (PROJECT_ROOT / "assets" / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    metadata = load_json("model_selection.json") or {}
    model_file = metadata.get("model_file", "gtsrb_best.keras")
    model_path = ARTIFACTS_DIR / model_file
    if not model_path.exists():
        return None
    import tensorflow as tf

    return tf.keras.models.load_model(model_path)


def load_json(name: str) -> dict | None:
    path = ARTIFACTS_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def metric_card(label: str, value: str, hint: str) -> None:
    st.markdown(
        f"""<div class="metric-card">
        <div class="label">{label}</div><div class="value">{value}</div>
        <div class="hint">{hint}</div></div>""",
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    st.sidebar.markdown(
        '<div class="brand"><span class="brand-mark">R</span> RoadSign AI</div>',
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Navigation",
        ["Vue d'ensemble", "Scanner un panneau", "Performances", "Méthodologie"],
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
    st.markdown(
        """<section class="hero">
        <span class="eyebrow">Computer vision · Sécurité routière</span>
        <h1>Comprendre la route,<br><strong>un panneau à la fois.</strong></h1>
        <p>Un système de classification de panneaux conçu autour de GTSRB,
        comparant un CNN construit sur mesure à un modèle EfficientNetB0 fine-tuné.</p>
        </section>""",
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    values = [
        ("Classes", "43", "Panneaux GTSRB"),
        ("Images", "50k+", "Train + test"),
        ("Entrée", "64 × 64", "Image RGB"),
        ("Modèles", "2", "CNN + transfert"),
    ]
    for col, (label, value, hint) in zip(cols, values):
        with col:
            metric_card(label, value, hint)

    st.markdown("## Une expérience pensée pour la décision")
    left, middle, right = st.columns(3)
    cards = [
        ("01 · Observer", "Chargez une photo prise sur route ou une image de test."),
        ("02 · Comprendre", "Explorez les trois hypothèses principales et leur confiance."),
        ("03 · Contrôler", "Repérez les prédictions incertaines avant toute utilisation."),
    ]
    for col, (title, body) in zip((left, middle, right), cards):
        with col:
            st.markdown(
                f'<div class="info-card"><h3>{title}</h3><p>{body}</p></div>',
                unsafe_allow_html=True,
            )


def scanner() -> None:
    st.markdown('<span class="eyebrow">Laboratoire de prédiction</span>', unsafe_allow_html=True)
    st.title("Scanner un panneau")
    st.caption("Formats acceptés : JPG, JPEG et PNG. Une image centrée donne de meilleurs résultats.")
    uploaded = st.file_uploader("Déposez une image ici", type=["jpg", "jpeg", "png"])

    if uploaded is None:
        st.markdown(
            '<div class="info-card"><h3>Prêt pour une image</h3>'
            '<p>Le modèle présentera la classe la plus probable et les alternatives.</p></div>',
            unsafe_allow_html=True,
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
        st.image(display_image, caption="Image analysée", use_container_width=True)

    model = load_model()
    with result_col:
        if model is None:
            st.warning(
                "Le modèle entraîné n'est pas encore disponible. Exécutez le notebook Kaggle "
                "puis placez le fichier `.keras` sélectionné dans `artifacts/`."
            )
            st.markdown(
                '<div class="disclaimer">Aucune prédiction fictive n’est affichée : '
                "la confiance doit venir du modèle réellement entraîné.</div>",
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
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            '<div class="disclaimer">Prototype académique : ne pas utiliser comme '
            "système autonome de conduite.</div>",
            unsafe_allow_html=True,
        )


def performances() -> None:
    st.markdown('<span class="eyebrow">Évaluation reproductible</span>', unsafe_allow_html=True)
    st.title("Performances du modèle")
    metrics = load_json("metrics.json")
    if metrics is None:
        st.info(
            "Les cartes seront alimentées automatiquement après entraînement. "
            "Aucune métrique de démonstration n'est présentée comme un résultat réel."
        )
        cols = st.columns(3)
        for col, label in zip(cols, ["Accuracy test", "Macro F1", "Validation"]):
            with col:
                metric_card(label, "—", "En attente d'entraînement")
    else:
        cols = st.columns(3)
        values = [
            ("Accuracy test", f"{metrics['accuracy']:.2%}", metrics["model"]),
            ("Macro F1", f"{metrics['macro_f1']:.2%}", "Poids égal par classe"),
            ("Meilleure validation", f"{metrics['best_val_accuracy']:.2%}", "Pendant l'entraînement"),
        ]
        for col, (label, value, hint) in zip(cols, values):
            with col:
                metric_card(label, value, hint)

    matrix_path = ARTIFACTS_DIR / "confusion_matrix.npy"
    if matrix_path.exists():
        matrix = np.load(matrix_path)
        fig = px.imshow(
            matrix,
            color_continuous_scale=["#ffffff", "#93c5fd", "#0755c9"],
            labels={"x": "Classe prédite", "y": "Classe réelle", "color": "Images"},
            aspect="auto",
        )
        fig.update_layout(height=650, margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.markdown(
            '<div class="info-card"><h3>Matrice de confusion</h3>'
            "<p>Elle apparaîtra ici après l’évaluation du jeu de test.</p></div>",
            unsafe_allow_html=True,
        )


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
        max pooling et dropout. Il fournit une baseline compréhensible.

        ### 3. Transférer puis affiner
        **EfficientNetB0** démarre avec ses poids ImageNet. Sa tête est entraînée,
        puis ses 30 dernières couches sont affinées à faible taux d'apprentissage.

        ### 4. Mesurer au-delà de l'accuracy
        Accuracy, top-3 accuracy, macro F1, rapport par classe et matrice de confusion
        documentent les forces comme les erreurs du modèle.
        """
    )
    st.markdown(
        '<div class="disclaimer"><strong>Choix responsable :</strong> les prédictions à '
        "faible confiance sont signalées et l’application rappelle ses limites.</div>",
        unsafe_allow_html=True,
    )


inject_style()
selected_page = render_sidebar()
{"Vue d'ensemble": overview, "Scanner un panneau": scanner, "Performances": performances, "Méthodologie": methodology}[
    selected_page
]()
