import streamlit as st
import pandas as pd
import numpy as np
import torch

from PIL import Image

from sklearn.metrics.pairwise import cosine_similarity
from transformers import CLIPModel, CLIPProcessor
from sentence_transformers import SentenceTransformer


# ============================================================
# Configuration
# ============================================================

st.set_page_config(
    page_title="Chanel Multimodal Recommendation",
    layout="wide"
)

FINAL_ALPHA_IMAGE = 0.75
FINAL_ALPHA_TEXT = 0.25


# ============================================================
# Chargement des données
# ============================================================

@st.cache_data
def load_data():

    products = pd.read_csv(
        "data/multimodal_products.csv"
    )

    image_embeddings = np.load(
        "Embeddings/clip_image_multimodal.npy"
    )

    text_embeddings = np.load(
        "Embeddings/sbert_multimodal.npy"
    )

    return (
        products,
        image_embeddings,
        text_embeddings
    )


products, image_embeddings, text_embeddings = load_data()


# ============================================================
# Chargement des modèles
# ============================================================

@st.cache_resource
def load_models():

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).to(device)

    clip_processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32"
    )

    sbert_model = SentenceTransformer(
        "sentence-transformers/"
        "paraphrase-multilingual-MiniLM-L12-v2"
    )

    clip_model.eval()

    return (
        clip_model,
        clip_processor,
        sbert_model,
        device
    )


clip_model, clip_processor, sbert_model, device = load_models()


# ============================================================
# Fonctions d'encodage
# ============================================================

def encode_image(image):

    image = image.convert("RGB")

    inputs = clip_processor(
        images=image,
        return_tensors="pt"
    )

    pixel_values = inputs[
        "pixel_values"
    ].to(device)

    with torch.no_grad():

        vision_outputs = clip_model.vision_model(
            pixel_values=pixel_values
        )

        pooled_output = (
            vision_outputs.pooler_output
        )

        embedding = (
            clip_model.visual_projection(
                pooled_output
            )
        )

    return (
        embedding
        .cpu()
        .numpy()
    )


def encode_text(text):

    embedding = sbert_model.encode(
        [text]
    )

    return embedding


# ============================================================
# Fonctions de recommandation
# ============================================================

def recommend_image(
    query_embedding,
    k=10
):

    similarities = cosine_similarity(
        query_embedding,
        image_embeddings
    )[0]

    top_indices = np.argsort(
        similarities
    )[::-1][:k]

    results = products.iloc[
        top_indices
    ].copy()

    results["score"] = (
        similarities[top_indices]
    )

    return results


def recommend_text(
    query_embedding,
    k=10
):

    similarities = cosine_similarity(
        query_embedding,
        text_embeddings
    )[0]

    top_indices = np.argsort(
        similarities
    )[::-1][:k]

    results = products.iloc[
        top_indices
    ].copy()

    results["score"] = (
        similarities[top_indices]
    )

    return results


def recommend_multimodal(
    image_query_embedding,
    text_query_embedding,
    k=10
):

    image_similarities = cosine_similarity(
        image_query_embedding,
        image_embeddings
    )[0]

    text_similarities = cosine_similarity(
        text_query_embedding,
        text_embeddings
    )[0]

    fusion_scores = (
        FINAL_ALPHA_IMAGE
        * image_similarities
        +
        FINAL_ALPHA_TEXT
        * text_similarities
    )

    top_indices = np.argsort(
        fusion_scores
    )[::-1][:k]

    results = products.iloc[
        top_indices
    ].copy()

    results["score_image"] = (
        image_similarities[
            top_indices
        ]
    )

    results["score_text"] = (
        text_similarities[
            top_indices
        ]
    )

    results["score_final"] = (
        fusion_scores[
            top_indices
        ]
    )

    return results


# ============================================================
# Affichage des recommandations
# ============================================================

def display_recommendations(
    results,
    score_column
):

    for start in range(
        0,
        len(results),
        5
    ):

        subset = results.iloc[
            start:start + 5
        ]

        columns = st.columns(5)

        for column, (_, row) in zip(
            columns,
            subset.iterrows()
        ):

            with column:

                st.image(
                    row["imageurl"],
                    use_container_width=True
                )

                st.write(
                    f"**{row['category2_code']}**"
                )

                st.caption(
                    row["title"]
                )

                st.write(
                    f"Similarité : "
                    f"{row[score_column]:.3f}"
                )


# ============================================================
# Interface
# ============================================================

st.title(
    "Système multimodal de recommandation Chanel"
)

st.write(
    "Recherche de produits similaires à partir "
    "d'une image, d'un texte ou d'une combinaison "
    "des deux."
)


mode = st.radio(
    "Mode de recherche",
    [
        "Recherche par image",
        "Recherche par texte",
        "Recherche multimodale"
    ],
    horizontal=True
)


# ============================================================
# Option 1 : Image
# ============================================================

if mode == "Recherche par image":

    uploaded_image = st.file_uploader(
        "Importer une image",
        type=[
            "jpg",
            "jpeg",
            "png"
        ]
    )

    if uploaded_image is not None:

        image = Image.open(
            uploaded_image
        )

        st.subheader(
            "Image de recherche"
        )

        st.image(
            image,
            width=300
        )

        if st.button(
            "Rechercher des produits similaires"
        ):

            query_embedding = (
                encode_image(image)
            )

            results = recommend_image(
                query_embedding,
                k=10
            )

            st.subheader(
                "Top 10 produits similaires"
            )

            display_recommendations(
                results,
                "score"
            )


# ============================================================
# Option 2 : Texte
# ============================================================

elif mode == "Recherche par texte":

    query_text = st.text_input(
        "Description du produit",
        placeholder=(
            "Exemple : sac noir en cuir "
            "avec métal doré"
        )
    )

    if st.button(
        "Rechercher"
    ):

        if query_text.strip():

            query_embedding = (
                encode_text(
                    query_text
                )
            )

            results = recommend_text(
                query_embedding,
                k=10
            )

            st.subheader(
                "Top 10 produits similaires"
            )

            display_recommendations(
                results,
                "score"
            )


# ============================================================
# Option 3 : Multimodal
# ============================================================

elif mode == "Recherche multimodale":

    uploaded_image = st.file_uploader(
        "Importer une image",
        type=[
            "jpg",
            "jpeg",
            "png"
        ]
    )

    query_text = st.text_input(
        "Ajouter une description",
        placeholder=(
            "Exemple : sac noir en cuir "
            "avec métal doré"
        )
    )

    st.caption(
        "Fusion utilisée : "
        "75 % image / 25 % texte"
    )

    if (
        uploaded_image is not None
        and query_text.strip()
    ):

        image = Image.open(
            uploaded_image
        )

        st.image(
            image,
            width=300
        )

        if st.button(
            "Rechercher avec image + texte"
        ):

            image_query_embedding = (
                encode_image(
                    image
                )
            )

            text_query_embedding = (
                encode_text(
                    query_text
                )
            )

            results = recommend_multimodal(
                image_query_embedding,
                text_query_embedding,
                k=10
            )

            st.subheader(
                "Top 10 recommandations multimodales"
            )

            display_recommendations(
                results,
                "score_final"
            )