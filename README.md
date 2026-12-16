# Système multimodal de recommandation de produits Chanel

## Objectif du projet

Ce projet a pour objectif d'analyser le dataset **Chanel.Product.prices.Germany** et de développer un système multimodal de recommandation de produits Chanel à partir :

- d'une image ;
- d'une description textuelle ;
- d'une combinaison image + texte.

Le projet compare plusieurs méthodes d'extraction de caractéristiques visuelles et textuelles avant de sélectionner les représentations les plus adaptées pour le système final.

## Structure du projet

```text
01_EDA.ipynb
02_Visual_Features.ipynb
03_Text_Features.ipynb
04_Multimodal_Preparation.ipynb
app.py

data/
Embeddings/
```

### Notebooks

- `01_EDA.ipynb` : analyse exploratoire, nettoyage et préparation des données.
- `02_Visual_Features.ipynb` : comparaison de HOG, ResNet50 et CLIP Image.
- `03_Text_Features.ipynb` : comparaison de TF-IDF, Sentence-BERT et CLIP Text.
- `04_Multimodal_Preparation.ipynb` : préparation des données finales, fusion multimodale et validation.

## Modèles retenus

Pour le système final :

- **CLIP Image** est utilisé pour la représentation visuelle ;
- **Sentence-BERT** est utilisé pour la représentation textuelle.

La fusion multimodale utilise la pondération suivante :

- **75 % image**
- **25 % texte**

Cette pondération a obtenu les meilleures performances moyennes lors de l'évaluation globale ainsi que sur les catégories minoritaires.

## Installation

Créer et activer un environnement Python, puis installer les dépendances :

```bash
pip install -r requirements.txt
```

## Lancement de l'application

Depuis le dossier du projet :

```bash
streamlit run app.py
```

L'application Streamlit propose trois modes de recherche :

1. **Recherche par image** : import d'une image et affichage des 10 produits les plus similaires visuellement.
2. **Recherche par texte** : saisie d'une description et affichage des 10 produits les plus proches sémantiquement.
3. **Recherche multimodale** : combinaison d'une image et d'un texte avec une pondération 75 % image / 25 % texte.

## Méthode de similarité

La similarité entre les produits est calculée avec la **cosine similarity** appliquée aux embeddings.

## Remarque

Le dataset multimodal initial contient 903 produits disposant d'une image valide et d'un texte exploitable.

Lors de l'extraction finale des embeddings CLIP Image, deux images sont devenues inaccessibles. Le système final est donc aligné sur **901 produits**.