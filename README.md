# RoadSign AI

Projet de Deep Learning de Master 2 consacré à la classification des 43 panneaux
du jeu de données **GTSRB**. Le projet compare un CNN simple à EfficientNetB0
fine-tuné, puis expose le meilleur modèle dans une application Streamlit blanc et
bleu.

## Pourquoi GTSRB ?

- La démo est immédiatement compréhensible et très visuelle.
- Les 43 classes rendent l'analyse plus riche qu'une classification binaire.
- Les erreurs et l'incertitude permettent une vraie discussion sur la sécurité.
- Le sujet se prête à une interface originale de scanner de panneau.

## Structure

```text
.
├── app.py                    # Application Streamlit
├── notebooks/gtsrb_project.ipynb
├── presentation/presentation.md
├── src/
│   ├── data.py               # Chargement Kaggle et prétraitement
│   ├── models.py             # CNN + EfficientNetB0
│   ├── evaluation.py         # Métriques et exports
│   └── train.py              # Pipeline CLI complet
├── artifacts/                # Poids et métriques générés
└── tests/
```

## Entraîner sur Kaggle

1. Créer un Kaggle Notebook avec accélérateur **GPU**.
2. Ajouter le dataset `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign`.
3. Importer ce dépôt dans `/kaggle/working/data_mining`.
4. Ouvrir et exécuter `notebooks/gtsrb_project.ipynb`.
5. Télécharger les fichiers créés dans `artifacts/`.

Le pipeline CLI équivalent est :

```bash
python -m src.train \
  --dataset-root /kaggle/input/gtsrb-german-traffic-sign \
  --epochs 15 \
  --batch-size 64
```

## Exécuter le notebook en local

Si vous n'utilisez pas Kaggle, téléchargez le dataset GTSRB depuis Kaggle puis
décompressez-le dans l'un de ces emplacements :

```text
data/
├── Train/
├── Test/
├── Train.csv
└── Test.csv
```

ou :

```text
data/gtsrb-german-traffic-sign/
├── Train/
├── Test/
├── Train.csv
└── Test.csv
```

L'erreur `No such file or directory: data/Train.csv` signifie simplement que le
dataset n'est pas encore présent localement.

## Lancer l'application

```bash
pip install -r requirements.txt
streamlit run app.py
```

Placez `gtsrb_best.keras`, `metrics.json` et `confusion_matrix.npy` dans
`artifacts/`. Sans ces artefacts, l'application reste navigable mais ne présente
aucune prédiction ou métrique fictive.

## Choix méthodologiques

- Taille `64 × 64` : compromis entre détails des panneaux et vitesse.
- Augmentation sans flip horizontal : un retournement pourrait changer le sens.
- CNN simple : baseline obligatoire et interprétable.
- EfficientNetB0 : transfert léger, adapté à une démo fluide.
- Fine-tuning limité aux 30 dernières couches avec faible learning rate.
- Macro F1 et matrice de confusion en complément de l'accuracy.

## Reproductibilité

Le split de validation utilise la seed `42`. Early stopping, réduction du learning
rate et sauvegarde du meilleur modèle limitent le surapprentissage. Les chiffres
de l'application sont exclusivement lus depuis les artefacts réellement produits.
