# RoadSign AI — présentation orale (10 minutes)

## Slide 1 — Le problème (45 s)

**Accroche :** « Une voiture ne doit pas seulement voir un panneau, elle doit
savoir quand elle n'est pas certaine de l'avoir compris. »

- Objectif : reconnaître 43 panneaux routiers à partir d'une image.
- Dataset : GTSRB, plus de 50 000 images, conditions de prise de vue variées.
- Livrable : modèle comparé et application de démonstration responsable.

## Slide 2 — Comprendre les données (1 min)

- Déséquilibre entre classes.
- Variations de luminosité, angle, distance et résolution.
- Risque métier : confondre deux limitations ou deux directions.
- Montrer une grille d'images du notebook.

## Slide 3 — Prétraitement (1 min)

- Conversion RGB et resize en 64 × 64.
- Rotation, zoom, translation et contraste modérés.
- Pas de flip horizontal : il altérerait la signification.
- Split validation reproductible avec seed 42.

## Slide 4 — CNN simple obligatoire (1 min)

- Trois blocs convolution + batch normalization + max pooling.
- Dropout pour limiter le surapprentissage.
- Baseline construite de zéro : référence pour juger le transfert.

## Slide 5 — Transfer learning (1 min 15)

- EfficientNetB0 pré-entraîné sur ImageNet.
- Phase 1 : backbone gelé, apprentissage de la tête.
- Phase 2 : fine-tuning des 30 dernières couches à faible learning rate.
- Intérêt : meilleures caractéristiques avec moins de calcul.

## Slide 6 — Évaluation (1 min 15)

- Accuracy test, macro F1, top-3 accuracy.
- Matrice de confusion et analyse des classes difficiles.
- Comparer honnêtement CNN et modèle fine-tuné avec les résultats du notebook.

## Slide 7 — Démo Streamlit (2 min)

1. Montrer la page d'accueil et la méthodologie.
2. Charger une image nette : commenter top-1 et alternatives.
3. Charger une image ambiguë : montrer l'alerte de faible confiance.
4. Ouvrir les performances et la matrice de confusion.

## Slide 8 — Limites et suite (1 min)

- GTSRB reste centré sur des panneaux allemands.
- Une confiance élevée n'est pas une garantie de sûreté.
- Suites : calibration de confiance, Grad-CAM, détection avant classification,
  collecte de panneaux français et quantification mobile.

## Conclusion (30 s)

RoadSign AI ne se limite pas à donner une classe : le projet compare deux
approches, documente leurs erreurs et transforme le résultat en expérience
utilisateur claire, reproductible et consciente de ses limites.

