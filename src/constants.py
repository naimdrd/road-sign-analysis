"""Shared project constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
IMAGE_SIZE = (64, 64)
NUM_CLASSES = 43

CLASS_NAMES = [
    "Limitation 20 km/h",
    "Limitation 30 km/h",
    "Limitation 50 km/h",
    "Limitation 60 km/h",
    "Limitation 70 km/h",
    "Limitation 80 km/h",
    "Fin de limitation 80 km/h",
    "Limitation 100 km/h",
    "Limitation 120 km/h",
    "Dépassement interdit",
    "Dépassement interdit aux poids lourds",
    "Priorité à la prochaine intersection",
    "Route prioritaire",
    "Cédez le passage",
    "Stop",
    "Circulation interdite",
    "Poids lourds interdits",
    "Sens interdit",
    "Danger général",
    "Virage dangereux à gauche",
    "Virage dangereux à droite",
    "Double virage",
    "Chaussée déformée",
    "Chaussée glissante",
    "Rétrécissement à droite",
    "Travaux",
    "Feux tricolores",
    "Passage piéton",
    "Enfants",
    "Vélos",
    "Neige ou verglas",
    "Animaux sauvages",
    "Fin de toutes les interdictions",
    "Tourner à droite",
    "Tourner à gauche",
    "Tout droit",
    "Tout droit ou à droite",
    "Tout droit ou à gauche",
    "Contournement par la droite",
    "Contournement par la gauche",
    "Giratoire obligatoire",
    "Fin d'interdiction de dépasser",
    "Fin d'interdiction de dépasser pour poids lourds",
]

