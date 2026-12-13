# Adapter Stable Diffusion au zellige marocain avec LoRA

Projet 5 — IA générative visuelle, EMSI Rabat, 5IASD.
Équipe : Mohamed Aymen Malek, Hamza Kassimi, Mohamed El Amine El Boudihi.
Encadrants : Pr Mohammed El Hassouni, Pr Abdoul Nasser Hamidou Soumana.

## Objectif
Spécialiser **Stable Diffusion 1.5** sur le style **zellige marocain** à partir de **30 images**,
en n'entraînant que des adaptateurs **LoRA** : W' = W + B·A, de rang r ≪ d.

## Résultats principaux
| Version | Paramètres entraînés | Taille | CLIP prompt ↑ | Style ↑ | KID×1000 ↓ |
|---|---|---|---|---|---|
| Modèle de base | — | — | 30,22 | 17,25 | 102,1 |
| v1 (légendes BLIP brutes, r=8) | 1,6 M (0,19 %) | 6,4 Mo | 29,42 | 21,76 | 43,3 |
| **v2 (légendes sans mots de style, r=8) — retenu** | 1,6 M (0,19 %) | 6,4 Mo | **29,51** | **23,23** | **30,9** |
| v2, r=4 | 0,8 M (0,09 %) | 3,2 Mo | 29,17 | 22,55 | 45,8 |
| v2, r=16 | 3,2 M (0,37 %) | 12,8 Mo | 29,08 | 24,67 | 28,8 |

- Entraînement : 1 000 steps en ~16 min sur une RTX 4050 Laptop (6 Go), 2,1 Go de mémoire GPU.
- Légendes décrivant le contenu seulement → le style est porté par le mot déclencheur `zlj style`.
- Rang, nombre de steps et échelle du LoRA règlent tous le compromis style / respect du prompt.

![Comparaison avant / après](rapport/figures/comparaison_v2_r8_step1000.png)
![Compromis contenu / style](rapport/figures/evaluation_compromis.png)

## Installation (Windows, GPU NVIDIA)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt bitsandbytes
```

## Pipeline
| Étape | Commande |
|---|---|
| 1. Collecte (Wikimedia Commons) | `python src/collect_wikimedia.py` |
| 1. Préparation 512×512 | `python src/prepare_data.py` |
| 2. Légendes BLIP | `python src/caption.py` |
| 3. Entraînement LoRA | `python src/train_lora.py --rang 8 --steps 1000 --nom v2_r8` |
| 4. Génération avant / après | `python src/generate.py --lora outputs/lora/v2_r8/step1000` |
| 5. Évaluation CLIP + KID | `python src/evaluate.py` |
| 6. Démo | `python app/demo_gradio.py` → http://127.0.0.1:7860 |

Tous les réglages sont dans `configs/config.yaml`.

## Structure
```
configs/    réglages (modèle, LoRA, entraînement, génération)
src/        une étape du pipeline par script
app/        démo Gradio
outputs/    poids LoRA, métriques (CSV)
rapport/    figures, crédits des images
```

## Limites
- 30 images et 24 images générées par configuration : les écarts < 0,5 point de CLIP ne sont pas significatifs.
- Fuite du style sans mot déclencheur, surtout sur les portes (prior preservation à tester).
- Le jeu de données mélange zellige et plâtre sculpté : le LoRA apprend « l'ornement marocain » au sens large.

## Crédits
Images : Wikimedia Commons, licences libres — auteurs et licences dans `rapport/credits_images.csv`.
Modèle de base : Stable Diffusion v1.5.