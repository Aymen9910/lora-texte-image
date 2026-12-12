"""Étape 1 : nettoie les images brutes et les recadre en carré de 512×512."""
from pathlib import Path
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from config import charge_config, RACINE

EXT = {".jpg", ".jpeg", ".png", ".webp"}


def empreinte(img, n=8):
    """Average hash : l'image réduite à 8×8 en gris, chaque pixel comparé à la moyenne."""
    petit = img.convert("L").resize((n, n), Image.LANCZOS)
    px = list(petit.tobytes())          # image en gris : 1 octet par pixel
    m = sum(px) / len(px)
    return "".join("1" if p > m else "0" for p in px)


def distance(h1, h2):
    return sum(a != b for a, b in zip(h1, h2))


def prepare():
    cfg = charge_config()
    src = RACINE / cfg["data"]["raw_dir"]
    dst = RACINE / cfg["data"]["processed_dir"]
    R = cfg["data"]["resolution"]
    dst.mkdir(parents=True, exist_ok=True)
    for f in dst.glob("*.png"):                      # on repart de zéro à chaque lancement
        f.unlink()

    gardees, hashes, rejets = [], [], {"petite": 0, "doublon": 0, "illisible": 0}
    for f in sorted(p for p in src.iterdir() if p.suffix.lower() in EXT):
        try:
            img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")   # remet les photos de téléphone à l'endroit
        except Exception:
            rejets["illisible"] += 1
            continue
        if min(img.size) < R:
            rejets["petite"] += 1
            continue
        h = empreinte(img)
        if any(distance(h, h2) <= 5 for h2 in hashes):      # presque identique à une image déjà gardée
            rejets["doublon"] += 1
            continue
        hashes.append(h)
        img = ImageOps.fit(img, (R, R), Image.LANCZOS)       # recadrage carré centré + redimensionnement
        nom = dst / f"{len(gardees):03d}.png"
        img.save(nom)
        gardees.append(nom)

    print(f"{len(gardees)} images gardées dans {dst}")
    print("rejetées :", rejets)
    if len(gardees) < 20:
        print("Attention : moins de 20 images, le LoRA risque de mal généraliser.")

    # aperçu pour le rapport
    k = min(16, len(gardees))
    if k:
        fig, ax = plt.subplots(2, (k + 1) // 2, figsize=(2 * ((k + 1) // 2), 4), squeeze=False)
        for a in ax.flat:
            a.axis("off")
        for a, f in zip(ax.flat, gardees[:k]):
            a.imshow(Image.open(f))
        plt.tight_layout()
        sortie = RACINE / "rapport/figures/dataset_apercu.png"
        plt.savefig(sortie, dpi=120)
        print("aperçu :", sortie)


if __name__ == "__main__":
    prepare()