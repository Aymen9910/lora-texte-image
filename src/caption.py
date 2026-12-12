"""Étape 2 : une légende BLIP par image + mot déclencheur -> metadata.jsonl."""
import json
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from config import charge_config, RACINE

BLIP = "Salesforce/blip-image-captioning-base"


def legende():
    cfg = charge_config()
    dossier = RACINE / cfg["data"]["processed_dir"]
    declencheur = cfg["mot_declencheur"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    proc = BlipProcessor.from_pretrained(BLIP)
    blip = BlipForConditionalGeneration.from_pretrained(BLIP, torch_dtype=torch.float16).to(device).eval()

    lignes = []
    for f in sorted(dossier.glob("*.png")):
        img = Image.open(f).convert("RGB")
        entree = proc(images=img, text="a photo of", return_tensors="pt").to(device, torch.float16)
        with torch.no_grad():
            ids = blip.generate(**entree, max_new_tokens=30, num_beams=3, no_repeat_ngram_size=3)
        texte = proc.decode(ids[0], skip_special_tokens=True).strip()
        texte = f"{texte}, {declencheur}"
        lignes.append({"file_name": f.name, "text": texte})
        print(f"{f.name} : {texte}")

    sortie = dossier / "metadata.jsonl"
    with open(sortie, "w", encoding="utf-8") as fh:
        for l in lignes:
            fh.write(json.dumps(l, ensure_ascii=False) + "\n")
    print(f"\n{len(lignes)} légendes écrites dans {sortie}")


if __name__ == "__main__":
    legende()