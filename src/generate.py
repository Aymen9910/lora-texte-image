"""Étape 4 : génération avant / après LoRA, mêmes prompts et même graine."""
import argparse
import torch
import matplotlib.pyplot as plt
from diffusers import StableDiffusionPipeline
from config import charge_config, RACINE

COLONNES = [  # (titre, échelle LoRA ou None = LoRA désactivé, avec mot déclencheur ?)
    ("base", None, False),
    ("base + mot", None, True),
    ("LoRA 1.5", 1.5, True),
    ("LoRA 1.0", 1.0, True),
    ("LoRA 1.0 sans mot", 1.0, False),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lora", default="outputs/lora/r8")
    p.add_argument("--nom", default="r8")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    cfg = charge_config()
    G, mot = cfg["generation"], cfg["mot_declencheur"]

    pipe = StableDiffusionPipeline.from_pretrained(
        cfg["modele_base"], torch_dtype=torch.float16, variant="fp16",
        safety_checker=None, requires_safety_checker=False).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.load_lora_weights(str(RACINE / a.lora), adapter_name="zlj")

    dossier_av = RACINE / "outputs/images/avant_lora"
    dossier_ap = RACINE / "outputs/images/apres_lora" / a.nom
    dossier_av.mkdir(parents=True, exist_ok=True)
    dossier_ap.mkdir(parents=True, exist_ok=True)

    prompts = G["prompts"]
    fig, ax = plt.subplots(len(prompts), len(COLONNES), figsize=(3 * len(COLONNES), 3 * len(prompts)))
    for i, prompt in enumerate(prompts):
        for j, (titre, echelle, avec_mot) in enumerate(COLONNES):
            texte = f"{prompt}, {mot}" if avec_mot else prompt
            if echelle is None:
                pipe.disable_lora()                                   # modèle de base pur
            else:
                pipe.enable_lora()
                pipe.set_adapters(["zlj"], adapter_weights=[echelle])  # W + echelle * B·A
            g = torch.Generator("cuda").manual_seed(a.seed)            # même bruit de départ partout
            img = pipe(texte, num_inference_steps=G["steps"], guidance_scale=G["guidance"],
                       generator=g).images[0]

            dossier = dossier_av if echelle is None else dossier_ap
            img.save(dossier / f"p{i}_c{j}.png")
            ax[i, j].imshow(img)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(titre, fontsize=11)
            if j == 0:
                ax[i, j].set_ylabel(prompt, fontsize=10)
            print(f"[{prompt}] {titre:18s} -> « {texte} »")

    plt.tight_layout()
    sortie = RACINE / f"rapport/figures/comparaison_{a.nom}.png"
    plt.savefig(sortie, dpi=110)
    print("figure :", sortie)


if __name__ == "__main__":
    main()