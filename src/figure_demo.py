"""Figure du rapport : même prompt et même graine, modèle de base contre LoRA retenu."""
import torch
import matplotlib.pyplot as plt
from diffusers import StableDiffusionPipeline
from config import charge_config, RACINE

PROMPT, GRAINE, ECHELLE, STEPS, CFG = "a door", 42, 1.0, 30, 7.5

cfg = charge_config()
texte = f"{PROMPT}, {cfg['mot_declencheur']}"
pipe = StableDiffusionPipeline.from_pretrained(
    cfg["modele_base"], dtype=torch.float16, variant="fp16",
    safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.set_progress_bar_config(disable=True)
pipe.load_lora_weights(str(RACINE / cfg["lora_final"]), adapter_name="zlj")


def image(lora_actif):
    if lora_actif:
        pipe.enable_lora()
        pipe.set_adapters(["zlj"], adapter_weights=[ECHELLE])
    else:
        pipe.disable_lora()
    g = torch.Generator("cuda").manual_seed(GRAINE)
    return pipe(texte, num_inference_steps=STEPS, guidance_scale=CFG, generator=g).images[0]


fig, ax = plt.subplots(1, 2, figsize=(10, 5.6))
for a, img, titre in zip(ax, [image(False), image(True)],
                         ["Modèle de base", "Modèle + LoRA zellige (r = 8)"]):
    a.imshow(img); a.set_title(titre, fontsize=13); a.axis("off")
fig.text(0.5, 0.03, f"Prompt : « {texte} » · graine {GRAINE} · échelle {ECHELLE} · "
                    f"{STEPS} étapes · CFG {CFG}", ha="center", fontsize=10, color="dimgray")
plt.tight_layout(rect=(0, 0.05, 1, 1))
sortie = RACINE / "rapport/figures/demo_gradio.png"
plt.savefig(sortie, dpi=120)
print("figure :", sortie)