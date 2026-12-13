"""Étape 5 : évaluation chiffrée (CLIP + KID) des versions du LoRA."""
import csv, gc
import numpy as np
import torch, torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from diffusers import StableDiffusionPipeline
from transformers import CLIPModel, CLIPProcessor
from config import charge_config, RACINE

PROMPTS = ["a door", "a fountain", "a vase on a table", "a living room interior",
           "a wall", "a courtyard floor", "a bench in a garden", "a lamp"]
SEEDS = [0, 1, 2]
STYLE = "a photo of Moroccan zellige, colorful geometric mosaic tilework"
CONFIGS = [  # (nom, dossier LoRA ou None, échelle, avec mot déclencheur ?)
    ("base",             None,                          0.0, False),
    ("base+mot",         None,                          0.0, True),
    ("v1",               "outputs/lora/r8",             1.0, True),
    ("v1_sans_mot",      "outputs/lora/r8",             1.0, False),
    ("v2_1000",          "outputs/lora/v2_r8/step1000", 1.0, True),
    ("v2_1500",          "outputs/lora/v2_r8",          1.0, True),
    ("v2_1500_x1.5",     "outputs/lora/v2_r8",          1.5, True),
    ("v2_1500_sans_mot", "outputs/lora/v2_r8",          1.0, False),
    # ablation sur le rang (légendes v2, 1000 steps)
    ("v2_r4",            "outputs/lora/v2_r4",          1.0, True),
    ("v2_r16",           "outputs/lora/v2_r16",         1.0, True),
]
FRONTIERE = ["base", "v2_1000", "v2_1500", "v2_1500_x1.5"]   # reliées en pointillés
RETENU = "v2_1000"                                           # modèle final
EVAL = RACINE / "outputs/images/eval"


def configs_disponibles():
    """Ignore les LoRA pas encore entraînés (par ex. v2_r16 avant son entraînement)."""
    ok = []
    for c in CONFIGS:
        chemin = c[1]
        if chemin is None or (RACINE / chemin / "pytorch_lora_weights.safetensors").exists():
            ok.append(c)
        else:
            print(f"{c[0]:18s} ignoré : {chemin} introuvable")
    return ok


def genere(cfg, configs):
    mot, G = cfg["mot_declencheur"], cfg["generation"]
    n = len(PROMPTS) * len(SEEDS)
    a_faire = [c for c in configs if len(list((EVAL / c[0]).glob("*.png"))) < n]
    for c in configs:
        if c not in a_faire:
            print(f"{c[0]:18s} déjà généré")
    if not a_faire:
        return

    pipe = StableDiffusionPipeline.from_pretrained(
        cfg["modele_base"], dtype=torch.float16, variant="fp16",
        safety_checker=None, requires_safety_checker=False).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    adaptateurs = {}
    for _, chemin, _, _ in a_faire:
        if chemin and chemin not in adaptateurs:
            adaptateurs[chemin] = f"a{len(adaptateurs)}"
            pipe.load_lora_weights(str(RACINE / chemin), adapter_name=adaptateurs[chemin])

    for nom, chemin, echelle, avec_mot in a_faire:
        dossier = EVAL / nom
        dossier.mkdir(parents=True, exist_ok=True)
        if chemin is None:
            pipe.disable_lora()
        else:
            pipe.enable_lora()
            pipe.set_adapters([adaptateurs[chemin]], adapter_weights=[echelle])
        for i, p in enumerate(PROMPTS):
            texte = f"{p}, {mot}" if avec_mot else p
            for s in SEEDS:
                g = torch.Generator("cuda").manual_seed(s)
                pipe(texte, num_inference_steps=G["steps"], guidance_scale=G["guidance"],
                     generator=g).images[0].save(dossier / f"p{i}_s{s}.png")
        print(f"{nom:18s} {n} images générées")
    del pipe
    gc.collect(); torch.cuda.empty_cache()


def evalue(configs):
    dev = "cuda"
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    @torch.no_grad()
    def emb_img(chemins):
        out = []
        for k in range(0, len(chemins), 16):
            ims = [Image.open(c).convert("RGB") for c in chemins[k:k + 16]]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
            v = clip.visual_projection(clip.vision_model(pixel_values=px).pooler_output)
            out.append(F.normalize(v, dim=-1))
        return torch.cat(out)

    @torch.no_grad()
    def emb_txt(textes):
        t = proc(text=textes, return_tensors="pt", padding=True)
        v = clip.text_projection(clip.text_model(input_ids=t["input_ids"].to(dev),
                                                 attention_mask=t["attention_mask"].to(dev)).pooler_output)
        return F.normalize(v, dim=-1)

    def u8(chemins):
        return torch.stack([torch.from_numpy(np.array(Image.open(c).convert("RGB").resize((299, 299))))
                            .permute(2, 0, 1) for c in chemins])

    reels = sorted((RACINE / "data/processed").glob("*.png")) + sorted((RACINE / "data/test").glob("*.png"))
    centre = F.normalize(emb_img(reels).mean(0), dim=-1)
    t_prompts, t_style = emb_txt(PROMPTS), emb_txt([STYLE])[0]
    reels_u8 = u8(reels)

    try:
        from torchmetrics.image.kid import KernelInceptionDistance
        kid_ok = True
    except Exception as e:
        print("KID indisponible :", e)
        kid_ok = False

    lignes = []
    for nom, *_ in configs:
        chemins = sorted((EVAL / nom).glob("*.png"))
        E = emb_img(chemins)
        idx = torch.tensor([int(c.stem.split("_")[0][1:]) for c in chemins], device=dev)
        r = {"config": nom,
             "clip_prompt": (100 * (E * t_prompts[idx]).sum(-1)).clamp(min=0).mean().item(),
             "style": (100 * E @ t_style).mean().item(),
             "proximite_reel": (100 * E @ centre).mean().item(),
             "kid_x1000": float("nan")}
        if kid_ok:
            torch.manual_seed(0)                          # sous-ensembles du KID reproductibles
            kid = KernelInceptionDistance(subset_size=20).to(dev)
            kid.update(reels_u8.to(dev), real=True)
            kid.update(u8(chemins).to(dev), real=False)
            r["kid_x1000"] = 1000 * kid.compute()[0].item()
        lignes.append(r)
        print(f"{nom:18s} | CLIP prompt {r['clip_prompt']:5.2f} | style {r['style']:5.2f} | "
              f"proximité réel {r['proximite_reel']:5.2f} | KID×1000 {r['kid_x1000']:6.2f}")

    (RACINE / "outputs/metrics").mkdir(parents=True, exist_ok=True)
    with open(RACINE / "outputs/metrics/evaluation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader(); w.writerows(lignes)
    return lignes


def trace(lignes):
    par_nom = {r["config"]: r for r in lignes}
    plt.figure(figsize=(8, 5.5))

    # frontière de compromis (pointillés)
    front = [par_nom[n] for n in FRONTIERE if n in par_nom]
    plt.plot([r["clip_prompt"] for r in front], [r["style"] for r in front],
             "--", color="gray", alpha=0.6, label="frontière de compromis")

    for r in lignes:
        marque = "s" if r["config"].startswith("v2_r") else "o"     # carrés = ablation sur le rang
        plt.scatter(r["clip_prompt"], r["style"], s=60, marker=marque)
        decalage = (6, -12) if r["config"] in ("base+mot", "v2_r4") else (6, 4)   # évite les chevauchements
        plt.annotate(r["config"], (r["clip_prompt"], r["style"]), textcoords="offset points",
                     xytext=decalage, fontsize=9)

    if RETENU in par_nom:
        plt.scatter(par_nom[RETENU]["clip_prompt"], par_nom[RETENU]["style"],
                    s=260, facecolors="none", edgecolors="black", linewidths=1.5, label="modèle retenu")

    plt.xlabel("CLIP prompt (respect du contenu) →")
    plt.ylabel("Style zellige (CLIP) →")
    plt.title("Compromis contenu / style selon la version du LoRA")
    plt.legend(loc="upper right", fontsize=9)
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(RACINE / "rapport/figures/evaluation_compromis.png", dpi=120)
    print("résultats : outputs/metrics/evaluation.csv | figure : rapport/figures/evaluation_compromis.png")


if __name__ == "__main__":
    cfg = charge_config()
    configs = configs_disponibles()
    genere(cfg, configs)
    trace(evalue(configs))