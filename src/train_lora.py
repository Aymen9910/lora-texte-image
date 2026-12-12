"""Étape 3 : entraînement LoRA du U-Net de Stable Diffusion 1.5 (optimisé pour 6 Go)."""
import argparse, csv, json, random, time
import torch, torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler, StableDiffusionPipeline
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from config import charge_config, RACINE


def sauve(unet, dossier):
    dossier.mkdir(parents=True, exist_ok=True)
    poids = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(save_directory=str(dossier), unet_lora_layers=poids,
                                              safe_serialization=True)
    taille = (dossier / "pytorch_lora_weights.safetensors").stat().st_size / 1e6
    print(f"   LoRA sauvegardé : {dossier} ({taille:.1f} Mo)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rang", type=int)      # pour les ablations : --rang 4, 16, 32
    p.add_argument("--steps", type=int)
    p.add_argument("--nom")
    a = p.parse_args()

    cfg = charge_config()
    E, L, M = cfg["entrainement"], cfg["lora"], cfg["modele_base"]
    rang = a.rang or L["rang"]
    steps = a.steps or E["steps"]
    nom = a.nom or f"r{rang}"
    sortie = RACINE / E["output_dir"] / nom
    random.seed(E["seed"]); torch.manual_seed(E["seed"])
    dev, dt = "cuda", torch.float16

    # ---------- 1. Pré-calcul : latents (VAE) et embeddings du texte (CLIP) ----------
    dossier = RACINE / cfg["data"]["processed_dir"]
    items = [json.loads(l) for l in open(dossier / "metadata.jsonl", encoding="utf-8")]
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])   # pixels dans [-1, 1]

    tok = CLIPTokenizer.from_pretrained(M, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(M, subfolder="text_encoder").to(dev, dtype=dt).eval()
    vae = AutoencoderKL.from_pretrained(M, subfolder="vae", torch_dtype=dt, variant="fp16").to(dev).eval()

    cache = []
    with torch.no_grad():
        for it in items:
            img = Image.open(dossier / it["file_name"]).convert("RGB")
            ids = tok(it["text"], padding="max_length", max_length=tok.model_max_length,
                      truncation=True, return_tensors="pt").input_ids.to(dev)
            emb = te(ids)[0]                                            # (1, 77, 768)
            for miroir in (False, True):                                # augmentation : image retournée
                im = img.transpose(Image.FLIP_LEFT_RIGHT) if miroir else img
                dist = vae.encode(tf(im).unsqueeze(0).to(dev, dt)).latent_dist
                cache.append((dist.mean, dist.std, emb))
    sf = vae.config.scaling_factor
    del te, vae
    torch.cuda.empty_cache()                                            # libère ~0,4 Go pour le U-Net
    print(f"{len(items)} images -> {len(cache)} exemples en cache (avec miroir)")

    # ---------- 2. U-Net gelé + adaptateurs LoRA ----------
    unet = UNet2DConditionModel.from_pretrained(M, subfolder="unet", torch_dtype=dt, variant="fp16").to(dev)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=rang, lora_alpha=rang, init_lora_weights="gaussian",
                                target_modules=L["cibles"]))
    cast_training_params(unet, dtype=torch.float32)                     # seuls A et B en fp32
    if E.get("gradient_checkpointing"):
        unet.enable_gradient_checkpointing()
    params = [q for q in unet.parameters() if q.requires_grad]
    n_l, n_t = sum(q.numel() for q in params), sum(q.numel() for q in unet.parameters())
    print(f"rang r = {rang} | paramètres entraînés : {n_l:,} / {n_t:,} ({100 * n_l / n_t:.2f} %)")

    if E.get("adam_8bit"):
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params, lr=E["lr"])
    else:
        opt = torch.optim.AdamW(params, lr=E["lr"])
    lr_sched = get_scheduler("constant_with_warmup", optimizer=opt, num_warmup_steps=100)
    bruit_sched = DDPMScheduler.from_pretrained(M, subfolder="scheduler")
    scaler = torch.amp.GradScaler("cuda")
    acc = E["grad_accum"]

    # ---------- 3. Boucle d'entraînement ----------
    unet.train()
    hist, t0 = [], time.time()
    for step in range(1, steps + 1):
        total = 0.0
        for _ in range(acc):
            mu, std, emb = random.choice(cache)
            lat = (mu + std * torch.randn_like(std)) * sf               # z = mu + sigma*eps (comme le VAE du TP2)
            bruit = torch.randn_like(lat)
            t = torch.randint(0, bruit_sched.config.num_train_timesteps, (1,), device=dev)
            lat_bruite = bruit_sched.add_noise(lat, bruit, t)          # x_t = sqrt(a_t) x_0 + sqrt(1-a_t) eps
            cible = bruit if bruit_sched.config.prediction_type == "epsilon" \
                else bruit_sched.get_velocity(lat, bruit, t)
            with torch.autocast("cuda", dtype=dt):
                pred = unet(lat_bruite, t, encoder_hidden_states=emb).sample
            perte = F.mse_loss(pred.float(), cible.float()) / acc
            scaler.scale(perte).backward()
            total += perte.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        lr_sched.step()
        hist.append(total)

        if step % 50 == 0:
            v = (time.time() - t0) / step
            print(f"step {step:4d}/{steps} | loss {sum(hist[-50:]) / 50:.4f} | {v:.2f} s/step | "
                  f"reste {v * (steps - step) / 60:.0f} min | GPU max {torch.cuda.max_memory_allocated() / 1e9:.1f} Go")
        if step % 500 == 0 and step != steps:
            sauve(unet, sortie / f"step{step}")
    sauve(unet, sortie)

    # ---------- 4. Courbe de perte ----------
    (RACINE / "outputs/metrics").mkdir(parents=True, exist_ok=True)
    with open(RACINE / f"outputs/metrics/loss_{nom}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["step", "loss"]] + [[i + 1, l] for i, l in enumerate(hist)])
    k = 50
    lisse = [sum(hist[max(0, i - k):i + 1]) / len(hist[max(0, i - k):i + 1]) for i in range(len(hist))]
    plt.figure(figsize=(7, 3.5))
    plt.plot(hist, alpha=0.25, label="loss par step")
    plt.plot(lisse, label=f"moyenne glissante ({k})")
    plt.xlabel("step"); plt.ylabel("MSE sur le bruit"); plt.title(f"Entraînement LoRA (r = {rang})")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(RACINE / f"rapport/figures/loss_{nom}.png", dpi=120)
    print(f"durée totale : {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()