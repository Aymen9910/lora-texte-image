"""Étape 6 : démo interactive — modèle de base contre modèle + LoRA zellige."""
import sys
from pathlib import Path
import torch
import gradio as gr
from diffusers import StableDiffusionPipeline

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))   # pour importer config.py
from config import charge_config, RACINE

cfg = charge_config()
MOT = cfg["mot_declencheur"]
LORA = cfg.get("lora_final", "outputs/lora/v2_r8/step1000")

pipe = StableDiffusionPipeline.from_pretrained(
    cfg["modele_base"], dtype=torch.float16, variant="fp16",
    safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.set_progress_bar_config(disable=True)
pipe.load_lora_weights(str(RACINE / LORA), adapter_name="zlj")


def genere(prompt, avec_mot, echelle, graine, steps, guidance):
    texte = f"{prompt}, {MOT}" if avec_mot and MOT not in prompt else prompt

    def une_image(lora_actif):
        if lora_actif:
            pipe.enable_lora()
            pipe.set_adapters(["zlj"], adapter_weights=[echelle])   # W + s·B·A
        else:
            pipe.disable_lora()
        g = torch.Generator("cuda").manual_seed(int(graine))       # même bruit pour les deux
        return pipe(texte, num_inference_steps=int(steps), guidance_scale=guidance,
                    generator=g).images[0]

    return une_image(False), une_image(True), f"Prompt envoyé aux deux modèles : « {texte} »"


with gr.Blocks() as demo:
    gr.Markdown(
        "# Adapter Stable Diffusion au zellige marocain avec LoRA\n"
        "Projet 5 — IA générative visuelle, EMSI. Même prompt, même graine : "
        "à gauche le modèle de base, à droite le modèle avec le LoRA (r = 8, 0,19 % des paramètres, 6,4 Mo)."
    )
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(label="Prompt", value="a fountain in a courtyard")
            avec_mot = gr.Checkbox(label=f"Ajouter le mot déclencheur « {MOT} »", value=True)
            echelle = gr.Slider(0.0, 1.5, value=1.0, step=0.1, label="Échelle du LoRA  (0 = modèle de base)")
            graine = gr.Number(value=42, precision=0, label="Graine")
            with gr.Accordion("Réglages avancés", open=False):
                steps = gr.Slider(10, 50, value=30, step=1, label="Étapes de débruitage")
                guidance = gr.Slider(1.0, 12.0, value=7.5, step=0.5, label="Guidance (CFG)")
            bouton = gr.Button("Générer", variant="primary")
            info = gr.Markdown()
        with gr.Column(scale=2):
            with gr.Row():
                img_base = gr.Image(label="Modèle de base")
                img_lora = gr.Image(label="Modèle + LoRA zellige")

    gr.Examples(
        examples=[["a door", True, 1.3, 42],
                  ["a vase on a table", True, 1.0, 7],
                  ["a living room interior", True, 1.3, 3],
                  ["a bench in a garden", True, 1.0, 11],
                  ["a door", False, 1.0, 42]],
        inputs=[prompt, avec_mot, echelle, graine],
    )
    bouton.click(genere, inputs=[prompt, avec_mot, echelle, graine, steps, guidance],
                 outputs=[img_base, img_lora, info])

if __name__ == "__main__":
    demo.queue().launch()