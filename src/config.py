from pathlib import Path
import yaml

RACINE = Path(__file__).resolve().parents[1]

def charge_config(chemin="configs/config.yaml"):
    with open(RACINE / chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)