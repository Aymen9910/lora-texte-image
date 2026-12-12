"""Télécharge des images libres de zellige depuis Wikimedia Commons dans data/raw/."""
import csv, re, time
import requests
from config import charge_config, RACINE

API = "https://commons.wikimedia.org/w/api.php"
HEAD = {"User-Agent": "lora-texte-image/1.0 (projet etudiant EMSI)"}   # exigé par Wikimedia
TERMES = ["zellige", "Moroccan zellige tiles", "zellij mosaic Morocco",
          "Moroccan tilework fountain", "zellige wall Fes"]
MAX = 60


def cherche(terme):
    params = {"action": "query", "format": "json", "generator": "search",
              "gsrsearch": f"{terme} filetype:bitmap", "gsrnamespace": 6, "gsrlimit": 50,
              "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1024}
    r = requests.get(API, params=params, headers=HEAD, timeout=30)
    r.raise_for_status()
    return r.json().get("query", {}).get("pages", {}).values()


def propre(html):
    return re.sub(r"<[^>]+>", "", html or "").strip()


def collecte():
    cfg = charge_config()
    dst = RACINE / cfg["data"]["raw_dir"]
    dst.mkdir(parents=True, exist_ok=True)
    vus, credits = set(), []

    for terme in TERMES:
        for p in cherche(terme):
            if len(credits) >= MAX:
                break
            if p["title"] in vus or "imageinfo" not in p:
                continue
            vus.add(p["title"])
            ii = p["imageinfo"][0]
            if ii["mime"] not in ("image/jpeg", "image/png") or min(ii["width"], ii["height"]) < 512:
                continue
            meta = ii.get("extmetadata", {})
            nom = f"wm_{len(credits):03d}." + ("png" if ii["mime"] == "image/png" else "jpg")
            ok = False
            for url in (ii.get("thumburl"), ii["url"]):          # miniature 1024 px, sinon l'original
                if not url:
                    continue
                try:
                    img = requests.get(url, headers=HEAD, timeout=60)
                    if img.status_code == 200:
                        (dst / nom).write_bytes(img.content)
                        ok = True
                        break
                except requests.RequestException:
                    pass
            if not ok:
                continue
            credits.append({"fichier": nom, "titre": p["title"],
                            "auteur": propre(meta.get("Artist", {}).get("value")),
                            "licence": meta.get("LicenseShortName", {}).get("value", ""),
                            "source": ii["descriptionurl"]})
            print(f"{nom}  {p['title'][:60]}")
            time.sleep(0.5)                                      # politesse envers le serveur

    sortie = RACINE / "rapport/credits_images.csv"
    with open(sortie, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fichier", "titre", "auteur", "licence", "source"])
        w.writeheader()
        w.writerows(credits)
    print(f"\n{len(credits)} images téléchargées dans {dst}")
    print("crédits :", sortie)


if __name__ == "__main__":
    collecte()