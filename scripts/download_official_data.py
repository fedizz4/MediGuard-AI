import urllib.request, ssl, zipfile
from pathlib import Path

ssl._create_default_https_context = ssl._create_unverified_context  # anti-blocage SSL Windows

RAW = Path("data/raw"); RAW.mkdir(parents=True, exist_ok=True)

def download(urls, dest, min_size=100_000):
    for url in urls:
        print(f"📥 {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                f.write(r.read())
            size = dest.stat().st_size
            if size < min_size:                       # <100 Ko = page d'erreur, pas le vrai fichier
                print(f"  ⚠️ Fichier trop petit ({size} octets) → lien mort, j'essaie le suivant")
                continue
            print(f"  ✅ {dest.name} ({size//1024} Ko)")
            return True
        except Exception as e:
            print(f"  ❌ {type(e).__name__}: {e}")
    return False

# ===== 1. SYNTHEA : 1K patients CSV (lien officiel github.io, 9 Mo) =====
print("\n=== 1/2 SYNTHEA (1K patients, CSV) ===")
syn_urls = [
    "https://synthetichealth.github.io/synthea-sample-data/downloads/synthea_sample_data_csv_apr2020.zip",
    "https://synthetichealth.github.io/synthea-sample-data/downloads/synthea_sample_data_csv_nov2021.zip",
]
syn_zip = RAW / "synthea_csv.zip"
if download(syn_urls, syn_zip):
    out = RAW / "synthea"; out.mkdir(exist_ok=True)
    with zipfile.ZipFile(syn_zip) as z:
        z.extractall(out)
    print(f"  📂 Dézippé dans {out}/")
    # On localise les vrais fichiers patients.csv (le zip contient des sous-dossiers)
    for pc in sorted(out.rglob("patients.csv"))[:5]:
        print(f"     👉 {pc.relative_to(RAW.parent)}  ({pc.stat().st_size//1024} Ko)")
else:
    print("  🛑 TOUS LES LIENS SYNTHEA ONT ÉCHOUÉ → copie-moi ce message, je trouve un autre lien.")

# ===== 2. GUIDES HAS (PDF officiels) =====
print("\n=== 2/2 GUIDES HAS ===")
has = [
    ("avc_parcours.pdf",      "https://www.has-sante.fr/upload/docs/application/pdf/2025-10/dir2/avc_-_guide_du_parcours_de_sante.pdf"),
    ("coronarienne.pdf",      "https://www.has-sante.fr/upload/docs/application/pdf/guide_maladie_coronarienne_version_web_.pdf"),
    ("avc_thrombectomie.pdf", "https://www.has-sante.fr/upload/docs/application/pdf/2018-07/rapport_thrombectomie_vd.pdf"),
]
for name, url in has:
    download([url], RAW / name, min_size=50_000)

# ===== RÉCAP =====
print("\n=== 📂 CONTENU FINAL de data/raw/ ===")
for p in sorted(RAW.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(RAW)}  ({p.stat().st_size//1024} Ko)")
print("\n🎉 Terminé.")