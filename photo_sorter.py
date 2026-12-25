# Sorteaza pozele in foldere dupa obiectul principal gasit in ele
import shutil
from pathlib import Path
from ultralytics import YOLO

AICI = Path(__file__).resolve().parent
SURSA = AICI / "poze"        # aici pui pozele
DESTINATIE = AICI / "sortate"  # aici apar copiile sortate
OAMENI = {"Person", "Man", "Woman", "Boy", "Girl", "Human face", "Human head"}

SURSA.mkdir(exist_ok=True)
poze = [p for p in SURSA.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
if not poze:
    raise SystemExit(f"Pune poze in folderul {SURSA} si ruleaza din nou.")

model = YOLO("yolov8m-oiv7.pt")

for poza in poze:
    try:
        rezultat = model(str(poza), conf=0.25, verbose=False)[0]
    except Exception as eroare:
        print(f"{poza.name}: nu am putut citi poza ({eroare})")
        continue

    if len(rezultat.boxes) == 0:
        categorie = "Necunoscute"
    else:
        cel_mai_sigur = max(rezultat.boxes, key=lambda b: float(b.conf))
        categorie = model.names[int(cel_mai_sigur.cls)]
        if categorie in OAMENI:
            categorie = "Oameni"

    folder = DESTINATIE / categorie
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(poza, folder / poza.name)
    print(f"{poza.name} -> {categorie}")

print(f"\nGata! Am sortat {len(poze)} fisiere in {DESTINATIE}")
