import shutil
from sklearn.model_selection import train_test_split
from config import RAW_DIR, SPLIT_DIR, SEED

SOURCES = {
    "colon_aca": RAW_DIR / "colon_image_sets" / "colon_aca",
    "colon_n":   RAW_DIR / "colon_image_sets" / "colon_n",
    "lung_aca":  RAW_DIR / "lung_image_sets" / "lung_aca",
    "lung_n":    RAW_DIR / "lung_image_sets" / "lung_n",
    "lung_scc":  RAW_DIR / "lung_image_sets" / "lung_scc",
}

if SPLIT_DIR.exists():
    shutil.rmtree(SPLIT_DIR)

for label, src in SOURCES.items():
    files = sorted(p.name for p in src.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    train, temp = train_test_split(files, test_size=0.30, random_state=SEED)
    val, test = train_test_split(temp, test_size=1/3, random_state=SEED)

    for subset, names in [("train", train), ("val", val), ("test", test)]:
        dst = SPLIT_DIR / subset / label
        dst.mkdir(parents=True, exist_ok=True)
        for n in names:
            shutil.copy(src / n, dst / n)
    print(f"{label}: train={len(train)} val={len(val)} test={len(test)}")

print("Done:", SPLIT_DIR)