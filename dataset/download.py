import re
import shutil
import subprocess
from pathlib import Path

import gdown

# ── Configurazione ──────────────────────────────────────────────
DRIVE_URL      = "https://drive.google.com/file/d/1Ehh92wDE3CWAiKG7E9E73HjN2Xk2XfEk/view?usp=sharing"
DATASET_NAME   = "dex-ycb"

ROOT = Path.cwd()                               
DATA_DIR       = ROOT / "data" / "raw"
ARCHIVE_PATH   = DATA_DIR / f"{DATASET_NAME}.tar.gz"
OUTPUT_DIR     = DATA_DIR / DATASET_NAME
DELETE_ARCHIVE = True  # elimina l'archivio dopo l'estrazione per liberare spazio
# ────────────────────────────────────────────────────────────────


def extract_drive_id(url: str) -> str:
    """Estrae l'ID del file da un link di condivisione di Google Drive."""
    for pattern in (r"/d/([\w-]+)", r"[?&]id=([\w-]+)"):
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(f"Impossibile trovare l'ID del file nel link: {url}")


def download_from_drive(url: str, dest: Path) -> Path:
    """Scarica un file condiviso da Google Drive (salta se già presente)."""
    if dest.exists():
        print(f"✔ Già scaricato: {dest}")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    direct_url = f"https://drive.google.com/uc?id={extract_drive_id(url)}"
    result = gdown.download(direct_url, str(dest), quiet=False)

    if result is None or not dest.exists():
        raise RuntimeError(
            "Download fallito. Verifica che il file sia condiviso come "
            "'Chiunque abbia il link'."
        )
    return dest


def extract_tar_gz(archive: Path, out_dir: Path) -> None:
    """Estrae un .tar.gz in out_dir, evitando cartelle doppie (out_dir/out_dir/...)."""
    tmp_dir = out_dir.with_name(out_dir.name + "_tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)

    subprocess.run(["tar", "-xzf", str(archive), "-C", str(tmp_dir)], check=True)

    # Se l'archivio contiene una sola cartella principale, usa quella come radice
    items = list(tmp_dir.iterdir())
    src = items[0] if len(items) == 1 and items[0].is_dir() else tmp_dir

    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.move(str(src), str(out_dir))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"✔ Estratto in {out_dir}")


def download_dataset() -> Path:
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        print(f"✔ Dataset già presente: {OUTPUT_DIR}")
        return OUTPUT_DIR

    download_from_drive(DRIVE_URL, ARCHIVE_PATH)
    extract_tar_gz(ARCHIVE_PATH, OUTPUT_DIR)

    if DELETE_ARCHIVE:
        ARCHIVE_PATH.unlink(missing_ok=True)
    return OUTPUT_DIR


if __name__ == "__main__":
    download_dataset()