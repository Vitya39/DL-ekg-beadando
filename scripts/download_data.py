"""PhysioNet/CinC Challenge 2017 training adatsor letöltő script."""

from __future__ import annotations

import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

BASE_URL = "https://physionet.org/files/challenge-2017/1.0.0"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_file(url: str, destination: Path) -> None:
    """Letölt egy fájlt URL-ről progress barral, atomikus átnevezéssel."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".part")

    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            total_size = int(response.headers.get("Content-Length", 0))
            with (
                temp_path.open("wb") as out_file,
                tqdm(
                    total=total_size,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=destination.name,
                ) as progress,
            ):
                while chunk := response.read(64 * 1024):
                    out_file.write(chunk)
                    progress.update(len(chunk))
    except urllib.error.URLError as exc:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(f"Sikertelen letöltés: {url}") from exc

    shutil.move(temp_path, destination)


def extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Kicsomagolja a ZIP archívumot a célkönyvtárba."""
    with zipfile.ZipFile(zip_path, "r") as archive:
        members = archive.infolist()
        for member in tqdm(members, desc=f"Kicsomagolás: {zip_path.name}", unit="fájl"):
            archive.extract(member, path=target_dir)


def main() -> None:
    """Letölti a training2017.zip archívumot és a frissített REFERENCE-v3.csv címkéket."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = RAW_DATA_DIR / "training2017.zip"
    training_dir = RAW_DATA_DIR / "training2017"
    ref_v3_path = RAW_DATA_DIR / "REFERENCE-v3.csv"

    if not training_dir.exists() or not any(training_dir.glob("*.mat")):
        if not zip_path.exists():
            print("PhysioNet 2017 training2017.zip letöltése...")
            download_file(f"{BASE_URL}/training2017.zip", zip_path)
        else:
            print(f"A ZIP már létezik: {zip_path}")

        print("Archívum kicsomagolása...")
        extract_zip(zip_path, RAW_DATA_DIR)
    else:
        print(f"A kicsomagolt adatok már megvannak: {training_dir}")

    if not ref_v3_path.exists():
        print("Frissített REFERENCE-v3.csv címkefájl letöltése...")
        download_file(f"{BASE_URL}/REFERENCE-v3.csv", ref_v3_path)
    else:
        print(f"A REFERENCE-v3.csv már létezik: {ref_v3_path}")

    mat_count = len(list(training_dir.glob("*.mat")))
    hea_count = len(list(training_dir.glob("*.hea")))
    print(f"Kész! Talált fájlok a {training_dir} mappában: {mat_count} .mat, {hea_count} .hea")


if __name__ == "__main__":
    main()
