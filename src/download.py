"""Download the dataset once."""

import urllib.request
import zipfile

from src.config import DATA_URL, EXCEL_NAME, RAW_DIR


def download() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    excel_path = RAW_DIR / EXCEL_NAME
    if excel_path.exists():
        print("Dataset already downloaded.")
        return
    zip_path = RAW_DIR / "online_retail_II.zip"
    if not zip_path.exists():
        print("Downloading the dataset (about 44 MB)...")
        partial = zip_path.with_suffix(".part")
        urllib.request.urlretrieve(DATA_URL, partial)
        partial.rename(zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extract(EXCEL_NAME, RAW_DIR)


if __name__ == "__main__":
    download()
