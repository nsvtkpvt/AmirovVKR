import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/nsvtkpvt/AmirovVKR/releases/download/v1.0/"
ARCHIVES = {
    "data.zip": ("data", 10100, "1270c4fc517458796713231835feb944e99e9e28dd000bf21bec1be83a81338c"),
    "models.zip": ("models", 16, "cde339a5f130883a50f4f878f40a69fbb4792215e6ecc8b7ba859dd1c2d9a17c"),
    "mad.zip": ("research/data/mad.csv", 1, "69dabfe5af3a714d90a1783b25776faa656e4b27d6e653d2920c1e13ec435a6b"),
}


#функция загрузки архива из GitHub Releases
def download(name, target):
    print(f"Загрузка {name}...")
    with urllib.request.urlopen(URL + name, timeout=90) as response, target.open("xb") as file:
        total = 0
        while chunk := response.read(1024 * 1024):
            file.write(chunk)
            total += 1
            if total % 50 == 0:
                print(f"{name}: получено {total} МиБ")


#функция установки набора данных или весов моделей
def install(name, path, count, digest):
    target = ROOT / path
    if target.exists():
        if target.is_file() and count == 1 and target.stat().st_size == 557799277:
            return
        if count > 1 and target.is_dir() and sum(p.is_file() for p in target.rglob("*")) >= count:
            return
        raise ValueError(f"Проверьте содержимое {target}. Существующие файлы сохранены.")

    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        archive = ROOT / name
        if not archive.is_file():
            archive = Path(folder) / name
            download(name, archive)
        with archive.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"Архив {name} повреждён или относится к другой версии.")
        print(f"Распаковка {name}...")
        with zipfile.ZipFile(archive) as source:
            source.extractall(folder)
        target.parent.mkdir(parents=True, exist_ok=True)
        (Path(folder) / path).rename(target)


if __name__ == "__main__":
    for name, options in ARCHIVES.items():
        try:
            install(name, *options)
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            sys.exit(f"{error}\nПоложите {name} из релиза v1.0 рядом с Установка.cmd и повторите установку.")
