import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/nsvtkpvt/AmirovVKR/releases/download/1.0/"
ARCHIVES = {
    "data.zip": ("data", 10100),
    "models.zip": ("models", 16),
    "mad.zip": ("research/data/mad.csv", 1),
}


def get_archive(name, folder):
    archive = ROOT / name
    if not archive.is_file():
        print(f"Загрузка {name}...")
        archive = folder / name
        with urllib.request.urlopen(URL + name, timeout=90) as response, archive.open("xb") as file:
            shutil.copyfileobj(response, file)

    return archive


def install(name, path, count):
    target = ROOT / path
    if target.exists():
        if target.is_file() and count == 1 and target.stat().st_size == 557799277:
            return
        if count > 1 and target.is_dir() and sum(p.is_file() for p in target.rglob("*")) >= count:
            return
        raise ValueError(f"Проверьте содержимое {target}. Существующие файлы сохранены.")

    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        folder = Path(temp)
        archive = get_archive(name, folder)
        print(f"Распаковка {name}...")
        with zipfile.ZipFile(archive) as source:
            if sum(not item.is_dir() for item in source.infolist()) != count:
                raise ValueError(f"В архиве {name} ожидалось файлов: {count}.")
            source.extractall(folder)
        target.parent.mkdir(parents=True, exist_ok=True)
        (folder / path).rename(target)


if __name__ == "__main__":
    for name, (path, count) in ARCHIVES.items():
        try:
            install(name, path, count)
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            sys.exit(f"{error}\nПоложите {name} из релиза 1.0 рядом с Установка.cmd и повторите установку.")
