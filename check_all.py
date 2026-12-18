import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

from modules.checks import save
from modules.thesis_tables import show_tables

CHECKS = ["coco", "mad_cars", "vcor", "detection",
          "classification", "segmentation", "imagenet", "background"]


#функция запуска проверок
def main():
    report = []
    save("report", pd.DataFrame([dict(script="check_all.py", status="RUNNING")]))
    for i, name in enumerate(CHECKS, start=1):
        script = Path(__file__).with_name(f"check_{name}.py")
        print(f"\n[{i}/{len(CHECKS)}] {script.name}", flush=True)
        start = perf_counter()
        result = subprocess.run([sys.executable, "-B", str(script)])
        state = "OK" if result.returncode == 0 else "ERROR"
        report.append(dict(script=script.name, status=state,
                           seconds=round(perf_counter() - start, 2)))
    table = pd.DataFrame(report)
    print(table.to_string(index=False))
    if "ERROR" in table.status.values:
        save("report", table)
        raise SystemExit(1)
    try:
        show_tables()
    except Exception:
        report.append(dict(script="show_tables", status="ERROR"))
        save("report", pd.DataFrame(report))
        raise
    save("report", table)


if __name__ == "__main__":
    main()
