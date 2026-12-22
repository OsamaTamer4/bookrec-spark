"""Checks that this computer can run the project, and says how to fix what is missing.

    python scripts/check_setup.py
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
problems = []


def check(ok, label, fix=""):
    print(f"  [{'OK' if ok else '!!'}] {label}")
    if not ok:
        problems.append(fix)


def java_version():
    home = os.environ.get("JAVA_HOME")
    java = str(Path(home) / "bin" / "java") if home else shutil.which("java")
    if not java:
        return None
    try:
        text = subprocess.run([java, "-version"], capture_output=True, text=True).stderr
    except OSError:
        return None          # JAVA_HOME points to a folder that does not exist
    found = re.search(r'version "(\d+)', text)
    return int(found.group(1)) if found else None


print("Checking your setup:")
v = sys.version_info
check((3, 10) <= v < (3, 14), f"Python {v.major}.{v.minor}", "Install Python 3.10, 3.11, 3.12 or 3.13.")

java = java_version()
check(java in (17, 21), f"Java {java or 'not found'}",
      "Install Java 17 (or 21) from https://adoptium.net and tick 'Set JAVA_HOME' in the installer. "
      "Then open a new terminal.")

try:
    import plotly, psutil, pyspark, streamlit  # noqa: F401, E401
    check(pyspark.__version__.startswith("4.0."), f"PySpark {pyspark.__version__}", "pip install -r requirements.txt")
    ram = psutil.virtual_memory().total / 1024 ** 3
    check(ram > 7, f"RAM {ram:.0f} GB", "Less than 8 GB of RAM: use the quick mode (--quick).")
except ImportError as error:
    check(False, f"Python packages ({error.name} is missing)", "pip install -r requirements.txt")

free = shutil.disk_usage(ROOT).free / 1024 ** 3
check(free > 5, f"Free disk space {free:.0f} GB", "Free at least 5 GB of disk space.")

if os.name == "nt":
    ready = (ROOT / "tools/hadoop/bin/winutils.exe").exists() and (ROOT / "tools/hadoop/bin/hadoop.dll").exists()
    check(ready, "Hadoop files for Windows", "python scripts/setup_windows.py")

if problems:
    print("\nTo fix:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("\nEverything is ready. Next: python run_pipeline.py --quick")
