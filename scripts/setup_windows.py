"""Windows only: fetch the two small Hadoop files that Spark needs to write Parquet.

    python scripts/setup_windows.py

They go into tools/hadoop/bin inside this project. Nothing else on the PC changes.
Each file is checked against a known SHA-256 before it is kept.
"""
import hashlib
import os
import urllib.request
from pathlib import Path

COMMIT = "ff8e529a72bde2ec95b06ab76e797bdcbade9685"
URL = f"https://raw.githubusercontent.com/kontext-tech/winutils/{COMMIT}/hadoop-3.4.0-win10-x64/bin"
FILES = {
    "winutils.exe": "f7294eca96ba9f2efcf66ff89db16ace67ae667692a09b49f024472b32fb354c",
    "hadoop.dll": "8769e86a8ad1bffb6a6038215eb82f523b25d92cca3d4dd32f62d4ff02418f8a",
}
TARGET = Path(__file__).resolve().parent.parent / "tools" / "hadoop" / "bin"


def main():
    if os.name != "nt":
        print("This is not Windows, so nothing is needed.")
        return
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        with urllib.request.urlopen(f"{URL}/{name}", timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise SystemExit(f"{name} does not match its checksum, so it was not saved.")
        (TARGET / name).write_bytes(content)
        print(f"{name}: ok")


if __name__ == "__main__":
    main()
