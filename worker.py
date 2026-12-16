import sys
import subprocess
import time
import hashlib
import zipfile
from pathlib import Path

if sys.argv[0].endswith(".pyz"):
    with zipfile.ZipFile(sys.argv[0]) as z:
        z.extractall()
    log = open("worker.log", "a")
    p = subprocess.Popen(
        [sys.executable, "-u", "worker.py"],
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    print("Worker", p.pid)
else:
    for name, expected in [
        ("audit", "cf3efbf47ef7bb56ad5b1427d8ab30346b3240b66c4427df69cf2c04746182e3"),
        (
            "contacts",
            "76ba293b14fba5a5a1d6db9affb377bf448a30bbfd351b2c1157de4f73675f78",
        ),
    ]:
        assert (
            hashlib.sha256(Path("reports", name + ".json").read_bytes()).hexdigest()
            == expected
        ), name
    print("EDA verified", time.ctime())
    py = ".venv/Scripts/python.exe"
    if not Path("deps.ok").exists():
        subprocess.run(
            [
                py,
                "-m",
                "pip",
                "install",
                "duckdb==2.0.1",
                "psutil",
                "numpy",
                "--only-binary=:all:",
            ],
            check=True,
        )
        Path("deps.ok").touch()
    subprocess.run([py, "-m", "unittest", "discover", "-s", "tests"], check=True)
    subprocess.run(
        [py, "-u", "pipeline.py"],
        check=True,
        stdout=sys.stdout,
        stderr=sys.stdout,
        stdin=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
