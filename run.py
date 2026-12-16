"""CLI for a clean checkout or a checkpointed run."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import zipfile

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
parser = argparse.ArgumentParser()
parser.add_argument(
    "stage",
    choices="prepare baseline validation candidates preview train predict check status resume".split(),
)
parser.add_argument("--extra", action="store_true")
parser.add_argument("--config", default="configs/run.json")
parser.add_argument("--choice", default=None)
parser.add_argument("--reselect", action="store_true")
args = parser.parse_args()
os.environ["AVITO_CONFIG"] = str(Path(args.config).resolve())


def execute():
    if args.stage == "status":
        print(Path("STATUS.json").read_text(encoding="utf8"))
        for p in Path(json.loads(Path(args.config).read_text())["cache"]).glob("*_*"):
            if p.is_dir():
                print(p.name, len(list(p.glob("[0-9]*.json"))), "parts")
        return
    if args.stage == "check":
        subprocess.run(
            [sys.executable, "check.py"] + (["--extra"] if args.extra else []),
            check=True,
        )
        return
    import pipeline as p

    if args.stage == "prepare" and not (p.RAW / "history.parquet").exists():
        archive = p.RAW.parent / "public_dataset.zip"
        with archive.open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != "2cce2d3672be5735bd575e517706a41bd1c4a0e5db941bdfbc18a5268765289c"
            ):
                raise ValueError("ZIP checksum")
        with zipfile.ZipFile(archive) as z:
            z.extractall(p.RAW)
    if args.stage == "resume":
        p.main(reselect=args.reselect)
        return
    threading.Thread(target=p.monitor, daemon=True).start()
    p.partition(p.cfg)
    if args.stage == "baseline":
        if not p.complete("base") or not Path("submission/baseline.csv").exists():
            p.run("base")
    elif args.stage == "validation":
        if not p.complete("dev", 3):
            p.run("dev", 3)
    elif args.stage == "candidates":
        p.cfg["dev_mod"] = 2
        if not p.complete("train", 5):
            p.run("train", 5)
    elif args.stage == "train":
        import rank

        start = time.monotonic()
        p.classifier = rank.fit()
        if (
            not Path("reports/fit.json").exists()
            or rank.MODEL.stat().st_mtime > Path("reports/fit.json").stat().st_mtime
        ):
            p.save(
                Path("reports/fit.json"),
                dict(
                    seconds=time.monotonic() - start,
                    peak_mb=p.peak,
                    importance=dict(
                        zip(
                            rank.FIELDS,
                            p.classifier.get_feature_importance(
                                thread_count=4
                            ).tolist(),
                        )
                    ),
                ),
            )
        result = p.rerank("dev", 3)
        sel_path = Path("reports/selection.json")
        if args.reselect or not sel_path.exists():
            table = json.loads(Path("reports/dev3.json").read_text())["results"]
            p.save(sel_path, dict(winner=p.select_winner(table, result)))
    elif args.stage in ("predict", "preview"):
        winner = p.configured_choice(args.choice)
        if winner == "cat":
            import rank

            p.classifier = rank.load()
        p.run("preview" if args.stage == "preview" else "final", choice=winner)


if __name__ == "__main__":
    execute()
