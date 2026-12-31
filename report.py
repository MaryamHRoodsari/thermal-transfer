"""Render an offline report from the checked-in benchmark results."""
import json
from pathlib import Path

root = Path(__file__).parent
import csv
data = list(csv.DictReader((root / "results/scores.csv").open(encoding="utf-8")))
template = (root / "template.html").read_text(encoding="utf-8")
payload = json.dumps(data, ensure_ascii=True).replace("<", r"\u003c")
(root / "demo.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")
