"""Run python prepare_demo.py before python testing3.py for a synthetic smoke test."""
import csv
from pathlib import Path

with Path(__file__).with_name("spam.csv").open("x", newline="", encoding="latin-1") as f:
    writer = csv.writer(f)
    writer.writerow(["label", "message"])
    for day in range(1, 31):
        writer.writerow(["ham", f"Can we meet on day {day} for project review?"])
        writer.writerow(["spam", f"Claim your free prize now with code WIN{day}"])
print("Synthetic templates only. Scores do not estimate real SMS performance.")
