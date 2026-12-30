"""Write GeneGPT questions to stdout without exposing reference labels."""
import csv
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if len(sys.argv) != 3 or sys.argv[2] not in {"basic", "sop_guided"}:
    raise SystemExit("Usage: python scripts/prepare_genegpt.py DATA.csv basic|sop_guided")
template = (root / "prompts" / (sys.argv[2] + "_prompt.txt")).read_text(encoding="utf8")
queries = {}
with open(sys.argv[1], encoding="utf-8-sig") as stream:
    for row in csv.DictReader(stream):
        question = template.replace("{gene_symbol}", row["gene_symbol"]).replace("{mut_hgvs}", row["mut_hgvs"])
        if question in queries:
            raise ValueError("Duplicate question")
        queries[question] = ""
json.dump({"oncogenicity": queries}, sys.stdout, ensure_ascii=False)
