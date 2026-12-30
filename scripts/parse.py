"""Convert a saved result string to a category. Empty strings denote invalid outputs."""
import re

labels=['Oncogenic','Likely Oncogenic','VUS','Likely Benign','Benign']
def parse(s,p):
 s=str(s).strip()
 m=re.search(r'.*classification:\s*([A-Za-z\s]+?);',s,re.I) if p=='sop' else re.search(r'likely oncogenic|likely benign|oncogenic|benign|variant of uncertain significance|vus',s,re.I)
 x=m[1].strip() if m and p=='sop' else m[0] if m else s
 x=re.sub(r'variant of uncertain significance( \[vus\])?','VUS',x,flags=re.I)
 return x.title().replace('Vus','VUS') if x.title().replace('Vus','VUS') in labels else ''

def numeric_score(text):
    match = re.search(r"Score:\s*([+-]?\d+\.?\d*)", str(text))
    return float(match[1]) if match else None

if __name__ == "__main__":
    import argparse
    import csv
    import sys

    parser = argparse.ArgumentParser(description="Align one inference CSV to a benchmark reference.")
    parser.add_argument("reference")
    parser.add_argument("predictions")
    parser.add_argument("model")
    parser.add_argument("prompt", choices=("basic", "sop"))
    parser.add_argument("--column", default="result")
    args = parser.parse_args()
    with open(args.reference, encoding="utf-8-sig", newline="") as stream:
        reference = list(csv.DictReader(stream))
    by_variant = {}
    with open(args.predictions, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row.get("mut_hgvs") or row.get("Variant_Information")
            if not key or key in by_variant:
                raise ValueError("Missing or duplicate HGVS key")
            by_variant[key] = row[args.column]
    if set(by_variant) != {v["mut_hgvs"] for v in reference} or len(reference) != len(by_variant):
        raise ValueError("Reference and prediction HGVS keys do not match one-to-one")
    output = csv.writer(sys.stdout)
    output.writerow(["entry_id","model","prompt","predicted_label","valid","score"])
    for v in reference:
        response = by_variant[v["mut_hgvs"]]
        label = parse(response,args.prompt)
        score = numeric_score(response) if args.prompt == "sop" else None
        output.writerow([v["entry_id"],args.model,args.prompt,label,int(bool(label)),score])
