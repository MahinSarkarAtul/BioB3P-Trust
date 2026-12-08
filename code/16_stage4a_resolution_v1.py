#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
import ast, csv, hashlib, json, time

ROOT = Path.home() / "BioB3P_Trust"
OUT = ROOT / "audits" / "stage4a1_resolution_v1"
OUT.mkdir(parents=True, exist_ok=True)

BIOCORE_TERMS = [
    "molecular_weight","charge_at_pH","isoelectric_point","gravy",
    "aromatic_fraction","hydrophobic_fraction","polar_fraction",
    "positive_fraction","negative_fraction","proline_fraction",
    "glycine_fraction","charge_density",
]
EXCLUDE_NAME_PARTS = [
    "13_biocore_provenance_audit",
    "16_stage4a_resolution",
    "BIOCORE_FEATURE_SPEC",
    "DATA_PROCESSING_PROTOCOL",
]
KEY_B3_TERMS = [
    "esm2_t33_650M_UR50D","TabPFN","iFeatureOmega","SelectKBest",
    "mutual_info_classif","700","0.215","1705","6780","seed",
    "random_state","undersampl",
]

def sha256_file(path: Path, chunk=1024*1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def is_excluded(path: Path) -> bool:
    s = str(path)
    return any(x in s for x in EXCLUDE_NAME_PARTS)

def scan_biocore_candidates():
    candidates = []
    for p in sorted((ROOT/"code").glob("*.py")):
        if is_excluded(p): 
            continue
        text = p.read_text(errors="replace")
        low = text.lower()
        hits = [t for t in BIOCORE_TERMS if t.lower() in low]
        if hits:
            candidates.append({
                "path": str(p.relative_to(ROOT)),
                "sha256": sha256_file(p),
                "hit_count": len(hits),
                "terms": hits,
            })
    candidates.sort(key=lambda x: (-x["hit_count"], x["path"]))
    return candidates

def extract_relevant_functions(path: Path):
    text = path.read_text(errors="replace")
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    blocks = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        start, end = getattr(node, "lineno", None), getattr(node, "end_lineno", None)
        if not start or not end: 
            continue
        block = "\n".join(lines[start-1:end])
        low = block.lower()
        matched = [t for t in BIOCORE_TERMS if t.lower() in low]
        if matched:
            blocks.append({
                "name": getattr(node, "name", "<unknown>"),
                "start_line": start,
                "end_line": end,
                "matched_terms": matched,
                "text": block,
            })
    return blocks

def load_csv(path: Path):
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))

def summarize_b3bpfn():
    repro_dir = ROOT/"audits"/"stage4a_b3bpfn_repro_v1"
    inv_path = repro_dir/"B3BPFN_ARTIFACT_INVENTORY.csv"
    ev_path = repro_dir/"B3BPFN_TEXT_EVIDENCE.csv"
    status_path = repro_dir/"B3BPFN_REPRO_STATUS.json"
    for p in [inv_path, ev_path, status_path]:
        if not p.exists():
            raise FileNotFoundError(p)
    inventory = load_csv(inv_path)
    evidence = load_csv(ev_path)
    status = json.loads(status_path.read_text())
    modelish = status.get("released_model_or_preprocessing_artifact_candidates", [])
    selected = []
    seen = set()
    for term in KEY_B3_TERMS:
        for row in evidence:
            if term.lower() in row.get("term","").lower() or term.lower() in row.get("text","").lower():
                key=(row["relative_path"],row["line"],row["text"])
                if key not in seen:
                    seen.add(key)
                    selected.append(row)
    return inventory, modelish, selected, status

def main():
    print("="*100)
    print("BioB3P-Trust — Stage 4A.1 Resolution Audit v1.0")
    print("="*100)

    candidates = scan_biocore_candidates()
    print("\nBIOCORE IMPLEMENTATION CANDIDATES (self-audit/docs excluded)")
    for i,c in enumerate(candidates[:10],1):
        print(f"  {i:02d}. hits={c['hit_count']:2d}  {c['path']}")
    if not candidates:
        raise SystemExit("FAIL: no pre-existing BioCore implementation candidate found.")

    top = candidates[0]
    top_path = ROOT/top["path"]
    blocks = extract_relevant_functions(top_path)
    print(f"\nTOP REAL CANDIDATE: {top['path']}")
    print(f"SHA256: {top['sha256']}")
    print(f"Relevant code blocks found: {len(blocks)}")

    bio_md = OUT/"BIOCORE_IMPLEMENTATION_RESOLUTION.md"
    with bio_md.open("w") as f:
        f.write("# BioCore implementation resolution\n\n")
        f.write(f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n\n")
        f.write("## Ranked real code candidates\n\n")
        for c in candidates[:10]:
            f.write(f"- `{c['path']}` — hits={c['hit_count']} — SHA256 `{c['sha256']}`\n")
        f.write(f"\n## Top candidate\n\n`{top['path']}`\n\nSHA256: `{top['sha256']}`\n\n")
        for b in blocks:
            f.write(f"### `{b['name']}` lines {b['start_line']}-{b['end_line']}\n\n")
            f.write(f"Matched terms: {', '.join(b['matched_terms'])}\n\n")
            f.write("```python\n"+b["text"]+"\n```\n\n")

    inventory, modelish, evidence, status = summarize_b3bpfn()

    print("\nB3BPFN RELEASED ARTIFACT CANDIDATES")
    for i,row in enumerate(modelish[:30],1):
        if isinstance(row, dict):
            print(f"  {i:02d}. {row.get('relative_path','')}")
        else:
            print(f"  {i:02d}. {row}")

    print("\nB3BPFN KEY TEXT EVIDENCE")
    for row in evidence[:40]:
        print(f"  {row['relative_path']}:{row['line']} [{row['term']}] {row['text'][:180]}")

    b3_md = OUT/"B3BPFN_KEY_EVIDENCE_RESOLUTION.md"
    with b3_md.open("w") as f:
        f.write("# B3BPFN key evidence resolution\n\n")
        f.write(f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n\n")
        f.write("## Released model/preprocessing artifact candidates\n\n")
        for row in modelish:
            if isinstance(row, dict):
                f.write(f"- `{row.get('relative_path','')}` (suffix `{row.get('suffix','')}`, bytes {row.get('size_bytes','')}, SHA256 `{row.get('sha256','')}`)\n")
            else:
                f.write(f"- `{row}`\n")
        f.write("\n## Key textual evidence\n\n")
        for row in evidence:
            f.write(f"- `{row['relative_path']}:{row['line']}` **{row['term']}** — `{row['text']}`\n")
        f.write("\n## Current-environment visibility\n\n")
        f.write("These versions are NOT historical-version evidence.\n\n")
        for k,v in status.get("installed_package_versions_current_environment",{}).items():
            f.write(f"- {k}: `{v}`\n")

    resolution = {
        "version":"1.0",
        "timestamp_local":time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "biocore_top_real_candidate":top,
        "biocore_relevant_blocks":[
            {"name":b["name"],"start_line":b["start_line"],"end_line":b["end_line"],"matched_terms":b["matched_terms"]}
            for b in blocks
        ],
        "b3bpfn_modelish_artifact_count":len(modelish),
        "b3bpfn_key_evidence_count":len(evidence),
        "note":"Evidence resolution only; no model training and no protected-test modeling.",
    }
    json_path=OUT/"STAGE4A1_RESOLUTION.json"
    json_path.write_text(json.dumps(resolution,indent=2))

    hash_path=OUT/"STAGE4A1_RESOLUTION_SHA256.txt"
    with hash_path.open("w") as f:
        for p in [bio_md,b3_md,json_path]:
            f.write(f"{sha256_file(p)}  {p.name}\n")

    print("\nWROTE:")
    for p in [bio_md,b3_md,json_path,hash_path]:
        print(" ",p)
    print("\nSTAGE 4A.1 RESOLUTION AUDIT: PASS")

if __name__=="__main__":
    main()
