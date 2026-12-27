"""Step 01a: Export clean 100% FASTA candidate pool (HESI COMPARE 2026 Plants +
UniProtKB/Swiss-Prot Reviewed Plant Negatives) with CD-HIT-safe short IDs (POS_0001.., NEG_0001..)
for exact CD-HIT 95% clustering (deduplication + cross-label conflict removal).

Outputs:
  - data/processed/step1_candidates_for_cdhit95.fasta
  - data/processed/step1_candidates_meta.csv
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COMPARE_FASTA = ROOT / "data" / "raw" / "COMPARE-2026-FastA_Seq-01-27-2026.fasta"
PAC_FASTA = ROOT / "data" / "raw" / "plant_allergens_cleaned.fasta"
SWISSPROT_FASTA = ROOT / "data" / "raw" / "swissprot_plant_negatives.fasta"
SWISSPROT_META = ROOT / "data" / "raw" / "swissprot_plant_negatives_meta.csv"

OUT_FASTA = ROOT / "data" / "processed" / "step1_candidates_for_cdhit95.fasta"
OUT_META = ROOT / "data" / "processed" / "step1_candidates_meta.csv"

VALID_AA = set("ARNDCQEGHILKMFPSTWYV")
IUIS_RE = re.compile(r"\b([A-Z][a-z]{2}\s+[a-z]{1,2}\s+\d+)\b")

EXTRA_PLANT_GENERA = {
    "prosopis", "hevea", "papaver", "vitis", "delonix", "macadamia", "zanthoxylum",
    "mangifera", "cucurbita", "linum", "phalaris", "pisum", "foeniculum", "syringa",
    "beta", "agrostis", "anthoxanthum", "schedonorus", "urochloa", "cocos", "buchanania",
    "acacia", "ananas", "manilkara", "gossypium", "cicer", "lycium", "triplochiton",
    "dioscorea", "zoysia", "selenicereus", "broussonetia", "aesculus",
}


def infer_allergen_family(desc: str) -> str:
    d = desc.lower()
    if any(k in d for k in ["lipid transfer", "ltp", "2s albumin", "prolamin", "gliadin", "glutenin", "hordein", "secalin", "zein", "amylase/trypsin", "trypsin inhibitor", "alpha-amylase inhibitor", "conglutin", "ara h 2", "ara h 6"]):
        return "Prolamin"
    if any(k in d for k in ["cupin", "vicilin", "legumin", "7s globulin", "11s globulin", "conglycinin", "glycinin", "seed storage", "ara h 1", "ara h 3"]):
        return "Cupin"
    if any(k in d for k in ["bet v 1", "pr-10", "pathogenesis", "mal d 1", "cor a 1", "pru p 1", "gly m 4", "api g 1", "dau c 1"]):
        return "PR-10 (Bet v 1)"
    if "profilin" in d:
        return "Profilin"
    if any(k in d for k in ["polcalcin", "calcium-binding", "ef-hand"]):
        return "Polcalcin (EF-hand)"
    if any(k in d for k in ["expansin", "group 1", "group 2", "group 5", "phl p 1", "phl p 5", "lol p 1"]):
        return "Pollen Expansin/Grass"
    if any(k in d for k in ["thaumatin", "pr-5", "chitinase", "hevein", "oleosin", "defensin", "gibberellin", "pectate lyase", "polygalacturonase", "cyclophilin"]):
        return "Defense/PR-Other"
    return "Enzyme/Other"


def canonical_species(org: str) -> str:
    # Normalize e.g. "Oryza sativa subsp. japonica (Rice)" -> "Oryza sativa"
    clean = re.sub(r"\s*\([^)]*\)", "", org).strip()
    parts = clean.split()
    if len(parts) >= 2:
        if parts[1].lower() in {"x", "×"} and len(parts) >= 3:
            return f"{parts[0]} {parts[2]}"
        return f"{parts[0]} {parts[1]}"
    return clean or "unknown"


def main() -> None:
    plant_genera = set(EXTRA_PLANT_GENERA)
    for b in PAC_FASTA.read_text(encoding="utf-8", errors="replace").strip().split(">")[1:]:
        m = re.search(r"\[([^\]]+)\]\s*$", b.splitlines()[0])
        if m:
            plant_genera.add(m.group(1).strip().split()[0].lower())

    rows: list[dict[str, str]] = []
    seen_pos_seqs: set[str] = set()
    pos_idx = 0

    # 1. Positives: 100% HESI COMPARE 2026 Plantae (>=50 aa, standard 20 AA, exact dedup)
    for b in COMPARE_FASTA.read_text(encoding="utf-8", errors="replace").strip().split(">")[1:]:
        lines = b.splitlines()
        hdr = lines[0].strip()
        seq = "".join(l.strip() for l in lines[1:]).upper().rstrip("*")
        m = re.search(r"\[([^\]]+)\]\s*$", hdr)
        org = m.group(1).strip() if m else "unknown"
        genus = org.split()[0].lower()
        if genus not in plant_genera:
            continue
        if len(seq) < 50 or len(seq) > 2500 or not set(seq).issubset(VALID_AA):
            continue
        if seq in seen_pos_seqs:
            continue
        seen_pos_seqs.add(seq)
        pos_idx += 1
        acc = hdr.split()[0]
        iuis_m = IUIS_RE.search(hdr)
        rows.append({
            "cdhit_id": f"POS_{pos_idx:04d}",
            "orig_id": acc,
            "label": "1",
            "source": "COMPARE_2026",
            "species": canonical_species(org),
            "genus": genus,
            "allergen_family": infer_allergen_family(hdr),
            "iuis_name": iuis_m.group(1) if iuis_m else "",
            "length": str(len(seq)),
            "description": hdr[:180],
            "sequence": seq,
        })

    # 2. Negatives: 100% UniProtKB/Swiss-Prot reviewed Viridiplantae
    sp_meta = {}
    with SWISSPROT_META.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            sp_meta[r["accession"]] = r

    seen_neg_seqs: set[str] = set()
    neg_idx = 0
    for b in SWISSPROT_FASTA.read_text(encoding="utf-8", errors="replace").strip().split(">")[1:]:
        lines = b.splitlines()
        hdr = lines[0].strip()
        acc = hdr.split()[0]
        seq = "".join(l.strip() for l in lines[1:]).upper().rstrip("*")
        if len(seq) < 50 or len(seq) > 1500 or not set(seq).issubset(VALID_AA):
            continue
        if seq in seen_pos_seqs or seq in seen_neg_seqs:
            continue
        seen_neg_seqs.add(seq)
        neg_idx += 1
        meta = sp_meta.get(acc, {})
        org = meta.get("organism", "unknown")
        genus = meta.get("genus", org.split()[0].lower() if org else "unknown")
        rows.append({
            "cdhit_id": f"NEG_{neg_idx:04d}",
            "orig_id": acc,
            "label": "0",
            "source": "SwissProt_Reviewed",
            "species": canonical_species(org),
            "genus": genus,
            "allergen_family": "Non-Allergen",
            "iuis_name": "",
            "length": str(len(seq)),
            "description": meta.get("protein_name", hdr)[:180],
            "sequence": seq,
        })

    # Write combined candidate FASTA (clean short IDs <= 8 chars so CD-HIT never truncates!)
    OUT_FASTA.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FASTA.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(f">{r['cdhit_id']}\n")
            seq = r["sequence"]
            for i in range(0, len(seq), 60):
                fh.write(seq[i : i + 60] + "\n")

    with OUT_META.open("w", encoding="utf-8", newline="") as fh:
        fields = ["cdhit_id", "orig_id", "label", "source", "species", "genus", "allergen_family", "iuis_name", "length", "description"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})

    pos_lens = [int(r["length"]) for r in rows if r["label"] == "1"]
    neg_lens = [int(r["length"]) for r in rows if r["label"] == "0"]
    print(f"Exported {len(rows)} candidate sequences -> {OUT_FASTA}")
    print(f"  Positives (COMPARE-2026 Plantae): {len(pos_lens)} | median len={np.median(pos_lens):.0f} aa (IQR {np.percentile(pos_lens,25):.0f}-{np.percentile(pos_lens,75):.0f})")
    print(f"  Negatives (Swiss-Prot Plantae):   {len(neg_lens)} | median len={np.median(neg_lens):.0f} aa (IQR {np.percentile(neg_lens,25):.0f}-{np.percentile(neg_lens,75):.0f})")
    print(f"  Positive species: {len({r['species'] for r in rows if r['label']=='1'})} | Negative species: {len({r['species'] for r in rows if r['label']=='0'})}")
    print("  Positive allergen family breakdown:")
    from collections import Counter
    for fam, cnt in Counter(r["allergen_family"] for r in rows if r["label"] == "1").most_common():
        print(f"    - {fam:24s}: {cnt}")


if __name__ == "__main__":
    main()
