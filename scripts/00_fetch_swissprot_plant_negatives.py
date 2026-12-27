"""Fetch matched-species UniProtKB/Swiss-Prot reviewed clean plant non-allergen proteins
covering the exact Plantae genera represented in HESI COMPARE 2026.

Saves reproducible raw snapshot:
  - data/raw/swissprot_plant_negatives.fasta
  - data/raw/swissprot_plant_negatives_meta.csv
"""
from __future__ import annotations

import csv
import io
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMPARE_FASTA = ROOT / "data" / "raw" / "COMPARE-2026-FastA_Seq-01-27-2026.fasta"
PAC_FASTA = ROOT / "data" / "raw" / "plant_allergens_cleaned.fasta"
OUT_FASTA = ROOT / "data" / "raw" / "swissprot_plant_negatives.fasta"
OUT_META = ROOT / "data" / "raw" / "swissprot_plant_negatives_meta.csv"

VALID_AA = set("ARNDCQEGHILKMFPSTWYV")

EXTRA_PLANT_GENERA = {
    "prosopis", "hevea", "papaver", "vitis", "delonix", "macadamia", "zanthoxylum",
    "mangifera", "cucurbita", "linum", "phalaris", "pisum", "foeniculum", "syringa",
    "beta", "agrostis", "anthoxanthum", "schedonorus", "urochloa", "cocos", "buchanania",
    "acacia", "ananas", "manilkara", "gossypium", "cicer", "lycium", "triplochiton",
    "dioscorea", "zoysia", "selenicereus", "broussonetia", "aesculus",
}

HIDDEN_ALLERGEN_PAT = re.compile(
    r"allergen|lipid[\s\-]transfer|nsltp|\bltp\b|profilin|bet\s*v\s*1|pr[\-\s]?10|"
    r"pathogenesis[\-\s]related|2s\s+albumin|prolamin|gliadin|glutenin|hordein|secalin|zein|"
    r"cupin|vicilin|legumin|conglycinin|glycinin|arachin|conarachin|polcalcin|"
    r"thaumatin|expansin|hevein|oleosin|defensin|cyclophilin|pectate\s+lyase|"
    r"polygalacturonase|gibberellin[\-\s]regulated|snakin|seed\s+storage|"
    r"amylase[\s/\-]trypsin\s+inhibitor|trypsin\s+inhibitor|kunitz|latex|rubber\s+elongation|"
    r"pollen\s+coat|major\s+pollen|group\s+\d+\s+pollen",
    re.IGNORECASE,
)


def get_compare_plant_genera() -> tuple[list[tuple[str, int]], set[str]]:
    plant_genera = set(EXTRA_PLANT_GENERA)
    for b in PAC_FASTA.read_text(encoding="utf-8", errors="replace").strip().split(">")[1:]:
        m = re.search(r"\[([^\]]+)\]\s*$", b.splitlines()[0])
        if m:
            plant_genera.add(m.group(1).strip().split()[0].lower())

    genus_counts: Counter[str] = Counter()
    compare_seqs: set[str] = set()
    for b in COMPARE_FASTA.read_text(encoding="utf-8", errors="replace").strip().split(">")[1:]:
        lines = b.splitlines()
        hdr = lines[0].strip()
        seq = "".join(l.strip() for l in lines[1:]).upper().rstrip("*")
        compare_seqs.add(seq)
        m = re.search(r"\[([^\]]+)\]\s*$", hdr)
        if m:
            genus_raw = m.group(1).strip().split()[0]
            if genus_raw.lower() in plant_genera:
                genus_counts[genus_raw] += 1
    return genus_counts.most_common(), compare_seqs


def fetch_uniprot_batch(query: str, size: int = 500) -> list[dict[str, str]]:
    params = urllib.parse.urlencode({
        "query": query,
        "format": "tsv",
        "fields": "accession,organism_name,protein_name,protein_families,length,sequence",
        "size": str(size),
    })
    url = f"https://rest.uniprot.org/uniprotkb/search?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "UET-Bioinformatics-PlantAllergen/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    return list(reader)


def main() -> None:
    genera_ranked, compare_seqs = get_compare_plant_genera()
    print(f"Found {len(genera_ranked)} Plantae genera in COMPARE-2026.")

    collected: dict[str, dict[str, str]] = {}
    screened_out = 0
    invalid_seq = 0
    overlap_compare = 0

    def process_rows(rows: list[dict[str, str]], per_genus_cap: int = 25) -> int:
        nonlocal screened_out, invalid_seq, overlap_compare
        added = 0
        genus_seen: Counter[str] = Counter()
        for r in collected.values():
            genus_seen[r["organism"].split()[0].lower()] += 1

        for row in rows:
            acc = (row.get("Entry") or "").strip()
            org = (row.get("Organism") or "").strip()
            pname = (row.get("Protein names") or "").strip()
            pfam = (row.get("Protein families") or "").strip()
            seq = (row.get("Sequence") or "").strip().upper().rstrip("*")
            if not acc or acc in collected:
                continue
            genus = org.split()[0].lower() if org else "unknown"
            if genus_seen[genus] >= per_genus_cap:
                continue
            if len(seq) < 50 or len(seq) > 1500 or not set(seq).issubset(VALID_AA):
                invalid_seq += 1
                continue
            if seq in compare_seqs:
                overlap_compare += 1
                continue
            if HIDDEN_ALLERGEN_PAT.search(f"{pname} {pfam}"):
                screened_out += 1
                continue
            collected[acc] = {
                "accession": acc,
                "organism": org,
                "genus": genus,
                "protein_name": pname,
                "protein_families": pfam,
                "length": str(len(seq)),
                "sequence": seq,
            }
            genus_seen[genus] += 1
            added += 1
        return added

    # Pass 1: Query COMPARE-2026 plant genera across full range (50..1500 aa)
    base_filter = "reviewed:true AND taxonomy_id:33090 AND NOT keyword:KW-0020 AND NOT cc_allergen:* AND fragment:false AND length:[50 TO 1500]"
    all_genera_names = [g for g, _ in genera_ranked]
    batch_size = 8
    for i in range(0, len(all_genera_names), batch_size):
        batch = all_genera_names[i : i + batch_size]
        org_clause = " OR ".join(f'organism_name:"{g}"' for g in batch)
        q = f"({base_filter}) AND ({org_clause})"
        try:
            rows = fetch_uniprot_batch(q, size=500)
            added = process_rows(rows, per_genus_cap=30)
            print(f"Pass1 Batch {i//batch_size + 1:2d} ({batch[0]}..{batch[-1]}): fetched {len(rows):3d} -> kept +{added:3d} (total={len(collected)})")
        except Exception as exc:
            print(f"Pass1 Batch {i//batch_size + 1:2d} warning: {exc}")
        time.sleep(0.20)

    # Pass 2: Targeted length-matched pass (50..320 aa) on COMPARE-2026 plant genera
    # to prevent length confounding bias vs plant allergens (median ~160 aa, IQR 132-303)
    short_filter = "reviewed:true AND taxonomy_id:33090 AND NOT keyword:KW-0020 AND NOT cc_allergen:* AND fragment:false AND length:[50 TO 320]"
    for i in range(0, len(all_genera_names), batch_size):
        batch = all_genera_names[i : i + batch_size]
        org_clause = " OR ".join(f'organism_name:"{g}"' for g in batch)
        q = f"({short_filter}) AND ({org_clause})"
        try:
            rows = fetch_uniprot_batch(q, size=500)
            added = process_rows(rows, per_genus_cap=65)
            print(f"Pass2 (50-320aa) Batch {i//batch_size + 1:2d}: fetched {len(rows):3d} -> kept +{added:3d} (total={len(collected)})")
        except Exception as exc:
            print(f"Pass2 Batch {i//batch_size + 1:2d} warning: {exc}")
        time.sleep(0.20)

    # Pass 3: Additional reviewed Viridiplantae 50..260 aa proteins if needed for tight length matching
    short_pool = [r for r in collected.values() if 50 <= int(r["length"]) <= 260]
    print(f"After Pass 2: {len(short_pool)} reviewed plant negatives in [50..260 aa] range.")
    if len(short_pool) < 900:
        for lo, hi in [(50, 140), (141, 200), (201, 280)]:
            q = f"reviewed:true AND taxonomy_id:33090 AND NOT keyword:KW-0020 AND NOT cc_allergen:* AND fragment:false AND length:[{lo} TO {hi}]"
            try:
                rows = fetch_uniprot_batch(q, size=500)
                added = process_rows(rows, per_genus_cap=90)
                print(f"Pass3 ({lo}-{hi}aa Viridiplantae): fetched {len(rows):3d} -> kept +{added:3d} (total={len(collected)})")
            except Exception as exc:
                print(f"Pass3 ({lo}-{hi}aa) warning: {exc}")
            time.sleep(0.20)

    # Save FASTA + CSV metadata
    with OUT_FASTA.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in collected.values():
            clean_name = rec["protein_name"].split("(")[0].strip()[:80]
            fh.write(f">{rec['accession']} {clean_name} [{rec['organism']}]\n")
            seq = rec["sequence"]
            for j in range(0, len(seq), 60):
                fh.write(seq[j : j + 60] + "\n")

    with OUT_META.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["accession", "organism", "genus", "protein_name", "protein_families", "length"],
        )
        writer.writeheader()
        for rec in collected.values():
            writer.writerow({k: rec[k] for k in writer.fieldnames})

    unique_genera = len({r["genus"] for r in collected.values()})
    unique_species = len({r["organism"] for r in collected.values()})
    print(f"\nDONE! Saved {len(collected)} clean Swiss-Prot reviewed Viridiplantae negatives")
    print(f"  Unique genera: {unique_genera} | Unique species: {unique_species}")
    print(f"  Screened out hidden allergen families: {screened_out} | Invalid AA/len: {invalid_seq} | Exact overlap COMPARE: {overlap_compare}")
    print(f"  FASTA -> {OUT_FASTA}")
    print(f"  META  -> {OUT_META}")


if __name__ == "__main__":
    main()
