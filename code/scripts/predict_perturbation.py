"""Run arbitrary perturbations through CellGemma without fine-tuning.

One CSV in, one folder of predictions per perturbation out. Supports the five
perturbation families the model was trained on, plus a vehicle control:

    drug        small molecule   -> Drug name / SMILES / Concentration / description
    kd          CRISPRi / shRNA  -> Gene knockdown: GENE (+ STRING neighbours)
    oe          CRISPRa / OE     -> Gene activation: GENE
    cytokine    ligand stimulus  -> Cytokine stimulation: GENE
    combo       two genes        -> Gene activation: A, B   (Norman-style pairs)
    vehicle     no perturbation  -> "Vehicle control" (sanity baseline)

Example
-------
    python code/scripts/predict_perturbation.py \
        --control-tsv data/samples/k562_source_top1000.tsv \
        --decoder model/decoders/tahoe \
        --csv perturbations.csv --samples 3 --out projects/drug-response/runs/demo

CSV columns (header required, empty cells allowed):
    name,type,gene,drug,smiles,concentration,description,kg,cell_name,cell_line_description,kind
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cellgemma_qa import prompt as prompt_mod  # noqa: E402
from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.output_qa import (  # noqa: E402
    effective_length,
    parse_gene_list,
    repetition_rate,
)

import infer  # noqa: E402

MODES = {
    "drug": ("small molecule", "Drug name / SMILES / Concentration / description", "tahoe, sciplex, l1000, emeraldbay"),
    "kd": ("gene knockdown", "Gene knockdown: GENE + STRING sentences", "k562, norman, nadig, jurkat"),
    "oe": ("gene activation", "Gene activation: GENE + STRING sentences", "norman, tahoe"),
    "cytokine": ("cytokine stimulation", "Cytokine stimulation: GENE", "parse, dong"),
    "combo": ("two-gene combination", "Gene activation: A, B", "norman, tahoe"),
    "vehicle": ("no perturbation", "Vehicle control (sanity check)", "any"),
}
DEFAULT_KIND = {"kd": "Gene knockdown", "oe": "Gene activation", "combo": "Gene activation", "cytokine": "Cytokine stimulation"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_control(path: str) -> tuple[list[str], np.ndarray]:
    genes, values = [], []
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip().lstrip("\ufeff")
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", "\t").split("\t")
            if len(parts) < 2:
                continue
            try:
                val = float(parts[1])
            except ValueError:
                continue
            genes.append(parts[0].upper())
            values.append(val)
    return genes, np.asarray(values, dtype=np.float32)


def read_prior(path: str) -> dict[str, float]:
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return {str(k).upper(): float(v) for k, v in raw.items()}


def slug(row: dict[str, str], idx: int) -> str:
    base = (row.get("name") or row.get("drug") or row.get("gene") or f"pert{idx}").strip()
    keep = [c if (c.isalnum() or c in "-_.") else "_" for c in base]
    return "".join(keep)[:60] or f"pert{idx}"


def perturbation_text(row: dict[str, str], kind: str) -> str:
    ptype = row["type"].strip().lower()
    gene = (row.get("gene") or "").strip()
    kg = (row.get("kg") or "").replace("|", "\n").strip()
    desc = (row.get("description") or "").strip()
    cell = (row.get("cell_name") or "").strip()
    cell_desc = (row.get("cell_line_description") or "").strip()

    if ptype == "drug":
        return prompt_mod.build_drug_text(
            name=row.get("drug", "").strip(),
            smiles=(row.get("smiles") or "").strip(),
            concentration=(row.get("concentration") or "").strip(),
            description=desc, cell_name=cell, cell_line_description=cell_desc,
        )
    if ptype in ("kd", "oe", "cytokine"):
        return prompt_mod.build_gene_text(
            kind, gene, kg, description=desc, cell_name=cell,
            cell_line_description=cell_desc, strict=False,
        )
    if ptype == "combo":
        genes = [g.strip() for g in gene.replace(";", ",").split(",") if g.strip()]
        return prompt_mod.build_combo_text(
            kind, genes, kg, description=desc, cell_name=cell,
            cell_line_description=cell_desc, strict=False,
        )
    if ptype == "vehicle":
        return "Vehicle control: no perturbation"
    raise ValueError(f"unknown type {ptype!r}; choose from {list(MODES)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--control-tsv", help="gene<tab>mean expression (log1p)")
    ap.add_argument("--decoder", help="model/decoders/<dataset>")
    ap.add_argument("--csv", help="perturbation table (see module docstring)")
    ap.add_argument("--model", default="model/weights")
    ap.add_argument("--regime", default="cellline", choices=["cellline", "global", "unconditioned", "perturbation"])
    ap.add_argument("--prior-json", default="", help="defaults to <decoder>/mean_delta_global.json")
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--k-source", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--alpha", type=float, default=None, help="override calibration.json amplitude")
    ap.add_argument("--sign-clamp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="output directory")
    ap.add_argument("--dry-run", action="store_true", help="build prompts only")
    ap.add_argument("--catalog", action="store_true", help="print supported perturbation modes and exit")
    args = ap.parse_args()

    if args.catalog:
        print(f"{'type':10s} {'family':22s} {'prompt block':46s} decoders")
        for k, (fam, blk, dec) in MODES.items():
            print(f"{k:10s} {fam:22s} {blk:46s} {dec}")
        return 0

    for req in ("control_tsv", "decoder", "csv", "out"):
        if not getattr(args, req):
            raise SystemExit(f"--{req.replace('_', '-')} is required")

    os.makedirs(args.out, exist_ok=True)
    genes, expr = read_control(args.control_tsv)
    order = np.argsort(-expr)
    genes = [genes[i] for i in order]
    expr = expr[order]
    index = {g: i for i, g in enumerate(genes)}
    log(f"control: {len(genes)} genes, top-5 {', '.join(genes[:5])}")

    prior_path = args.prior_json or os.path.join(args.decoder, "mean_delta_global.json")
    prior_map = read_prior(prior_path)
    prior = np.asarray([prior_map.get(g, 0.0) for g in genes], dtype=np.float32)
    log(f"prior: {np.count_nonzero(prior)}/{len(genes)} genes covered ({prior_path})")

    rows: list[dict[str, str]] = []
    with open(args.csv, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            if not row.get("type"):
                continue
            row["type"] = row["type"].lower()
            rows.append(row)
    if not rows:
        raise SystemExit("empty perturbation table")
    log(f"{len(rows)} perturbations")

    texts, names = [], []
    for i, row in enumerate(rows):
        kind = row.get("kind") or DEFAULT_KIND.get(row["type"], "Gene activation")
        texts.append(prompt_mod.build_prompt(
            perturbation_text(row, kind), genes, expr,
            prior_expr=prior if args.regime in ("cellline", "global", "perturbation") else None,
            regime=args.regime, k_source=args.k_source,
        ))
        names.append(slug(row, i))
    log(f"prompts built: {len(texts)}, mean {int(np.mean([len(t) for t in texts]))} chars")

    if args.dry_run:
        for n, t in zip(names, texts):
            os.makedirs(os.path.join(args.out, n), exist_ok=True)
            open(os.path.join(args.out, n, "prompt.txt"), "w", encoding="utf-8").write(t)
        print(texts[0][:800])
        return 0

    decoder = Decoder.from_dir(args.decoder)
    calib = {"alpha": 1.0, "sign_clamp": False}
    calib_path = os.path.join(args.decoder, "calibration.json")
    if os.path.isfile(calib_path):
        with open(calib_path, encoding="utf-8") as fh:
            calib.update(json.load(fh))
    alpha = args.alpha if args.alpha is not None else float(calib.get("alpha", 1.0))
    clamp = bool(args.sign_clamp or calib.get("sign_clamp", False))
    log(f"decoder {os.path.basename(args.decoder.rstrip('/'))}: alpha={alpha} sign_clamp={clamp}")

    tok, model = infer.load_model(args.model, "auto")
    flat = infer.generate_batch(tok, model, texts, args.samples, args.max_new_tokens, args.seed)
    if isinstance(flat, str):                      # 单条 prompt 时返回字符串
        flat = [flat]
    n = args.samples
    if len(flat) != len(texts) * n:
        raise SystemExit(f"unexpected generation count {len(flat)} != {len(texts)}x{n}")

    summary = []
    for k, (name, row) in enumerate(zip(names, rows)):
        out_list = flat[k * n:(k + 1) * n]
        folder = os.path.join(args.out, name)
        os.makedirs(folder, exist_ok=True)
        open(os.path.join(folder, "prompt.txt"), "w", encoding="utf-8").write(texts[k])
        deltas, qc = [], []
        for i, out in enumerate(out_list):
            open(os.path.join(folder, f"gen_{i}.txt"), "w", encoding="utf-8").write(out)
            items, invalid = parse_gene_list(out)
            if not items:
                qc.append(dict(sample=i, n_listed=0, note="no parseable list"))
                continue
            res = decoder.reconstruct(items, index, x_base=prior, task_index=args.task_index,
                                      rank_scope="sign", sign_clamp=clamp)
            deltas.append(np.asarray(res["delta"], dtype=np.float32))
            qc.append(dict(sample=i, n_listed=len(items), n_unique=effective_length(items),
                           repetition=round(repetition_rate(items), 4), invalid=len(invalid),
                           truncated=len(out.split()) >= args.max_new_tokens * 0.98))
        if not deltas:
            log(f"  {name}: no parseable output, skipped")
            summary.append(dict(name=name, type=row["type"], n_listed=0, note="no output"))
            continue
        delta = np.mean(deltas, axis=0) * alpha
        y = np.clip(prior + delta, 0, None)
        top_up, top_down = np.argsort(-y)[:50], np.argsort(y)[:50]
        with open(os.path.join(folder, "predicted.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["gene", "control", "prior_delta", "model_delta", "predicted"])
            for i in np.argsort(-np.abs(delta))[:5000]:
                w.writerow([genes[i], f"{expr[i]:.5f}", f"{prior[i]:.5f}", f"{delta[i]:.5f}", f"{y[i]:.5f}"])
        for fname, idx in (("top_up.csv", top_up), ("top_down.csv", top_down)):
            with open(os.path.join(folder, fname), "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["gene", "control", "prior_delta", "model_delta", "predicted"])
                for i in idx:
                    w.writerow([genes[i], f"{expr[i]:.5f}", f"{prior[i]:.5f}", f"{delta[i]:.5f}", f"{y[i]:.5f}"])
        json.dump(dict(name=name, type=row["type"], kind=row.get("kind", ""), regime=args.regime,
                       decoder=os.path.basename(args.decoder.rstrip("/")), alpha=alpha,
                       sign_clamp=clamp, samples=len(deltas), qc=qc),
                  open(os.path.join(folder, "qc.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        n_list = int(np.median([q["n_listed"] for q in qc]))
        summary.append(dict(name=name, type=row["type"], n_listed=n_list,
                            uniq=round(float(np.median([q.get("n_unique", 0) for q in qc])), 1),
                            repetition=round(float(np.median([q.get("repetition", 0) for q in qc])), 4),
                            truncated=int(sum(bool(q.get("truncated")) for q in qc)),
                            delta_std=round(float(delta.std()), 4),
                            n_changed=int(np.count_nonzero(delta))))
        log(f"  {name}: listed={n_list} changed={int(np.count_nonzero(delta))} std={delta.std():.4f} "
            f"top+ {', '.join(genes[i] for i in top_up[:5])}")

    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(json.dumps(dict(out=args.out, n=len(summary), alpha=alpha, sign_clamp=clamp,
                          decoder=os.path.basename(args.decoder.rstrip("/"))), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


