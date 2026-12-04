"""Drug-response prediction driver (CellGemma + dataset decoder).

Given a control expression profile, a drug description and a cell line, build the
paper-format prompt, sample the model, decode the signed gene list with the
dataset decoder and write the predicted expression plus the top up/down genes.

Everything is plain files so the same command works on the 3090 box:

    python code/scripts/predict_drug.py \
        --control-tsv data/samples/A549_control.tsv \
        --decoder model/decoders/sciplex \
        --drug-name "Dexamethasone" --smiles "CC1(C)C2CCC1(CS(O)(=O)=O)C(=O)C2" \
        --concentration "1 uM" --drug-description "synthetic glucocorticoid" \
        --cell-name A549 --cell-line-description "A549 is a lung adenocarcinoma line." \
        --samples 5 --out runs/20261203-drug-demo

`--control-tsv` is two columns (gene, mean expression on the log1p scale) covering
the full gene space used by the decoder; genes are sorted by expression to build
the top-1000 cell sentence.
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
    gene_validity,
    parse_gene_list,
    repetition_rate,
)

import infer  # noqa: E402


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
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return {str(k).upper(): float(v) for k, v in raw.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--control-tsv", required=True, help="gene<tab>mean expression (log1p)")
    ap.add_argument("--decoder", required=True, help="model/decoders/<dataset>")
    ap.add_argument("--model", default="model/weights")
    ap.add_argument("--drug-name", required=True)
    ap.add_argument("--smiles", default="")
    ap.add_argument("--concentration", default="", help="e.g. '1 uM' - unit is required by the paper")
    ap.add_argument("--drug-description", default="")
    ap.add_argument("--cell-name", default="")
    ap.add_argument("--cell-line-description", default="")
    ap.add_argument("--regime", default="cellline", choices=["cellline", "global", "unconditioned", "perturbation"])
    ap.add_argument("--prior-json", default="", help="defaults to <decoder>/mean_delta_global.json")
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--k-source", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--alpha", type=float, default=None, help="覆盖 calibration.json 的幅度系数")
    ap.add_argument("--sign-clamp", action="store_true", help="强制 δ 符号与生成列表一致")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="build the prompt only, no model load")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    genes, expr = read_control(args.control_tsv)
    order = np.argsort(-expr)
    genes = [genes[i] for i in order]
    expr = expr[order]
    index = {g: i for i, g in enumerate(genes)}
    log(f"control: {len(genes)} genes, top-10 {', '.join(genes[:10])}")

    prior_path = args.prior_json or os.path.join(args.decoder, "mean_delta_global.json")
    prior_map = read_prior(prior_path) if os.path.exists(prior_path) else {}
    prior = np.asarray([prior_map.get(g, 0.0) for g in genes], dtype=np.float32)
    log(f"prior: {np.count_nonzero(prior)} / {len(genes)} genes have a mean delta")

    pert = prompt_mod.build_drug_text(
        name=args.drug_name,
        smiles=args.smiles,
        concentration=args.concentration,
        description=args.drug_description,
        cell_name=args.cell_name,
        cell_line_description=args.cell_line_description,
    )
    text = prompt_mod.build_prompt(
        pert,
        genes,
        expr,
        prior_expr=prior if args.regime in ("cellline", "global", "perturbation") else None,
        regime=args.regime,
        k_source=args.k_source,
    )
    open(os.path.join(args.out, "prompt.txt"), "w", encoding="utf-8").write(text)
    log(f"prompt: {len(text)} chars")

    if args.dry_run:
        print(text[:1200])
        return 0

    decoder = Decoder.from_dir(args.decoder)
    calib = {"alpha": 1.0, "sign_clamp": False}
    calib_path = os.path.join(args.decoder, "calibration.json")
    if os.path.isfile(calib_path):
        with open(calib_path, encoding="utf-8") as fh:
            calib.update(json.load(fh))
    tok, model = infer.load_model(args.model, "auto")
    outs = infer.generate(tok, model, text, args.samples, args.max_new_tokens, args.seed)

    deltas, qc = [], []
    for i, out in enumerate(outs):
        open(os.path.join(args.out, f"gen_{i}.txt"), "w", encoding="utf-8").write(out)
        items, invalid = parse_gene_list(out)
        if not items:
            continue
        res = decoder.reconstruct(items, index, x_base=prior, task_index=args.task_index, rank_scope="sign")
        deltas.append(np.asarray(res["delta"], dtype=np.float32))
        qc.append(dict(sample=i, n_listed=len(items), n_unique=effective_length(items),
                       repetition=repetition_rate(items), invalid=len(invalid),
                       truncated=len(out.split()) >= args.max_new_tokens * 0.98))
    if not deltas:
        raise SystemExit("no parseable gene list in any sample")
    delta = np.mean(deltas, axis=0)
    y = np.clip(prior + delta, 0, None)

    top_up = np.argsort(-y)[:50]
    top_down = np.argsort(y)[:50]
    with open(os.path.join(args.out, "predicted.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["gene", "control", "prior_delta", "model_delta", "predicted"])
        for i in np.argsort(-np.abs(delta))[:5000]:
            w.writerow([genes[i], f"{expr[i]:.5f}", f"{prior[i]:.5f}", f"{delta[i]:.5f}", f"{y[i]:.5f}"])
    for name, idx in (("top_up.csv", top_up), ("top_down.csv", top_down)):
        with open(os.path.join(args.out, name), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["gene", "control", "prior_delta", "model_delta", "predicted"])
            for i in idx:
                w.writerow([genes[i], f"{expr[i]:.5f}", f"{prior[i]:.5f}", f"{delta[i]:.5f}", f"{y[i]:.5f}"])

    summary = dict(
        drug=args.drug_name, concentration=args.concentration, cell_name=args.cell_name,
        decoder=os.path.basename(args.decoder.rstrip("/")), regime=args.regime,
        task_index=args.task_index, samples=len(deltas), n_genes=len(genes),
        n_changed=int(np.count_nonzero(delta)), delta_std=float(delta.std()),
        qc=qc,
        input_files=dict(control=args.control_tsv, decoder=args.decoder, prior=prior_path),
    )
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "qc"}, ensure_ascii=False, indent=2))
    print("top up:", ", ".join(genes[i] for i in top_up[:10]))
    print("top down:", ", ".join(genes[i] for i in top_down[:10]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


