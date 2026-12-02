PY ?= python
W  ?= /work/weights
R  ?= runs
DATA ?= data/curated/norman_sub.npz
DECODER ?= $(W)/decoders/norman
TS := $(shell date +%Y%m%d-%H%M)

.PHONY: help test lint weights smoke bench prereg-hash prepare replicate figs clean

help:
	@echo "make test        纯 numpy 自检（不需要 GPU/权重）"
	@echo "make weights     下载 google/cellgemma-e4b（14.53 GB，走 hf-mirror）"
	@echo "make smoke       单细胞冒烟（需要 GPU + 权重）"
	@echo "make bench       吞吐矩阵（需要 GPU + 权重）"
	@echo "make prepare     把 h5ad 抽成复现用 npz（DATA 见 Makefile 顶部）"
	@echo "make replicate   跑一个 setting 的 NR（需要 GPU + 权重 + 数据）"
	@echo "make figs        从 runs/ 里的结果出图"
	@echo "make prereg-hash 记录 PREREGISTRATION.md 与 prompt/decoder 的 sha256"

test:
	$(PY) -m cellgemma_qa.selftest
	$(PY) -m cellgemma_qa.decoder
	$(PY) -m cellgemma_qa.prompt
	$(PY) code/tests/test_decoder_semantics.py
	$(PY) code/tests/test_replication.py

prereg-hash:
	@mkdir -p $(R)/$(TS)
	@sha256sum PREREGISTRATION.md configs/datasets.json \
		code/cellgemma_qa/prompt.py code/cellgemma_qa/decoder.py \
		| tee $(R)/$(TS)/prereg.sha256

weights:
	$(PY) code/scripts/fetch_weights.py list
	$(PY) code/scripts/fetch_weights.py download --include "*.safetensors" --include "*.json"
	$(PY) code/scripts/fetch_weights.py verify

prepare:
	$(PY) code/scripts/prepare_dataset.py --h5ad $(H5AD) --labels $(LABELS) \
		--max-control 500 --max-per-label 200 --out $(DATA)

replicate:
	$(PY) code/scripts/replicate.py --data $(DATA) --labels $(LABELS) \
		--model $(W) --decoder $(DECODER) --kind "$(KIND)" \
		--samples 3 --max-new-tokens 2048 --save-vectors --out $(R)/$(TS)-g3

figs:
	$(PY) code/figures/make_figures.py fig2 --runs "$(R)/*/settings.jsonl" --out figures
	$(PY) code/figures/make_figures.py contract --out figures

smoke:
	$(PY) code/scripts/infer.py --model $(W) --decoder $(W)/decoders/k562 \
		--genes-file data/samples/k562_source_top1000.tsv --gene BCL2L11 \
		--cell-name K562 --out $(R)/smoke

bench:
	$(PY) code/scripts/bench.py --model $(W) --samples 4

clean:
	rm -rf $(R)/smoke $(R)/bench && find . -name __pycache__ -type d -exec rm -rf {} +
