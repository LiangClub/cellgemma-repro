PY ?= python
W  ?= /work/weights
R  ?= runs

.PHONY: help test lint weights smoke bench clean

help:
	@echo "make test      纯 numpy 自检（不需要 GPU/权重）"
	@echo "make weights   下载 google/cellgemma-e4b（14.53 GB，走 hf-mirror）"
	@echo "make smoke     单细胞冒烟（需要 GPU + 权重）"
	@echo "make bench     吞吐矩阵（需要 GPU + 权重）"

test:
	$(PY) -m cellgemma_qa.selftest
	$(PY) -m cellgemma_qa.decoder
	$(PY) -m cellgemma_qa.prompt
	$(PY) code/tests/test_decoder_semantics.py

weights:
	$(PY) code/scripts/fetch_weights.py list
	$(PY) code/scripts/fetch_weights.py download --include "*.safetensors" --include "*.json"
	$(PY) code/scripts/fetch_weights.py verify

smoke:
	$(PY) code/scripts/infer.py --model $(W) --decoder $(W)/decoders/k562 \
		--genes-file data/samples/k562_source_top1000.tsv --gene BCL2L11 \
		--cell-name K562 --out $(R)/smoke

bench:
	$(PY) code/scripts/bench.py --model $(W) --samples 4

clean:
	rm -rf $(R)/smoke $(R)/bench && find . -name __pycache__ -type d -exec rm -rf {} +
