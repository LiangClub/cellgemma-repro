# CellGemma 研发环境
# 所有命令都在 00.cellgemma 目录下执行： make <target>（目录契约见 STRUCTURE.md）
SHELL := /bin/bash
ROOT  := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
TAG   ?= cellgemma:dev
NAME  ?= cellgemma
TS    ?= $(shell date +%Y%m%d-%H%M)
PY    ?= python
W     ?= /work/model/weights
PROJ  ?= reproduction
RUN   ?= projects/$(PROJ)/runs/$(TS)
PB    ?= data/curated/norman_sub.npz
DEC   ?= /work/model/decoders/k562
CTRL  ?= data/samples/k562_source_top1000.tsv

.PHONY: help build shell test test-all test-semantics smoke doctor weights tree structure \
        new-run pb gen train-decoder eval-decoder predict-drug archive-logs down

help:
	@echo "环境      build | shell | doctor | weights | down"
	@echo "测试      test | test-semantics | test-all | smoke"
	@echo "微调      pb(H5AD=,PB=)  gen(PB=,N=)  train-decoder(PB=,RUN=,DEC=)  eval-decoder(RUN=,DEC=)"
	@echo "预测      predict-drug(CTRL=,DEC=,DRUG=,CONC=,CELL=,DESC=)"
	@echo "维护      structure | tree | new-run(NAME=,PROJ=) | archive-logs"

build:
	bash image/build.sh

shell:
	bash image/run.sh bash

test:
	bash image/run.sh bash -lc "cd /work/code && $(PY) -m cellgemma_qa.decoder && $(PY) -m cellgemma_qa.prompt && $(PY) -m cellgemma_qa.selftest"

test-semantics:
	bash image/run.sh bash -lc "cd /work/code && $(PY) tests/test_decoder_semantics.py"

test-all: test test-semantics

doctor:
	bash image/run.sh $(PY) /work/code/scripts/doctor.py --weights $(W)

smoke:
	bash image/run.sh bash -lc "cd /work && $(PY) code/scripts/infer.py --model $(W) --decoder /work/model/decoders/k562 --genes-file data/samples/k562_source_top1000.tsv --gene BCL2L11 --kind 'Gene knockdown' --out $(RUN)-smoke"

weights:
	bash image/run.sh $(PY) /work/code/scripts/fetch_weights.py --out $(W) download

# ---- 微调流水线 -----------------------------------------------------------
pb:
	bash image/run.sh bash -lc "cd /work && $(PY) code/scripts/build_pseudobulk.py --h5ad $(H5AD) --control-cells $(or $(CONTROL_CELLS),360) --k $(or $(K),3) --depth $(or $(DEPTH),12441) --out $(PB)"

gen:
	bash image/run.sh bash -lc "cd /work && $(PY) code/scripts/paper_repro.py --pseudobulk $(PB) --auto-targets $(or $(N),20) --samples $(or $(M),5) --model $(W) --out $(RUN)-gen"

train-decoder:
	bash image/run.sh bash -lc "cd /work && $(PY) code/scripts/train_decoder.py --pseudobulk $(PB) --outputs $(RUN)-gen --out $(DEC) --task-index $(or $(TASK),7) --epochs $(or $(EPOCHS),1)"

eval-decoder:
	bash image/run.sh bash -lc "cd /work && $(PY) code/scripts/replicate.py --pseudobulk $(PB) --labels $(LABELS) --model $(W) --decoder $(DEC) --samples 5 --out $(RUN)-eval && $(PY) code/scripts/analyze_vectors.py --run $(RUN)-eval --pseudobulk $(PB)"

# ---- 药物反应预测 ---------------------------------------------------------
predict-drug:
	bash image/run.sh bash -lc "cd /work && $(PY) code/scripts/predict_drug.py --control-tsv $(CTRL) --decoder $(DEC) --model $(W) --drug-name '$(DRUG)' --concentration '$(CONC)' --cell-name $(CELL) --cell-line-description '$(DESC)' --samples $(or $(M),5) --out $(RUN)-drug"

# ---- 维护 -----------------------------------------------------------------
structure:
	@cd $(ROOT) && cat STRUCTURE.md

tree:
	@cd $(ROOT) && find . -maxdepth 2 -not -path './model/*' -not -path './data/raw/*' -not -path './archive/*' -not -path './.git/*' -not -path './projects/*/runs/*' | sort | sed 's|[^/]*/|  |g'

new-run:
	@mkdir -p $(ROOT)/projects/$(PROJ)/runs/$(NAME) && cp -r $(ROOT)/projects/_template/. $(ROOT)/projects/$(PROJ)/runs/$(NAME)/ && echo "created projects/$(PROJ)/runs/$(NAME)"

archive-logs:
	@cd $(ROOT) && mkdir -p archive/logs-$(TS) && find logs -type f -mtime +30 -exec mv {} archive/logs-$(TS)/ \; && echo "archived logs older than 30 days"

down:
	-docker rm -f $(NAME)
