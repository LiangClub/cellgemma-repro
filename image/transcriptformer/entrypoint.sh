#!/usr/bin/env bash
# TranscriptFormer v0.6.0 容器入口：打印环境自检，然后把命令交出去
set -e

if [ "${TF_SKIP_BANNER:-0}" != "1" ]; then
  echo "──────────────────────────────────────────────"
  echo " TranscriptFormer v0.6.0 container (CZI 2025, MIT)"
  echo "   python : $(python -V 2>&1)"
  python - <<'PY' || true
import torch
ok = torch.cuda.is_available()
name = torch.cuda.get_device_name(0) if ok else "-"
tot = f"{torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GB" if ok else "-"
print(f"   torch  : {torch.__version__}  cuda={torch.version.cuda}  gpu={name} {tot}")
PY
  python -c "import sys;sys.path.insert(0,'/opt/transcriptformer/src');import transcriptformer as t;print('   tf     : v0.6.0',t.__file__)" 2>/dev/null \
    || echo "   tf     : 未找到 /opt/transcriptformer"
  echo "   workdir: $(pwd)"
  echo "──────────────────────────────────────────────"
fi

exec "$@"
