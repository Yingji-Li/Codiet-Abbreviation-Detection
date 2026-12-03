#!/usr/bin/env bash
# Fine-tune BioLinkBERT-base on the Schwartz & Hearst yeast corpus, then score it.
#
#   ./train_biolinkbert.sh                 # train, predict on abbrev_corpora_bioc, evaluate
#   ./train_biolinkbert.sh --epochs 10     # extra args go to the train command
#
# Training data:  data/yeast/yeast_abbrev_labeled.txt
# Base weights:   models/BioLinkBERT-base (committed; Hub commit in models/BioLinkBERT-base/REVISION)
# Excluded:       every abstract in abbrev_corpora_bioc / bioc_test_papers (by PMID and text)
# Output model:   models/biolinkbert_sh (best dev pair F1) + training_log.json
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

"$PY" - <<'EOF'
import torch, transformers
gpu = torch.cuda.is_available()
print(f"torch {torch.__version__}, transformers {transformers.__version__}, "
      f"device: {torch.cuda.get_device_name(0) if gpu else 'CPU (no CUDA found)'}")
if not gpu:
    print("warning: no GPU visible, training will be slow (hours). "
          "Install a CUDA build of torch, see requirements-biolinkbert.txt")
EOF

"$PY" biolinkbert_baseline.py train "$@"
"$PY" biolinkbert_baseline.py predict abbrev_corpora_bioc
"$PY" evaluate.py outputs/abbrev_corpora_bioc --by-dataset --summary
