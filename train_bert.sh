#!/usr/bin/env bash
# General-domain control for train_biolinkbert.sh: fine-tune bert-base-uncased with the
# exact same data, split, seed and hyperparameters, then score it next to BioLinkBERT.
# bert-base-uncased matches BioLinkBERT-base in size (12 layers, 768 hidden) and casing
# (uncased), so any gap comes from the biomedical pretraining.
#
#   ./train_bert.sh                 # download base if needed, train, predict, evaluate
#   ./train_bert.sh --epochs 10     # extra args go to the train command (use the same
#                                   # ones you gave train_biolinkbert.sh)
#
# Training data:  data/yeast/yeast_abbrev_labeled.txt
# Base weights:   models/bert-base-uncased (fetched once by download-base; Hub commit in REVISION)
# Excluded:       every abstract in abbrev_corpora_bioc / bioc_test_papers (by PMID and text)
# Output model:   models/bert_sh (best dev pair F1) + training_log.json
# Predictions:    outputs/abbrev_corpora_bioc/bert.csv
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

if [ ! -f models/bert-base-uncased/config.json ]; then
    "$PY" biolinkbert_baseline.py download-base --model bert
fi
"$PY" biolinkbert_baseline.py train --model bert "$@"
"$PY" biolinkbert_baseline.py predict abbrev_corpora_bioc --model bert
"$PY" evaluate.py outputs/abbrev_corpora_bioc --by-dataset --summary
