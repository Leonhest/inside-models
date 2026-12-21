#!/bin/bash
# Finish both networks, gently, one after the other. Stop at any time with: pkill -f train_rest; pkill -f _train.py   Run again to continue.
cd "$(dirname "$0")/.."; P="nice -n 15 .venv/bin/python -u"
$P tools/flow_train.py 16000 >> .local/flow/log.txt 2>&1 && .venv/bin/python tools/flow_export.py
$P tools/nca_train.py earth 4000 >> .local/nca/earth.log 2>&1 && .venv/bin/python tools/nca_export.py earth
$P tools/nca_train.py astronaut 4000 >> .local/nca/astronaut.log 2>&1 && .venv/bin/python tools/nca_export.py astronaut
