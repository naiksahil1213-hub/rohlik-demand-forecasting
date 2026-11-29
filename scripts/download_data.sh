#!/usr/bin/env bash
# Downloads the Rohlik data into data/raw/
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
kaggle competitions download -c rohlik-sales-forecasting-challenge-v2 -p data/raw
unzip -o data/raw/rohlik-sales-forecasting-challenge-v2.zip -d data/raw
rm data/raw/rohlik-sales-forecasting-challenge-v2.zip
ls -lh data/raw
