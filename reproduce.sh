#!/usr/bin/env bash
# Regenerate Tables 1 and 2 from the stored model outputs (CPU only, ~1 minute).
set -e
cd "$(dirname "$0")"
python analysis/table1.py
python analysis/table2.py
