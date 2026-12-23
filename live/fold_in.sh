#!/bin/sh
# Fold practice sittings from data_live/ into live/model.pt and live/quick.pt. Stop the live app first.
cd "$(dirname "$0")"
exec uv run -q --no-project --python 3.12 --with 'torch>=2.6' --with numpy python fold_in.py "$@"
