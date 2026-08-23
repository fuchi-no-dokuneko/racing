#!/usr/bin/env sh
set -eu

python3 -m pip install --no-index --no-deps "$(dirname "$0")/wheels/beautifulsoup4-4.12.3-py3-none-any.whl"
