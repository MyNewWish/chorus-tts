#!/usr/bin/env bash
# Chatterbox (Resemble AI, MIT). torch 2.6 from PyPI.
source "$(dirname "$0")/_common.sh"
VERSION=0.1.7
begin_env chatterbox 3.11
uv pip install "chatterbox-tts==${VERSION}"
finish_env "chatterbox-tts ${VERSION}"
