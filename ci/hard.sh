#!/usr/bin/env bash
# Puts the toughened AIs just downloaded into hard_in where the noise tool looks for them.
# Two versions of the same AI are refused: nobody could tell later which one was used.
set -euo pipefail
mkdir -p models/weights/hard
find hard_in -type f -name '*.pt' | sort | while read -r file; do
  name="$(basename "$file")"
  if [ -e "models/weights/hard/$name" ]; then echo "two versions of $name: name one set only"; exit 1; fi
  mv "$file" models/weights/hard/
  sha256sum "models/weights/hard/$name"
  cat "${file%.pt}.json" || true
done
if [ -z "$(ls models/weights/hard)" ]; then echo "no toughened AI came"; exit 1; fi
