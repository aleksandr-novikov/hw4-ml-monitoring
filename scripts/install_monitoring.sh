#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
case "$(uname -s)-$(uname -m)" in
 Darwin-arm64) platform=darwin-arm64 ;;
 *) echo 'Native demo currently supports Apple Silicon macOS.' >&2; exit 1 ;;
esac
mkdir -p .tools
for spec in prometheus:3.5.0 alertmanager:0.28.1; do
 name=${spec%:*}; version=${spec#*:}
 archive="$name-$version.$platform.tar.gz"
 url="https://github.com/prometheus/$name/releases/download/v$version"
 curl -fL "$url/$archive" -o ".tools/$archive"
 curl -fL "$url/sha256sums.txt" -o ".tools/$name-checksums.txt"
 (cd .tools; awk -v f="$archive" '$2==f {print}' "$name-checksums.txt" > "$name-selected.sha256"; test -s "$name-selected.sha256"; shasum -a 256 -c "$name-selected.sha256"; tar -xzf "$archive")
done
