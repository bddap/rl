#!/usr/bin/env bash
set -euo pipefail

root=${1:?expected assets directory}
prefix=${2:-}
while IFS= read -r path || [[ -n "$path" ]]; do
    [[ "$path" == "$prefix"* ]] || continue
    file="$root/$path"
    if [[ ! -f "$file" || ! -s "$file" || ! -r "$file" ]]; then
        echo "missing or unreadable file $file" >&2
        exit 1
    fi
done < "$(dirname "$0")/../net/required-assets.txt"
