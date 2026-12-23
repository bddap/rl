#!/usr/bin/env bash
# CC0 ambient beds for the soundscape (rl#357) — see NOTICE for provenance.
set -euo pipefail

repo="bddap-bot/rl-assets"
tag="ambience-v3"

# BEVY_ASSET_ROOT is the same override crab_world::assets::asset_root() honors; with
# it set no cargo is needed to locate the destination.
if [[ -n "${BEVY_ASSET_ROOT:-}" ]]; then
    assets="$BEVY_ASSET_ROOT/assets"
else
    manifest="$(cargo metadata --format-version 1 --no-deps \
        | jq -r '.packages[] | select(.name == "crab-world") | .manifest_path')"
    if [[ -z "$manifest" ]]; then
        echo "error: cargo metadata reported no 'crab-world' package — was it renamed?" >&2
        echo "       update this script's selector to match crab_world::assets::asset_root()." >&2
        exit 1
    fi
    assets="$(dirname "$manifest")/assets"
fi

require_beds() {
    bash "$(dirname "$0")/require-assets.sh" "$assets" ambience/
}

dest="$assets/ambience"
mkdir -p "$dest"

# Skip the download when this tag's beds are already here: release assets are immutable
# per tag, and hitting GitHub on every run turns API flakes into failures. The marker records which
# tag the on-disk beds came from, so a tag bump here still re-fetches.
marker="$dest/.fetched-tag"
if [[ "$(cat "$marker" 2>/dev/null)" == "$tag" ]] && require_beds; then
    echo "ambience beds already at $tag -> $dest"
    exit 0
fi

rm -f "$marker"
gh release download "$tag" -R "$repo" -p '*.wav' -D "$dest" --clobber
require_beds
echo "$tag" > "$marker"
echo "fetched ambience beds -> $dest"
