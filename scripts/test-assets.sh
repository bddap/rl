#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
export BEVY_ASSET_ROOT="$root"
mkdir -p "$root/assets/"{ambience,controls}
mapfile -t paths < net/required-assets.txt
for path in "${paths[@]}"; do
    echo fixture > "$root/assets/$path"
done
bash scripts/require-assets.sh "$root/assets"

# Stop before a real build or download even if preflight regresses.
function nix-shell {
    touch "$BEVY_ASSET_ROOT/built"
    rm "$BEVY_ASSET_ROOT/assets/ambience/footsteps.wav"
}
function gh { touch "$BEVY_ASSET_ROOT/downloaded"; }
export -f nix-shell gh

mkdir -p "$root/game-web/dist" "$root/scripts" "$root/net"
cp game-web/run.sh "$root/game-web/"
cp scripts/require-assets.sh "$root/scripts/"
cp net/required-assets.txt "$root/net/"
cp Cargo.lock "$root/"
touch "$root/game-web/dist/previous"
for path in "${paths[@]}"; do
    file="$root/assets/$path"
    rm "$file"
    if bash "$root/game-web/run.sh" dist 2>"$root/log" || [[ -e "$root/built" ]]; then
        echo "packaging accepted a missing $path" >&2
        exit 1
    fi
    grep -Fq "$file" "$root/log"
    echo fixture > "$file"
done

if bash "$root/game-web/run.sh" dist 2>"$root/log"; then
    exit 1
fi
test -e "$root/built"
test -e "$root/game-web/dist/previous"
grep -Fq "footsteps.wav" "$root/log"
echo fixture > "$root/assets/ambience/footsteps.wav"

marker="$root/assets/ambience/.fetched-tag"
for path in "${paths[@]}"; do
    [[ "$path" == ambience/* ]] || continue
    bash scripts/fetch-ambience.sh >"$root/log"
    test -s "$marker"
    rm "$root/downloaded"
    bash scripts/fetch-ambience.sh >"$root/log"
    test ! -e "$root/downloaded"
    rm "$root/assets/$path"
    if bash scripts/fetch-ambience.sh >"$root/log" 2>&1; then
        echo "fetch accepted a missing $path" >&2
        exit 1
    fi
    test -e "$root/downloaded"
    test ! -e "$marker"
    rm "$root/downloaded"
    echo fixture > "$root/assets/$path"
done
echo "checked ${#paths[@]} single omissions, mid-build removal and the ambience cache"
