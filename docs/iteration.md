# Time a change

At `4ea38fd` the full test command took 2 h 15 min under load. A one-line
change to the plane's wind audio reference took 4 min 25 s to reach a release
binary. One generation of Sally's search and a recorded replay took 20 min 37 s.

## Reproduce the two paths

Run each Cargo command with `nix-shell --run` from the repository root. Measure
elapsed seconds around the whole invocation, including shell entry. CPU is
user plus system seconds charged to the process tree, excluding any separate
compiler cache service. Load is the one-minute average at entry on a shared
16-logical-CPU machine. One observation per row, rounded to seconds.
There was no admission queue between commands. CPU can exceed wall time on
parallel work. Load alone cannot separate scheduling delays from I/O.

### Gameplay edit

Use `cargo build --release -p game` for each build. Keep the package sources
and Nix inputs warm. Start with an empty Cargo target and the usual shared
compiler cache, repeat unchanged, then change `PLANE_TOP_SPEED_MPS` in
`crab-world/src/vehicle.rs` from 9.13 to 9.14. This feeds `FULL_WIND_MPS`.
Use a previously unseen nearby value on every repeat to avoid a cache hit.
Rebuild, restore 9.13 and rebuild before running checks. For the separate
cold control, use another empty target with `RUSTC_WRAPPER=` after both paths.

| Step | Wall | CPU | Load |
|---|---:|---:|---:|
| Empty target, shared cache | 337 | 390 | 42 |
| No edit | 22 | 7 | 42 |
| New speed reference | 265 | 364 | 40 |
| Restore, previously built value | 13 | 6 | 43 |
| `cargo fmt --check` | 10 | 5 | 42 |
| `cargo clippy --quiet --all-targets -- --deny warnings` | 48 | 49 | 41 |
| `cargo check --target wasm32-unknown-unknown -p net-proto -p net-link -p game-web` | 37 | 20 | 38 |
| `cargo test -q -- --test-threads=2` | 8130 | 4550 | 36 |
| Cold release control, compiler cache off | 1560 | 5890 | 33 |

All commands passed. The edit rebuilt crab-world, net-proto, net-link, net
and game. Cargo itself reported 244 s for the edit and 1.53 s for the restore.
The restore is a cache hit control, unsuitable as a second edit sample.
The 144 crab-world tests took 7585 s of the 400-test run, with zero ignored.
Another loaded run at `8b09410` took 5734 s for those 144 after dependency
debug information changed. Different load prevents attributing the difference.

### Repeated native release edits

For daily edits, keep one `nix-shell` open. Run
`cargo build --release -p game` after each edit in the same target
directory. Cargo keeps intermediate results
for local crates. Allow room for them (772 MiB in one game build).
The web bundle keeps incremental compilation off.

A compiler wrapper that changes rustc flags between shells can erase the
gain. With a fresh shell per edit the wrapper passed a different temporary
path to rustc each time and all three comparisons missed the 25% target.
In one shell the same wrapper gave 68, 27 and 24 s against 299, 287 and
161 s. Load changed sharply during the second pair.

To reproduce the table, use two trees at `c23cd0a` with separate targets.
Set `incremental = true` under `[profile.release]` in one. Run each build
in a fresh shell with `RUSTC_WRAPPER=` and `CARGO_BUILD_JOBS=6`.
Start the empty targets together, then time one edit at a time including
shell entry. Each row lists `PLANE_TOP_SPEED_MPS` values in run order,
one per tree.

| Build | Baseline seconds | Incremental seconds |
|---|---:|---:|
| Empty target | 5601.03 | 5445.65 |
| Baseline first (9.13361 → 9.13362) | 296.35 | 58.97 |
| Incremental first (9.13363 → 9.13364) | 301.60 | 63.43 |
| Baseline first (9.13365 → 9.13366) | 330.35 | 62.89 |

Use fresh values on repeat runs. Entry load was 55–59. CPU time fell from
382–385 s to 32–33 s. Cold CPU time went from 6331 to 6363 s, so the
small cold wall difference is weak evidence of any change.

### Policy iteration

Use the rig step from `scripts/sally/sally.sh rig` with the pinned licensed
input. The rig row times Blender alone, excluding the script's default drop.
Build the tools after the web check and before the tests with
`cargo build --release -p crab-world --bin sally-train --bin sally-eval --bin sally-drop`.
Run the release binaries in a prepared shell after the tests, with a fresh
output directory and no checkpoint.

| Step | Wall | CPU | Load |
|---|---:|---:|---:|
| Rig export, concurrent with the empty-target build | 49 | 12 | 44 |
| Build tools | 101 | 109 | 39 |
| `sally-drop sally.glb --seconds 2 --drop-m 0 --substeps 16` | 19 | 16 | 45 |
| `sally-train sally.glb --out generation --ticks 32128 --seed 446` | 1113 | 4333 | 43 |
| `sally-eval sally.glb --policy trained --weights generation/policy.json --record poses` | 124 | 323 | 35 |
| Repeat without `--record poses` | 121 | 320 | 33 |

The drop cost 7.81 CPU seconds per simulated second with zero excess at the
limits. The budget covers the initial actor and one generation. In the
post-filter regime at `4ea38fd`, fitness was 1.104. Both eval reports were
byte-identical. All four pose streams were finite at 64 Hz, with 61 bodies
and 2436 frames including the four initial poses. Replay here means running
the saved actor through physics. Offline movie rendering is outside this loop.

## Review and landing

The actual servo change at `4ea38fd` supplies the review and landing sample.
From the end of the pre-change probe to the two-round review record was
13 min 26 s of elapsed time. The first pass preserved
filtered feedback, the second added direct motor assertions and corrected
the docs. The combined record was written during evaluation. Active time
and overlap for each round are unknown. The commit followed the record by 32 min 55 s,
also within evaluation. Do not add these intervals to the eval time.

From commit to landing confirmation took 3 h 27 min 49 s. The first check
started after 28 s, including submission overhead. No separate queue wait
was recorded. Successive check starts give 9 s for format, 868 s for lint,
1010 s for release, 8300 s for tests and 2221 s to the end of the web check,
then 12 s to confirmation. All five passed on the original base in one cycle,
zero rebases and zero landing retries. A preliminary test attempt timed out
at three hours. Its overlap is unknown, so it is excluded from the total.
The landing includes its checks. Adding the fresh table to it would double
count them. Historical CPU, load and cache hits were not recorded.

## Where to spend time

Rank by observed wall exposure for one Rust submission with local and landing
tests, one policy iteration and one new gameplay build. These are frequencies
for this comparison, not estimates of how often changes ship.

1. **Tests (#444)** cost 8130 s × 2 at the sampled rate. Repeat the entire
   command before and after on an otherwise idle machine with equivalent
   caches. Get below 600 s while preserving every distinct assertion.
2. **Simulation (#439)** costs 1113 s × 1 plus 124 s × 1. The repeat without
   recording is a control. Aim for at least 20% less CPU per simulated second
   on paired two-second drops with zero limit excess. Repeat the seed budget
   and all four evals, rescoring controls on the same servo regime.
3. **Gameplay rebuilds (#446)** cost 265 s × 1, about 243 s above no change.
   Target a 25% cut across three matched pairs with warm dependencies.
   Use previously unseen reference values for each build, alternate order,
   match load and check the cold control for regression. Keep all five checks.

The cold build occurs zero times in a warm iteration. Preserve cache reuse.
Format, lint and web together cost 96 s. The long historical lint and web
times did not recur. Review caught concrete errors and no rebase delay
appeared. None justifies a separate optimization from these samples.

At each landing record the pin, load, cache state, command times, review
and rework intervals, queue wait, rebases and retries for the paths run.
Repeat both paths at release against this pin under matched conditions.
Revert optimizations that save no time.
