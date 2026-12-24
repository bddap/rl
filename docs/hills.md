# Sally on the rescue hills

## Crossing contract

[The rescue sketch](rescue.md) gives Sally four beats away from the lane.
For this benchmark, allow two seconds per beat and place the bank 0.40 m
from the lane (about eight runner heights). Require **both** the diversion
and the return in 8 s each, from each of three starts. This implies 50 mm/s
along the route. These are provisional design distances and times. The
test measures straight legs from rest. A turn, limb clearance for a plane
and a playable decoy window still need an encounter test.

Use seed 281 of the shipped game terrain. Coordinates are seam centres in
world metres. A grade is rise per horizontal run in percent. The two X
grades describe the approach and exit in travel order. Z gives the grade
toward world +Z. F crosses the cell diagonal and the others cross cell edges.

| Leg | X | Z | Heading +X | Heading −X | Z grade |
| --- | ---: | ---: | ---: | ---: | ---: |
| F level | −2760 | −1860 | 0 | 0 | 0 |
| G gentle | −1035 | −1710 | +3.33 | −3.33 | 0 |
| B bank | 1275 | −1350 | +13.33 → +16.67 | −16.67 → −13.33 | 0 |
| S steep | −75 | −1050 | +26.67 | −26.67 | 0 |
| T traverse | −1515 | −240 | 0 | 0 | +23.33 |
| H held out | −1875 | −1680 | +10 → +13.33 | −13.33 → −10 | 0 |

Require F, G, B, S and T. Leave H unrun until validation and exclude it from
training and model selection. The grade values come from differences of
adjacent height samples 30 m apart on the triangles touching the seam.

## Replay protocol

Use the first revision printed by
`git log --reverse -S '## Bank contact regression' --format=%H -- docs/hills.md`.
Use the project shell, release profile and default crab-world features. Terrain SHA-256
`1076f9781b804b48034c8dd2415382e9f3fe47c983022d2911cabb476907d326`.
Use the [licensed setup](policy.md) and the following pins for every row.

* Rig with 61 bones, SHA-256
  `b01cb55e5da669ad10ba17c9286206c13e3e81e44ec73c6e87123204a658e052`.
* Frozen #440 actor, seed 66, 1,250,000 training ticks at 4ea38fd,
  SHA-256 `9c61087567adbb125517dbbb428e9b42c224562524ee150ad62747ca6f2310c8`.
  Training and both arms of the test use the post-4ea38fd servo filter.

The measurement used a temporary headless probe. To repeat it with the
[game driver](../net/src/render/sally.rs) as a guide, use these steps.

1. Make a fresh `headless_world(TerrainGrid::gcr())` with `VehiclePlugin`
   and no craft for every start. Set direction d to +1 or −1. Spawn at
   (X − 0.20 d, Z + offset) with offsets −0.05, 0, +0.05 m.
   For m = `model_left`, set yaw to atan2(d m.z, d m.x), respectively
   −0.0005022355 and 3.1410904 radians. Lift the rest pose until the
   least vertex clearance over local terrain is 10 mm. Wake all bones.
2. Run one startup update, then 512 fixed steps at 64 Hz. Before each step
   with all joint handles present, use `Servos::observe` with `WalkLeft`,
   a command counter starting at zero and the rotated model left vector.
   Subtract ground height under the carapace from every observed bone Y.
   Feed `Driver::act` to `Servos::drive`. For each matched control replace
   the action vector with zeros. Keep driving after arrival. Each trial
   produced 511 actions after the first physics step created the joints.
3. Measure carapace displacement from its initial rest transform. Arrival
   requires signed progress d ΔX ≥ 400 mm across the seam and |ΔZ| ≤ 150 mm
   on a supported tick. Support requires tilt below 45° from upright and
   every belly vertex over 2 mm above its local surface. Slip is the largest
   loss from any earlier progress peak including the start. It measures
   backsliding of the body.
4. A tilt of at least 45° starts a fall. Recovery starts at the first of
   32 consecutive supported ticks. Fail the leg for an unrecovered fall,
   a nonfinite pose, positive `Skeleton::limit_excess` (including its
   0.035 rad tolerance), or a hull whose **highest** vertex clearance
   drops below −5 mm at any tick. Check each vertex against the terrain
   at its own X and Z. Keep smaller full burials visible in the report.

## Seam sweep

Use the game dispatcher as in `terrain::tests::probe_contacts`. At F, G,
B, S and T, align +Y to the lower-X face normal. Sweep each of the 61
hulls through all pairs of yaw and pitch from 0° to 345° in 15° steps.
Use the rotation product alignment × yaw × pitch. Place the lowest support along
that normal at the centre plus (10, −7) mm in XZ times each integer from
−4 through 3. Translate vertically until the least signed vertex distance
to either supporting plane is −0.5 mm. B has two grades. The other four
sites have one plane each. Request 2 mm prediction and compare every
penetrating manifold (or the closest prediction) with its best matching
face normal.

Each site had 281,088 queries, no missed predictions and minimum normal
dot above 0.9999. Maximum depths in mm were F 0.5305, G 0.5306,
B 0.5023, S 0.5302 and T 0.5300. On `b7a2d71` the same sweep missed
689 predictions and reported up to 1.735 m depth on T.

## Bank contact regression

Repeat B +X at offset zero with the stride candidate generated by the
recipe in #451 (comment 8034326885),
SHA-256 `f20efaabb5f8c6f95c8dd95dc5a3cea5d534bced7673fa0b16f8b39018210141`.
The candidate completed all 512 ticks with finite poses and zero joint excess. It
advanced 170 mm. This exercises the change in supporting faces even though
the carapace stops short of the seam.

## Results

The frozen seed 66 actor passed **12 of 30** starts. Only the level crossing passed all
six. Zero action passed **0 of 30**. Keep the flat control and train for
the failed legs before testing H.

Each triple follows the offset order above. Distances are millimetres,
rounded after scoring. Progress and ΔZ are final displacements. Arrival
is the first qualifying tick (divide by 64 for seconds). A dash means no
arrival. Zero shows signed progress under zero action.

| Leg and heading | Progress | Slip | ΔZ | Arrival | Pass | Zero |
| --- | --- | --- | --- | --- | ---: | --- |
| F +X | 511/511/524 | 10/10/10 | 123/123/97 | 401/401/373 | 3/3 | 0/0/0 |
| F −X | 516/516/516 | 10/10/10 | −84/−84/−84 | 399/399/399 | 3/3 | 0/0/0 |
| G +X | 426/402/425 | 9/10/8 | −93/−107/−77 | 476/511/477 | 3/3 | −1/−1/−1 |
| G −X | 215/267/265 | 10/7/10 | 61/48/39 | –/–/– | 0/3 | 1/1/1 |
| B +X | 124/150/127 | 14/14/14 | −111/−79/−81 | –/–/– | 0/3 | −3/−3/−3 |
| B −X | 380/517/355 | 11/29/12 | −67/−53/−89 | –/317/– | 1/3 | 4/4/4 |
| S +X | −172/−159/−159 | 172/159/159 | 56/59/59 | –/–/– | 0/3 | −9/−9/−9 |
| S −X | 200/675/700 | 29/15/15 | 14/−190/−174 | –/277/272 | 2/3 | 11/11/11 |
| T +X | 445/498/411 | 6/5/6 | −644/−493/−433 | –/–/– | 0/3 | 0/0/0 |
| T −X | 211/137/247 | 30/25/135 | −509/−451/−508 | –/–/– | 0/3 | 0/0/0 |

### Why crossings failed

* **Pace.** G downhill and B uphill stayed upright but never reached
  400 mm. B downhill fell once on each run and recovered in 5/23/5
  ticks. Only the centre start reached the target.
* **Overturns.** S uphill fell at tick 58 on all three starts and never
  recovered. S downhill recovered in 17/16/16 ticks. The first start
  fell again at tick 105 and stayed down. Both other starts crossed in
  the corridor before drifting out of it.
* **Downhill drift.** T +X stayed upright and covered the distance but
  left the corridor. T −X fell once per start, recovered in 11/9/40
  ticks and missed both distance and lane.

All 30,720 physics steps had finite poses, zero excess beyond the joint
tolerance and no fully buried hull. The zero controls show that passive
sliding alone cannot explain the misses.
