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

Use revision `0cb5ef648d940d3c0f8e4053a73fb1ceb33c045c` in the project
shell, release profile, default crab-world features. Terrain SHA-256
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

## Results

The actor passed **12 of 30** starts. Only the level crossing passed all
six. Zero action passed **0 of 30**. Keep the flat control and train for
the failed legs before testing H.

Each triple follows the offset order above. Distances are millimetres,
rounded after scoring. Progress and ΔZ are final displacements. Arrival
is the first qualifying tick (divide by 64 for seconds). A dash means no
arrival. The star marks a later fall that invalidated an arrival. Zero
shows signed progress under zero action.

| Leg and heading | Progress | Slip | ΔZ | Arrival | Pass | Zero |
| --- | --- | --- | --- | --- | ---: | --- |
| F +X | 511/511/524 | 10/10/10 | 123/123/97 | 401/401/373 | 3/3 | 0/0/0 |
| F −X | 516/516/516 | 10/10/10 | −84/−84/−84 | 399/399/399 | 3/3 | 0/0/0 |
| G +X | 439/453/422 | 10/9/9 | −2/−46/−82 | 469/427/477 | 3/3 | −1/−1/−1 |
| G −X | 241/177/210 | 9/13/13 | 49/56/59 | –/–/– | 0/3 | 1/1/1 |
| B +X | 155/128/148 | 10/11/9 | −28/−57/−42 | –/–/– | 0/3 | −3/−3/−3 |
| B −X | 416/395/414 | 8/7/7 | 70/34/55 | 488/–/487 | 2/3 | 2/2/2 |
| S +X | −161/−141/−179 | 161/142/179 | 52/57/52 | –/–/– | 0/3 | −6/−6/−6 |
| S −X | 266/552/651 | 24/26/13 | −54/−119/−56 | –/367/367* | 1/3 | 7/7/6 |
| T +X | 449/479/392 | 6/5/5 | −472/−514/−677 | –/–/– | 0/3 | 0/0/0 |
| T −X | 166/162/1 | 87/100/31 | −627/−638/−167 | –/–/– | 0/3 | 0/0/0 |

### Why crossings failed

* **Pace.** G downhill and B uphill stayed upright but never reached
  400 mm. B downhill tilted past 45° once in each run and recovered in
  3/4/3 ticks. The centre start ran out of time 5 mm short.
* **Overturns.** S uphill fell at ticks 60/63/60 and never recovered.
  S downhill fell twice per start. First recoveries took 5/6/5 ticks.
  The centre recovered again in one tick. The outer two fell at ticks
  97 and 481 and stayed down through the deadline. Counting distance
  alone would have credited the last one.
* **Downhill drift.** T +X stayed upright but left the corridor. Even the
  two runs that covered the distance missed the lane. T −X fell once
  per start. The first two recovered in 40 and 32 ticks but lost ground
  and missed the lane. The third fell at tick 10 and never recovered.
  Zero action drifted less than 7.4 mm downhill on T.

There were no other falls. All 30,720 physics steps had finite poses and
zero excess beyond the joint tolerance. T +X had two ticks (4 and 5) per driven
start with a fully buried hull, at worst 1.892 mm below terrain. All other
runs had none. No run breached the 5 mm bound. The zero controls show
that passive sliding alone cannot explain the misses. These checks do
not exclude a contribution from shallow contact errors on the traverse.
