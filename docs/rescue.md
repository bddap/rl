# The last line across the cut

Get a stranded runner into a cliff shelter before the tide covers its landing.
The plane can deliver a line to the shelter winch. It cannot fit through the
door. Sally hunts movement at the landing. The runner can give the pilot a
safe approach by making a racket on the wrong side of the path.

This is the design for #448 and #452. The forked gate, approach warning and
[diversion with Sally](policy.md#install-sally-for-the-native-game) are playable.
The drop and catch are playable. The shelter and tide are proposals.

## Playing together

Choose **Host** and share the code in the lobby. Before launch, teammates
choose **Join lobby**. They can leave the code blank on the same LAN.
Wait for both players in the roster to start together, or start alone and
keep the code for later. **Play solo (offline)** accepts no connections.

Once the host starts the round, enter the full code in **Join code** and
choose **Join running round by code**. On **Connection lost**, choose
**Rejoin the match** to reconnect without entering the code again.
The host must keep the session open, including on the result screen.
The line countdown continues during a departure. If the round has ended,
the next arrival sees the result and can start a rematch.

## Playing both routes

Start on **Far Bank**. Restart after a rescue to play **Switchback**.
Rescue again to return to Far Bank. Restart during a run or after a crash
to try the same route on fresh ground.

On **Switchback**, leave the long straight to the plane. Pull the rattle
if Sally is present. Sprint diagonally to the green ring, 1.9 m forward and 0.7 m to the
side of the launch centre. Hold **Rattle / extract** there. The pilot flies *past* the runner
to the forks. Wait for the knocks. The gate accepts a release only in the
last 0.7 seconds of the projected approach. Dropping at the first Far Bank
opportunity misses here. Press again on the signal. Watch for the forks
to flash mint and **Line away** in the cockpit. A green cable connects the
gate to the ring when the line opens. The mast disappears at close range
so the runner can see the pass.

Alone with Sally, pull at launch and fly the same late pass. Brake, exit and turn
back toward the green ring on the launch side of the gate. Following the
plane’s nose after the drop takes you farther away.

## Reading a pass

Fly between the posts and below their gold forks. On Far Bank the gate stands 3 m
before the green extraction post.
The host projects the plane’s current velocity up to 1.5 seconds ahead on
Far Bank and 0.7 seconds on Switchback.
When the plane’s centre is on course to pass between the posts below the
forks, both players see **PLANE INBOUND** between two gold chevrons and
hear two knocks. Turning wide or climbing above the forks clears the
warning.

During your own approach warning, press left mouse or gamepad A in the
plane to **Drop line**. The server checks the projected course at the
press. On Far Bank both players see **LINE HIT** for a path through
the forks or **LINE MISS** otherwise. Holding the button through a turn
does not retry. The ship cannot drop a line. Hold Tab or Back to see
the controls for the current role.

On the first straight, low approach, both players hear a short buzz if the
pilot misses. A buzz before the two knocks means the pilot dropped early.
Line up low between the forks and press again on **PLANE INBOUND**.
Listen for a rising
whistle when the line reaches the green post and a bell when the runner
catches it. An immediate catch replaces the whistle with the bell.
A crash means the plane struck Sally. These signals sound in the centre
from either seat. Use the markers to steer.

## Catching the line

A hit sends the line through the forks at the projected crossing time.
At the green post, hold **Rattle / extract** (left mouse or right trigger)
on foot. A waiting runner can catch as soon as the line arrives. A runner
who gets there later has until the 30-second countdown ends.

On Far Bank, follow **GREEN POST**. The rim of its ring marks the
catch radius, about 5.7 cm horizontally from the center of the post.
**IN REACH** means your feet are on the ground inside or on that rim.
Keep holding **Rattle / extract** while the line is on its way.
**LINE OPEN** means it has arrived. Flying over the post cannot finish
the round.

Past Sally, a small red snapper guards the straight path on Far Bank,
90 cm before the post. When it raises its claws, veer left or right.
If it stops you, step sideways beyond its 8 cm reach before turning toward
the ring. Once the line opens, the countdown keeps running even if
you’re blocked.

For a second rescue, swing wide on the right as you approach from launch.
Hold **Rattle / extract** on foot beside the gold hatchling, 24 cm to the
right of the snapper. Once **HATCHLING ABOARD** appears, either player
on foot can catch the line at the green post.
The detour costs time on the same countdown. If time is tight, go straight
for the ring after dodging the snapper.

In a Far Bank pair, sprint for the green post as soon as you pull the rattle.
The run takes about 33 seconds. If the line arrives six seconds after the
pull, you have about three seconds to correct course. The pilot should
watch for **CENTRE LANE CLEAR** before flying low. Once the line is on
its way, **POST** on the runner’s marker shows the distance left to run.
If **PILOT: AVOID SALLY** appears after the drop, the pilot should
steer clear of Sally while the runner keeps sprinting for the post.

Alone on Far Bank, pull the rattle, board the plane and make the same drop.
**LINE HIT** confirms the drop. Check the lane too. A plane strike
still ends the round. Keep the green post in sight as you brake,
exit and sprint toward it. Allow room to land because you keep
the plane’s momentum in the air.

A missed drop leaves a delivered line in place. A second accurate drop
cannot extend the countdown. On Far Bank, watch for **LINE IN USE**.
When the timer runs out, make another pass.

## Drawing Sally away

With Sally enabled, stand within half a metre of the launch point and use
**Rattle / extract** (left click or right trigger) to pull the bank
rattle. On Far Bank both players see **RATTLE HIT** or **RATTLE MISS**. After a
miss, get back in range and press again. It works once per round. A ring pulses at the sound source.
On Far Bank, follow the red SALLY label and distance. She walks toward the bank for up to
eight seconds, then heads back. Wait for **CENTRE LANE CLEAR** before
committing to a low pass. Alone, pull first and board while she walks.

The clear signal covers a straight flight down the centre from either
starting slot. It turns green once Sally’s last limb clears the wing path.
A wide or turning plane can still hit her.

## Ending a round

Catch the line on foot and everyone sees **RESCUED / LINE CAUGHT**.
Bring the hatchling along for **DOUBLE RESCUE / HATCHLING SAFE**.
If a plane touches Sally first, everyone sees **FAILED / PLANE HIT SALLY**.
The result stays up for teammates who join later, even if the runner leaves.
A missed drop or an expired line still leaves time for another pass.

Press **R** or gamepad **Start** to restart. Either player can restart the
whole group on a fresh approach. Restart clears the result, line, diversion
and hatchling pickup.

## What happened on the hill

At `c696791`, build with `cargo build --release -p game` in the project shell
after `bash scripts/fetch-ambience.sh`.
Record from just before movement. Times below are recording seconds.
These are scripted first-person trials on random hills with software rendering.
The second pair logged late input on 22 of 30 ticks in one window. Use the
order of events here. Measure reaction budgets again at real time.

* **Two windows.** Run `game play --host --discover-secs 16` and
  `game play --join --discover-secs 16`. Both agreed on two players in
  2.8 and 2.5 seconds respectively. Sprint forward with the action held
  at 01. In the other window, board the plane at 03.
  Throttle with W at 07, steer right at 11. Stop the
  runner at 12 for two seconds to wait for the turn. At 07–09 a dark ring
  covers the pilot's view. Two tones give way to engine noise on the mixed
  track. At 11–15 the pilot sees the moon and a green sliver while the runner
  still faces a bank. Nothing tells the runner when to move again.
* **Alone.** Use `game play`, Down, Enter and the same Shift + W + left
  mouse approach on seed `0xc1e53ee51ea7b370`. At 43–55 footsteps and
  chirps accompany a thin green light growing between grass clumps.
  No result in 68 seconds. There is a direction but no decision about a
  partner. This short run says nothing about whether the goal is reachable.
* **Reverse the window assignments.** Both peers agreed in 2.8 seconds.
  A first attempt produced no cockpit transition. On the repeat,
  hold each boarding input for 0.75 seconds.
  Throttle at 08, rudder left at 10. Sidestep
  and jump at 11 to clear the expected pass, resume at 12 and jump at 16.
  These are planned responses. At 09 the pilot sees a blue capsule.
  Around 11 the ground view goes gray, then a bright little plane appears
  at 11.5. At 13 a green post slips past the pilot. Separate soundtracks
  at 09–14 reveal a loud engine in the plane and insects and intermittent
  steps on foot. The runner cannot rely on hearing the engine.

An independent review challenged the instant flyby. Even with both views,
the first pass was hard to identify. On the repeat a fresh viewer could see
the capsule but could not identify a person or a pickup. A catch that
requires both players at the crossing would punish guessing.
Keep the thrill of catching on arrival and give a late runner a visible line
to chase. The pilot must see the approach before the ally disappears below
the nose. The runner needs warning before the view fills with the plane.

## Design proposal for a full rescue

1. **Scout.** Show the tide climbing the landing posts. Put a tall, forked
   gate on the near lip and a winch on the far wall. The pilot chooses an
   approach and lines up the two posts. The runner uses the warning to
   time the diversion even when a bank hides the plane.
2. **Divert.** On foot, sound the rattle on the side bank.
   Leave before Sally returns. Early buys room to move but
   risks her return during the pass. Late can save a wavering pilot at
   the cost of a shorter sprint. Show her actual turn and light the clear
   lane only when her limbs clear it. If she stays put, wave off.
3. **Deliver.** The pilot chooses to skim through the opening and press
   once to drop the line, or climb out for another pass. A high release
   misses the guide. A low pass into a claw risks losing the plane.
   Test the swept release against the visible guide, including both edges
   and a fast crossing between ticks. A hit snaps a bright line taut to
   the winch with a rising whistle on both ends. A miss clatters and
   marks the miss side. Keep steering live through both actions.
4. **Escape.** A grounded runner in the marked loop catches automatically
   while the line is live. Reel the runner across, show the door close and
   end together. A late runner sees the lit length shrink toward the post.
   After a miss, try the next pass if there is time. A fatal strike on the
   runner or delivering plane, or a submerged landing, ends the round.
   Show the cause to everyone. Retry the same hill immediately with fresh
   equipment and offer to exchange jobs. On a win show who drew Sally,
   delivered and escaped, then offer another route or a rematch.

Keep the rig dimensions. Sally’s 53 mm shell spans about one 51 mm runner height
before counting the legs. Make the landing narrow enough for her actual
reach to matter. Measure the turn from the trained walker targeting the
decoy and the return toward the landing. Use true contacts for strikes.
A sound starting cannot certify safety. Never enlarge the picture to sell
a hit. Prove both crossings on the chosen grades before setting the tide.

With zero remotes, sound the same decoy, board, drop, slow down and exit
on the near side, then run into the loop. Use the same server, momentum,
timers and win condition with any number of players. A pair can overlap
the sprint and pass. A lone player has to plan the exit before committing.
Size the runout and line lifetime from the measured solo landing and return,
including a margin for correction. If one body cannot do it, move the guide
or extend the common window. A ship can scout but cannot deliver the line.

## Play the fork on paper

Use eight beats and a pawn per player at the bank. Each beat choose one
move per pawn together. Wait anywhere, sound the shared single-use decoy
at the bank, board there, run bank → path → pad one edge, exit from air
to path, or drop from air. The plane crosses on beats 3 and 6 only.
Resolve movement and decoy first. Sally leaves through the fourth beat
after the sound, then returns. A drop at a crossing while she guards it loses the plane.
Otherwise a valid drop enables a catch. Check for a catch on the pad,
then lose any exposed runner there if Sally is back. Tide ends beat 8.
Try a hook valid only on the drop beat and a line valid for two extra beats.
These are ordering assumptions. Assume perfect aim, gait and braking.

| Moves by beat | Hook | Line |
| --- | --- | --- |
| Sound + board, run, run + drop | Save 3 | Save 3 |
| Sound + board, wait, run + drop, run | Caught 6 | Save 4 |
| Board alone, runner moves on 2 and 3, drop on 3 without sound | Strike 3 | Strike 3 |
| First row with drop delayed to 4 | Caught 6 | Caught 6 |
| Reset and restore drop on 3 | Save 3 | Save 3 |
| Board on 2, skip first pass, sound on 4, run twice and drop on 6 | Save 6 | Save 6 |
| Alone, sound, board, drop, exit, run on successive beats from 1 | Caught 6 | Save 5 |
| Alone, sound on 1, board on 2, wave off on 3 and drop on 6 | Strike 6 | Strike 6 |
| Both wait | Tide 8 | Tide 8 |

The hook rewards exact agreement but strands even a perfect lone pilot.
The line preserves the dangerous approach and lets a second decision fix
a small timing error. A whole missed pass still hurts.
After spending the decoy, a lone pilot may have to abandon the approach
and retry the hill. Waiting to sound it lets a pair take the later pass. Teach this on a
straight approach with room for two passes, then bend the next approach
behind a ridge so the runner must signal before the pilot sees the pad.

**Prediction.** After a visible miss, at least three of five new pairs
will change the lure timing or flight path without coaching and save the
runner on the next same-hill attempt. Swap roles and ask each to predict
where the other loses sight. Record both choices, miss side and result.
If they repeat the same inputs or cannot say why they missed, fix the
warning or sight line before tightening the tide. Test with sound muted
and with the engine loud. After a solo wave-off, verify a fresh decoy on
retry and a successful return on foot. Neither waiting nor overflight alone should ever win.
