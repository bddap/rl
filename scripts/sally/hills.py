"""Reconstruct the frozen hill readouts from the level actor and selected mutations."""

import hashlib
import json
import random
import sys
from pathlib import Path


def stride(i):
    return i % 66 >= 31 and (i % 66 - 31) % 7 != 0


def perturb(rng, weights, sigma, active):
    return [w + rng.gauss(0, sigma) if active(i) else w for i, w in enumerate(weights)]


def replay(weights, seed, count, selected, draw):
    rng = random.Random(seed)
    for generation in range(max(selected) + 1):
        # Unselected siblings consume the same random stream.
        children = [draw(rng, weights, generation, j) for j in range(count)]
        if generation in selected:
            weights = children[selected[generation]]
    return weights


def climb(rng, weights, _g, j):
    row = rng.randrange(6)
    return perturb(rng, weights, (0.005, 0.01, 0.017, 0.03)[j % 4],
                   lambda i: stride(i) and (j < 4 or i // 66 == row))


def refine(rng, weights, g, j, *, scale=(0.003, 0.008, 0.015, 0.028), group=4):
    row = rng.randrange(6)
    active = (stride, lambda i: i % 66 < 31, lambda i: i // 66 == row, lambda i: True)
    return perturb(rng, weights, scale[j % len(scale)], active[(g + j // group) % 4])


def readouts(level):
    start = replay([w * 0.7 for w in level], 15030449, 12,
                   {4: 0, 5: 6, 6: 9, 9: 3, 10: 9},
                   lambda r, w, g, j: perturb(r, w, (0.04, 0.08, 0.14)[j % 3], stride))
    bank = replay(start, 15030450, 8,
                  {0: 0, 1: 6, 2: 7, 4: 0, 5: 0, 6: 4, 7: 4, 8: 4, 12: 0, 13: 5},
                  lambda r, w, g, j: perturb(r, w, (0.01, 0.02, 0.04, 0.065)[j % 4], stride))
    selection = {4: 6, 5: 0, 7: 5, 13: 7, 18: 4}
    slope = replay(bank, 15030451, 8, selection, climb)
    downhill = replay(bank, 15030451, 8, selection | {20: 7, 25: 6}, climb)
    front = replay(slope, 15030452, 8, {0: 2, 1: 5, 4: 0, 5: 4, 8: 0, 9: 0},
                   lambda r, w, g, j: perturb(r, w, (0.015, 0.03, 0.055, 0.08)[j % 4],
                                              stride if j < 4 else lambda i: i % 66 < 31))
    back = downhill.copy()
    # Rear-high traverse starts from the sixth hinge’s forward gravity trim.
    back[5 * 66 + 20] += 1.5
    uphill = replay(downhill, 15030458, 9,
                    {2: 0, 6: 8, 7: 8, 8: 0, 9: 7, 10: 7, 11: 6, 15: 1, 16: 1, 18: 1,
                     20: 1, 21: 0, 25: 1, 27: 3, 29: 0, 31: 0},
                    lambda r, w, g, j: refine(r, w, g + 1, j, scale=(0.003, 0.008, 0.015), group=1))
    uphill = replay(uphill, 15030459, 9, {0: 5, 1: 4, 2: 0},
                    lambda r, w, g, j: refine(r, w, g, j, scale=(0.002, 0.005, 0.011), group=1))
    return dict(uphill=uphill, uphill_hz=1.7, downhill=downhill,
                front_high=replay(front, 15030455, 10, {0: 3, 1: 2, 2: 3, 3: 4}, refine),
                back_high=replay(back, 15030456, 10, {0: 9, 1: 6, 2: 3, 3: 0}, refine))


if __name__ == "__main__":
    source = Path(sys.argv[1]).read_bytes()
    if hashlib.sha256(source).hexdigest() != "9c61087567adbb125517dbbb428e9b42c224562524ee150ad62747ca6f2310c8":
        sys.exit("Expected the frozen seed 66 policy")
    actor = json.loads(source)
    actor["hills"] = readouts(actor["weights"])
    sys.stdout.write(json.dumps(actor, separators=(",", ":")))
