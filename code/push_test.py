"""Push the trained robot sideways and see whether it stays up.

    python code/push_test.py

After four seconds the torso gets a sideways push for 0.2 seconds. Half of the bikes
are pushed to the left, the other half to the right. This was never practiced.
"""
import argparse
import json
from pathlib import Path

import torch

from bike import DECISIONS, MIN_DISTANCE, BikeEnv
from ppo_config import load_network

ROOT = Path(__file__).resolve().parent.parent
FORCES = (0, 50, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000)    # newtons
COUNT = 1000
SEED = 777
PUSH_START, PUSH_END = 200, 210              # in decisions of 0.02 s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "model" / "p1_round_150.pt"))
    p.add_argument("--device", default="cuda:0", help="cuda:0, or cpu (slow)")
    options = p.parse_args()

    env = BikeEnv(COUNT, SEED, test=True, device=options.device)
    network = load_network(env, options.model)
    side = torch.tensor([1.0, -1.0], device=options.device).repeat(COUNT // 2)
    everyone = torch.ones(COUNT, dtype=torch.bool, device=options.device)
    result = []

    for force in FORCES:
        with torch.inference_mode():
            env.restart(everyone)
            observation = env.get_observations()
            for t in range(DECISIONS):
                env.push = side * force if PUSH_START <= t < PUSH_END else side * 0
                observation, *_ = env.step(network(observation))
            successful = ~env.fallen & (env.pose[:, 0] >= MIN_DISTANCE)
        result.append(dict(push_newton=force, duration_s=0.2, successful=int(successful.sum()),
                           fallen=int(env.fallen.sum()), out_of=COUNT))
        print(result[-1], flush=True)

    target = ROOT / "output" / "eval" / "push.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
