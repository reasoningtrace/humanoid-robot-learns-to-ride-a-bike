"""The final test: 1,000 new attempts, without learning and without randomness in the choices.

    python code/evaluate.py --model model/p1_round_150.pt --out p1_0150
    python code/evaluate.py --controller straight      do nothing
    python code/evaluate.py --controller random        steer and pedal at random

With --out you get two files in output/eval/: a .json with the result and an .npz
with every position of every bike. That .npz is large and is needed for the pictures.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bike import DECISIONS, MIN_DISTANCE, BikeEnv
from ppo_config import load_network

OUTPUT = Path(__file__).resolve().parent.parent / "output" / "eval"


def read_options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model")
    p.add_argument("--controller", default="net", choices=["net", "straight", "random"])
    p.add_argument("--no_pedaling", action="store_true", help="set the pedal force to zero")
    p.add_argument("--n", type=int, default=1000, help="number of attempts")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", help="name of the output files")
    p.add_argument("--device", default="cuda:0", help="cuda:0, or cpu (slow)")
    options = p.parse_args()
    if options.controller == "net" and not options.model:
        p.error("give --model, or choose --controller straight or --controller random")
    return options


def ride(env, network, controller):
    """Let all bikes ride for ten seconds. Returns positions, fall times and largest lean."""
    n, device = env.num_envs, env.device
    observation = env.get_observations()
    poses = [env.pose.cpu().numpy().copy()]
    fall_time = torch.full((n,), float("inf"), device=device)
    largest_lean = torch.zeros(n, device=device)
    with torch.inference_mode():
        for t in range(DECISIONS):
            if network:
                action = network(observation, stochastic_output=False)
            elif controller == "random":
                action = torch.rand(n, 2, device=device) * 2 - 1
            else:
                action = torch.zeros(n, 2, device=device)
            already_down = env.fallen.clone()
            observation, *_ = env.step(action)
            fall_time[env.fallen & ~already_down] = (t + 1) * 0.02
            poses.append(env.pose.cpu().numpy().copy())
            if t >= 100:                     # after 2 seconds
                lean = env.lean_and_heading()[0].abs()
                largest_lean = torch.maximum(largest_lean, lean)
    return np.array(poses), fall_time.cpu().numpy(), largest_lean.cpu().numpy()


def median(values, digits):
    """Rounded median, or None if there is nothing to measure."""
    return round(float(np.median(values)), digits) if len(values) else None


def main():
    options = read_options()
    env = BikeEnv(options.n, options.seed, test=True,
                  no_pedaling=options.no_pedaling, device=options.device)
    torch.manual_seed(options.seed)
    network = load_network(env, options.model) if options.controller == "net" else None
    poses, fall_time, largest_lean = ride(env, network, options.controller)

    fallen = env.fallen.cpu().numpy()
    distance, sideways = poses[-1][:, 0], poses[-1][:, 1]
    successful = ~fallen & (distance >= MIN_DISTANCE)
    power = env.work.cpu().numpy() / 10
    final_speed = env.velocity[:, 0].cpu().numpy()

    result = dict(
        controller=options.controller,
        no_pedaling=options.no_pedaling,
        model=options.model,
        attempts=options.n,
        seed=options.seed,
        successful=int(successful.sum()),
        pct=round(100 * successful.mean(), 1),
        fallen=int(fallen.sum()),
        upright_but_under_20m=int((~fallen & ~successful).sum()),
        median_time_to_fall_s=median(fall_time[fallen], 2),
        median_avg_power_W=median(power[successful], 1),
        median_final_speed_ms=median(final_speed[successful], 2),
        median_distance_m=median(distance, 1),
        median_sideways_drift_m=median(abs(sideways[successful]), 2),
        median_max_lean_after_2s_deg=median(np.degrees(largest_lean[successful]), 1),
    )
    print(json.dumps(result, indent=1))
    if options.out:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUTPUT / f"{options.out}.npz", Q=poses, success=successful, fall_time=fall_time)
        (OUTPUT / f"{options.out}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
