"""Teach the robot to ride a bike, from scratch.

    python code/train.py --name p1

Writes to output/runs/<name>/: log.csv (one row per round), meta.json (summary)
and the models. Needs an NVIDIA card.
"""
import time

BEGIN = time.time()

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from bike import BikeEnv
from ppo_config import settings

OUTPUT = Path(__file__).resolve().parent.parent / "output" / "runs"
COLUMNS = ("round training_clock_s steps simulated_hours attempts falls successful "
           "success_pct_this_round std mean_speed").split()


def read_options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--envs", type=int, default=1024, help="number of bikes at the same time")
    p.add_argument("--iters", type=int, default=150, help="number of learning rounds")
    p.add_argument("--steps", type=int, default=32, help="decisions per bike per round")
    p.add_argument("--no_pedaling", action="store_true", help="learn steering only, without pedal force")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def main():
    options = read_options()
    torch.manual_seed(options.seed)
    folder = OUTPUT / options.name
    folder.mkdir(parents=True)               # stops if the name already exists

    env = BikeEnv(options.envs, options.seed, no_pedaling=options.no_pedaling)
    runner = OnPolicyRunner(
        env, settings(options.iters, options.steps, options.seed), None, "cuda:0")

    def save(round_no):
        contents = {"actor": runner.alg.get_policy().state_dict(), "iter": round_no}
        torch.save(contents, folder / f"model_{round_no:04d}.pt")

    save(0)
    log_file = open(folder / "log.csv", "w", newline="")
    log = csv.writer(log_file)
    log.writerow(COLUMNS)

    round_no = 0
    previous = [0, 0, 0]
    first_success = None
    first_90pct = None
    learning_update = runner.alg.update

    def learn_and_log():
        """Do a normal learning round, then write down how things stand."""
        nonlocal round_no, previous, first_success, first_90pct
        loss = learning_update()
        velocity = env.velocity[:, 0].mean().item()
        torch.cuda.synchronize()
        round_no += 1
        clock = time.time() - learning_start
        attempts, falls, successful = env.counter.tolist()
        steps = round_no * options.steps * options.envs
        new = attempts - previous[0]
        pct = 100 * (successful - previous[2]) / max(new, 1)
        std = runner.alg.get_policy().output_std.mean().item()
        row = [round_no, round(clock, 2), steps, round(steps * 0.02 / 3600, 2),
               attempts, falls, successful, round(pct, 1), round(std, 3), round(velocity, 2)]
        if successful and not first_success:
            first_success = row
        if pct >= 90 and new >= 50 and not first_90pct:
            first_90pct = row
        previous = [attempts, falls, successful]
        log.writerow(row)
        log_file.flush()
        if round_no <= 80 or round_no % 5 == 0:
            save(round_no)
        return loss

    runner.alg.update = learn_and_log
    startup = time.time() - BEGIN
    learning_start = time.time()
    runner.learn(options.iters, init_at_random_ep_len=False)
    torch.cuda.synchronize()
    learning_time = time.time() - learning_start
    save(options.iters)
    log_file.close()

    attempts, falls, successful = env.counter.tolist()
    steps = options.iters * options.steps * options.envs
    meta = dict(
        args=vars(options),
        start=datetime.fromtimestamp(BEGIN).isoformat(timespec="seconds"),
        startup_s=round(startup, 2),
        training_s=round(learning_time, 2),
        steps=steps,
        simulated_hours=round(steps * 0.02 / 3600, 2),
        attempts=attempts,
        falls=falls,
        successful=successful,
        first_successful_round=first_success,
        first_round_90pct=first_90pct,
        vram_mb=torch.cuda.max_memory_reserved() // 2**20,
    )
    (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
