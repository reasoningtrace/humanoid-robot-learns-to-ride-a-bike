# A humanoid robot learns to ride a bike

Can a robot in a simulation learn to ride an ordinary city bike on a laptop, without anyone showing it how? It has to steer and pedal by itself. A motor, training wheels or hidden support are not allowed.

On my laptop, the first successful ride came after 12 seconds of training and 8,614 falls. This repository has the code, the logs, the trained model and everything I simplified.

![The robot on its Dutch city bike](images/opening.jpg)

## What counts as success

I wrote this down before the first training run with pedals. It is in [CRITERIA.json](CRITERIA.json), translated from the Dutch original, and the criteria have not changed since. You can't check that from this repository, so you will have to take my word for it.

- **An attempt** lasts 10 seconds. The bike starts out rolling at 1 meter per second, slightly tilted.
- **A fall** is a lean of more than 45 degrees.
- **A success** is 10 seconds without falling and at least 20 meters forward.
- **The final test** is 1,000 new attempts in which the robot no longer learns anything.

## Results

1,024 bikes practiced at the same time. I did the training three times, each time with different random numbers (the seed).

| Training run | First successful ride | At least 90% succeed | Falls, all bikes together | Final test |
|---|---|---|---|---|
| p1 (seed 1), the one in the video | after 12.1 s | after 17.3 s | 8,614 | 1,000 of 1,000 |
| p2 (seed 2) | after 12.3 s | after 14.3 s | 7,417 | 1,000 of 1,000 |
| p2 (seed 3) | after 9.5 s | after 14.0 s | 6,687 | 1,000 of 1,000 |

The seconds are real clock time, without the roughly 6 seconds of startup. Those 12.1 seconds held 6.2 hours of simulated riding, across all bikes together. Run p1 took 43.3 seconds in total. After the first successful ride, not a single bike fell in p1. The two p2 runs were shorter: 60 rounds instead of 150.

In the final test, p1 pedaled at 60 watts and was going 3.5 meters per second after 10 seconds. Those are medians over the 1,000 attempts.

### Did the learning make the difference?

| Comparison | Successful out of 1,000 | What happens |
|---|---|---|
| Untrained network | 0 | falls after 1.3 s |
| Doing nothing | 0 | falls after 1.3 s |
| Steering and pedaling at random | 0 | falls after 1.3 s |
| Trained robot, pedal force set to zero | 0 | always falls, after 4.6 s |
| Robot that only learned to steer | 0 | stays up, but rolls to a stop after 5 meters |

The last row matters: without pedaling you don't always fall within 10 seconds. You just don't get far.

### A push from the side

After 4 seconds, the torso got a sideways push for 0.2 seconds. The robot had never practiced that. From 50 up to and including 600 newtons, all 1,000 bikes stayed up. At 800 and 1,000 newtons, all of them fell. I did not measure between 600 and 800.

## What is simplified

- The robot is a 35-kilo block fixed to the saddle. It can't fall off and it can't move its body.
- Arms and legs are not part of the simulation. The robot steers and pedals through two numbers: a steering angle and a force on the pedals.
- The pedal force is the same all the way around. A person has a dead spot, this robot doesn't. There is no freewheel either.
- The force is capped at 40 newton meters and 200 watts.
- It starts out rolling. It can't get on the bike or ride off from a standstill.
- The road is flat, straight and dry. There is no wind.
- It is given its exact lean, heading and speed. It doesn't have to see anything.
- This is a simulation. I have not tried it on a real robot.

## What went wrong

- **Picking up a block.** This was the first plan, with a robot arm. After nine training runs there was no proven success. Three of them got the final test, all three with 0 of 1,000.
- **Handlebars that were almost locked.** In the first bike version, still with a motor, 27% succeeded. The steering limit was written in radians, but MuJoCo read degrees. So the handlebars could only turn 1 degree.
- **Riding with a motor.** After that fix it succeeded 1,000 out of 1,000 times, after 7.8 seconds of learning. But a bike that drives itself is a scooter. So I started over, with pedals.
- **A push that never arrived.** In the first push test, the air resistance overwrote the push, so nothing had been pushed at all. I threw that measurement away and did it again.

![An untrained attempt, after the fall](images/fall.jpg)

The code of the block test and the motor version is not in this repository.

## Try it yourself

You need an NVIDIA graphics card. I used:

- a laptop with a GeForce RTX 5070 Ti (driver 621.24), an AMD Ryzen AI 9 HX 370 and 32 GB of memory
- Windows 11 and Python 3.12.13
- the versions in [requirements.txt](requirements.txt)
- Blender 5.1 for the pictures

Run everything from the main folder of this repository.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python code/train.py --name p1
python code/evaluate.py --model output/runs/p1/model_0150.pt
```

On Linux the second line is `source .venv/bin/activate`. I have not tried that.

The other training runs and tests:

```
python code/train.py --name p2_seed2 --seed 2 --iters 60
python code/train.py --name p2_seed3 --seed 3 --iters 60
python code/train.py --name steering_only --no_pedaling

python code/evaluate.py --controller straight
python code/evaluate.py --controller random
python code/evaluate.py --model model/p1_round_000.pt
python code/evaluate.py --model model/p1_round_150.pt --no_pedaling
python code/evaluate.py --model output/runs/steering_only/model_0150.pt --no_pedaling
python code/push_test.py
```

Without an NVIDIA card you can still test the included model on the processor: `python code/evaluate.py --model model/p1_round_150.pt --n 8 --device cpu`.

### What happened when I repeated it

I repeated the test on the same laptop, with a new, empty environment and the cleaned-up code. Seed 1 both times:

| | Original test | Repeat |
|---|---|---|
| First successful ride | after 12.1 s (round 34) | after 17.6 s (round 46) |
| At least 90% succeed | after 17.3 s | after 18.8 s |
| Falls | 8,614 | 8,679 |
| Whole training run | 43.3 s | 53.0 s |
| Final test | 1,000 of 1,000 | 1,000 of 1,000 |
| Power in the final test | 60 W | 53 W |
| Speed after 10 seconds | 3.5 m/s | 3.1 m/s |

So the robot learns it again, but not in exactly the same time. Expect the same on your machine. Learning time depends on your computer, and a graphics card does not always add numbers in the same order, so a run can go differently. A successful ride after 12 seconds is what I measured once, not a fixed number. The figures are in `results/p1_repeat/`.

Startup takes longer the first time, 39 seconds for me, because Warp still has to build its code.

**About the code.** I made the code readable after the test. The old and new versions were compared side by side on the processor: the model was the same, and three series of 260 decisions with 16 bikes gave exactly the same outcome. After that, one full training run with final test was done with the new code, see the table above. The other two seeds and the steering-only training were not repeated. With the Blender scripts, two single pictures were made again: the fall and the toppling field.

The code and data were in Dutch at first. File, folder, field and run names were translated on 29 December 2026; the numbers and the model files are unchanged. After the translation, the final test and the push test with the included model gave the same results as before. The Dutch version, including the original criteria file, is in the git history at commit f474150.

## What is in this repository

| Folder or file | Contents |
|---|---|
| `code/bike.py` | the bike, the robot, the physics and the reward |
| `code/ppo_config.py` | settings of the learning algorithm |
| `code/train.py` | the training |
| `code/evaluate.py` | the final test and the comparisons |
| `code/push_test.py` | the sideways push |
| `model/` | the network of p1 after round 0 (untrained), 20 and 150 (finished) |
| `results/` | a log (`log.csv`) and summary (`meta.json`) per training run, all test results in `eval/`, and my repeat in `p1_repeat/` |
| `blender/` | the scripts that drew the pictures, and `order.npy`: which bike stands where in the field |
| `images/` | three pictures |

The files in `results/` come from the original test, except `p1_repeat/`. That is why they mention folders that are not in this repository, such as `pedaling/runs/`. The file `p1_0020.json` is the result of p1 after round 20. The column `render_slot` shows whether a render was running on the graphics card at the same time; in these runs that was never the case. The cleaned-up code no longer writes that column.

## How the pictures were made

The simulation saves the position of every bike 50 times per second. The Blender scripts turn those positions into pictures. No fall was staged, and in the scripts everything runs at real speed. These things were chosen or added:

- **Legs and arms** are drawn. The feet follow the pedals from the simulation.
- **The opening** is attempt 324 of the network after round 20. I picked it because the robot wobbles for a long time. The shot stops after 6.25 seconds; after 6.38 seconds it has fallen.
- **The fall** is attempt 22 of the untrained network. It falls after 1.28 seconds, exactly the median of the 1,000 attempts.
- **The start** (shot `start`) is attempt 843 after round 20. It falls after 3.52 seconds of riding; the shot stops just before that.
- **The ride past the windmill** is attempt 350 of the trained network.
- **The field** is 1,024 real attempts. Each bike was simulated on its own and then placed in the field, so they can't hit each other. They are arranged by when they fall: the first to fall stands closest to the camera. The fall times themselves were not changed.
- **Standing still before the departure** is the frozen starting position. In the simulation the bike is already rolling at that point.

![The field with 1,024 bikes](images/field.jpg)

The saved positions are too large for this repository. You can make them yourself:

```
python code/evaluate.py --model model/p1_round_000.pt --out p1_0000
python code/evaluate.py --model model/p1_round_020.pt --out p1_0020
python code/evaluate.py --model model/p1_round_150.pt --out p1_0150
python code/evaluate.py --model model/p1_round_000.pt --n 1024 --out field_0000
python code/evaluate.py --model model/p1_round_150.pt --n 1024 --out field_0150

blender -b --python blender/bike_shots.py -- fall film
```

Each `.npz` file contains `Q` (the positions: time step, bike, 11 numbers), `success` (successful or not) and `fall_time` (the moment of falling). Blender makes separate pictures. You can turn them into a clip with ffmpeg:

```
ffmpeg -framerate 24 -i blender/frames/fall/%04d.png -c:v libx264 -crf 12 -pix_fmt yuv420p fall.mp4
```

## Sources

| What | Version | License |
|---|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco), physics | 4.2.0 | Apache-2.0 |
| [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), MuJoCo on the graphics card | 4.2.0 | Apache-2.0 |
| [NVIDIA Warp](https://github.com/NVIDIA/warp) | 1.20.1 | Apache-2.0 |
| [rsl_rl](https://github.com/leggedrobotics/rsl_rl), the learning algorithm | 5.5.2 | BSD-3-Clause |
| [PyTorch](https://github.com/pytorch/pytorch) | 2.14.1 | BSD-3-Clause, with parts under other licenses |
| [Blender](https://www.blender.org), the pictures | 5.1 | GPL |

The learning algorithm is called PPO: Schulman and others, [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017.

The bike, robot and landscape are original shapes. No models by others were used.

## License

Code, measurements, model and pictures are available under the [MIT license](LICENSE).

## Video

This test is part of a video by [Reasoning Trace](https://www.youtube.com/@reasoningtrace): [Ik leer een humanoid fietsen. Het ging 8.614 keer mis](https://www.youtube.com/watch?v=-63wQGDhEec&list=PLNHdq-_t3PUc). The video is in Dutch.

There is also an English version, on the channel [Reasoning Trace (English)](https://www.youtube.com/@ReasoningTraces): [I Gave an AI Robot a Bike. 8,614 Falls Later...](https://youtu.be/AwTFCyr25OQ).
