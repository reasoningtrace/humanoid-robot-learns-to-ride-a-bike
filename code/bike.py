"""The robot on its Dutch city bike: the physics model and the environment it learns in.

The robot has two controls: the steering angle and the force on the pedals. There is
no motor, no training wheels and no hidden support. All bikes are simulated at the same
time with MuJoCo Warp, normally on the graphics card.
"""
import math

import mujoco
import torch

# Bike dimensions, in meters and radians
WHEEL_RADIUS = 0.35
WHEELBASE = 1.10
TRAIL = 0.07
HEAD_ANGLE = math.radians(22)                # measured from vertical
SIN_HA, COS_HA = math.sin(HEAD_ANGLE), math.cos(HEAD_ANGLE)
FORK_X = WHEELBASE + TRAIL - WHEEL_RADIUS * math.tan(HEAD_ANGLE)
CRANK_LENGTH = 0.165
BOTTOM_BRACKET_X, BOTTOM_BRACKET_Z = 0.45, 0.29
GEAR_RATIO = 2.3                             # wheel turns per crank turn

# Drive, resistance and steering
START_SPEED = 1.0                            # m/s
TARGET_SPEED = 3.0                           # m/s
MAX_TORQUE = 40.0                            # Nm at the crank
MAX_POWER = 200.0                            # watts
AIR_DRAG = 0.36                              # force = this number x speed squared
MAX_STEER_ANGLE = 0.8                        # rad

# Time and rules
TIME_STEP = 0.005                            # s, one step of the simulation
STEPS_PER_DECISION = 4                       # so the network decides 50 times per second
ATTEMPT_DURATION = 10.0                      # s
FALL_ANGLE = math.radians(45)
MIN_DISTANCE = 20                            # m
DECISIONS = int(ATTEMPT_DURATION / (TIME_STEP * STEPS_PER_DECISION))

# Index of each joint in the list of positions (qpos).
# 0-2 is the location, 3-6 the rotation. In the list of velocities (qvel) each index is 1 lower.
REAR_WHEEL, CRANK, STEERING, FRONT_WHEEL = 7, 8, 9, 10


def steering_axis_x(z):
    """Position of the slanted steering axis at height z."""
    return WHEELBASE + TRAIL - z * math.tan(HEAD_ANGLE)


def model_xml():
    """Description of the bike, robot and ground in the MuJoCo format."""
    head_x = steering_axis_x(0.95)
    r, vx = WHEEL_RADIUS, FORK_X
    # Note: without angle="radian" MuJoCo reads joint limits in degrees.
    return f"""
<mujoco model="city_bike_pedaling">
  <compiler angle="radian"/>
  <option timestep="{TIME_STEP}" integrator="implicitfast" cone="elliptic" impratio="10"
          iterations="15" ls_iterations="25"/>
  <default>
    <geom contype="0" conaffinity="0" condim="3" friction="1.0 .005 .0001"/>
  </default>
  <worldbody>
    <geom name="ground" type="plane" size="0 0 .05" contype="1" conaffinity="1"/>
    <body name="frame">
      <freejoint name="free"/>
      <inertial pos=".42 0 .53" mass="12.5" diaginertia=".85 1.8 1.05"/>
      <geom name="saddle" type="capsule" fromto=".12 0 .93 .30 0 .93" size=".05"
            contype="2" conaffinity="1"/>
      <body name="robot" pos=".2 0 0">
        <inertial pos=".08 0 1.17" mass="35" diaginertia="2.6 2.4 .7"/>
        <geom name="torso" type="capsule" fromto="0 0 1.08 .06 0 1.42" size=".12"
              contype="2" conaffinity="1"/>
        <geom name="head" type="sphere" pos=".09 0 1.68" size=".11"
              contype="2" conaffinity="1"/>
      </body>
      <body name="rear_wheel" pos="0 0 {r}">
        <joint name="rear" type="hinge" axis="0 1 0" frictionloss="1.0"/>
        <inertial pos="0 0 0" mass="2.2" diaginertia=".11 .21 .11"/>
        <geom name="rear_tire" type="ellipsoid" size="{r} .02 {r}"
              contype="2" conaffinity="1"/>
      </body>
      <body name="crank" pos="{BOTTOM_BRACKET_X} 0 {BOTTOM_BRACKET_Z}">
        <joint name="crank" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 0" mass="1.5" diaginertia=".03 .03 .03"/>
        <geom name="pedal_r" type="capsule" size=".02" contype="2" conaffinity="1"
              fromto="{CRANK_LENGTH} -.11 0 {CRANK_LENGTH} -.19 0"/>
        <geom name="pedal_l" type="capsule" size=".02" contype="2" conaffinity="1"
              fromto="{-CRANK_LENGTH} .11 0 {-CRANK_LENGTH} .19 0"/>
      </body>
      <body name="front_fork" pos="{vx} 0 {r}">
        <joint name="steering" type="hinge" axis="{-SIN_HA} 0 {COS_HA}" range="-1.2 1.2"
               limited="true" damping=".3" armature=".01"/>
        <inertial pos="{(head_x - vx) * .7} 0 .42" mass="3" diaginertia=".12 .08 .06"/>
        <geom name="grip_l" type="capsule" size=".02" contype="2" conaffinity="1"
              fromto="{.50 - vx} .28 {1.10 - r} {.72 - vx} .22 {1.12 - r}"/>
        <geom name="grip_r" type="capsule" size=".02" contype="2" conaffinity="1"
              fromto="{.50 - vx} -.28 {1.10 - r} {.72 - vx} -.22 {1.12 - r}"/>
        <body name="front_wheel" pos="{WHEELBASE - vx} 0 0">
          <joint name="front" type="hinge" axis="0 1 0" frictionloss="1.0"/>
          <inertial pos="0 0 0" mass="2" diaginertia=".10 .19 .10"/>
          <geom name="front_tire" type="ellipsoid" size="{r} .02 {r}"
                contype="2" conaffinity="1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <equality>
    <!-- the chain: the rear wheel always turns {GEAR_RATIO} times as fast as the crank -->
    <joint name="chain" joint1="rear" joint2="crank"
           polycoef="0 {GEAR_RATIO} 0 0 0" solref=".01 1"/>
  </equality>
  <actuator>
    <position name="steering" joint="steering" kp="60" kv="4" forcerange="-25 25"/>
    <motor name="pedaling" joint="crank" ctrllimited="true" ctrlrange="0 {MAX_TORQUE}"/>
  </actuator>
</mujoco>"""


class BikeEnv:
    """Many separate bikes at once, in the form rsl_rl expects.

    test=True         a fallen bike stays down instead of starting again
    no_pedaling=True  the pedal force is always zero
    """

    def __init__(self, count, seed=1, test=False, no_pedaling=False, device="cuda:0"):
        import mujoco_warp as mjw
        import warp as wp

        self.wp, self.mjw = wp, mjw
        # These names are required by rsl_rl.
        self.num_envs = count
        self.num_actions = 2
        self.device = device
        self.max_episode_length = DECISIONS
        self.cfg = {}
        self.test = test
        self.no_pedaling = no_pedaling

        model = mujoco.MjModel.from_xml_string(model_xml())
        positions = [model.joint(n).qposadr[0] for n in ("rear", "crank", "steering", "front")]
        assert positions == [REAR_WHEEL, CRANK, STEERING, FRONT_WHEEL]
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        with wp.ScopedDevice(device):
            self.m = mjw.put_model(model)
            self.m.opt.warn_overflow = 0
            self.d = mjw.put_data(model, data, nworld=count, nconmax=14, njmax=64)
            # Same memory as the simulation, viewed as PyTorch tensors.
            self.pose = wp.to_torch(self.d.qpos)
            self.velocity = wp.to_torch(self.d.qvel)
            self.control = wp.to_torch(self.d.ctrl)
            self.warm_start = wp.to_torch(self.d.qacc_warmstart)
            self.force = wp.to_torch(self.d.xfrc_applied)
            # On the graphics card the four simulation steps are recorded once and replayed.
            self.recording = None
            if str(device).startswith("cuda"):
                with wp.ScopedCapture() as recording:
                    self._simulate()
                self.recording = recording.graph

        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(seed)
        self.episode_length_buf = torch.zeros(count, dtype=torch.long, device=device)
        self.action = torch.zeros(count, 2, device=device)
        self.fallen = torch.zeros(count, dtype=torch.bool, device=device)
        self.counter = torch.zeros(3, device=device, dtype=torch.long)   # attempts, falls, successful
        self.work = torch.zeros(count, device=device)                    # joules
        self.push = torch.zeros(count, device=device)                    # newtons, positive is to the left
        self.restart(torch.ones(count, dtype=torch.bool, device=device))

    def _simulate(self):
        for _ in range(STEPS_PER_DECISION):
            self.mjw.step(self.m, self.d)

    def restart(self, which):
        """Put the selected bikes back at the start: rolling, and slightly tilted."""
        draw = torch.rand(self.num_envs, 4, device=self.device, generator=self.rng) * 2 - 1
        angles = draw * math.radians(4)
        half_lean, half_heading, steer = angles[:, 0] / 2, angles[:, 1] / 2, angles[:, 2]
        zero = torch.zeros_like(half_lean)
        crank = draw[:, 3] * math.pi
        ch, sh = half_lean.cos(), half_lean.sin()
        ck, sk = half_heading.cos(), half_heading.sin()
        spin = START_SPEED / WHEEL_RADIUS

        pose = torch.stack(
            [zero, zero, zero, ck * ch, ck * sh, sk * sh, sk * ch,
             crank * GEAR_RATIO, crank, steer, zero], -1)
        velocity = torch.stack(
            [START_SPEED * torch.cos(2 * half_heading), START_SPEED * torch.sin(2 * half_heading),
             zero, zero, zero, zero,
             zero + spin, zero + spin / GEAR_RATIO, zero, zero + spin], -1)

        row = which[:, None]
        self.pose.copy_(torch.where(row, pose, self.pose))
        self.velocity.copy_(torch.where(row, velocity, self.velocity))
        self.warm_start.masked_fill_(row, 0)
        self.action = torch.where(row, torch.zeros_like(self.action), self.action)
        self.episode_length_buf = torch.where(which, 0, self.episode_length_buf)
        self.fallen = self.fallen & ~which
        self.work = torch.where(which, torch.zeros_like(self.work), self.work)

    def lean_and_heading(self):
        """How far the bike leans sideways and which way it is heading, in radians."""
        w, x, y, z = self.pose[:, 3:7].unbind(-1)
        lean = torch.atan2(2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
        heading = torch.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
        return lean, heading

    def get_observations(self):
        """What the network gets to see: twelve numbers, exact and without a camera."""
        from tensordict import TensorDict

        lean, heading = self.lean_and_heading()
        crank = self.pose[:, CRANK]
        observed = torch.stack([
            lean * 5,
            self.velocity[:, 3],                              # how fast it is tipping over
            heading * 2,
            self.velocity[:, 5],                              # how fast it is turning
            self.pose[:, STEERING] * 3,
            self.velocity[:, STEERING - 1] * 0.3,
            (self.pose[:, 1] * 0.5).clamp(-3, 3),             # distance from the center of the path
            self.velocity[:, REAR_WHEEL - 1] * WHEEL_RADIUS / TARGET_SPEED,
            torch.sin(crank),
            torch.cos(crank),
            self.action[:, 0],                                # its previous choice
            self.action[:, 1],
        ], -1)
        return TensorDict({"actor": observed.clamp(-10, 10)}, batch_size=[self.num_envs])

    def step(self, action):
        """Carry out one decision (0.02 s) and return observation, reward and end of attempt."""
        action = action.clamp(-1, 1)
        change = action - self.action
        self.action = action.clone()
        riding = (~self.fallen).float()

        # Pedal force: never backwards, at most 40 Nm and at most 200 watts.
        crank_speed = self.velocity[:, CRANK - 1]
        torque = torch.minimum(
            action[:, 1].clamp_min(0) * MAX_TORQUE,
            MAX_POWER / crank_speed.abs().clamp_min(0.1))
        torque = torque * riding * (0.0 if self.no_pedaling else 1.0)
        self.control[:, 0] = action[:, 0] * MAX_STEER_ANGLE * riding
        self.control[:, 1] = torque
        self.work = self.work + torque * crank_speed * 0.02

        # Air resistance on the robot, plus the push if there is one.
        v_ground = self.velocity[:, :2]
        self.force[:, 2, :2] = -AIR_DRAG * v_ground.norm(dim=-1, keepdim=True) * v_ground
        self.force[:, 2, 1] += self.push

        if self.recording is not None:
            self.wp.capture_launch(self.recording)
        else:
            with self.wp.ScopedDevice(self.device):
                self._simulate()
        self.episode_length_buf = self.episode_length_buf + 1

        lean, heading = self.lean_and_heading()
        fall = (lean.abs() > FALL_ANGLE) | ~torch.isfinite(lean)
        time_up = self.episode_length_buf >= DECISIONS
        reward = self._reward(lean, heading, change, fall)

        self.fallen = self.fallen | fall
        done = fall | time_up
        successful = time_up & ~fall & (self.pose[:, 0] >= MIN_DISTANCE)
        if self.test:
            return self.get_observations(), reward, done, {}
        self.counter += torch.stack([done.sum(), fall.sum(), successful.sum()])
        self.restart(done)
        return self.get_observations(), reward, done.long(), {"time_outs": time_up & ~fall}

    def _reward(self, lean, heading, change, fall):
        """Points for staying upright, straight and moving forward. Minus one point for falling."""
        vx = self.velocity[:, 0]
        points = (
            1
            + torch.exp(-(lean / 0.15) ** 2)
            + torch.exp(-(heading / 0.3) ** 2)
            + 0.5 * torch.exp(-self.pose[:, 1] ** 2)
            + 1.5 * (vx / TARGET_SPEED).clamp(-1, 1)
            - 0.5 * (vx - TARGET_SPEED - 0.5).clamp_min(0)
            - 0.2 * change[:, 0] ** 2                         # no jerking the handlebars
            - 0.05 * change[:, 1] ** 2
            - 0.02 * self.velocity[:, STEERING - 1] ** 2
        )
        return 0.02 * points - 1.0 * fall.float()
