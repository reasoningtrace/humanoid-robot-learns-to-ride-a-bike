"""De robot op zijn omafiets: het natuurkundige model en de omgeving waarin hij leert.

De robot heeft twee knoppen: de stuurhoek en de kracht op de trappers. Er is geen
motor, geen zijwieltje en geen verborgen steun. Alle fietsen worden tegelijk
doorgerekend met MuJoCo Warp, normaal op de grafische kaart.
"""
import math

import mujoco
import torch

# Maten van de fiets, in meters en radialen
WIELSTRAAL = 0.35
WIELBASIS = 1.10
NALOOP = 0.07
BALHOOFDHOEK = math.radians(22)              # ten opzichte van verticaal
SIN_BH, COS_BH = math.sin(BALHOOFDHOEK), math.cos(BALHOOFDHOEK)
VORK_X = WIELBASIS + NALOOP - WIELSTRAAL * math.tan(BALHOOFDHOEK)
CRANKLENGTE = 0.165
TRAPAS_X, TRAPAS_Z = 0.45, 0.29
OVERBRENGING = 2.3                           # wielomwentelingen per trapomwenteling

# Aandrijving, weerstand en besturing
STARTSNELHEID = 1.0                          # m/s
DOELSNELHEID = 3.0                           # m/s
MAX_KOPPEL = 40.0                            # Nm op de crank
MAX_VERMOGEN = 200.0                         # watt
LUCHTWEERSTAND = 0.36                        # kracht = dit getal x snelheid in het kwadraat
MAX_STUURHOEK = 0.8                          # rad

# Tijd en regels
TIJDSTAP = 0.005                             # s, stap van de simulatie
STAPPEN_PER_BESLUIT = 4                      # het netwerk beslist dus 50 keer per seconde
POGINGDUUR = 10.0                            # s
VALHOEK = math.radians(45)
MIN_AFSTAND = 20                             # m
BESLUITEN = int(POGINGDUUR / (TIJDSTAP * STAPPEN_PER_BESLUIT))

# Plek van elk gewricht in de standenlijst (qpos).
# 0-2 is de plaats, 3-6 de draaiing. In de snelhedenlijst (qvel) is het steeds 1 lager.
ACHTERWIEL, CRANK, STUUR, VOORWIEL = 7, 8, 9, 10


def stuuras_x(z):
    """Plaats van de schuine stuuras op hoogte z."""
    return WIELBASIS + NALOOP - z * math.tan(BALHOOFDHOEK)


def model_xml():
    """Beschrijving van fiets, robot en grond in het formaat van MuJoCo."""
    balhoofd_x = stuuras_x(0.95)
    r, vx = WIELSTRAAL, VORK_X
    # Let op: zonder angle="radian" leest MuJoCo hoekgrenzen in graden.
    return f"""
<mujoco model="omafiets_trappen">
  <compiler angle="radian"/>
  <option timestep="{TIJDSTAP}" integrator="implicitfast" cone="elliptic" impratio="10"
          iterations="15" ls_iterations="25"/>
  <default>
    <geom contype="0" conaffinity="0" condim="3" friction="1.0 .005 .0001"/>
  </default>
  <worldbody>
    <geom name="grond" type="plane" size="0 0 .05" contype="1" conaffinity="1"/>
    <body name="frame">
      <freejoint name="vrij"/>
      <inertial pos=".42 0 .53" mass="12.5" diaginertia=".85 1.8 1.05"/>
      <geom name="zadel" type="capsule" fromto=".12 0 .93 .30 0 .93" size=".05"
            contype="2" conaffinity="1"/>
      <body name="robot" pos=".2 0 0">
        <inertial pos=".08 0 1.17" mass="35" diaginertia="2.6 2.4 .7"/>
        <geom name="romp" type="capsule" fromto="0 0 1.08 .06 0 1.42" size=".12"
              contype="2" conaffinity="1"/>
        <geom name="hoofd" type="sphere" pos=".09 0 1.68" size=".11"
              contype="2" conaffinity="1"/>
      </body>
      <body name="achterwiel" pos="0 0 {r}">
        <joint name="achter" type="hinge" axis="0 1 0" frictionloss="1.0"/>
        <inertial pos="0 0 0" mass="2.2" diaginertia=".11 .21 .11"/>
        <geom name="achterband" type="ellipsoid" size="{r} .02 {r}"
              contype="2" conaffinity="1"/>
      </body>
      <body name="crank" pos="{TRAPAS_X} 0 {TRAPAS_Z}">
        <joint name="crank" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 0" mass="1.5" diaginertia=".03 .03 .03"/>
        <geom name="pedaal_r" type="capsule" size=".02" contype="2" conaffinity="1"
              fromto="{CRANKLENGTE} -.11 0 {CRANKLENGTE} -.19 0"/>
        <geom name="pedaal_l" type="capsule" size=".02" contype="2" conaffinity="1"
              fromto="{-CRANKLENGTE} .11 0 {-CRANKLENGTE} .19 0"/>
      </body>
      <body name="voorvork" pos="{vx} 0 {r}">
        <joint name="stuur" type="hinge" axis="{-SIN_BH} 0 {COS_BH}" range="-1.2 1.2"
               limited="true" damping=".3" armature=".01"/>
        <inertial pos="{(balhoofd_x - vx) * .7} 0 .42" mass="3" diaginertia=".12 .08 .06"/>
        <geom name="handvat_l" type="capsule" size=".02" contype="2" conaffinity="1"
              fromto="{.50 - vx} .28 {1.10 - r} {.72 - vx} .22 {1.12 - r}"/>
        <geom name="handvat_r" type="capsule" size=".02" contype="2" conaffinity="1"
              fromto="{.50 - vx} -.28 {1.10 - r} {.72 - vx} -.22 {1.12 - r}"/>
        <body name="voorwiel" pos="{WIELBASIS - vx} 0 0">
          <joint name="voor" type="hinge" axis="0 1 0" frictionloss="1.0"/>
          <inertial pos="0 0 0" mass="2" diaginertia=".10 .19 .10"/>
          <geom name="voorband" type="ellipsoid" size="{r} .02 {r}"
                contype="2" conaffinity="1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <equality>
    <!-- de ketting: het achterwiel draait altijd {OVERBRENGING} keer zo snel als de crank -->
    <joint name="ketting" joint1="achter" joint2="crank"
           polycoef="0 {OVERBRENGING} 0 0 0" solref=".01 1"/>
  </equality>
  <actuator>
    <position name="stuur" joint="stuur" kp="60" kv="4" forcerange="-25 25"/>
    <motor name="trappen" joint="crank" ctrllimited="true" ctrlrange="0 {MAX_KOPPEL}"/>
  </actuator>
</mujoco>"""


class FietsOmgeving:
    """Veel losse fietsen tegelijk, in de vorm die rsl_rl verwacht.

    toets=True          een gevallen fiets blijft liggen in plaats van opnieuw te starten
    zonder_trappen=True de trapkracht staat altijd op nul
    """

    def __init__(self, aantal, zaad=1, toets=False, zonder_trappen=False, apparaat="cuda:0"):
        import mujoco_warp as mjw
        import warp as wp

        self.wp, self.mjw = wp, mjw
        # Deze namen schrijft rsl_rl voor.
        self.num_envs = aantal
        self.num_actions = 2
        self.device = apparaat
        self.max_episode_length = BESLUITEN
        self.cfg = {}
        self.toets = toets
        self.zonder_trappen = zonder_trappen

        model = mujoco.MjModel.from_xml_string(model_xml())
        plekken = [model.joint(n).qposadr[0] for n in ("achter", "crank", "stuur", "voor")]
        assert plekken == [ACHTERWIEL, CRANK, STUUR, VOORWIEL]
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        with wp.ScopedDevice(apparaat):
            self.m = mjw.put_model(model)
            self.m.opt.warn_overflow = 0
            self.d = mjw.put_data(model, data, nworld=aantal, nconmax=14, njmax=64)
            # Zelfde geheugen als de simulatie, maar dan als PyTorch-tensor.
            self.stand = wp.to_torch(self.d.qpos)
            self.snelheid = wp.to_torch(self.d.qvel)
            self.opdracht = wp.to_torch(self.d.ctrl)
            self.warme_start = wp.to_torch(self.d.qacc_warmstart)
            self.kracht = wp.to_torch(self.d.xfrc_applied)
            # Op de grafische kaart nemen we de vier simulatiestappen een keer op.
            self.opname = None
            if str(apparaat).startswith("cuda"):
                with wp.ScopedCapture() as opname:
                    self._simuleer()
                self.opname = opname.graph

        self.loting = torch.Generator(device=apparaat)
        self.loting.manual_seed(zaad)
        self.episode_length_buf = torch.zeros(aantal, dtype=torch.long, device=apparaat)
        self.actie = torch.zeros(aantal, 2, device=apparaat)
        self.gevallen = torch.zeros(aantal, dtype=torch.bool, device=apparaat)
        self.teller = torch.zeros(3, device=apparaat, dtype=torch.long)  # pogingen, vallen, geslaagd
        self.arbeid = torch.zeros(aantal, device=apparaat)               # joule
        self.duw = torch.zeros(aantal, device=apparaat)                  # newton, naar links is plus
        self.herstart(torch.ones(aantal, dtype=torch.bool, device=apparaat))

    def _simuleer(self):
        for _ in range(STAPPEN_PER_BESLUIT):
            self.mjw.step(self.m, self.d)

    def herstart(self, welke):
        """Zet de aangewezen fietsen terug aan de start: rollend, en een beetje scheef."""
        lot = torch.rand(self.num_envs, 4, device=self.device, generator=self.loting) * 2 - 1
        hoeken = lot * math.radians(4)
        halve_helling, halve_koers, stuur = hoeken[:, 0] / 2, hoeken[:, 1] / 2, hoeken[:, 2]
        nul = torch.zeros_like(halve_helling)
        crank = lot[:, 3] * math.pi
        ch, sh = halve_helling.cos(), halve_helling.sin()
        ck, sk = halve_koers.cos(), halve_koers.sin()
        draai = STARTSNELHEID / WIELSTRAAL

        stand = torch.stack(
            [nul, nul, nul, ck * ch, ck * sh, sk * sh, sk * ch,
             crank * OVERBRENGING, crank, stuur, nul], -1)
        snelheid = torch.stack(
            [STARTSNELHEID * torch.cos(2 * halve_koers), STARTSNELHEID * torch.sin(2 * halve_koers),
             nul, nul, nul, nul,
             nul + draai, nul + draai / OVERBRENGING, nul, nul + draai], -1)

        rij = welke[:, None]
        self.stand.copy_(torch.where(rij, stand, self.stand))
        self.snelheid.copy_(torch.where(rij, snelheid, self.snelheid))
        self.warme_start.masked_fill_(rij, 0)
        self.actie = torch.where(rij, torch.zeros_like(self.actie), self.actie)
        self.episode_length_buf = torch.where(welke, 0, self.episode_length_buf)
        self.gevallen = self.gevallen & ~welke
        self.arbeid = torch.where(welke, torch.zeros_like(self.arbeid), self.arbeid)

    def helling_en_koers(self):
        """Hoe ver de fiets opzij helt en welke kant hij op rijdt, in radialen."""
        w, x, y, z = self.stand[:, 3:7].unbind(-1)
        helling = torch.atan2(2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
        koers = torch.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
        return helling, koers

    def get_observations(self):
        """Wat het netwerk te zien krijgt: twaalf getallen, exact en zonder camera."""
        from tensordict import TensorDict

        helling, koers = self.helling_en_koers()
        crank = self.stand[:, CRANK]
        gezien = torch.stack([
            helling * 5,
            self.snelheid[:, 3],                              # hoe snel hij omvalt
            koers * 2,
            self.snelheid[:, 5],                              # hoe snel hij draait
            self.stand[:, STUUR] * 3,
            self.snelheid[:, STUUR - 1] * 0.3,
            (self.stand[:, 1] * 0.5).clamp(-3, 3),            # afstand tot het midden van het pad
            self.snelheid[:, ACHTERWIEL - 1] * WIELSTRAAL / DOELSNELHEID,
            torch.sin(crank),
            torch.cos(crank),
            self.actie[:, 0],                                 # zijn vorige keuze
            self.actie[:, 1],
        ], -1)
        return TensorDict({"actor": gezien.clamp(-10, 10)}, batch_size=[self.num_envs])

    def step(self, actie):
        """Voer een besluit uit (0,02 s) en geef waarneming, beloning en einde terug."""
        actie = actie.clamp(-1, 1)
        verschil = actie - self.actie
        self.actie = actie.clone()
        rijdt = (~self.gevallen).float()

        # Trapkracht: nooit achteruit, hoogstens 40 Nm en hoogstens 200 watt.
        crank_snelheid = self.snelheid[:, CRANK - 1]
        koppel = torch.minimum(
            actie[:, 1].clamp_min(0) * MAX_KOPPEL,
            MAX_VERMOGEN / crank_snelheid.abs().clamp_min(0.1))
        koppel = koppel * rijdt * (0.0 if self.zonder_trappen else 1.0)
        self.opdracht[:, 0] = actie[:, 0] * MAX_STUURHOEK * rijdt
        self.opdracht[:, 1] = koppel
        self.arbeid = self.arbeid + koppel * crank_snelheid * 0.02

        # Luchtweerstand op de robot, plus de duw als die er is.
        v_vlak = self.snelheid[:, :2]
        self.kracht[:, 2, :2] = -LUCHTWEERSTAND * v_vlak.norm(dim=-1, keepdim=True) * v_vlak
        self.kracht[:, 2, 1] += self.duw

        if self.opname is not None:
            self.wp.capture_launch(self.opname)
        else:
            with self.wp.ScopedDevice(self.device):
                self._simuleer()
        self.episode_length_buf = self.episode_length_buf + 1

        helling, koers = self.helling_en_koers()
        val = (helling.abs() > VALHOEK) | ~torch.isfinite(helling)
        tijd_om = self.episode_length_buf >= BESLUITEN
        beloning = self._beloning(helling, koers, verschil, val)

        self.gevallen = self.gevallen | val
        klaar = val | tijd_om
        geslaagd = tijd_om & ~val & (self.stand[:, 0] >= MIN_AFSTAND)
        if self.toets:
            return self.get_observations(), beloning, klaar, {}
        self.teller += torch.stack([klaar.sum(), val.sum(), geslaagd.sum()])
        self.herstart(klaar)
        return self.get_observations(), beloning, klaar.long(), {"time_outs": tijd_om & ~val}

    def _beloning(self, helling, koers, verschil, val):
        """Punten voor rechtop, rechtdoor en vooruit. Min een punt voor vallen."""
        vx = self.snelheid[:, 0]
        punten = (
            1
            + torch.exp(-(helling / 0.15) ** 2)
            + torch.exp(-(koers / 0.3) ** 2)
            + 0.5 * torch.exp(-self.stand[:, 1] ** 2)
            + 1.5 * (vx / DOELSNELHEID).clamp(-1, 1)
            - 0.5 * (vx - DOELSNELHEID - 0.5).clamp_min(0)
            - 0.2 * verschil[:, 0] ** 2                       # niet rukken aan het stuur
            - 0.05 * verschil[:, 1] ** 2
            - 0.02 * self.snelheid[:, STUUR - 1] ** 2
        )
        return 0.02 * punten - 1.0 * val.float()
