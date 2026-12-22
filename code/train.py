"""Leer de robot fietsen, vanaf nul.

    python code/train.py --naam p1

Schrijft naar uitvoer/runs/<naam>/: log.csv (een regel per ronde), meta.json
(samenvatting) en de modellen. Heeft een NVIDIA-kaart nodig.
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

from fiets import FietsOmgeving
from leerinstellingen import instellingen

UITVOER = Path(__file__).resolve().parent.parent / "uitvoer" / "runs"
KOLOMMEN = ("ronde klok_leren_s stappen gesimuleerd_uur pogingen valpartijen geslaagd "
            "slaagpct_deze_ronde std snelheid_gem").split()


def lees_opties():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--naam", required=True)
    p.add_argument("--envs", type=int, default=1024, help="aantal fietsen tegelijk")
    p.add_argument("--iters", type=int, default=150, help="aantal leerrondes")
    p.add_argument("--stappen", type=int, default=32, help="besluiten per fiets per ronde")
    p.add_argument("--geen_trap", action="store_true", help="leer alleen sturen, zonder trapkracht")
    p.add_argument("--zaad", type=int, default=1)
    return p.parse_args()


def main():
    opties = lees_opties()
    torch.manual_seed(opties.zaad)
    map_ = UITVOER / opties.naam
    map_.mkdir(parents=True)                 # stopt als de naam al bestaat

    omgeving = FietsOmgeving(opties.envs, opties.zaad, zonder_trappen=opties.geen_trap)
    runner = OnPolicyRunner(
        omgeving, instellingen(opties.iters, opties.stappen, opties.zaad), None, "cuda:0")

    def bewaar(ronde):
        inhoud = {"actor": runner.alg.get_policy().state_dict(), "iter": ronde}
        torch.save(inhoud, map_ / f"model_{ronde:04d}.pt")

    bewaar(0)
    logbestand = open(map_ / "log.csv", "w", newline="")
    log = csv.writer(logbestand)
    log.writerow(KOLOMMEN)

    ronde = 0
    vorige = [0, 0, 0]
    eerste_geslaagd = None
    eerste_90pct = None
    leer_ronde = runner.alg.update

    def leer_en_log():
        """Doe een gewone leerronde en schrijf daarna op hoe het ervoor staat."""
        nonlocal ronde, vorige, eerste_geslaagd, eerste_90pct
        verlies = leer_ronde()
        snelheid = omgeving.snelheid[:, 0].mean().item()
        torch.cuda.synchronize()
        ronde += 1
        klok = time.time() - begin_leren
        pogingen, vallen, geslaagd = omgeving.teller.tolist()
        stappen = ronde * opties.stappen * opties.envs
        nieuw = pogingen - vorige[0]
        pct = 100 * (geslaagd - vorige[2]) / max(nieuw, 1)
        std = runner.alg.get_policy().output_std.mean().item()
        rij = [ronde, round(klok, 2), stappen, round(stappen * 0.02 / 3600, 2),
               pogingen, vallen, geslaagd, round(pct, 1), round(std, 3), round(snelheid, 2)]
        if geslaagd and not eerste_geslaagd:
            eerste_geslaagd = rij
        if pct >= 90 and nieuw >= 50 and not eerste_90pct:
            eerste_90pct = rij
        vorige = [pogingen, vallen, geslaagd]
        log.writerow(rij)
        logbestand.flush()
        if ronde <= 80 or ronde % 5 == 0:
            bewaar(ronde)
        return verlies

    runner.alg.update = leer_en_log
    opstarten = time.time() - BEGIN
    begin_leren = time.time()
    runner.learn(opties.iters, init_at_random_ep_len=False)
    torch.cuda.synchronize()
    leertijd = time.time() - begin_leren
    bewaar(opties.iters)
    logbestand.close()

    pogingen, vallen, geslaagd = omgeving.teller.tolist()
    stappen = opties.iters * opties.stappen * opties.envs
    meta = dict(
        args=vars(opties),
        start=datetime.fromtimestamp(BEGIN).isoformat(timespec="seconds"),
        opstarten_s=round(opstarten, 2),
        leren_s=round(leertijd, 2),
        stappen=stappen,
        gesimuleerd_uur=round(stappen * 0.02 / 3600, 2),
        pogingen=pogingen,
        valpartijen=vallen,
        geslaagd=geslaagd,
        eerste_geslaagde_ronde=eerste_geslaagd,
        eerste_ronde_90pct=eerste_90pct,
        vram_mb=torch.cuda.max_memory_reserved() // 2**20,
    )
    (map_ / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
