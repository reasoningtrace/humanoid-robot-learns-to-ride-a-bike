"""Duw de getrainde robot opzij en kijk of hij overeind blijft.

    python code/duwtest.py

Na vier seconden krijgt de romp 0,2 seconde lang een zijwaartse duw. De helft van de
fietsen wordt naar links geduwd, de andere helft naar rechts. Dit is nooit geoefend.
"""
import argparse
import json
from pathlib import Path

import torch

from fiets import BESLUITEN, MIN_AFSTAND, FietsOmgeving
from leerinstellingen import laad_netwerk

HIER = Path(__file__).resolve().parent.parent
KRACHTEN = (0, 50, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000)  # newton
AANTAL = 1000
ZAAD = 777
DUW_BEGIN, DUW_EIND = 200, 210               # in besluiten van 0,02 s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(HIER / "model" / "p1_ronde_150.pt"))
    p.add_argument("--apparaat", default="cuda:0", help="cuda:0, of cpu (traag)")
    opties = p.parse_args()

    omgeving = FietsOmgeving(AANTAL, ZAAD, toets=True, apparaat=opties.apparaat)
    netwerk = laad_netwerk(omgeving, opties.model)
    kant = torch.tensor([1.0, -1.0], device=opties.apparaat).repeat(AANTAL // 2)
    allemaal = torch.ones(AANTAL, dtype=torch.bool, device=opties.apparaat)
    uitslag = []

    for kracht in KRACHTEN:
        with torch.inference_mode():
            omgeving.herstart(allemaal)
            waarneming = omgeving.get_observations()
            for t in range(BESLUITEN):
                omgeving.duw = kant * kracht if DUW_BEGIN <= t < DUW_EIND else kant * 0
                waarneming, *_ = omgeving.step(netwerk(waarneming))
            geslaagd = ~omgeving.gevallen & (omgeving.stand[:, 0] >= MIN_AFSTAND)
        uitslag.append(dict(duw_newton=kracht, duur_s=0.2, geslaagd=int(geslaagd.sum()),
                            gevallen=int(omgeving.gevallen.sum()), van=AANTAL))
        print(uitslag[-1], flush=True)

    doel = HIER / "uitvoer" / "eval" / "duw.json"
    doel.parent.mkdir(parents=True, exist_ok=True)
    doel.write_text(json.dumps(uitslag, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
