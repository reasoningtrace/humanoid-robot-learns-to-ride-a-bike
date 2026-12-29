"""De eindtest: 1.000 nieuwe pogingen, zonder leren en zonder toeval in de keuzes.

    python code/evalueer.py --model model/p1_ronde_150.pt --uit p1_0150
    python code/evalueer.py --stuur recht            niets doen
    python code/evalueer.py --stuur toeval           willekeurig sturen en trappen

Met --uit komen er twee bestanden in uitvoer/eval/: een .json met de uitslag en een
.npz met elke stand van elke fiets. Die .npz is groot en is nodig voor de beelden.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiets import BESLUITEN, MIN_AFSTAND, FietsOmgeving
from leerinstellingen import laad_netwerk

UITVOER = Path(__file__).resolve().parent.parent / "uitvoer" / "eval"


def lees_opties():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model")
    p.add_argument("--stuur", default="net", choices=["net", "recht", "toeval"])
    p.add_argument("--geen_trap", action="store_true", help="zet de trapkracht op nul")
    p.add_argument("--n", type=int, default=1000, help="aantal pogingen")
    p.add_argument("--zaad", type=int, default=12345)
    p.add_argument("--uit", help="naam van de uitvoerbestanden")
    p.add_argument("--apparaat", default="cuda:0", help="cuda:0, of cpu (traag)")
    opties = p.parse_args()
    if opties.stuur == "net" and not opties.model:
        p.error("geef --model, of kies --stuur recht of --stuur toeval")
    return opties


def rijd(omgeving, netwerk, stuur):
    """Laat alle fietsen tien seconden rijden. Geeft standen, valtijden en grootste helling."""
    n, apparaat = omgeving.num_envs, omgeving.device
    waarneming = omgeving.get_observations()
    standen = [omgeving.stand.cpu().numpy().copy()]
    valtijd = torch.full((n,), float("inf"), device=apparaat)
    grootste_helling = torch.zeros(n, device=apparaat)
    with torch.inference_mode():
        for t in range(BESLUITEN):
            if netwerk:
                actie = netwerk(waarneming, stochastic_output=False)
            elif stuur == "toeval":
                actie = torch.rand(n, 2, device=apparaat) * 2 - 1
            else:
                actie = torch.zeros(n, 2, device=apparaat)
            lag_al = omgeving.gevallen.clone()
            waarneming, *_ = omgeving.step(actie)
            valtijd[omgeving.gevallen & ~lag_al] = (t + 1) * 0.02
            standen.append(omgeving.stand.cpu().numpy().copy())
            if t >= 100:                     # na 2 seconden
                helling = omgeving.helling_en_koers()[0].abs()
                grootste_helling = torch.maximum(grootste_helling, helling)
    return np.array(standen), valtijd.cpu().numpy(), grootste_helling.cpu().numpy()


def mediaan(waarden, cijfers):
    """Afgeronde mediaan, of None als er niets te meten is."""
    return round(float(np.median(waarden)), cijfers) if len(waarden) else None


def main():
    opties = lees_opties()
    omgeving = FietsOmgeving(opties.n, opties.zaad, toets=True,
                             zonder_trappen=opties.geen_trap, apparaat=opties.apparaat)
    torch.manual_seed(opties.zaad)
    netwerk = laad_netwerk(omgeving, opties.model) if opties.stuur == "net" else None
    standen, valtijd, grootste_helling = rijd(omgeving, netwerk, opties.stuur)

    gevallen = omgeving.gevallen.cpu().numpy()
    afstand, zijwaarts = standen[-1][:, 0], standen[-1][:, 1]
    geslaagd = ~gevallen & (afstand >= MIN_AFSTAND)
    vermogen = omgeving.arbeid.cpu().numpy() / 10
    eindsnelheid = omgeving.snelheid[:, 0].cpu().numpy()

    uitslag = dict(
        stuur=opties.stuur,
        geen_trap=opties.geen_trap,
        model=opties.model,
        pogingen=opties.n,
        zaad=opties.zaad,
        geslaagd=int(geslaagd.sum()),
        pct=round(100 * geslaagd.mean(), 1),
        gevallen=int(gevallen.sum()),
        overeind_maar_geen_20m=int((~gevallen & ~geslaagd).sum()),
        mediane_tijd_tot_val_s=mediaan(valtijd[gevallen], 2),
        gem_vermogen_W=mediaan(vermogen[geslaagd], 1),
        eindsnelheid_ms=mediaan(eindsnelheid[geslaagd], 2),
        mediaan_afstand_m=mediaan(afstand, 1),
        zijafwijking_mediaan_m=mediaan(abs(zijwaarts[geslaagd]), 2),
        max_helling_na_2s_mediaan_graden=mediaan(np.degrees(grootste_helling[geslaagd]), 1),
    )
    print(json.dumps(uitslag, indent=1))
    if opties.uit:
        UITVOER.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(UITVOER / f"{opties.uit}.npz", Q=standen, goed=geslaagd, valt=valtijd)
        (UITVOER / f"{opties.uit}.json").write_text(json.dumps(uitslag, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
