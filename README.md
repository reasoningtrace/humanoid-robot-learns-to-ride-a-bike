# Een robot leert fietsen

*A simulated humanoid on a Dutch city bike learns to steer and pedal from scratch, with no motor, no training wheels and no example to copy. On one laptop, the first successful ride came after 12 seconds of training and 8,614 falls. This repository holds the code, the logs, the trained model and everything we simplified; the rest is in Dutch.*

Bij de video [Ik leer een AI-robot fietsen. Het ging 8.614 keer mis](https://www.youtube.com/watch?v=-63wQGDhEec&list=PLNHdq-_t3PUc) van [Reasoning Trace](https://www.youtube.com/@reasoningtrace).

![De robot op zijn omafiets](beeld/opening.jpg)

## Wat we wilden weten

Kan een robot in een simulatie leren fietsen op een gewone laptop, zonder dat iemand hem voordoet hoe het moet? Hij moet zelf sturen en zelf trappen. Een motor, zijwieltjes of een verborgen steun zijn niet toegestaan.

## De maatstaf

Voor de eerste training met trappen hebben we opgeschreven wanneer het telt. Dat staat in [MAATSTAF.json](MAATSTAF.json) en is daarna niet aangepast. Aan deze repo kun je dat niet controleren; daarin moet je ons geloven.

- **Een poging** duurt 10 seconden. De fiets begint rollend op 1 meter per seconde, een beetje scheef.
- **Een val** is een helling van meer dan 45 graden.
- **Geslaagd** is 10 seconden niet vallen en minstens 20 meter vooruitkomen.
- **De eindtest** is 1.000 nieuwe pogingen, waarbij de robot niets meer leert.

## De uitslag

Er oefenden 1.024 fietsen tegelijk. We hebben de training drie keer gedaan, steeds met andere toevalsgetallen (het zaad).

| Training | Eerste geslaagde rit | Minstens 90% slaagt | Valpartijen | Eindtest |
|---|---|---|---|---|
| p1 (zaad 1), deze zie je in de video | na 12,1 s | na 17,3 s | 8.614 | 1.000 van 1.000 |
| p2 (zaad 2) | na 12,3 s | na 14,3 s | 7.417 | 1.000 van 1.000 |
| p2 (zaad 3) | na 9,5 s | na 14,0 s | 6.687 | 1.000 van 1.000 |

De seconden zijn echte kloktijd, zonder de ongeveer 6 seconden opstarten. In die 12,1 seconden zat 6,2 uur aan gesimuleerd fietsen, over alle fietsen bij elkaar. Training p1 liep in totaal 43,3 seconden. Na de eerste geslaagde rit viel er in p1 geen enkele fiets meer. De twee p2-trainingen waren korter: 60 rondes in plaats van 150.

In de eindtest trapte p1 gemiddeld 60 watt en reed hij na 10 seconden 3,5 meter per seconde. Dat zijn medianen over de 1.000 pogingen.

### Ligt het echt aan het leren?

| Vergelijking | Geslaagd van 1.000 | Wat er gebeurt |
|---|---|---|
| Ongetraind netwerk | 0 | valt na 1,3 s |
| Niets doen | 0 | valt na 1,3 s |
| Willekeurig sturen en trappen | 0 | valt na 1,3 s |
| Getrainde robot, trapkracht op nul | 0 | valt altijd, na 4,6 s |
| Robot die alleen leerde sturen | 0 | blijft overeind, maar rolt uit na 5 meter |

De laatste regel is belangrijk: zonder trappen val je dus niet altijd binnen 10 seconden. Je komt alleen niet ver.

### Een duw opzij

Na 4 seconden kreeg de romp 0,2 seconde lang een duw van opzij. Dat had de robot nooit geoefend. Van 50 tot en met 600 newton bleven alle 1.000 fietsen overeind. Bij 800 en 1.000 newton viel alles. Tussen 600 en 800 hebben we niet gemeten.

## Wat er in deze repo staat

| Map of bestand | Inhoud |
|---|---|
| `code/fiets.py` | de fiets, de robot, de natuurkunde en de beloning |
| `code/leerinstellingen.py` | instellingen van het leeralgoritme |
| `code/train.py` | de training |
| `code/evalueer.py` | de eindtest en de vergelijkingen |
| `code/duwtest.py` | de duw opzij |
| `model/` | het netwerk van p1 na ronde 0 (ongetraind), 20 en 150 (klaar) |
| `resultaten/` | logboek (`log.csv`) en samenvatting (`meta.json`) per training, alle uitslagen in `eval/`, en onze herhaling in `p1_nagedaan/` |
| `blender/` | de scripts waarmee de beelden zijn getekend, en `orde.npy`: welke fiets waar in het veld staat |
| `beeld/` | drie beelden |

De bestanden in `resultaten/` komen uit onze oorspronkelijke proef, behalve `p1_nagedaan/`. Daarom staan er nog oude mapnamen in, zoals `trappen/runs/`. Het bestand `p1_0020.json` is de uitslag van p1 na ronde 20. De kolom `render_slot` laat zien of er tegelijk een render op de videokaart liep; in deze trainingen was dat nooit zo. De opgeschoonde code schrijft die kolom niet meer.

## Zelf nadoen

Je hebt een NVIDIA-videokaart nodig. Wij gebruikten:

- laptop met een GeForce RTX 5070 Ti (driver 621.24), AMD Ryzen AI 9 HX 370 en 32 GB geheugen
- Windows 11 en Python 3.12.13
- de versies in [requirements.txt](requirements.txt)
- Blender 5.1 voor de beelden

Voer alles uit vanuit de hoofdmap van deze repo.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python code/train.py --naam p1
python code/evalueer.py --model uitvoer/runs/p1/model_0150.pt
```

Op Linux is de tweede regel `source .venv/bin/activate`. Dat hebben we niet geprobeerd.

De andere trainingen en tests:

```
python code/train.py --naam p2_zaad2 --zaad 2 --iters 60
python code/train.py --naam p2_zaad3 --zaad 3 --iters 60
python code/train.py --naam alleen_sturen --geen_trap

python code/evalueer.py --stuur recht
python code/evalueer.py --stuur toeval
python code/evalueer.py --model model/p1_ronde_000.pt
python code/evalueer.py --model model/p1_ronde_150.pt --geen_trap
python code/evalueer.py --model uitvoer/runs/alleen_sturen/model_0150.pt --geen_trap
python code/duwtest.py
```

Zonder NVIDIA-kaart kun je het bijgeleverde model wel testen, op de processor: `python code/evalueer.py --model model/p1_ronde_150.pt --n 8 --apparaat cpu`.

### Wat er bij ons uitkwam toen we het nadeden

We hebben deze repo zelf nagedaan op dezelfde laptop, met een nieuwe, lege omgeving en de opgeschoonde code. Beide keren zaad 1:

| | Oorspronkelijke proef | Nagedaan |
|---|---|---|
| Eerste geslaagde rit | na 12,1 s (ronde 34) | na 17,6 s (ronde 46) |
| Minstens 90% slaagt | na 17,3 s | na 18,8 s |
| Valpartijen | 8.614 | 8.679 |
| Hele training | 43,3 s | 53,0 s |
| Eindtest | 1.000 van 1.000 | 1.000 van 1.000 |
| Vermogen in de eindtest | 60 W | 53 W |
| Snelheid na 10 seconden | 3,5 m/s | 3,1 m/s |

De robot leert het dus opnieuw, maar niet in precies dezelfde tijd. Verwacht dat bij jou ook. Leertijd hangt af van je computer, en een videokaart telt niet altijd in dezelfde volgorde op, waardoor een training anders kan lopen. Een geslaagde rit na 12 seconden is wat wij een keer maten, geen vast getal. De cijfers staan in `resultaten/p1_nagedaan/`.

De eerste keer duurt het opstarten langer, bij ons 39 seconden, omdat Warp dan zijn rekencode nog moet maken.

**Over de code.** We hebben de code na de proef leesbaar gemaakt. De oude en de nieuwe versie zijn op de processor naast elkaar gezet: het model was gelijk, en in drie reeksen van 260 besluiten met 16 fietsen kwam er exact hetzelfde uit. Daarna is met de nieuwe code een volledige training met eindtest gedraaid, zie de tabel hierboven. De andere twee zaden, de training met alleen sturen en de volledige duwtest zijn niet opnieuw gedraaid. Van de Blender-scripts zijn twee losse beelden opnieuw gemaakt: de val en het vallende veld.

## Wat vereenvoudigd is

- De robot is een blok van 35 kilo dat vastzit op het zadel. Hij kan er niet af vallen en niet meebewegen met zijn lijf.
- Armen en benen doen niet mee in de simulatie. De robot stuurt en trapt via twee getallen: een stuurhoek en een kracht op de trappers.
- De trapkracht is de hele omwenteling gelijk. Een mens heeft een dood punt, deze robot niet. Er is ook geen vrijloop.
- De kracht is begrensd op 40 newtonmeter en 200 watt.
- Hij begint rollend. Zelf opstappen en wegrijden uit stilstand kan hij niet.
- De weg is vlak, recht en droog. Er is geen wind.
- Hij krijgt zijn helling, koers en snelheid exact door. Hij hoeft niets te zien.
- Dit is een simulatie. We hebben het niet op een echte robot geprobeerd.

## Hoe de beelden zijn gemaakt

De simulatie slaat van elke fiets 50 keer per seconde de stand op. De Blender-scripts zetten die standen om in beeld. Er is geen val nagespeeld en in de scripts loopt alles op echte snelheid. Wel hebben we gekozen en neergezet:

- **Benen en armen** zijn getekend. De voeten volgen de trappers uit de simulatie.
- **De opening** is poging 324 van het netwerk na ronde 20. Die is uitgezocht omdat de robot lang slingert. Het shot stopt na 6,25 seconden; na 6,38 seconden is hij gevallen.
- **De val** is poging 22 van het ongetrainde netwerk. Die valt na 1,28 seconden, precies de mediaan van de 1.000 pogingen.
- **De start** (shot `start`) is poging 843 na ronde 20. Het shot stopt voordat hij valt, na 3,52 seconden rijden.
- **De rit langs de molen** is poging 350 van het getrainde netwerk.
- **Het veld** bestaat uit 1.024 echte pogingen. Elke fiets is los gesimuleerd en daarna in het veld gezet, dus ze kunnen elkaar niet raken. We hebben ze op valmoment neergezet: wie het eerst valt, staat het dichtst bij de camera. De valtijden zelf zijn niet veranderd.
- **Stilstand voor het vertrek** is de bevroren beginstand. In de simulatie rolt de fiets dan al.

![Het veld met 1.024 fietsen](beeld/veld.jpg)

De opgeslagen standen zijn te groot voor deze repo. Zo maak je ze zelf:

```
python code/evalueer.py --model model/p1_ronde_000.pt --uit p1_0000
python code/evalueer.py --model model/p1_ronde_020.pt --uit p1_0020
python code/evalueer.py --model model/p1_ronde_150.pt --uit p1_0150
python code/evalueer.py --model model/p1_ronde_000.pt --n 1024 --uit veld_0000
python code/evalueer.py --model model/p1_ronde_150.pt --n 1024 --uit veld_0150

blender -b --python blender/fietsproef.py -- val film
```

Elk `.npz`-bestand bevat `Q` (de standen: tijdstap, fiets, 11 getallen), `goed` (geslaagd of niet) en `valt` (het moment van vallen). Blender maakt losse beelden. Een filmpje maak je daarna met ffmpeg:

```
ffmpeg -framerate 24 -i blender/frames/val/%04d.png -c:v libx264 -crf 12 -pix_fmt yuv420p val.mp4
```

## Wat mislukte

- **Een blokje oppakken.** Dit was ons eerste plan, met een robotarm. Na negen trainingen hadden we geen bewezen succes. Drie ervan kregen de eindtest, alle drie met 0 van 1.000.
- **Een stuur dat bijna vastzat.** In de eerste fietsversie, nog met motor, slaagde 27%. De grens van het stuur stond in radialen, maar MuJoCo las graden. Het stuur kon daardoor maar 1 graad draaien.
- **Fietsen met een motor.** Na die reparatie slaagde hij 1.000 van de 1.000 keer, al na 7,8 seconden leren. Maar een fiets die zichzelf aandrijft is een scooter. Daarom zijn we opnieuw begonnen, met trappers.
- **Een duw die niet aankwam.** Bij de eerste duwtest overschreef de luchtweerstand de duw. Er was dus nooit geduwd. Die meting is weggegooid en opnieuw gedaan.

![Een ongetrainde poging, na de val](beeld/val.jpg)

De code van de blokjesproef en de motorversie zit niet in deze repo.

## Bronnen

| Wat | Versie | Licentie |
|---|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco), natuurkunde | 4.2.0 | Apache-2.0 |
| [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), MuJoCo op de videokaart | 4.2.0 | Apache-2.0 |
| [NVIDIA Warp](https://github.com/NVIDIA/warp) | 1.20.1 | Apache-2.0 |
| [rsl_rl](https://github.com/leggedrobotics/rsl_rl), het leeralgoritme | 5.5.2 | BSD-3-Clause |
| [PyTorch](https://github.com/pytorch/pytorch) | 2.14.1 | BSD-3-Clause, met delen onder andere licenties |
| [Blender](https://www.blender.org), de beelden | 5.1 | GPL |

Het leeralgoritme heet PPO: Schulman en anderen, [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017.

Fiets, robot en landschap zijn eigen vormen. Er zijn geen modellen van anderen gebruikt.

## Licentie

Code, meetgegevens, model en beelden vallen onder de [MIT-licentie](LICENSE).
