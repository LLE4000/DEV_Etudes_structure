# -*- coding: utf-8 -*-
"""L'audit du 23/12/2026, béton armé, les POUTRES (et ce qu'elles envoient à « Taux d'armature ») : pour chaque constat, l'état
qui était faux, ses bornes et une relation générale balayée sur des états tirés au sort (graines fixes). Les valeurs attendues
sont calculées ICI, à la main, sans rien reprendre des moteurs ; chaque contrôle rougit quand on retire sa correction (essayé
dans une copie détachée).

BETO-03 · les armatures latérales d'une poutre envoyée au taux d'armature : n par face = ⌈écart / 30⌉ − 1, l'écart entre les
  axes RÉELS des lits 1 (c + Ø_étrier + Ø/2 de chaque parement) — ce que la poutre dessine et compte. L = 6 m, les barres
  s'arrêtent à c = 3 cm des abouts : 5,94 m ; un Ø10 pèse 7850·π·0,010²/4 = 0,6165 kg/m :
    20 × 40 par défaut, 2Ø16, étrier Ø10 : 40 − 2 × (3 + 1,0 + 0,8) = 30,4 > 30 → 1 par face : 2 × 5,94 × 0,6165 = 7,32 kg ;
      4Ø16 : 4 × 5,94 × 1,5783 = 37,50 kg ; étriers 15,02 kg ; total 59,84 kg (avant : aucune latérale, 52,52 kg) ;
    30 × 70, 3Ø20 et 2Ø16, étrier Ø8 : 70 − 4,8 − 4,6 = 60,6 → 2 par face, 14,65 kg (avant : 1, compté entre les axes de calcul) ;
    30 × 100, 2Ø16, étrier Ø10 : 90,4 → 3 par face, 21,97 kg (avant : 2).
  Le lien écrit entre les deux calculs : barres du taux = Σ (kg/m de la section × l) − c × (kg/m de la première + de la dernière).

    /usr/bin/python3.12 tests/test_audit2_poutre.py
"""
import copy
import html
import json
import math
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import commun as C  # noqa: E402
from api_web import poutre as PO  # noqa: E402
from api_web import routeur as RT  # noqa: E402
from api_web import taux as TX  # noqa: E402
from beton.poutre import entree as EP  # noqa: E402
from beton.poutre import moteur as MB  # noqa: E402
from beton.taux import depuis_poutre as DP  # noqa: E402
from beton.taux import moteur as MT  # noqa: E402

OK, KO = [], []
S = ["sections", 0]


def chk(nom, cond, info=""):
    """Un contrôle : ``cond`` est une fonction (ce qui lève est un échec, dit) ou une valeur."""
    try:
        bon = bool(cond() if callable(cond) else cond)
    except Exception as e:  # noqa: BLE001 — une clé absente (la correction retirée) est un contrôle rouge, pas un arrêt
        bon, info = False, f"{type(e).__name__} : {e}"
    (OK if bon else KO).append((nom, info))
    print(("OK   " if bon else "KO   ") + nom + ("" if bon else f"  | {str(info)[:300]}"))


def proche(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def net(fragment):
    """Le texte d'un fragment HTML, comme l'œil le lit."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment)))


def req(**q):
    """Une requête de l'écran, par le routeur ; le refus est une erreur."""
    r = json.loads(RT.traiter(json.dumps(q)))
    assert r.get("ok"), r.get("erreur")
    return r


def saisie(*champs, etat=None):
    """Une poutre saisie comme à l'écran (api_web/poutre.modifier) ; chaque saisie doit passer."""
    e = etat if etat is not None else PO.nouvel_etat()
    for chemin, valeur in champs:
        m = PO.modifier(e, chemin, valeur)
        assert m is None, (chemin, valeur, m)
    return e


def m_lin(d):
    """La masse linéique d'une barre (kg/m) : 7 850 kg/m³."""
    return 7850 * math.pi * (d / 1000.0) ** 2 / 4


# ====================================================================== BETO-03
print("\n=== BETO-03 · une poutre envoyée au taux d'armature garde ses armatures latérales ===")


def laterales_main(h, c, etr, inf, sup):
    """Les latérales par face, à la main : autant qu'il en faut pour ne pas laisser plus de 30 cm entre deux barres."""
    ecart = h - (c + etr / 10 + inf / 20) - (c + etr / 10 + sup / 20)
    n = 0
    while ecart / (n + 1) > 30 + 1e-9:
        n += 1
    return n, ecart


def envoyee(e):
    """(la poutre reçue par « Taux d'armature », son calcul), par le bouton de l'écran."""
    etat = TX.normaliser(PO.transmettre(copy.deepcopy(e), "taux", "24/12/2026")["etat"])
    p = etat["poutres"][0]
    return etat, p, MT.calculer({k: v for k, v in p.items() if k != "verrou"})


def par_troncon(p, x):
    """Les latérales par face à l'abscisse x (m) de la poutre reçue."""
    return sum(b["n"] for b in p["barres"] if b["famille"] == "peau" and (b["de"] is None or b["de"] <= x) and (b["a"] is None or x <= b["a"]))


ALLUME = ((["taux", "actif"], True), (S + ["longueur"], "6"))
ETATS3 = (((), 1, 7.32, 59.84), (((["b"], "30"), (["h"], "70"), (S + ["inf", 0, "n"], "3"), (S + ["inf", 0, "d"], "20"), (S + ["etriers", 0, "d"], "8")), 2, 14.65, 93.26),
          (((["b"], "30"), (["h"], "100")), 3, 21.97, 92.62))
vus3 = []
for champs, n, kg, total in ETATS3:
    etat3, p3, r3 = envoyee(saisie(*champs, *ALLUME))
    vus3.append((par_troncon(p3, 3.0), round(sum(x["masse"] for x in r3["reperes"] if x["sorte"] == "barre" and x["famille"] == "peau"), 2),
                 round(r3["totaux"]["masse"], 2)))
chk("BETO-03 · les états du constat, 6 m : la poutre par défaut (20 × 40) arrive avec 1 latérale par face, 7,32 kg, 59,84 kg d'acier (avant : aucune, 52,52) ; "
    "30 × 70 : 2 par face, 14,65 kg ; 30 × 100 : 3 par face, 21,97 kg", vus3 == [(n, kg, t) for _, n, kg, t in ETATS3], vus3)
e3 = saisie(*ALLUME)
chk("BETO-03 · les deux écrans disent la même chose : « Latérales 2 Ø10 » dans la poutre, une ligne « Peau » de 7,3 kg dans la note reçue (avant : aucune)",
    lambda: "Latérales 2 Ø10" in net(PO.resultat(copy.deepcopy(e3))["volets"]).replace("\xa0", " ")
    and re.search(r"Peau\s*7,3\s*kg", net(TX.resultat(envoyee(e3)[0])["resultat"]).replace("\xa0", " ")))
rnd = random.Random(2312)
faux3, liens3, n3, vues = [], [], 0, set()
while n3 < 300:
    b, h, c, etr = rnd.choice((20, 25, 30, 40)), rnd.randint(30, 150), rnd.choice((2.5, 3.0, 3.5, 4.0)), rnd.choice((8, 10, 12))
    secs = [(rnd.randint(2, 4), rnd.choice((12, 16, 20, 25)), 2, rnd.choice((12, 16, 20)), rnd.choice((1.0, 2.0, 3.0, 4.0))) for _ in range(rnd.choice((1, 1, 2, 3)))]
    attendues = [laterales_main(h, c, etr, i, s) for _, i, _, s, _ in secs]
    if any(abs(x / 30 - round(x / 30)) < 1e-6 for _, x in attendues):
        continue                                                      # (juste au multiple : l'arrondi du flottant décide)
    n3 += 1
    p = EP.nouvelle_poutre()
    p.update(b=float(b), h=float(h), enrobage=c)
    p["sections"] = [dict(EP.nouvelle_section("ABC"[k]), inf=[{"n": ni, "d": di}], sup=[{"n": ns, "d": ds}], etriers=[{"type": "etrier", "d": etr}])
                     for k, (ni, di, ns, ds, _) in enumerate(secs)]
    longueurs = [x[4] for x in secs]
    q = DP.convertir(p, longueurs)
    x0 = [sum(longueurs[:k]) + longueurs[k] / 2 for k in range(len(secs))]
    recues = [par_troncon(q, x) for x in x0]
    vues |= {n for n, _ in attendues}
    if recues != [n for n, _ in attendues] or recues != [s["geometrie"]["laterales"]["n"] for s in MB.verifier(p)["sections"]]:
        faux3.append((b, h, c, etr, secs, recues, attendues))
    kg_m = [ni * m_lin(di) + ns * m_lin(ds) + 2 * n * m_lin(10) for (ni, di, ns, ds, _), (n, _) in zip(secs, attendues)]
    barres = sum(r["masse"] for r in MT.calculer(q)["reperes"] if r["sorte"] == "barre")
    if not proche(barres, sum(k * x for k, x in zip(kg_m, longueurs)) - c / 100 * (kg_m[0] + kg_m[-1])):
        liens3.append((b, h, c, etr, secs, barres))
chk(f"BETO-03 · {n3} poutres tirées au sort (h de 30 à 150 cm, 1 à 3 sections, L ≤ 12 m, de 0 à {max(vues)} latérales par face) : autant de latérales des deux côtés, celles "
    "du compte à la main (avant : une de moins par face dans 8 % des cas)", not faux3 and vues >= {0, 1, 2, 3, 4}, faux3[:2])
chk("BETO-03 · … et le lien écrit entre les deux masses est tenu à 10⁻⁹ (avant : rompu pour 10 % des poutres, jusqu'à 17 % d'acier en moins)", not liens3, liens3[:2])
chk("BETO-03 · des latérales IMPOSÉES dans la poutre arrivent telles quelles (2 Ø12 par face), et aucune quand on en impose zéro",
    lambda: [(x["n"], x["d"]) for x in envoyee(saisie((S + ["laterales", "n"], "2"), (S + ["laterales", "d"], "12"), *ALLUME))[1]["barres"] if x["famille"] == "peau"] == [(2, 12)]
    and not any(x["famille"] == "peau" for x in envoyee(saisie((["h"], "100"), (S + ["laterales", "n"], "0"), *ALLUME))[1]["barres"]))


print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
