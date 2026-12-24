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

BETO-05 · l'étoile du sélecteur d'armatures : la plus petite section qui tient, se pose et ne rend rien non conforme. À la main,
  par défaut (C30/37, γ_s 1,5, 2Ø16 en haut), étrier Ø8 tous les 15 cm, le lit à y = ⌈c + Ø_étr + Ø/2 + 1 cm⌉ au ½ cm, d = h − y :
  acier A_s ≥ M / (500/1,5 · 0,9·d) ; enrobage c + Ø_étr ≥ Ø + 10 mm (EN 1992-1-1 § 4.4.1.2(3), Δc_dev = 10) ; hauteur
  √(M / (12,96·b·0,1709)) + y ≤ h :
    40 × 60, c 2,5, M 220 : 1 346 mm² en Ø20 (d 54,5), 1 358 en Ø25 (d 54). 3Ø25 (1 473) : 25 + 8 = 33 mm < 35 → 5Ø20 (1 571) ;
    30 × 80, c 2,5, M 294 : 1 315 et 1 324 mm², la même chose → 5Ø20 ;
    40 × 60, c 3, M 258 : 1 593 mm² en Ø20 (d 54), 1 607 en Ø32 (d 53,5). 2Ø32 (1 608) : 38 mm < 42, et 54,0 + 6,5 = 60,5 > 60 cm
      → 6Ø20 (1 885 ; 38 ≥ 30, 54,0 + 6,0 = 60,0) ;
    40 × 60, c 2,5, M 226, 6Ø20 déjà posées et conformes : 1 382 mm² → 5Ø20 (avant : 3Ø25, « Non conforme »).

BETO-11 · « Ajouter une poutre » reprend les options de la poutre ouverte (docs/site/MODELES_DIMENSIONNEMENT.md § 7). À la main,
  jeu de pose 2 cm, arrondi 1 cm, c 3 cm, étrier Ø10 : y = ⌈3 + 1,0 + Ø/2 + 2⌉ ; A_s = M / (500/γ_s · 0,9·d) :
    40 × 60, 4Ø20 (1 256,6 mm²), M 200 : y = 7, d = 53, 1 257,9 mm² → 100,1 %, V2 comme V1 (avant V2 : d = 54, 98,2 %, conforme) ;
    30 × 50, 3Ø16 (603,2), M 78 : d = 43, 604,7 → 100,2 % ; 30 × 40, 3Ø16, M 60 : d = 33, 606,1 → 100,5 % ;
    γ_s 1,6, jeu 1,5, arrondi 1, 30 × 60, 4Ø20, M 175 : f_yd = 312,5, d = 53, 1 174,0 mm² → 93,4 % (avant V2 : 86,0 %).

BETO-06 · un champ ENTIER refuse une décimale, en nommant le champ (« 2,5 » barres en devenaient 2, sans un mot) ; et la largeur
  part telle quelle à la bibliothèque des enrobages. À la main (EN 1992-1-2, tableau 5.5, poutre sur appuis simples, R 90 : b/a =
  150/55, 200/45, 300/40, 400/35), 2Ø16 sous un étrier Ø10, Δc_dev = 10 mm, c = a − 8 − 10 + 10 :
    b = 19,95 cm = 199,5 mm < 200 → a = 55 → 47 mm (avant : 200 mm transmis, a = 45, 37 mm) ;
    b = 29,96 cm = 299,6 mm < 300 → a = 45 → 37 mm (avant : 300, a = 40, 32 mm).

BETO-07 · la majoration de la poutre (au forfait : chutes, ligatures, recouvrements, ancrages) ne suit pas dans « Taux d'armature »,
  où celle d'ici ne couvre que chutes et ligatures, les recouvrements comptés barre par barre : la reprendre les compterait deux
  fois. Aucun calcul ne change, la note reçue le dit. À la main, 30 × 60, 4Ø20, 2Ø16, 2 × 1 Ø10 latérale, étriers Ø10 tous les
  30 cm, L = 13,5 m > 12 m (barres de 13,44 m) : un recouvrement de 50 Ø par barre, 4 · 1,0 · 2,466 + 2 · 0,8 · 1,578 + 2 · 0,5 ·
  0,617 = 13,0 kg, comptés une fois ; barres 13,44 · (4 · 2,466 + 2 · 1,578 + 2 · 0,617) = 191,6 ; 46 cadres de 1,76 m : 49,9. Majorée de
  5 % comme de 10 % dans la poutre, la note reçue porte 254,5 kg nets, 267,2 à 5 % (10 % repris en feraient 279,9).

Après relecture (24/12/2026) · la même passerelle : le retour d'étrier réglé dans la poutre (10 cm par défaut) ne suit pas, un cadre a ici
  deux retours de max(10 Ø ; 70 mm). À la main, 20 × 40, c = 3 cm : 2 · (14 + 34) = 96 cm, et 2 × 7, 8, 10, 12 cm en Ø6, 8, 10, 12.

    /usr/bin/python3.12 tests/test_audit2_poutre.py
"""
import copy
import html
import importlib
import json
import math
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import commun as C  # noqa: E402
from api_web import garde_corps as GC  # noqa: E402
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


# ====================================================================== BETO-05
print("\n=== BETO-05 · l'étoile du sélecteur d'armatures ne rend jamais la poutre non conforme ===")
RESISTANCES = {"C25/30": (10.37, .1513), "C30/37": (12.96, .1709), "C35/45": (15.56, .1868)}   # (α_b, μ à 500 N/mm²)


def etoile_main(b, h, c, etr, beton, m, d_haut):
    """(la disposition que l'étoile doit donner à la face inférieure, ce qu'aucune disposition ne lève), en cm, mm et kN·m, sans rien
    lire du moteur. Ce que TOUTES les dispositions laissent faux (la hauteur, quand M est trop grand pour la section ; l'enrobage, quand les
    barres du haut le commandent) ne vient pas de ce choix : il n'en écarte aucune."""
    ab, mu = RESISTANCES[beton]
    liste = []
    for a, n, d in sorted((n * math.pi * d * d / 4, n, d) for n in range(2, 7) for d in (10, 12, 16, 20, 25, 32)):
        y = math.ceil(round((c + etr / 10 + d / 20 + 1) / 0.5, 6)) * 0.5
        jour = (b * 10 - 2 * (c * 10 + etr) - n * d) / (n - 1)
        fautes = {k for k, tenu in (("enrobage", c * 10 + etr >= max(d, d_haut) + 10 - 1e-9),
                                    ("hauteur", math.sqrt(m * 1e6 / (ab * b * 10 * mu)) / 10 + y <= h + 1e-9)) if not tenu}
        if jour > 0:
            liste.append((f"{n}Ø{d}", a >= m * 1e6 / (500 / 1.5 * 0.9 * (h - y) * 10) and jour >= max(d, 25) - 1e-9, fautes))
    communes = set.intersection(*(f for _, _, f in liste))
    return next((nom for nom, tient, f in liste if tient and f <= communes), None), communes


def etoile(e):
    """La disposition que l'écran marque ★ pour la face inférieure (None : aucune)."""
    m = re.search(r'<button class="pk-row(?: cur)? opt" data-choix="([^"]+)"', PO.selecteur(e, "inf-0"))
    return m.group(1) if m else None


def poutre5(b, h, c, etr, m, *plus):
    return saisie((["b"], str(b)), (["h"], str(h)), (["enrobage"], str(c).replace(".", ",")), (S + ["etriers", 0, "d"], str(etr)), (S + ["pas"], "15"),
                  (S + ["M_inf"], str(m)), *plus)


ETATS5 = (((40, 60, 2.5, 8, 220), (), "5Ø20"), ((30, 80, 2.5, 8, 294), (), "5Ø20"), ((40, 60, 3, 8, 258), (), "6Ø20"),
          ((40, 60, 2.5, 8, 226), ((S + ["inf", 0, "n"], "6"), (S + ["inf", 0, "d"], "20")), "5Ø20"))
vus5 = []
for cas, plus, attendu in ETATS5:
    e5 = poutre5(*cas, *plus)
    nom5 = etoile(e5)
    clic = req(module="poutre", action="choisir", etat=copy.deepcopy(e5), role="inf-0", nom=nom5 or "2Ø10")
    vus5.append((nom5, etoile_main(*cas[:4], "C30/37", cas[4], 16)[0], clic["resume"]["statut"].split(",")[0]))
chk("BETO-05 · les quatre états du constat : l'étoile va à 5Ø20, 5Ø20, 6Ø20 et 5Ø20, et le clic laisse la poutre conforme (avant : 3Ø25, 3Ø25, 2Ø32 et "
    "3Ø25, « Non conforme »)", vus5 == [(x, x, "Conforme") for _, _, x in ETATS5], vus5)
h5 = PO.selecteur(poutre5(40, 60, 2.5, 8, 220), "inf-0")
ligne5 = {n: (net(html.unescape(p)).replace("\xa0", " "), niv) for n, p, niv in re.findall(r'data-choix="([^"]+)" data-prop="([^"]*)".*?<span class="chip (\w)">', h5, re.S)}
chk("BETO-05 · la ligne d'une disposition écartée le dit, en rouge : « rend non conforme : enrobage » (3Ø25), « rend non conforme : hauteur, enrobage » (2Ø32 à "
    "c 3, M 258) ; celle de l'étoile ne dit rien",
    lambda: ligne5["3Ø25"][0].strip().endswith("· rend non conforme : enrobage") and ligne5["3Ø25"][1] == "r" and "non conforme" not in ligne5["5Ø20"][0]
    and "rend non conforme : hauteur, enrobage" in net(html.unescape(PO.selecteur(poutre5(40, 60, 3, 8, 258), "inf-0"))).replace("\xa0", " "), ligne5.get("3Ø25"))
e5 = poutre5(40, 60, 2.5, 8, 220, (S + ["inf", 0, "n"], "3"), (S + ["inf", 0, "d"], "25"))
chk("BETO-05 · 3Ø25 déjà retenues (enrobage non conforme) : l'étoile reste à 5Ø20, et leur ligne dit « laisse non conforme : enrobage »",
    lambda: etoile(e5) == "5Ø20" and "3Ø25" in net(PO.selecteur(e5, "inf-0"))
    and "laisse non conforme : enrobage" in net(re.search(r'<div class="pk-prop">.*?</div>', PO.selecteur(e5, "inf-0"), re.S).group(0)).replace("\xa0", " "), etoile(e5))
rnd = random.Random(505)
faux5, clics5, n5, sans5, retenues, conformes5 = [], [], 0, 0, set(), 0
while n5 < 400:
    b, h = rnd.choice(((25, 50), (30, 60), (40, 60), (30, 70), (40, 80), (50, 90)))
    c, etr, beton = rnd.choice((2.0, 2.5, 3.0, 3.5, 4.0)), rnd.choice((8, 10, 12)), rnd.choice(tuple(RESISTANCES))
    m = round(b * h * h / 1000 * rnd.uniform(0.5, 2.2))
    n0, d0 = rnd.choice((2, 3, 4, 5, 6)), rnd.choice((12, 16, 20, 25, 32))
    e5 = poutre5(b, h, c, etr, m, (["beton"], beton), (S + ["sup", 0, "n"], "3"), (S + ["sup", 0, "d"], "20"),
                 (S + ["inf", 0, "n"], str(n0)), (S + ["inf", 0, "d"], str(d0)))
    n5 += 1
    (voulue, communes), vue = etoile_main(b, h, c, etr, beton, m, 20), etoile(e5)
    sans5 += voulue is None
    if vue != voulue:
        faux5.append(((b, h, c, etr, beton, m), f"{n0}Ø{d0}", vue, voulue))
    if vue is not None:
        retenues.add(vue)
        e6 = PO.normaliser(copy.deepcopy(e5))
        PO.choisir_section(e6, "inf-0", vue)
        apres = MB.verifier({k: v for k, v in e6["poutres"][0].items() if k != "verrou"})["sections"][0]
        nok = {v["cle"] for v in apres["verifications"] if v["etat"] == "nok"} | {i["cle"] for i in apres["dispositions"]["items"] if i["etat"] == "nok"}
        conformes5 += not nok
        if nok != communes | ({"enrobage_etrier"} if c * 10 < max(etr, 10) + 10 else set()):
            clics5.append(((b, h, c, etr, beton, m), f"{n0}Ø{d0}", vue, nok, communes))
chk(f"BETO-05 · {n5} poutres tirées au sort, dont la disposition retenue est déjà fausse ou non ({sans5} sans aucune qui convienne, {len(retenues)} étoiles "
    "différentes) : l'étoile est celle du calcul à la main, quelle que soit la disposition retenue ; aucune étoile quand aucune ne convient",
    not faux5 and sans5 >= 20 and len(retenues) >= 8, (len(faux5), faux5[:3]))
chk(f"BETO-05 · … et le clic sur l'étoile ne laisse rien de non conforme ({conformes5} poutres), hors ce qu'aucune disposition ne lève : la hauteur d'une "
    "section trop petite, l'enrobage des étriers ou celui que commandent les barres du haut", not clics5 and conformes5 >= 100, (len(clics5), clics5[:3]))


# ====================================================================== BETO-11
print("\n=== BETO-11 · la poutre ajoutée reprend les options de la poutre ouverte ===")


def acier_main(h, m, n, d, jeu, arrondi, gs, c=3.0, etr=10):
    """(le taux de l'acier inférieur en %, la hauteur utile en cm), à la main."""
    y = c + etr / 10 + d / 20 + jeu
    y = math.ceil(round(y / arrondi, 6)) * arrondi if arrondi else y
    return 100 * m * 1e6 / (500 / gs * 0.9 * (h - y) * 10) / (n * math.pi * d * d / 4), h - y


def acier(p):
    g = MB.verifier({k: v for k, v in p.items() if k != "verrou"})["sections"][0]["grandeurs"]
    return 100 * g["besoin_inf"] / g["As_inf"], g["d_inf"]


def remplir(e, b, h, n, d, m):
    return saisie((["b"], str(b)), (["h"], str(h)), (S + ["inf", 0, "n"], str(n)), (S + ["inf", 0, "d"], str(d)), (S + ["pas"], "15"), (S + ["M_inf"], str(m)), etat=e)


vus11 = []
for gab, cas in (({"jeu_premier_lit": 2.0, "arrondi": 1.0}, (40, 60, 4, 20, 200)), ({"jeu_premier_lit": 2.0, "arrondi": 1.0}, (30, 50, 3, 16, 78)),
                 ({"jeu_premier_lit": 2.0, "arrondi": 1.0}, (30, 40, 3, 16, 60)), ({"jeu_premier_lit": 1.5, "arrondi": 1.0, "gamma_s": 1.6}, (30, 60, 4, 20, 175))):
    e11 = remplir(req(module="poutre", action="nouveau", gabarit=gab)["etat"], *cas)
    e11 = remplir(req(module="poutre", action="ajouter", etat=e11)["etat"], *cas)
    main11 = acier_main(cas[1], cas[4], cas[2], cas[3], gab["jeu_premier_lit"], gab["arrondi"], gab.get("gamma_s", 1.5))
    vus11.append(tuple(round(t, 1) for t, _ in (acier(e11["poutres"][0]), acier(e11["poutres"][1]), main11)) + (e11["poutres"][1]["nom"],)
                 + tuple(proche(acier(p)[1], main11[1]) for p in e11["poutres"]))
chk("BETO-11 · sous le gabarit du bureau (jeu 2 cm, arrondi 1 cm ; ou γ_s 1,6), V2 saisie comme V1 a le même taux : 100,1 %, 100,2 %, 100,5 % et 93,4 % "
    "(avant V2 : 98,2, 98,0, 97,5 et 86,0 %)", vus11 == [(t, t, t, "V2", True, True) for t in (100.1, 100.2, 100.5, 93.4)], vus11)
OPTIONS = {"jeu_premier_lit": (0, 0.5, 1, 1.5, 2), "jeu_entre_lits": (1, 2.5, 3), "arrondi": (0, 0.5, 1), "gamma_s": (1.15, 1.5, 1.6), "dg": (16, 20, 40),
           "peau_d": (8, 10, 12), "peau_smax": (20, 30), "taux/actif": (True, False), "taux/note": (True, False), "taux/majoration": (5, 10, 15),
           "taux/retour": (10, 25), "taux/arrondi": (1, 5)}
rnd = random.Random(1111)
faux11, neuves11 = [], []
for _ in range(200):
    e11 = PO.nouvel_etat()
    for _ in range(rnd.choice((1, 2))):                               # (la poutre ouverte n'est pas toujours la première)
        for cle, choix in OPTIONS.items():
            if rnd.random() < 0.7:
                saisie((cle.split("/"), rnd.choice(choix)), etat=e11)
        saisie((["b"], str(rnd.choice((25, 30, 40)))), (["h"], str(rnd.choice((50, 60, 80)))), (["enrobage"], "4"), (S + ["M_inf"], "120"), (S + ["inf", 0, "n"], "4"), etat=e11)
        if rnd.random() < 0.5:
            PO.gerer_elements(e11, "dupliquer")
    PO.gerer_elements(e11, "activer", rnd.randrange(len(e11["poutres"])))
    ouverte, voulues = copy.deepcopy(e11["poutres"][e11["actif"]]), PO.lire_gabarit(e11)
    PO.gerer_elements(e11, "ajouter")
    neuve = e11["poutres"][e11["actif"]]
    if PO.lire_gabarit(e11) != voulues:
        faux11.append((voulues, PO.lire_gabarit(e11)))
    usine = EP.nouvelle_poutre()
    if any(neuve[k] != usine[k] for k in ("b", "h", "beton", "fyk", "enrobage", "sections")) or ouverte not in e11["poutres"]:
        neuves11.append(neuve)
chk(f"BETO-11 · 200 notes aux options tirées au sort : les {len(PO.GABARIT)} options de la poutre ajoutée sont celles de la poutre ouverte", set(OPTIONS) == set(PO.GABARIT) and not faux11, faux11[:1])
chk("BETO-11 · … ses dimensions, ses matériaux, ses lits et ses efforts restent ceux d'une poutre neuve, et la poutre ouverte ne bouge pas", not neuves11, neuves11[:1])
e11 = saisie((["taux", "actif"], True), (["taux", "majoration"], "15"), (["jeu_premier_lit"], "2"))
PO.gerer_elements(e11, "ajouter")
saisie((["taux", "majoration"], "20"), (["jeu_premier_lit"], "0"), etat=e11)
chk("BETO-11 · les options de la poutre ajoutée sont les siennes : les changer ne touche pas la première",
    [(p["taux"]["majoration"], p["jeu_premier_lit"]) for p in e11["poutres"]] == [(15, 2), (20, 0)], [(p["taux"], p["jeu_premier_lit"]) for p in e11["poutres"]])


# ====================================================================== BETO-06
print("\n=== BETO-06 · un champ entier refuse une décimale ; la largeur part telle quelle à la bibliothèque ===")
SAISIES6 = ((S + ["inf", 0, "n"], "2,5", "Section A · lit 1 inférieur · nombre de barres"), (S + ["sup", 0, "n"], "3,4", "Section A · lit 1 supérieur · nombre de barres"),
            (S + ["laterales", "n"], "1,4", "Section A · latérales · nombre de barres"), (S + ["laterales", "d"], "11,7", "Section A · latérales · Ø"),
            (S + ["laterales", "d"], "10,4", "Section A · latérales · Ø"), (S + ["inf", 0, "d"], "15,6", "Section A · lit 1 inférieur · Ø"),
            (S + ["etriers", 0, "d"], "9,4", "Section A · ligne d'étriers C1 · Ø"), (S + ["etriers", 0, "de"], "1,6", "Section A · ligne d'étriers C1 · première barre entourée"),
            (["fyk"], "499,6", "Acier"), (["peau_d"], "9,6", "Ø des latérales automatiques"))
faux6 = []
for chemin, valeur, champ in SAISIES6:
    e6 = PO.nouvel_etat()
    avant = copy.deepcopy(e6)
    m6 = PO.modifier(e6, chemin, valeur)
    if m6 != f"Saisie refusée : {champ} : entier attendu (reçu {valeur})" or e6 != avant:
        faux6.append((chemin, valeur, m6))
chk(f"BETO-06 · poutre : {len(SAISIES6)} saisies décimales dans un champ entier (2,5 barres, 1,4 latérale, Ø 15,6…), chacune refusée en nommant le champ, "
    "l'état intact (avant : arrondies sans un mot)", not faux6, faux6[:3])
e6 = saisie((S + ["inf", 0, "n"], "3,0"), (S + ["sup", 0, "n"], 4), (S + ["laterales", "n"], " 2 "), (S + ["laterales", "d"], "12"), (["fyk"], "400"))
s6 = e6["poutres"][0]["sections"][0]
chk("BETO-06 · … un entier passe, écrit « 3 », « 3,0 » ou « 2 » entre deux espaces, et se garde en entier",
    [(x, type(x)) for x in (s6["inf"][0]["n"], s6["sup"][0]["n"], s6["laterales"]["n"], s6["laterales"]["d"], e6["poutres"][0]["fyk"])]
    == [(x, int) for x in (3, 4, 2, 12, 400)], (s6["inf"], s6["laterales"]))
gc6 = []
for chemin, valeur, dit in ((["fixation", "ancrage", "n_par_rangee"], "2,4", "le nombre d'ancrages par rangée n = 2,4"),
                            (["fixation", "ancrage", "n_par_rangee"], "1,6", "le nombre d'ancrages par rangée n = 1,6"),
                            (["remplissage", "n_lisses"], "2,5", "le nombre de lisses n = 2,5"),
                            (["fixation", "soudure", "troncons", "n"], "1,5", "le nombre de tronçons des cordons n = 1,5")):
    e6 = GC.nouvel_etat()
    avant = copy.deepcopy(e6)
    m6 = GC.modifier(e6, chemin, valeur)
    if m6 != f"Refus : {dit} — un nombre entier est attendu" or e6 != avant:
        gc6.append((chemin, valeur, m6))
    if GC.modifier(e6, chemin, "3") is not None or e6 == avant:
        gc6.append((chemin, "3"))
chk("BETO-06 · garde-corps : les ancrages par rangée, les lisses et les tronçons de cordon refusent une décimale, l'état intact ; « 3 » passe", not gc6, gc6[:2])


def champs_entiers(donnees):
    """{chemin : la valeur affichée} des champs ENTIERS d'un écran."""
    out = {}
    for x in re.findall(r"<input\b[^>]*>", donnees):
        if 'data-sorte="entier"' in x:
            out[re.search(r'data-chemin="([^"]+)"', x).group(1)] = html.unescape(re.search(r' value="([^"]*)"', x).group(1))
    return out


ECRANS6 = (("poutre", ((["taux", "actif"], True), (S + ["inf", "+"], 1))), ("dalle", ()), ("dalle", ((["type"], "predalle"), (S + ["nappes", "inf", "mode"], "barres"))),
           ("taux", ()), ("armatures", ()), ("age", ()), ("enrobage", ()), ("donnees_beton", ()), ("garde_corps", ()), ("garde_corps", ((["remplissage", "type"], "lisses"),)))
muets6, vus6 = [], {}
for module, saisies in ECRANS6:
    mod = importlib.import_module(f"api_web.{module}")
    depart = mod.nouvel_etat()
    for chemin, valeur in saisies:
        assert mod.modifier(depart, chemin, valeur) is None, (module, chemin, valeur)
    entiers = champs_entiers(mod.resultat(copy.deepcopy(depart))["donnees"])
    vus6[module] = vus6.get(module, 0) + len(entiers)
    for chemin, affiche in entiers.items():
        e6 = copy.deepcopy(depart)
        n = C.lire_nombre(affiche)
        m6 = mod.modifier(e6, chemin.split("/"), f"{int(n if n is not None else 3)},4")
        if not m6 or e6 != depart:
            muets6.append((module, chemin, m6))
chk(f"BETO-06 · chaque champ entier des écrans du béton armé et du garde-corps ({sum(vus6.values())} : {', '.join(f'{k} {v}' for k, v in vus6.items() if v)}) refuse une "
    "décimale avec un message, l'état intact", not muets6 and vus6["poutre"] >= 4 and vus6["garde_corps"] >= 2, (muets6[:3], vus6))


def enrobages(b):
    """(la largeur reçue, c_nom) : la bibliothèque ouverte depuis une poutre de ``b`` cm (tel que tapé), R 90, puis seule, à la même largeur."""
    e = saisie((["b"], b), (["h"], "60"))
    x = req(module="poutre", action="bibliotheque", etat=e, rubrique="enrobages", params={"feu": "R90", "exposition": "XC1"})
    y = req(action="consulter", bibliotheque="beton", rubrique="enrobages",
            params={"onglet": "calcul", "element": "poutre", "classe": "C30/37", "exposition": "XC1", "feu": "R90", "phi": 16, "phi_etrier": 10, "b": float(b.replace(",", ".")) * 10})
    return x["params"]["b"], x["fiche"]["valeur"], y["fiche"]["valeur"]


vus6b = [enrobages(b) for b in ("19,95", "29,96", "20", "30")]
chk("BETO-06 · la bibliothèque ouverte depuis la poutre, R 90 : b = 19,95 cm → 199,5 mm, c = 47 mm ; 29,96 → 299,6 mm, 37 (avant : 200 et 37, 300 et 32) ; 20 et "
    "30 cm : 37 et 32, inchangés", vus6b == [(199.5, 47, 47), (299.6, 37, 37), (200, 37, 37), (300, 32, 32)], vus6b)
rnd = random.Random(606)
faux6b = []
for _ in range(60):
    b = f"{rnd.choice((15, 20, 30, 40)) + rnd.choice((-0.5, -0.05, -0.04, -0.01, 0, 0.01, 0.05, 0.5)):.2f}".replace(".", ",")
    recu, depuis, seule = enrobages(b)
    if not proche(recu, float(b.replace(",", ".")) * 10) or depuis != seule:
        faux6b.append((b, recu, depuis, seule))
chk("BETO-06 · … et 60 largeurs autour des seuils du tableau (15, 20, 30, 40 cm) : la même réponse que la bibliothèque seule à la largeur tapée", not faux6b, faux6b[:3])


# ====================================================================== BETO-07
print("\n=== BETO-07 · la majoration de la poutre ne suit pas dans le taux détaillé, et la note reçue le dit ===")


def recue(maj, L, *plus):
    """(la note « Taux d'armature » reçue d'une poutre 30 × 60, 4Ø20, majorée de ``maj`` %, son calcul, son message de provenance)."""
    e = saisie((["b"], "30"), (["h"], "60"), (S + ["inf", 0, "n"], "4"), (S + ["inf", 0, "d"], "20"), (["taux", "actif"], True),
               (["taux", "majoration"], str(maj).replace(".", ",")), (S + ["longueur"], str(L).replace(".", ",")))
    etat, p, r = envoyee(e)
    for chemin, valeur in plus:
        assert TX.modifier(etat, chemin, valeur) is None, (chemin, valeur)
    texte = net(TX.resultat(copy.deepcopy(etat))["resultat"]).replace("\xa0", " ")
    return etat, r, texte


PHRASE = "Majoration de la poutre : {} %, forfait avec recouvrements et ancrages ; ici 5 %, chutes et ligatures, recouvrements comptés à part."
textes7 = {maj: recue(maj, 6)[2] for maj in (0, 5, 7.5, 10, 15)}
chk("BETO-07 · la poutre majorée de 10 % (ou 0, 7,5, 15 %) : la note reçue dit que son pourcentage n'a pas suivi, et pourquoi ; à 5 %, le même des deux "
    "côtés, elle ne dit rien (avant : jamais un mot)",
    all((PHRASE.format(str(m).replace(".", ",")) in x) is (m != 5) for m, x in textes7.items()) and "Majoration de la poutre" not in textes7[5], textes7[10][:400])
calculs7 = [recue(maj, L)[1] for L in (6, 13.5) for maj in (0, 5, 10, 15)]
chk("BETO-07 · aucun calcul ne change : la masse nette, la masse majorée de 5 % et les recouvrements (13,0 kg à 13,5 m, comptés une fois ; 0 à 6 m) sont les "
    "mêmes quelle que soit la majoration de la poutre",
    len({(round(r["totaux"]["masse"], 6), round(r["totaux"]["masse_majoree"], 6)) for r in calculs7[:4]}) == 1
    and [(round(r["totaux"]["masse"], 1), round(r["totaux"]["masse_majoree"], 1)) for r in calculs7[4:]] == [(254.5, 267.2)] * 4
    and all(proche(r["totaux"]["masse_majoree"], 1.05 * r["totaux"]["masse"]) for r in calculs7),
    [(r["totaux"]["masse"], r["totaux"]["masse_majoree"]) for r in calculs7])
sans7 = MT.calculer({**{k: v for k, v in recue(10, 13.5)[0]["poutres"][0].items() if k != "verrou"}, "recouvrements": {"actifs": False, "l_com": 12.0, "k": 50.0}})
chk("BETO-07 · … 13,0 kg de recouvrements, le compte à la main (50 Ø par barre au-delà de 12 m)",
    lambda: abs(calculs7[6]["totaux"]["masse"] - sans7["totaux"]["masse"] - (4 * 1.0 * m_lin(20) + 2 * 0.8 * m_lin(16) + 2 * 0.5 * m_lin(10))) < 0.01
    and round(4 * 1.0 * m_lin(20) + 2 * 0.8 * m_lin(16) + 2 * 0.5 * m_lin(10), 1) == 13.0, calculs7[6]["totaux"]["masse"] - sans7["totaux"]["masse"])
chk("BETO-07 · la phrase suit la note reçue : sa majoration portée à 7 % s'y lit, 10 % (celle de la poutre) l'efface ; recouvrements décochés, « non comptés »",
    lambda: "; ici 7 %, chutes et ligatures" in recue(10, 6, (["majoration"], "7"))[2] and "Majoration de la poutre" not in recue(10, 6, (["majoration"], "10"))[2]
    and "recouvrements non comptés." in recue(10, 6, (["recouvrements", "actifs"], False))[2])
etat7 = recue(10, 6)[0]
ancienne = copy.deepcopy(etat7)
ancienne["poutres"][0]["origine"].pop("majoration", None)
chk("BETO-07 · la provenance fait l'aller-retour d'un fichier ; une note reçue avant, sans ce pourcentage, s'ouvre et ne dit rien de plus",
    lambda: TX.normaliser(json.loads(json.dumps(etat7)))["poutres"][0]["origine"]["majoration"] == 10
    and "majoration" not in TX.normaliser(copy.deepcopy(ancienne))["poutres"][0]["origine"]
    and "Majoration de la poutre" not in net(TX.resultat(TX.normaliser(copy.deepcopy(ancienne)))["resultat"]))


# ====================================================================== la même passerelle : le retour d'étrier
print("\n=== Après relecture (24/12/2026) · le retour d'étrier réglé dans la poutre ne suit pas non plus, et la note reçue le dit ===")


def retour_regle(cm, d):
    """(la note reçue, la longueur d'un cadre, son message de provenance) : la poutre par défaut, un cadre Ø``d``, un retour de ``cm`` cm."""
    e = saisie((S + ["etriers", 0, "d"], str(d)), (["taux", "actif"], True), (["taux", "retour"], str(cm).replace(".", ",")), (S + ["longueur"], "6"))
    etat, _, r = envoyee(e)
    return etat, r["types"][0]["lignes"][0]["l_unitaire"], net(TX.resultat(copy.deepcopy(etat))["resultat"]).replace("\xa0", " ")


cas8 = {(cm, d): retour_regle(cm, d) for cm in (0, 5, 7, 7.5, 8, 10, 12, 15, 20, 50) for d in (6, 8, 10, 12)}
# ce que « Taux d'armature » compte, à la main : max(10 Ø ; 70 mm) ; la poutre 20 × 40, c = 3 cm : 2·(14 + 34) = 96 cm de contour
ici8 = {d: max(10 * d, 70) / 10 for d in (6, 8, 10, 12)}
chk("retour d'étrier · un réglage de la poutre qui n'est pas celui d'ici est dit, avec les deux valeurs ; 10 cm (le défaut) ou le même des deux côtés : rien",
    all((f"Retour d'étrier de la poutre : {str(cm).replace('.', ',')} cm ; ici max(10 Ø ; 70 mm)." in x[2]) is (cm != 10 and cm != ici8[d])
        and ("Retour d'étrier de la poutre" in x[2]) is (cm != 10 and cm != ici8[d]) for (cm, d), x in cas8.items()),
    [k for k, x in cas8.items() if ("Retour d'étrier de la poutre" in x[2]) is not (k[0] != 10 and k[0] != ici8[k[1]])])
chk("retour d'étrier · aucun calcul ne change : un cadre mesure 96 cm et deux retours de max(10 Ø ; 7 cm), quel que soit le réglage de la poutre",
    all(proche(x[1], (96 + 2 * ici8[d]) / 100) for (cm, d), x in cas8.items()), {k: x[1] for k, x in cas8.items()})
etat8 = cas8[(15, 8)][0]
ancienne8 = copy.deepcopy(etat8)
ancienne8["poutres"][0]["origine"].pop("retour", None)
chk("retour d'étrier · gardé avec la provenance dans un fichier ; une note reçue avant s'ouvre et ne dit rien de plus",
    lambda: TX.normaliser(json.loads(json.dumps(etat8)))["poutres"][0]["origine"]["retour"] == 15
    and "Retour d'étrier de la poutre" not in net(TX.resultat(TX.normaliser(copy.deepcopy(ancienne8)))["resultat"]))


print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
