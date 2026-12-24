# -*- coding: utf-8 -*-
"""Soudures — les GESTES de l'écran et l'état qu'ils laissent (second audit, 23/12/2026) : « Personnaliser », les cordons
libres, les tuiles, la phrase. Une section par constat : l'état du constat, l'ANCIEN et le NOUVEAU résultat dans l'intitulé,
le recalcul qui fait foi écrit ici, à la main, sans le moteur ; puis la relation générale, balayée. La section CLASSE garde
la règle commune : LA CHARGE ÉCRITE EST LA CHARGE CALCULÉE, LA LONGUEUR ÉCRITE EST LA LONGUEUR DÉPOSÉE, et « Personnaliser »
ne change ni le taux, ni le statut, ni les réserves.

LE RECALCUL À LA MAIN (``main``), cordons droits, effort dans leur plan : A = Σ a·l, G, J = Σ a·∫ρ² ds (l efficace, l'aire
des gorges sur la ligne : EN 1993-1-8 §4.5.3.2(3)) ; q = F/A + M_G/J·(−Δy ; Δx) ; sur chaque bout, q se lit en q_t (le long) et q_n
(en travers) : σ⊥ = τ⊥ = q_n/√2, τ∥ = q_t ; σ_c = √(σ⊥² + 3(τ⊥² + τ∥²)) ≤ βLw·f_u/(β_w·γM2) = βLw·360 N/mm² (S235), βLw = 1,2 −
0,2·L_j/(150·a) ≤ 1 dans un assemblage par recouvrement (§4.11).

    /usr/bin/python3.12 tests/test_soudures_gestes.py
"""
import copy
import html
import json
import math
import os
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.soudures import configurations as CF  # noqa: E402
from acier.soudures import controles as CT  # noqa: E402
from acier.soudures import deux_plats as DP  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import personnaliser as PS  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import soudures as S  # noqa: E402
from api_web import soudures_phrase as SP  # noqa: E402

T0 = time.time()
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  ✓ " if cond else "  ✗ ") + nom + ("" if cond else f"  [{str(info)[:700]}]"))


def pres(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b))


# ------------------------------------------------------------------ l'écran, conduit comme par le navigateur
class Refuse(Exception):
    """Un geste refusé : son message."""


def geste(e, chemin, valeur):
    """Une saisie : la note relue (``normaliser``, avant CHAQUE action, comme le routeur) puis écrite. (note, notice ou None)"""
    e = S.normaliser(json.loads(json.dumps(e)))
    m = S.modifier(e, chemin.split("/"), valeur)
    if m and not isinstance(m, C.Info):
        raise Refuse(m)
    return e, m


def jeu(*gestes, etat=None):
    """La note après ces gestes ; ``Refuse`` si l'un est refusé."""
    e = etat if etat is not None else S.nouvel_etat()
    for ch, v in gestes:
        e, _ = geste(e, ch, v)
    return S.normaliser(json.loads(json.dumps(e)))


def refus(e, chemin, valeur):
    """Le texte du refus d'un geste (« » : accepté)."""
    try:
        geste(e, chemin, valeur)
    except Refuse as x:
        return str(x)
    return ""


def cas(e):
    return e["cas"][e["actif"]]


def res(e):
    return ET.verifier(cas(e))


def phrase(e):
    return SP.texte(cas(e), res(e), cas(e)["nom"])


def carte(e):
    """Le texte de la carte (ce que l'œil lit)."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", S.resultat(copy.deepcopy(e))["resultat"]))).strip()


def pct(r):
    return round(100.0 * r["taux_max"], 1) if r.get("taux_max") is not None else None


def main(cordons, Fx, Fy, R=(0.0, 0.0), M=0.0):
    """Le recalcul À LA MAIN (en-tête). ``cordons`` : (x1, y1, x2, y2, a, βLw) sur leur longueur EFFICACE ; N, N·mm."""
    A = sum(a * math.hypot(x2 - x1, y2 - y1) for x1, y1, x2, y2, a, _ in cordons)
    xG = sum(a * math.hypot(x2 - x1, y2 - y1) * (x1 + x2) / 2 for x1, y1, x2, y2, a, _ in cordons) / A
    yG = sum(a * math.hypot(x2 - x1, y2 - y1) * (y1 + y2) / 2 for x1, y1, x2, y2, a, _ in cordons) / A
    J = 0.0
    for x1, y1, x2, y2, a, _ in cordons:
        L = math.hypot(x2 - x1, y2 - y1)
        J += a * (L ** 3 / 12.0 + L * (((x1 + x2) / 2 - xG) ** 2 + ((y1 + y2) / 2 - yG) ** 2))
    MG = M + (R[0] - xG) * Fy - (R[1] - yG) * Fx
    pire = 0.0
    for x1, y1, x2, y2, a, blw in cordons:
        L = math.hypot(x2 - x1, y2 - y1)
        tx, ty = (x2 - x1) / L, (y2 - y1) / L
        for x, y in ((x1, y1), (x2, y2)):
            qx, qy = Fx / A - MG / J * (y - yG), Fy / A + MG / J * (x - xG)
            qt, qn = qx * tx + qy * ty, -qx * ty + qy * tx
            sp = tp = qn / math.sqrt(2.0)
            pire = max(pire, math.sqrt(sp ** 2 + 3.0 * (tp ** 2 + qt ** 2)) / (360.0 * blw))
    return pire


C_BUREAU = (("prereglage", "c_gauche"), ("dims/l_haut", "150"), ("dims/h", "200"), ("dims/l_bas", "150"), ("a", "10"),
            ("efforts/Vy", "-65"), ("position/e", "260"))
# le C du bureau, R à 260 de son bord ouvert : haut et bas 150 − 2·10 (x de 270 à 400, y ±100), verticale 200 − 2·10 (x 410)
C_MAIN = ((270, 100, 400, 100, 10, 1), (410, -90, 410, 90, 10, 1), (270, -100, 400, -100, 10, 1))


# ==================================================================== SOUD-19 · SOUD-09
print("\nSOUD-19, SOUD-09 · « Personnaliser » deux plats : la charge montrée est la charge calculée")
# Avant : le réglage « deux plats » restait CACHÉ dans les cordons libres. Efforts par plat (½ proposé, V_y −32,5 kN par plat) →
# Personnaliser → la charge saisie n'entrait plus dans le calcul : V_y −65, −130 ou −650 kN montré, 19,8 % « Conforme » rendu.
t_un, t_dix = main(C_MAIN, 0, -65e3), main(C_MAIN, 0, -650e3)
e = jeu(*C_BUREAU, ("deux_plats/mode", "par_plat"))
r0 = res(e)
e1, notice = geste(e, "prereglage", "perso")
chk("efforts par plat → « Personnaliser » : deux cas, un par plat, plus de réglage caché ; la notice le dit",
    [c["nom"] for c in e1["cas"]] == ["S1 avant", "S1 arrière"] and not any(DP.reglage(c) for c in e1["cas"])
    and str(notice) == "Personnalisé : 3 cordons repris, taux 19,8 % (identique), un cas par plat", (str(notice), [c["nom"] for c in e1["cas"]]))
chk("chaque cas porte les efforts de SON plat : V_y −32,5 kN écrit et calculé, taux inchangé (19,8 %)",
    "Vy −32,5 kN" in phrase(e1) and pres(res(e1)["taux_max"], r0["taux_max"], 1e-12) and pres(res(e1)["taux_max"], t_un / 2, 1e-6), phrase(e1))
for v, attendu in (("-65", t_un), ("-650", t_dix)):
    ev = jeu(("efforts/Vy", v), etat=e1)
    chk(f"puis V_y {v} kN : {100 * attendu:.1f} % (recalcul à la main) — avant, 19,8 %".replace(".", ","),
        pres(res(ev)["taux_max"], attendu, 1e-6) and res(ev)["statut"] == (CT.CONFORME if attendu <= 1 else CT.NON_CONFORME), pct(res(ev)))
e = jeu(*C_BUREAU, ("deux_plats/mode", "par_plat"), ("plats/1/Vy", "-40"))
e1, _ = geste(e, "prereglage", "perso")
chk("deux plats inégaux (−32,5 et −40) : le cas ouvert est celui qui gouverne, sous −40 kN, même taux",
    cas(e1)["nom"] == "S1 arrière" and "Vy −40 kN" in phrase(e1) and pres(res(e1)["taux_max"], res(e)["taux_max"], 1e-12), phrase(e1))

# SOUD-09 : 2 plats symétriques, V_y −65 kN au total → la phrase disait « Vy −65 kN » et le moteur en calculait la moitié
e = jeu(*C_BUREAU, ("deux_plats/mode", "symetrie"))
e1, notice = geste(e, "prereglage", "perso")
chk("2 plats symétriques → « Personnaliser » : un cas, sous la charge d'UN plat (V_y −32,5 kN), même taux ; dit par la notice et le nom",
    [c["nom"] for c in e1["cas"]] == ["S1 par plat"] and "Vy −32,5 kN" in phrase(e1) and pres(res(e1)["taux_max"], t_un / 2, 1e-6)
    and str(notice) == "Personnalisé : 3 cordons repris, taux 19,8 % (identique), sous la charge d'un plat", (str(notice), phrase(e1)))
chk("puis V_y −65 kN : 39,7 % (recalcul à la main), avant 19,8 %", pres(res(jeu(("efforts/Vy", "-65"), etat=e1))["taux_max"], t_un, 1e-6))
e = jeu(*C_BUREAU, ("deux_plats/mode", "symetrie"), ("efforts/N", "5"))
chk("un partage refusé (N hors du plan) refuse « Personnaliser » en disant quoi donner",
    refus(e, "prereglage", "perso") == "Personnaliser : Partage ½ refusé : N = +5 kN sort du plan de symétrie — donner les efforts de chaque plat",
    refus(e, "prereglage", "perso"))

# une note d'avant : cordons libres qui portent encore leur partage
ancien = jeu(*C_BUREAU)
c0 = cas(ancien)
c0["params"].pop("prereglage")
par_plat = {"mode": "par_plat", "plats": [{"nom": "plat avant", "efforts": dict(c0["efforts"], Vy=-32.5)},
                                          {"nom": "plat arrière", "efforts": dict(c0["efforts"], Vy=-40.0)}]}
for nom, dp, attendu, noms, vy in (("symétrie", {"mode": "symetrie", "symetrie_etablie": True}, t_un / 2, ["S1 par plat", "S2"], "Vy −32,5 kN"),
                                   ("efforts par plat", par_plat, t_un * 40 / 65, ["S1 avant", "S1 arrière", "S2"], "Vy −40 kN")):
    a = copy.deepcopy(ancien)
    a["cas"][0]["params"]["deux_plats"] = copy.deepcopy(dp)
    a["cas"].append(S.cas_neuf("S2"))
    avant = ET.verifier(a["cas"][0])["taux_max"]
    n = S.normaliser(json.loads(json.dumps(a)))
    chk(f"une note d'avant ({nom}) : relue, même taux, la charge montrée est la charge calculée, les autres cas gardés",
        [c["nom"] for c in n["cas"]] == noms and pres(avant, attendu, 1e-6) and pres(res(n)["taux_max"], avant, 1e-12) and vy in phrase(n)
        and not any(DP.reglage(c) for c in n["cas"]) and S.normaliser(copy.deepcopy(n)) == n, (phrase(n), [c["nom"] for c in n["cas"]]))
    a["actif"] = 1
    n = S.normaliser(json.loads(json.dumps(a)))
    chk(f"une note d'avant ({nom}) : le cas ouvert reste ouvert", cas(n)["nom"] == "S2", cas(n)["nom"])
a = copy.deepcopy(ancien)
a["cas"][0]["params"]["deux_plats"] = {"mode": "symetrie", "symetrie_etablie": True}
a["cas"][0]["efforts"]["N"] = 5.0
n = S.normaliser(json.loads(json.dumps(a)))
n2, notice = geste(n, "deux_plats/mode", "par_plat")
chk("une note d'avant au partage refusé : « à corriger », et le bouton de la carte rend un cas par plat",
    res(n)["statut"] == CT.A_CORRIGER and "Efforts de chaque plat" in carte(n) and [c["nom"] for c in n2["cas"]] == ["S1 avant", "S1 arrière"]
    and "Vy −32,5 kN" in phrase(n2), (carte(n)[:300], [c["nom"] for c in n2["cas"]]))


print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s) · {time.time() - T0:.1f} s")
for n, i in KO:
    print("   -", n, "|", str(i)[:400])
sys.exit(1 if KO else 0)
