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
import base64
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

import pymupdf  # noqa: E402

from acier.note_a3 import developpement as D  # noqa: E402
from acier.soudures import configurations as CF  # noqa: E402
from acier.soudures import controles as CT  # noqa: E402
from acier.soudures import deux_plats as DP  # noqa: E402
from acier.soudures import developpement as DV  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import note_calcul as NC  # noqa: E402
from acier.soudures import personnaliser as PS  # noqa: E402
from acier.soudures import scene as SN  # noqa: E402
from acier.soudures import topologie as TP  # noqa: E402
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


# ==================================================================== SOUD-05 · SOUD-16 · SOUD-20
print("\nSOUD-05, SOUD-16, SOUD-20 · recouvrement long (§4.11) : βLw relu à chaque calcul, cordon par cordon")


def blw(L, a):
    """βLw,1 = 1,2 − 0,2·L_j/(150·a) ≤ 1 (EN 1993-1-8 §4.11(3)), à la main."""
    return min(1.0, 1.2 - 0.2 * L / (150.0 * a))


def paralleles(L, a1, a2, V, reduit=True):
    """Deux cordons parallèles de L mm, à ±100, gorges a1 (haut) et a2 (bas), tirés le long par V (kN) dans leur axe."""
    return main(((a1, 100, L - a1, 100, a1, blw(L, a1) if reduit else 1), (a2, -100, L - a2, -100, a2, blw(L, a2) if reduit else 1)), V * 1e3, 0)


def deux(L, a, V, *suite):
    return jeu(("prereglage", "paralleles"), ("dims/b", str(L)), ("dims/h", "200"), ("position/dy", "0"), ("a", str(a)), ("efforts/Vx", str(V)), *suite)


# (1) C1 b 200, t 30/30, L 1200, a 8, frontaux 0, N 1000 → « Personnaliser » → a 3 : βLw,1 = 1,2 − 0,2·1200/450 = 0,667 ;
#     τ∥ = 500 000/(3·1194) = 139,6 N/mm² ; √3·139,6/(0,667·360) = 100,7 % (avant : βLw resté à 1, 67,2 % « Conforme »)
C1_LONG = (("config", "C1"), ("params/b", "200"), ("params/tA", "30"), ("params/tB", "30"), ("params/L_rec", "1200"), ("params/a", "8"),
           ("params/frontaux", "0"), ("efforts/N", "1000"), ("efforts/V", "0"))
e = jeu(*C1_LONG, ("prereglage", "perso"), ("a", "3"))
att = math.sqrt(3.0) * 500e3 / (3 * 1194) / (360.0 * blw(1200, 3))
chk("C1 L 1200 a 8 → « Personnaliser » → a 3 : 67,2 % « Conforme » → 100,7 % « Non conforme » (= C1 saisi avec a 3)",
    pres(res(e)["taux_max"], att, 1e-9) and pct(res(e)) == 100.7 and res(e)["statut"] == CT.NON_CONFORME
    and pres(res(e)["taux_max"], res(jeu(*C1_LONG, ("params/a", "3")))["taux_max"], 1e-12), pct(res(e)))
# (2) deux parallèles, b 1000, a 5, V_x 1200, « oui », puis b 3000 puis a 4 : βLw,1 = 0,400 puis 0,200 (avant : 0,933 gardé)
e = deux(1000, 5, 1200, ("recouvrement", "1"), ("dims/b", "3000"))
chk("b 1000 → 3000 après « oui » : 20,7 % → 48,3 %", pres(res(e)["taux_max"], paralleles(3000, 5, 5, 1200), 1e-9) and pct(res(e)) == 48.3, pct(res(e)))
e = jeu(("a", "4"), etat=e)
chk("… puis a 4 : 25,8 % « Conforme » → 120,6 % « Non conforme »", pres(res(e)["taux_max"], paralleles(3000, 4, 4, 1200), 1e-9) and pct(res(e)) == 120.6, pct(res(e)))
e = deux(3000, 5, 300, ("recouvrement", "1"), ("dims/b", "700"))
chk("dans l'autre sens, b 3000 → 700 (≤ 150·a) : 52,3 % → 20,9 %, βLw = 1", pres(res(e)["taux_max"], paralleles(700, 5, 5, 300, False), 1e-9) and pct(res(e)) == 20.9, pct(res(e)))
# les gorges PROPOSÉES : chacune avec SON βLw (avant : celui de la gorge d'avant — « a 3 ★ 88,2 % », attendu 245,6 %)
for L, a0, V in ((1300, 6, 1000), (1000, 5, 700), (2000, 8, 1900)):
    e = deux(L, a0, V, ("recouvrement", "1"))
    h = S.selecteur(copy.deepcopy(e), "gorges:12")
    lus = {float(a.replace(",", ".")): t for a, t in re.findall(r'data-valeur="([\d,]+)"[^>]*>.*?<span class="sdr-taux"[^>]*>([\d ,]+) %</span>', h)}
    lus = {a: float(t.replace(",", ".").replace(" ", "")) for a, t in lus.items()}
    att = {a: round(100 * paralleles(L, a, a, V), 1) for a in lus}
    etoile = re.search(r'data-valeur="([\d,]+)" data-plus-petite', h)
    chk(f"deux parallèles de {L}, a {a0}, V_x {V}, « oui » : chaque gorge proposée est au taux de SA réduction, ★ sur la plus petite qui tient",
        len(lus) >= 6 and all(abs(lus[a] - att[a]) < 0.051 for a in lus) and etoile
        and float(etoile.group(1).replace(",", ".")) == min(a for a in att if att[a] <= 100.0), (lus, att, etoile and etoile.group(1)))
# la règle : changer b ou a APRÈS la réponse rend le même taux que répondre après le changement
faux = []
for L0, L1 in ((1000, 1600), (2400, 1100), (1300, 1300)):
    for a0, a1 in ((5, 3), (4, 8), (6, 6)):
        e = deux(L0, a0, 500, ("recouvrement", "1"), ("dims/b", str(L1)), ("a", str(a1)))
        if not pres(res(e)["taux_max"], paralleles(L1, a1, a1, 500), 1e-9):
            faux.append((L0, L1, a0, a1, pct(res(e))))
chk("9 suites « oui », puis b et a changés : le taux du recalcul à la main, à 10⁻⁹ près", not faux, faux)
# βLw,1 ≤ 0 (L_j ≥ 900·a) : refus nommé, comme C1 — y compris pour la plus petite de deux gorges
e = deux(2700, 5, 500, ("recouvrement", "1"), ("gorge/mode", "par_cordon"), ("bords/bas/a", "3"))
# (26/12/2026, réunion de l'étape 5 — la suite SUIT : le refus écrit ses milliers séparés, « 2 700 mm », espace fine insécable — E3)
chk("L_j = 2700 = 900 × 3 : la résistance du cordon de 3 mm est nulle, refus nommé (EN 1993-1-8 §4.11)",
    res(e)["statut"] == CT.IMPOSSIBLE and any("trop long, L_j = 2\u202f700 mm ≥ 900·a = 2\u202f700 mm" in m for m in res(e)["messages"]), res(e)["messages"])

# SOUD-16 : deux gorges — chaque cordon sa réduction ; le joint et son miroir rendent le même taux
for V, avant, attendu in ((2200, "80,4 % « Conforme »", 127.1), (1500, "54,8 %", 86.7)):
    rs = [res(deux(1300, 5, V, ("gorge/mode", "par_cordon"), ("bords/haut/a", str(h)), ("bords/bas/a", str(b)), ("recouvrement", "1"))) for h, b in ((8, 3), (3, 8))]
    chk(f"1300 mm, haut a 8, bas a 3, V_x {V} : {avant} → {attendu} %, comme son miroir (haut 3, bas 8)".replace(".", ","),
        all(pres(r["taux_max"], paralleles(1300, 8, 3, V), 1e-9) and pct(r) == attendu for r in rs), [pct(r) for r in rs])
r = rs[0]
chk("la carte et la note disent les deux βLw : 0,983 (a 8), 0,622 (a 3)", any("βLw = 0,983 (a 8), 0,622 (a 3) appliqués" in m for m in r["messages"])
    and pres(r["gouvernant"]["beta_Lw"], blw(1300, 3)) and r["gouvernant"]["joint_long"] == {"L_j": 1300.0, "a": 3.0}, r["messages"])
# un C 500 / 300 / 500 soudé d'un trait : il recouvre 500 mm, pas les 1 300 de sa passe
C500 = (("prereglage", "c_gauche"), ("dims/l_haut", "500"), ("dims/h", "300"), ("dims/l_bas", "500"), ("a", "5"), ("efforts/Vx", "500"), ("position/e", "100"))
e = jeu(*C500, ("passes", "continue"))
att = main(((105, 150, 600, 150, 5, 1), (600, -150, 600, 150, 5, 1), (105, -150, 600, -150, 5, 1)), 500e3, 0)
chk("C 500/300/500 d'un trait, a 5, V_x 500 : L_j 500 ≤ 750, aucune question, 37,3 % (avant : « 1 300 mm », puis 43,7 %)",
    pres(res(e)["taux_max"], att, 1e-9) and pct(res(e)) == 37.3 and res(e)["statut"] == CT.CONFORME, (pct(res(e)), res(e)["statut"]))

# SOUD-20 : la question se pose sur chaque cordon, avec SA gorge — la même, une passe ou trois
C700 = (("prereglage", "c_gauche"), ("dims/l_haut", "150"), ("dims/h", "700"), ("dims/l_bas", "150"), ("gorge/mode", "par_cordon"), ("bords/haut/a", "8"),
        ("bords/droite/a", "3"), ("bords/bas/a", "8"), ("efforts/Vy", "-250"), ("position/e", "-75"))


def question(r):
    return sorted(c["cle"] for c in r["controles"] if c["cle"].startswith("recouvrement:") and c["etat"] == CT.MANQUANT)


rs = {k: res(jeu(*C700, ("passes", k))) for k in ("separees", "continue")}
chk("C 150/700/150, a 8/3/8 : la verticale de 700 mm > 150·3 pose la question, en trois passes comme d'un trait (avant, d'un trait : 27,3 % « Conforme »)",
    all(question(r) == ["recouvrement:verticale"] and r["statut"] == CT.A_VERIFIER for r in rs.values()), {k: (question(r), r["statut"]) for k, r in rs.items()})
r = res(jeu(*C700, ("passes", "continue"), ("recouvrement", "1")))
chk("… « Recouvrement » : βLw,1 = 1,2 − 0,2·700/450 = 0,889 sur la verticale, 1 sur les deux autres",
    [(a, round(b, 3)) for a, b in r["pieces"]["gorges"]] == [(8.0, 1.0), (3.0, 0.889)], r["pieces"].get("gorges"))
# une arête saisie en deux morceaux alignés reste UNE longueur (2 × 400, a 3 : 800 > 450)
P2 = {"elements": [dict(S.LB.ELEMENT_SEGMENT, nom=n, x1=x, y1=0.0, x2=x + 400.0, y2=0.0, a=3.0) for n, x in (("un", 0.0), ("deux", 400.0))]}
c2 = dict(S.cas_neuf("S1"), params=dict(S.cas_neuf("S1")["params"], **P2), efforts=dict(S.EFFORTS_ZERO, Vx=50.0), ecran={})
chk("deux segments de 400 mm bout à bout, alignés, a 3 : une longueur de 800 mm, la question se pose", question(ET.verifier(c2)) == ["recouvrement:un + deux"],
    question(ET.verifier(c2)))
# un gabarit personnalisé porte sa réponse ; ce qu'on y AJOUTE ou ALLONGE repose la question
C2_LONG = (("config", "C2"), ("params/l", "1500"), ("params/tB", "10"), ("params/a", "5"), ("efforts/N", "300"), ("efforts/M", "0"))
g0 = res(jeu(*C2_LONG))
e = jeu(*C2_LONG, ("prereglage", "perso"))
chk("C2 de 1500 mm, a 5 : « Personnaliser » garde le taux et le statut (un cordon en T n'est pas un recouvrement)",
    pres(res(e)["taux_max"], g0["taux_max"], 1e-9) and res(e)["statut"] == g0["statut"] and not question(res(e)), (g0["statut"], res(e)["statut"]))
court = jeu(("params/elements/+", "segment"), etat=e)
long_ = jeu(("params/elements/2/x2", "1500"), ("params/elements/2/y1", "300"), ("params/elements/2/y2", "300"), etat=court)
chk("… un cordon court ajouté : rien à demander ; porté à 1500 mm : la question se pose, « à vérifier »",
    not question(res(court)) and "recouvrement:cordon 3" in question(res(long_)) and res(long_)["statut"] in (CT.A_VERIFIER, CT.NON_CONFORME)
    and cas(long_)["params"]["recouvrement"] is None, (question(res(court)), question(res(long_))))
chk("… « Pas de recouvrement » : la question tombe, la déclaration est dite (OK, §4.11), et se change dans l'éditeur",
    not question(res(jeu(("recouvrement", "0"), etat=long_))) and any(c["cle"] == "recouvrement" and c["etat"] == CT.OK for c in res(jeu(("recouvrement", "0"), etat=long_))["controles"])
    and 'data-chemin="recouvrement"' in S.resultat(jeu(("recouvrement", "0"), etat=long_))["donnees"])
C1_F = (("config", "C1"), ("params/b", "200"), ("params/L_rec", "300"), ("params/a", "5"), ("params/lateraux", False), ("params/frontaux", "1"), ("efforts/N", "300"))
e = jeu(*C1_F, ("prereglage", "perso"), ("params/elements/+", "segment"), ("params/elements/1/x2", "1500"), ("params/elements/1/y1", "100"), ("params/elements/1/y2", "100"))
chk("C1 frontal personnalisé + un latéral de 1500, a 5 : un recouvrement, βLw,1 = 0,80 compté (17,7 % « Conforme » sans réduction → 22,2 %)",
    pres(res(e)["beta_Lw"], blw(1500, 5)) and pct(res(e)) == 22.2, (res(e)["beta_Lw"], pct(res(e))))
# « Personnaliser » un C1 : C1 au bit près, quels que soient b, L, a — un frontal plus long que 150·a n'est pas L_j
faux = []
for b in (200, 1300):
    for L in (120, 700, 1400, 2600):
        for a in (3, 5, 8):
            for lat, fr in ((True, 0), (True, 2), (False, 1)):
                c = ET.nouveau_cas("C1")
                c["params"].update({"b": float(b), "L_rec": float(L), "a": float(a), "lateraux": lat, "frontaux": fr, "tA": 30.0, "tB": 30.0})
                c["efforts"] = {"N": 400.0, "V": 30.0}
                r1, r2 = ET.verifier(c), ET.verifier(PS.personnaliser(c))
                if r1["statut"] != r2["statut"] or (r1["taux_max"] is not None and not pres(r1["taux_max"], r2["taux_max"], 1e-9)):
                    faux.append((b, L, a, lat, fr, r1["statut"], pct(r1), r2["statut"], pct(r2)))
chk("72 recouvrements C1 personnalisés : même statut, même taux à 10⁻⁹ près (b jusqu'à 1300, L jusqu'à 2600, frontaux seuls compris)", not faux, faux[:4])
# une note d'avant : {L_j, a} se lit « oui » ; un gabarit personnalisé sans réponse la reçoit
a = deux(1000, 5, 1200)
a["cas"][0]["params"]["recouvrement"] = {"L_j": 1000.0, "a": 5.0}
n = S.normaliser(json.loads(json.dumps(a)))
chk("une note d'avant ({L_j, a}) : relue « oui », même taux (62,5 %) ; b porté à 3000 : 48,3 %",
    cas(n)["params"]["recouvrement"] is True and pres(res(n)["taux_max"], paralleles(1000, 5, 5, 1200), 1e-9)
    and pct(res(jeu(("dims/b", "3000"), etat=n))) == 48.3, cas(n)["params"]["recouvrement"])
# (relecture du 24/12/2026 : le dernier, un frontal de 1 200 mm, plus long que 150·a = 750 — sans sa marque, βLw,1 = 0,88 à tort)
C1_LARGE = (("config", "C1"), ("params/b", "1200"), ("params/L_rec", "300"), ("params/a", "5"), ("efforts/N", "300"))
for quoi, gestes, attendu in (("C2 de 1500", C2_LONG, False), ("C1 frontal seul", C1_F, True), ("C1 de 1200 de large, sous N : 16,3 %", C1_LARGE, True)):
    a = jeu(*gestes, ("prereglage", "perso"))
    cas(a)["params"].pop("recouvrement")
    for el in cas(a)["params"]["elements"]:
        el.pop("frontal", None)
    n = S.normaliser(json.loads(json.dumps(a)))
    chk(f"une note d'avant ({quoi} personnalisé, sans réponse) : relue « {'oui' if attendu else 'non'} », même taux, même statut",
        cas(n)["params"]["recouvrement"] is attendu and not question(res(n))
        and pres(res(n)["taux_max"], res(jeu(*gestes))["taux_max"], 1e-9) and res(n)["statut"] == res(jeu(*gestes))["statut"], (cas(n)["params"].get("recouvrement"), res(n)["statut"]))


# l'explication courte de la carte se refait à la main : C 150/900/150, a 4, V_y −65 à 0 : L_j 900, βLw = 1,2 − 0,2·900/600 = 0,9 ; le cordon du
# haut est horizontal, σ⊥ = q_n/(√2·a·βLw) = 82,80/(√2 × 4 × 0,9) = 16,26
e = jeu(("prereglage", "c_gauche"), ("dims/l_haut", "150"), ("dims/h", "900"), ("dims/l_bas", "150"), ("a", "4"), ("efforts/Vy", "-65"), ("position/e", "260"),
        ("prereglage", "perso"), ("recouvrement", "1"))
t_ = carte(e)
chk("la carte écrit βLw entre le flux et la gorge : « 1,2 − 0,2 × 900/(150 × 4) = 0,900 · |q|/β Lw = 141,59 », et σ⊥ se refait depuis q",
    "= 1,2 − 0,2 × 900/(150 × 4) = 0,900 · |q|/β Lw = 141,59 N/mm" in t_ and "q (−96,86 ; −82,80) N/mm" in t_ and "σ ⊥ +16,26" in t_
    and abs(82.80 / (math.sqrt(2.0) * 4 * 0.9) - 16.26) < 0.01, t_[t_.find("Au point"):][:420])
chk("… et la bulle du point aussi : « |q|/β Lw 141,6 (β Lw 0,900) »", "|q| 127,4 |q|/β Lw 141,6 (β Lw 0,900) gorge σ ⊥ +16,3" in t_, t_[t_.find("|q|/β Lw 1"):][:120])
chk("… sans recouvrement, ni l'une ni l'autre", "β Lw = 1,2" not in carte(jeu(("recouvrement", "0"), etat=e)) and "|q|/β" not in carte(jeu(("recouvrement", "0"), etat=e)), "")


# ==================================================================== SOUD-02 · SOUD-06
print("\nSOUD-02 · après « Personnaliser », une pénétration ne dépasse pas la pièce, et la pièce entière est le plafond (§4.7)")
# C7 b 200, t 12, p 5 des deux faces, N 600 : σ⊥ = 600 000/(2·5·200) = 300 N/mm² > 0,9·f_u/γM2 = 259,2 : 115,7 %. Dès p₁ + p₂ ≥ 12 :
# la pièce, 600 000/(12·200) = 250 N/mm² pour f_y = 235 : 106,4 %. Avant : « a 6 ★ 96,5 % », a 8 72,3 %, a 20 28,9 % « Conforme »
C7_P = (("config", "C7"), ("params/b", "200"), ("params/t", "12"), ("params/penetration", "partielle"), ("params/p", "5"), ("efforts/N", "600"), ("prereglage", "perso"))
C2_P = (("config", "C2"), ("params/l", "200"), ("params/tB", "10"), ("params/tA", "10"), ("params/jonction", "partielle"), ("params/p", "4"), ("efforts/N", "500"),
        ("efforts/M", "0"), ("prereglage", "perso"))
for nom, gestes, piece, trop, avant in (("C7 t 12, p 5 des deux faces, N 600", C7_P, 250.0 / 235.0, "13", "a 6 ★ 96,5 %, a 8 72,3 %"),
                                        ("C2 t_B 10, p 4 des deux faces, N 500", C2_P, 250.0 / 235.0, "11", "a 5 ★ 96,5 %, a 8 60,3 %")):
    e = jeu(*gestes)
    h = S.selecteur(copy.deepcopy(e), "gorges:12")
    lus = {a: t for a, t in re.findall(r'data-valeur="([\d,]+)"[^>]*>.*?<span class="sdr-taux"[^>]*>([\d ,]+ %|—)</span>', h)}
    vals = [float(t[:-2].replace(",", ".")) for t in lus.values() if t != "—"]
    chk(f"{nom} : aucune pénétration proposée ne fait mieux que la pièce ({100 * piece:.1f} %), aucune étoile (avant : {avant})".replace("106.4", "106,4"),
        len(lus) == 8 and min(vals) == round(100 * piece, 1) and "data-plus-petite" not in h and ">p 6 " in h, (lus, "data-plus-petite" in h))
    r = res(jeu(("a", "8"), etat=e))
    chk(f"{nom}, puis p 8 : p₁ + p₂ ≥ t, la pièce gouverne, {100 * piece:.1f} % ; la soudure est UNE, de la longueur du plat, et la note le dit".replace("106.4", "106,4"),
        pres(r["taux_max"], piece, 1e-9) and r["statut"] == CT.NON_CONFORME and [(c["l_eff"], c["pleine"]) for c in r["chaines"]] == [(200.0, True)]
        and any("p₁ + p₂ = 16 mm ≥ t" in m for m in r["messages"]) and sum(p["l_eff"] for p in r["passes"]) == 200.0, (pct(r), r["chaines"], r["messages"]))
    r = res(jeu(("a", trop), etat=e))
    chk(f"{nom}, puis p {trop} : plus grande que la pièce, refus nommé, comme le gabarit", r["statut"] == CT.IMPOSSIBLE
        and any("plus grande que l'épaisseur t" in m for m in r["messages"]), r["messages"])


def gabarit(cfg, t, p, deux, ef, jon="partielle", a=5.0, tr=None):
    c = ET.nouveau_cas(cfg)
    c["params"].update({"p": float(p), "a": float(a), "poteau": "plat"} if cfg == "C3" else {"p": float(p)} if cfg == "C7" else {"p": float(p), "a": float(a), "tA": float(t)})
    c["params"]["tB" if cfg == "C2" else "t"] = float(t)
    c["params"]["deux_faces" if cfg == "C7" else "deux_cordons"] = deux
    c["params"]["penetration" if cfg == "C7" else "jonction"] = jon
    if tr:
        c["params"]["troncons"] = dict(tr)
    c["efforts"] = dict({k: 0.0 for k in c["efforts"]}, **ef)
    return c


EFF = {"C2": {"N": 60.0, "Va": 30.0, "M": 0.3}, "C3": {"V": 40.0, "N": 20.0}, "C7": {"N": 90.0, "V": 30.0, "M": 1.0}}
faux, n = [], 0
for cfg in ("C2", "C3", "C7"):
    for t in (8.0, 12.0, 20.0):
        for deux_ in (True, False):
            e0 = {"cas": [dict(gabarit(cfg, t, 3.0, deux_, EFF[cfg]), nom="S1")], "actif": 0}
            e = jeu(("prereglage", "perso"), etat=e0)
            for p in (3.0, 3.9, t / 2 - 0.1, t / 2, t / 2 + 0.7, t - 0.5, t, t + 0.5):
                a, b = ET.verifier(gabarit(cfg, t, p, deux_, EFF[cfg])), res(jeu(("a", str(p)), etat=e))
                n += 1
                if a["statut"] != b["statut"] or (a["taux_max"] is not None and not pres(a["taux_max"], b["taux_max"], 1e-9)):
                    faux.append((cfg, t, deux_, p, a["statut"], pct(a), b["statut"], pct(b)))
chk(f"{n} états C2, C3, C7 personnalisés à p 3, puis p de 3 à t + 0,5 : le statut et le taux du gabarit à cette pénétration, à 10⁻⁹ près", not faux, faux[:5])
# C5 : l'âme a SON épaisseur (t_w 5,6), la semelle la sienne (t_f 8,5, dont la face intérieure s'arrête aux congés)
c5 = ET.nouveau_cas("C5")
c5["params"].update({"jonction_semelles": "partielle", "p_f": 3.0, "ame": False})
e = jeu(("prereglage", "perso"), etat={"cas": [dict(c5, nom="S1")], "actif": 0})
r1, r2 = res(jeu(("a", "4"), etat=e)), res(jeu(("a", "4,5"), etat=e))
c5["params"]["p_f"] = 4.0
chk("C5, semelles partielles : p 4 (2p < t_f 8,5) = le gabarit ; p 4,5 : la pénétration traverse la semelle, refus qui le dit",
    pres(r1["taux_max"], ET.verifier(c5)["taux_max"], 1e-9) and r2["statut"] == CT.IMPOSSIBLE and any("traverse la pièce" in m for m in r2["messages"]), (pct(r1), r2["messages"]))
# par tronçons : une pénétration qui traverse la pièce est une soudure bout à bout, refusée (§4.3.4)
e = jeu(("prereglage", "perso"), etat={"cas": [dict(gabarit("C2", 10, 4, True, EFF["C2"], tr={"n": 2, "l": 60.0}), nom="S1")], "actif": 0})
r1, r2 = res(e), res(jeu(("a", "5"), etat=e))
chk("C2 t 10, p 4 par tronçons, puis p 5 : refus, « par tronçons » (avant : 60 mm de bout à bout par tronçon comptés comme deux pénétrations)",
    r1["statut"] != CT.IMPOSSIBLE and r2["statut"] == CT.IMPOSSIBLE and any("ne se pose pas par tronçons" in m for m in r2["messages"]), (r1["statut"], r2["messages"]))
# un tube C6 d'une note enregistrée : p = t est la paroi entière, p > t un refus (avant : a 8 dans une paroi de 4 mm, 51,0 % « Conforme »)
c6 = ET.nouveau_cas("C6")
c6["params"].update({"profil": "CHS 88.9x4", "jonction": "partielle", "p": 3.0})
c6["efforts"] = dict({k: 0.0 for k in c6["efforts"]}, My=5.0)
e = jeu(("prereglage", "perso"), etat={"cas": [dict(c6, nom="S1")], "actif": 0})
c6["params"]["p"] = 4.0
chk("C6 CHS 88,9×4 personnalisé : p 4 = t, la paroi entière comme au gabarit ; p 8 : refus",
    pres(res(jeu(("a", "4"), etat=e))["taux_max"], ET.verifier(c6)["taux_max"], 1e-9) and res(jeu(("a", "8"), etat=e))["statut"] == CT.IMPOSSIBLE, pct(ET.verifier(c6)))

print("\nSOUD-06 · l'épaisseur changée après « Personnaliser » est celle que le calcul prend (§4.7.1)")
# C2 pleine l 200, t_B 20 → 10, N 600 : 600 000/(10·200) = 300 N/mm² ; f_y 225 (le support de 20 mm) : 133,3 % (avant 66,7 % « Conforme »)
C2_PL = (("config", "C2"), ("params/l", "200"), ("params/tB", "20"), ("params/tA", "20"), ("params/jonction", "pleine"), ("efforts/N", "600"), ("efforts/M", "0"), ("prereglage", "perso"))
e = jeu(*C2_PL)
r = res(jeu(("params/tB", "10"), etat=e))
chk("C2 pleine personnalisée, t_B 20 → 10, N 600 : 66,7 % « Conforme » → 133,3 % « Non conforme »",
    pres(r["taux_max"], 300.0 / 225.0, 1e-9) and r["statut"] == CT.NON_CONFORME, pct(r))
chk("la phrase écrit l'épaisseur comptée, jamais une gorge : « pleine pénétration t 20 », puis « t 10 » (avant « a 20 »)",
    "· pleine pénétration t 20 ·" in phrase(e) and "· pleine pénétration t 10 ·" in phrase(jeu(("params/tB", "10"), etat=e)), phrase(e))
h = S.resultat(copy.deepcopy(e))["donnees"]
chk("la ligne du cordon montre son épaisseur t à la place d'une gorge ; une gorge y est refusée, pour tous comme pour un",
    'data-chemin="params/elements/0/t"' in h and 'data-chemin="params/elements/0/a"' not in h and 'data-chemin="a"' not in h
    and "sans gorge" in refus(e, "a", "3") and "sans gorge" in refus(e, "params/elements/0/a", "3"), (refus(e, "a", "3"), refus(e, "params/elements/0/a", "3")))
chk("l'épaisseur saisie sur la ligne : comptée (t 10 : 133,3 %) ; au plus celle de la pièce",
    pres(res(jeu(("params/elements/0/t", "10"), etat=e))["taux_max"], 300.0 / 225.0, 1e-9) and "Au plus 20 mm" in refus(e, "params/elements/0/t", "30"), refus(e, "params/elements/0/t", "30"))
faux, n = [], 0
for cfg in ("C2", "C3", "C7"):
    for jon in (("partielle", "pleine") if cfg == "C7" else ("angle", "partielle", "pleine")):
        for deux_ in (True, False):
            for t0, t1 in ((20.0, 10.0), (10.0, 24.0), (16.0, 12.0)):
                e = jeu(("prereglage", "perso"), etat={"cas": [dict(gabarit(cfg, t0, 5, deux_, EFF[cfg], jon), nom="S1")], "actif": 0})
                e = jeu(*[(f"params/{k}", str(t1)) for k in (("tA", "tB") if cfg == "C7" else ("tB",))], etat=e)
                att = gabarit(cfg, t1, 5, deux_, EFF[cfg], jon)
                if cfg == "C2":
                    att["params"]["tA"] = t0
                a, b = ET.verifier(att), res(e)
                n += 1
                if a["statut"] != b["statut"] or (a["taux_max"] is not None and not pres(a["taux_max"], b["taux_max"], 1e-9)):
                    faux.append((cfg, jon, deux_, t0, t1, a["statut"], pct(a), b["statut"], pct(b)))
chk(f"{n} états C2, C3, C7 en angle, partielle et pleine, une et deux faces, personnalisés puis t changé : le gabarit à cette épaisseur, à 10⁻⁹ près", not faux, faux[:5])
# un support « plat » d'épaisseur non saisie (C3) est pris égal à la pièce, et le reste : t_B vidé, puis 12 ; une autre hypothèse n'y touche pas
e = jeu(("prereglage", "perso"), ("params/tB", ""), ("params/tB", "12"), etat={"cas": [dict(gabarit("C3", 20.0, 5, True, EFF["C3"], "pleine"), nom="S1")], "actif": 0})
autre = {"tA": 5.0, "tB": 5.0, "hypothese_epaisseur": "une autre hypothèse", "elements": []}
PS.changer_epaisseur(autre, "tB", 8.0)
chk("C3 sur un support « plat », t_B vidé puis 12 : t_A 12, l'hypothèse le dit, le gabarit à 12 ; une autre hypothèse, une autre t_A : gardées",
    cas(e)["params"]["tA"] == 12.0 and res(e)["acier"]["hypothese"].endswith("prise égale à t = 12 mm")
    and pres(res(e)["taux_max"], ET.verifier(gabarit("C3", 12.0, 5, True, EFF["C3"], "pleine"))["taux_max"], 1e-9)
    and autre["tA"] == 5.0 and autre["hypothese_epaisseur"] == "une autre hypothèse", (cas(e)["params"].get("tA"), cas(e)["params"].get("hypothese_epaisseur"), autre))
# les deux cordons d'angle d'un T suivent aussi les faces : C2 a 5, t_B 20 → 10, N 200, M 2 : I = 2·5·190·5² = 47 500 mm⁴,
# f_z = 200 000/1 900 + 2·10⁶·5/47 500 = 315,8 N/mm² ; σ_c = 2·315,8/√2 = 446,6 : 124,1 % (avant, les cordons à ±10 : 82,7 % « Conforme »)
e = jeu(("config", "C2"), ("params/l", "200"), ("params/tB", "20"), ("params/tA", "20"), ("params/a", "5"), ("efforts/N", "200"), ("efforts/M", "2"),
        ("prereglage", "perso"), ("params/tB", "10"))
chk("C2 en cordons d'angle, t_B 20 → 10, N 200, M 2 : 82,7 % « Conforme » → 124,1 %", pres(res(e)["taux_max"], math.sqrt(2.0) * (200e3 / 1900 + 2e6 * 5 / 47500) / 360, 1e-9), pct(res(e)))
# C5 : t_B est la paroi la plus épaisse (la semelle, 8,5) ; l'âme garde la sienne (5,6)
c5 = ET.nouveau_cas("C5")
c5["params"].update({"jonction_semelles": "pleine", "jonction_ame": "pleine"})
e = jeu(("prereglage", "perso"), etat={"cas": [dict(c5, nom="S1")], "actif": 0})
chk("C5 IPE 200 pleine personnalisé : taux inchangé, « t 8,5 / 8,5 / 5,6 » ; t_B 10 : les semelles à 10, l'âme à 5,6",
    pres(res(e)["taux_max"], ET.verifier(c5)["taux_max"], 1e-9) and "pleine pénétration t 8,5 / 8,5 / 5,6" in phrase(e)
    and "pleine pénétration t 10 / 10 / 5,6" in phrase(jeu(("params/tB", "10"), etat=e)), phrase(e))
chk("… t_B 5,6 (l'épaisseur de l'âme), puis 10 : l'âme reste à 5,6 ; t_B vidé puis 12 : de même",
    "pleine pénétration t 10 / 10 / 5,6" in phrase(jeu(("params/tB", "5,6"), ("params/tB", "10"), etat=e))
    and "pleine pénétration t 12 / 12 / 5,6" in phrase(jeu(("params/tB", ""), ("params/tB", "12"), etat=e)), phrase(jeu(("params/tB", "5,6"), ("params/tB", "10"), etat=e)))
# des pénétrations qui traversaient la pièce ne traversent pas une pièce plus épaisse : la semelle d'un C5 (2·p_f = 12 mm) portée à 20
c5["params"].update({"jonction_semelles": "partielle", "p_f": 6.0})
e = jeu(("prereglage", "perso"), etat={"cas": [dict(c5, nom="S1")], "actif": 0})
r = res(jeu(("params/tB", "20"), etat=e))
chk("C5 semelles partielles p 6 (12 mm ≥ t_f 8,5 : pleine pénétration, comme au gabarit) ; t_B 20 : refus, elle ne traverse plus la pièce",
    pres(res(e)["taux_max"], ET.verifier(c5)["taux_max"], 1e-9) and r["statut"] == CT.IMPOSSIBLE
    and any("12 mm en tout, ne traversent pas la pièce de t = 20 mm" in m for m in r["messages"]), (pct(res(e)), r["messages"]))
# un bout à bout vaut la plus mince des DEUX pièces : t_A seul ramené à 10
e = jeu(("prereglage", "perso"), ("params/tA", "10"), etat={"cas": [dict(gabarit("C7", 20.0, 5, True, {"N": 700.0}, "pleine"), nom="S1")], "actif": 0})
chk("C7 pleine t 20, N 700, t_A seul ramené à 10 : 700 000/(10·150) = 466,7 N/mm² sur f_y 225 (la pièce de 20) : 207,4 %",
    pres(res(e)["taux_max"], 700e3 / (10 * 150) / 225.0, 1e-9), pct(res(e)))
# une note d'avant : ses cordons n'ont pas d'épaisseur, et t_B y a été changé sans que le calcul le sache
for jon, avant, attendu in (("partielle", 64.3, 88.9), ("pleine", 44.4, 88.9)):
    a = jeu(("config", "C2"), ("params/l", "200"), ("params/tB", "20"), ("params/tA", "20"), ("params/jonction", jon), ("params/p", "6"), ("efforts/N", "400"), ("efforts/M", "0"), ("prereglage", "perso"))
    cas(a)["params"].pop("recouvrement")
    if jon == "partielle":
        for el in cas(a)["params"]["elements"]:
            el.pop("t")
    n1 = S.normaliser(json.loads(json.dumps(a)))
    cas(a)["params"]["tB"] = 10.0
    n2 = S.normaliser(json.loads(json.dumps(a)))
    chk(f"une note d'avant, C2 {jon}, N 400 : relue, même taux ({avant} %) ; celle où t_B avait été ramené à 10 : {avant} % → {attendu} %, ce que rend le gabarit".replace(".", ","),
        pct(res(n1)) == avant and pct(res(n2)) == attendu, (pct(res(n1)), pct(res(n2))))


# ==================================================================== SOUD-03 · SOUD-04 · SOUD-15 · SOUD-18
print("\nSOUD-03, SOUD-04 · un tube carré ou rectangulaire se soude tout autour : des arcs y sont refusés, aucune réserve à tort")


def depose(e):
    """La longueur DÉPOSÉE que le moteur compte (mm) : la somme des passes soudées de ses éléments (``topologie``)."""
    return sum(p["l_depose"] for p in TP.passes(cas(e)["params"]))


def tube(profil, *suite, a="4", **ef):
    return jeu(("prereglage", "cercle"), ("profil", profil), ("a", a), *suite, *[(f"efforts/{k}", str(v)) for k, v in ef.items()])


for profil, h, b, t in (("SHS 100x100x5", 100, 100, 5), ("RHS 120x80x5", 120, 80, 5), ("SHS 60x60x4", 60, 60, 4)):
    re_ = 1.5 * t                                                   # le rayon extérieur des coins (EN 10210-2)
    tour = 2 * (h + b) - 8 * re_ + 2 * math.pi * re_                 # le pourtour, à la main : SHS 100×100×5 : 387,1 mm
    e = tube(profil, FZ=-20)
    r = res(e)
    c6 = ET.nouveau_cas("C6")
    c6["params"].update({"profil": profil, "a": 4.0})
    c6["efforts"] = dict({k: 0.0 for k in c6["efforts"]}, N=-20.0)
    # N/(a·L) sur les gorges, σ⊥ = τ⊥ = q/√2, σ_c = √2·q : SHS 100×100×5, 20 000/(4·387,1) = 12,9 N/mm² : 5,1 %
    chk(f"{profil} soudé tout autour, a 4, F_z −20 : « Conforme », {100 * math.sqrt(2) * 20e3 / (4 * tour) / 360:.1f} %, sans réserve, comme le gabarit C6 (avant : « À vérifier », soudure partielle)".replace(".", ","),
        pres(r["taux_max"], math.sqrt(2) * 20e3 / (4 * tour) / 360, 1e-9) and r["statut"] == CT.CONFORME == ET.verifier(c6)["statut"]
        and pres(r["taux_max"], ET.verifier(c6)["taux_max"], 1e-9) and abs(depose(e) - tour) < 1e-6 and "soudé tout autour" in phrase(e), (r["statut"], pct(r), depose(e), tour))
    h_ = S.resultat(copy.deepcopy(e))["donnees"]
    msg = [refus(e, "soudure", k) for k in ("arc", "deux", "repartis")] + [refus(e, "arcs/+", "1")]
    chk(f"{profil} : « un arc », « × 2 opposés », « n répartis » ne sont pas offerts, et refusés (avant : « 2 × 40 mm opposés » écrit, tout le pourtour calculé)",
        'data-chemin="soudure"' not in h_ and all("des arcs se soudent sur un tube rond" in m for m in msg), msg)
e = tube("CHS 88.9x4", ("soudure", "deux"), FZ=80)
e1, notice = geste(e, "profil", "SHS 100x100x5")
chk("un tube rond soudé par arcs devient carré : tout autour, et la notice le dit",
    str(notice).startswith("SHS 100×100×5 : soudé tout autour") and "soudé tout autour" in phrase(e1) and abs(depose(e1) - 387.12) < 0.01 and pct(res(e1)) == 20.3,
    (str(notice), phrase(e1)))
a = tube("SHS 100x100x5", FZ=80)
cas(a)["params"]["prereglage"]["dims"].update({"arcs": [{"centre": 90.0, "longueur": 40.0}], "opposes": True})
n = S.normaliser(json.loads(json.dumps(a)))
chk("une note d'avant (SHS « 2 × 40 mm opposés », 20,3 %) : le calcul est refusé, en le disant ; le bouton « tout autour » la répare",
    res(n)["statut"] == CT.IMPOSSIBLE and any("des arcs se soudent sur un tube rond" in m for m in res(n)["messages"])
    and 'data-chemin="soudure"' in S.resultat(copy.deepcopy(n))["donnees"] and pct(res(jeu(("soudure", "tout"), etat=n))) == 20.3, res(n)["messages"])

print("\nSOUD-15 · un arc de tube se dit d'une seule façon : la longueur écrite est la longueur déposée")


def main_arc(R_, a_, deb, bal, Fx, Fy):
    """L'arc à la main : 2 000 petites cordes de sa partie efficace (− a à chaque bout), par la même règle que ``main``."""
    d = math.degrees(a_ / R_)
    n = 2000
    pts = [(R_ * math.cos(math.radians(x)), R_ * math.sin(math.radians(x))) for x in (deb + d + (bal - 2 * d) * i / n for i in range(n + 1))]
    return main([(x1, y1, x2, y2, a_, 1) for (x1, y1), (x2, y2) in zip(pts, pts[1:])], Fx, Fy)


ARC273 = (("soudure", "arc"), ("arcs/0/depart", "0"), ("arcs/0/balayage", "270"))
e = tube("CHS 273x6.3", *ARC273, ("arcs/0/fin", "30"), FX=20)
att = main_arc(136.5, 4.0, 0.0, 30.0, 20e3, 0.0)
chk("CHS 273×6,3, un arc de 270° dont la poignée de fin glisse à 30° : « 71,5 mm à 15° », 4,2 % → 133,4 % « Non conforme »",
    "soudé 71,5 mm à 15°" in phrase(e) and abs(res(e)["taux_max"] / att - 1) < 2e-3 and pct(res(e)) == 133.4 and abs(depose(e) - 71.5) < 0.05, (phrase(e), pct(res(e)), att))
a = tube("CHS 273x6.3", *ARC273, FX=20)
cas(a)["params"]["prereglage"]["dims"]["arcs"][0].update({"longueur": 71.5, "centre": 15.0})
n = S.normaliser(json.loads(json.dumps(a)))
chk("une note d'avant qui porte les deux grandeurs : la longueur, celle que la phrase écrivait", "balayage" not in cas(n)["params"]["prereglage"]["dims"]["arcs"][0]
    and pct(res(n)) == 133.4 and abs(depose(n) - 71.5) < 0.05, cas(n)["params"]["prereglage"]["dims"]["arcs"])
chk("un arc plus long que le tour, un bord plus long que l'arête : refusés, la saisie dit pourquoi",
    "plus que le tour du tube (857,7 mm)" in refus(e, "arcs/0/longueur", "900")
    and "Au plus 100 mm" in refus(jeu(("prereglage", "ligne")), "bords/bas/longueur", "150"),
    (refus(e, "arcs/0/longueur", "900"), refus(jeu(("prereglage", "ligne")), "bords/bas/longueur", "150")))
e = jeu(("prereglage", "ligne"), ("bords/bas/longueur", "90"), ("efforts/Vx", "10"), ("dims/b", "80"))
chk("une arête de 100 dont 90 soudés, ramenée à 80 : 80 mm écrits, 80 mm déposés (avant : 90 écrits)", "80 mm sur le bord bas" in phrase(e) and abs(depose(e) - 80) < 1e-9, phrase(e))


def longueur_ecrite(e):
    """La longueur soudée que la PHRASE écrit pour un tube rond (mm) ; None quand elle ne la dit pas (« 3 arcs »)."""
    f = next(m["texte"] for m in SP.mots(cas(e), res(e), "S1")[0] if m["mot"] == "forme")
    D = {"CHS 88.9x4": 88.9, "CHS 168.3x5": 168.3, "CHS 273x6.3": 273.0}[cas(e)["params"]["prereglage"]["dims"]["profil"]]
    if f == "tout autour":
        return math.pi * D
    m = re.match(r"(?:(\d+) × )?([\d ,]+)( mm|°)", f)
    if not m:
        return None
    x = float(m.group(2).replace(" ", "").replace(",", "."))
    return int(m.group(1) or 1) * (x if m.group(3) == " mm" else math.pi * D * x / 360.0)


SUITES_ARCS = [
    [("soudure", "arc"), ("arcs/0/balayage", "120"), ("arcs/0/debut", "10"), ("arcs/0/fin", "95"), ("arcs/0/centre", "45")],
    [("soudure", "deux"), ("arcs/0/balayage", "50"), ("arcs/0/fin", "130"), ("arcs/0/longueur", "61,5"), ("arcs/0/depart", "20")],
    [("soudure", "repartis"), ("arcs/0/balayage", "30"), ("arcs/n", "4"), ("arcs/0/debut", "80"), ("soudure", "repartis")],
    [("soudure", "arc"), ("arcs/0/balayage", "200"), ("arcs/+", {"debut": 230.0, "fin": 280.0}), ("arcs/1/balayage", "40"), ("arcs/1/fin", "300"), ("arcs/0/retirer", "1")],
    [("soudure", "deux"), ("arcs/0/balayage", "70"), ("arcs/0/debut", "50"), ("arcs/+", "1"), ("arcs/2/retirer", "1"), ("soudure", "deux"), ("soudure", "tout")],
    [("soudure", "arc"), ("arcs/0/longueur", "80"), ("arcs/0/fin", "170"), ("arcs/0/balayage", "33,3"), ("arcs/0/centre", "0"), ("soudure", "repartis"), ("arcs/n", "5")],
]
faux, n = [], 0
for profil in ("CHS 88.9x4", "CHS 168.3x5", "CHS 273x6.3"):
    for suite in SUITES_ARCS:
        e = tube(profil, FX=5, MY=1)
        for ch, v in suite:
            e = jeu((ch, v), etat=e)
            arcs = cas(e)["params"]["prereglage"]["dims"].get("arcs") or []
            L = longueur_ecrite(e)
            n += 1
            if any(("longueur" in x) == ("balayage" in x) for x in arcs) or (L is not None and abs(L - depose(e)) > 0.06 * max(1, len(arcs))):
                faux.append((profil, ch, v, L, depose(e), arcs))
chk(f"{n} gestes d'arc (champs, poignées, départ, centre, arcs ajoutés, répartis, opposés, ôtés) : une seule grandeur par arc, et la longueur de la phrase est celle du calcul", not faux, faux[:3])

print("\nSOUD-18 · « Personnaliser » un tube soudé en partie garde sa réserve (§4.12)")
reserves = lambda r: sorted(c["court"] for c in r["controles"] if c["etat"] != CT.OK)  # noqa: E731
for quoi, suite, taux, n_res in (("un arc de 270°", (("soudure", "arc"), ("arcs/0/depart", "0"), ("arcs/0/balayage", "270")), 10.6, 2),
                                 ("2 × 150 mm opposés", (("soudure", "deux"), ("arcs/0/longueur", "150")), 6.9, 1),
                                 ("3 × 100 mm", (("soudure", "repartis"), ("arcs/0/longueur", "100"), ("arcs/n", "3")), None, 1)):
    e = tube("CHS 168.3x5", *suite, FZ=20)
    e1 = jeu(("prereglage", "perso"), etat=e)
    r0, r1 = res(e), res(e1)
    chk(f"CHS 168,3×5, F_z 20, {quoi} : « À vérifier » avant et après « Personnaliser » (avant : « Conforme »), mêmes taux et réserves",
        r0["statut"] == r1["statut"] == CT.A_VERIFIER and reserves(r0) == reserves(r1) and len(reserves(r1)) == n_res and pres(r0["taux_max"], r1["taux_max"], 1e-9)
        and (taux is None or pct(r1) == taux), (r0["statut"], r1["statut"], reserves(r1), pct(r1)))
e = jeu(("prereglage", "perso"), ("params/elements/0/ang2", "360"),
        etat=tube("CHS 168.3x5", ("soudure", "arc"), ("arcs/0/depart", "0"), ("arcs/0/balayage", "270"), FZ=20))
chk("… l'arc porté à 360° en cordons libres : le tour est complet, la réserve tombe (§4.12(3))", res(e)["statut"] == CT.CONFORME and not reserves(res(e)), reserves(res(e)))
e = jeu(("prereglage", "perso"), ("params/elements/1/-", "1"), etat=tube("SHS 100x100x5", FZ=-20))
chk("… un tube carré personnalisé dont on ôte une face : soudé en partie, la réserve vient", any("soudure partielle sur tube" in x for x in reserves(res(e))), reserves(res(e)))


# ==================================================================== CROI-07
print("\nCROI-07 · un gabarit attend SA charge, comme une tuile : aucun verdict sous une charge que personne n'a saisie")
# Avant : la charge d'exemple du moteur restait dans le cas. Tuile « rectangle » puis C2 : « Charge à poser » à l'écran, « CONFORME 49,6 % »
# dans la note (N +40, M +1), et « Conforme » à l'écran au clic suivant ; une charge déjà saisie (V_y −250, 112,8 %) y était remplacée
TUILES_ = ("ligne", "paralleles", "c_gauche", "c_droit", "rectangle", "cercle", "profile", "perso")
faux, n = [], 0
for t_ in (None,) + TUILES_:
    for cfg in CF.CONFIGS:
        e = jeu(*(() if t_ is None else (("prereglage", t_),)), ("config", cfg))
        r = S.resultat(copy.deepcopy(e))
        n += 1
        montres = re.findall(r'data-chemin="(?:efforts|plats/\d)/\w+"[^>]*value="([^"]*)"', r["donnees"])
        if r["resume"]["statut"] != "Charge à poser" or any(cas(e)["efforts"].values()) or not montres or any(montres) or "◉" in "".join(v["svg"] for v in r["vues"]) \
                or "charge ?" not in phrase(e) or "★" in S.gorges_proposees(cas(e), "12"):
            faux.append((t_, cfg, r["resume"], montres))
chk(f"note neuve ou tuile, puis chaque gabarit du menu « Type » ({n} suites) : « Charge à poser », des champs vides, ni taux, ni point, ni ★", not faux, faux[:4])
e = jeu(("prereglage", "rectangle"), ("efforts/Vy", "-250"))
e2, e5 = jeu(("config", "C2"), etat=e), jeu(("config", "C2"), ("efforts/N", "100"), ("config", "C5"))
chk("une charge saisie n'est jamais remplacée par une charge d'exemple : rectangle V_y −250 (112,8 %) puis C2, C2 N 100 puis C5 : « Charge à poser » (avant « Conforme » 49,6 et 67,8 %)",
    pct(res(e)) == 112.8 and all(S.resultat(copy.deepcopy(x))["resume"]["statut"] == "Charge à poser" for x in (e2, e5)), (pct(res(e)), pct(res(e2)), pct(res(e5))))
faux = []
for cfg in CF.CONFIGS:
    d = ET.nouveau_cas(cfg)
    x = jeu(("config", cfg), *[(f"efforts/{k}", str(v).replace(".", ",")) for k, v in d["efforts"].items()])
    if not pres(res(x)["taux_max"], ET.verifier(d)["taux_max"], 1e-12) or res(x)["statut"] != ET.verifier(d)["statut"] or SP.charge_absente(cas(x)):
        faux.append((cfg, pct(res(x)), pct(ET.verifier(d))))
v20 = ET.nouveau_cas("C5")
v20["efforts"] = dict({k: 0.0 for k in v20["efforts"]}, Vz=20.0)
chk("la charge saisie est celle qui se calcule : les 8 gabarits sous leur charge d'exemple TAPÉE, comme le moteur ; C5, V_z 20 seul : 3,2 % (avant 64,8 %, M_y 30 gardé)",
    not faux and pres(res(jeu(("config", "C5"), ("efforts/Vz", "20")))["taux_max"], ET.verifier(v20)["taux_max"], 1e-12) and pct(ET.verifier(v20)) == 3.2, faux)
a = jeu(("prereglage", "rectangle"), ("config", "C5"))
cas(a)["efforts"] = dict(CF.EFFORTS_DEFAUT["C5"])                 # (enregistrée avant : la charge d'exemple sous « charge à poser »)
chk("une note enregistrée ainsi avant : rouverte, « Charge à poser » (avant « Conforme » 67,8 %)",
    S.resultat(S.normaliser(json.loads(json.dumps(a))))["resume"]["statut"] == "Charge à poser", cas(a))
o = {"cas": [ET.nouveau_cas("C2", "S1")], "actif": 0}
o = jeu(("config", "C5"), etat=o)
chk("un cas d'origine (sans les réglages de cet écran) garde le comportement de l'écran d'origine : C5 et sa charge d'exemple",
    cas(o)["efforts"] == CF.EFFORTS_DEFAUT["C5"] and "ecran" not in cas(o), cas(o).get("ecran"))
e = jeu(("config", "C1"), ("params/L_rec", "4500"))
r = S.resultat(copy.deepcopy(e))
chk("un calcul impossible reste « impossible » sans charge, dans le résumé comme dans la carte", r["resume"]["statut"] == "Calcul impossible" and "Calcul impossible" in carte(e), r["resume"])
for cfg in ("C2", "C5"):
    d = S.telecharger(jeu(("prereglage", "rectangle"), ("config", cfg)), "note_pdf", {"nom": "x"})
    with pymupdf.open(stream=base64.b64decode(d["base64"]), filetype="pdf") as doc:
        t_ = " ".join(p.get_text() for p in doc)
    chk(f"la note du même état ({cfg}) : « CHARGE À POSER », sans verdict ni η (avant « CONFORME »)", "CHARGE À POSER" in t_ and "CONFORME" not in t_ and "η max" not in t_, t_[:300])
# la règle générale : une commande rend un état déjà RELU — ce que l'écran dit au clic suivant est ce qu'il vient de dire
faux, n = [], 0
DEPARTS = [(t_, (("prereglage", t_),)) for t_ in TUILES_] + [(c_, (("config", c_),)) for c_ in CF.CONFIGS] + [
    ("C chargé", (("prereglage", "c_gauche"), ("efforts/Vy", "-40"))), ("C5 chargé", (("config", "C5"), ("efforts/Vz", "20"))),
    ("C5 personnalisé", (("config", "C5"), ("efforts/Vz", "20"), ("prereglage", "perso")))]
for nom, gestes in DEPARTS:
    e0 = jeu(*gestes)
    r = S.resultat(copy.deepcopy(e0))
    offerts = {}
    for b in re.findall(r'<(?:button|input)[^>]*data-chemin="[^>]*>', r["donnees"] + r["resultat"]):
        v = re.search(r'data-valeur="([^"]*)"', b) or re.search(r'value="([^"]*)"', b)
        offerts.setdefault(html.unescape(re.search(r'data-chemin="([^"]*)"', b).group(1)), []).append(html.unescape(v.group(1)) if v else "1")
    offerts.pop("import", None)
    for ch, vs in offerts.items():
        for v in dict.fromkeys(vs if ch in ("prereglage", "config") else vs[:3]):
            e = json.loads(json.dumps(e0))
            m = S.modifier(e, ch.split("/"), v or "12")
            if m and not isinstance(m, C.Info):
                continue                                          # (un refus : la note est restée intacte)
            n += 1
            if S.normaliser(json.loads(json.dumps(e))) != e:
                faux.append((nom, ch, v))
chk(f"{n} commandes de l'écran jouées une à une depuis {len(DEPARTS)} états : la relecture ne change plus rien (avant : 35, toutes « une tuile, puis un gabarit »)", n > 800 and not faux, faux[:6])


# ==================================================================== un gabarit par tronçons
print("\n« Personnaliser » un gabarit par tronçons : le même verdict (§4.3.2.2)")
# La semelle d'un C5 soudée des deux faces : dehors n tronçons, un à chaque bout ; dedans un par demi-semelle. En cordons libres, chacun
# de ces quatre-là passait pour une pièce à lui seul, sans tronçon à ses bouts : « à vérifier » → « Non conforme », pour la même soudure
TR3 = {"n": 3, "l": 40.0}


def troncons_c5(tr, **kw):
    c = ET.nouveau_cas("C5")
    c["params"].update(dict({"profil": "HEB 200", "troncons_semelles": dict(tr)}, **kw))
    c["efforts"] = dict({k: 0.0 for k in c["efforts"]}, N=20.0, My=6.0, Vz=15.0)
    return {"cas": [dict(c, nom="S1")], "actif": 0}


sortes = lambda r: sorted({(c["famille"], c["cle"].split(":")[0], c["etat"]) for c in r["controles"] if c["etat"] != CT.OK})  # noqa: E731
e = troncons_c5(TR3)
p = jeu(("prereglage", "perso"), etat=e)
r0, r1 = res(e), res(p)
chk("C5 HEB 200, semelles des deux faces en 3 × 40 : « à vérifier » avant et après « Personnaliser » (avant : « Non conforme »), même taux, mêmes réserves",
    r0["statut"] == r1["statut"] == CT.A_VERIFIER and pres(r0["taux_max"], r1["taux_max"], 1e-9) and sortes(r0) == sortes(r1), (r0["statut"], r1["statut"], sortes(r1)))
sans = jeu(*[("params/elements/0/-", "1")] * 1, etat=p)
chk("… le cordon extérieur du haut retiré : ses deux tronçons du dedans sont seuls, la règle des bouts revient",
    res(sans)["statut"] == CT.NON_CONFORME and [c["cle"] for c in res(sans)["controles"] if c["cle"].startswith("bouts")] == ["bouts:semelle sup. int. droite", "bouts:semelle sup. int. gauche"],
    [c["cle"] for c in res(sans)["controles"]])
un = troncons_c5({"n": 1, "l": 60.0})
chk("… un seul tronçon partout : « Non conforme » avant et après", res(un)["statut"] == res(jeu(("prereglage", "perso"), etat=un))["statut"] == CT.NON_CONFORME, sortes(res(un)))


# ==================================================================== CLASSE
print("\nCLASSE · la charge écrite est la charge calculée, la longueur écrite la longueur déposée ; « Personnaliser » ne change rien")
# Pour CHAQUE nature de cas et chaque suite de gestes :
#   1. doubler toutes les charges MONTRÉES double le taux (le modèle est linéaire) — une charge gardée ailleurs ne le ferait pas ;
#   2. le torseur que le moteur transporte est celui que l'écran montre (celui d'UN plat, dit par la carte, à deux plats) ;
#   3. « Personnaliser » rend le même taux (10⁻⁹), le même statut, les mêmes réserves ; et 1 et 2 tiennent après lui.
PLANS = {"un plat": (), "2 plats symétriques": (("deux_plats/mode", "symetrie"),),
         "2 plats, efforts par plat": (("deux_plats/mode", "par_plat"), ("plats/1/Vy", "-17"), ("plats/0/Vx", "3"))}
NATURES = {}
TRONCONS = lambda k, n, l: ((f"params/{k}/on", True), (f"params/{k}/n", str(n)), (f"params/{k}/l", str(l)))  # noqa: E731
for t_, dims in (("ligne", ()), ("paralleles", (("dims/b", "180"),)), ("c_gauche", (("dims/l_haut", "150"), ("dims/l_bas", "120"))), ("c_droit", ()), ("rectangle", ())):
    for nom, dp in PLANS.items():
        base = (("prereglage", t_),) + dims + (("a", "6"), ("position/e", "130"), ("efforts/Vy", "-40"), ("efforts/Vx", "15"), ("efforts/Mz", "1,5"))
        NATURES[f"{t_}, {nom}"] = base + dp
        NATURES[f"{t_}, {nom}, torseur en G"] = base + dp + (("charge/enG", "1"),)
    if t_ in ("c_gauche", "c_droit", "rectangle"):
        NATURES[f"{t_}, d'un trait"] = base + (("passes", "continue"),)
    # (une ligne seule n'a pas d'inertie autour de son axe : ses efforts restent dans le plan)
    NATURES[f"{t_}, un bord soudé en partie"] = base + (("bords/bas/actif", "1"), ("bords/bas/longueur", "60")) + (
        () if t_ == "ligne" else (("efforts/N", "4"), ("efforts/Mx", "0,3"), ("position/z", "20")))
for profil, soudures_ in (("CHS 168.3x5", ("tout", "arc", "deux", "repartis")), ("SHS 100x100x5", ("tout",)), ("RHS 120x80x5", ("tout",))):
    for so in soudures_:
        for pose in ("debout", "paroi", "sous_face", "incline"):
            NATURES[f"{profil}, {so}, {pose}"] = (("prereglage", "cercle"), ("profil", profil), ("pose", pose)) + ((("soudure", so), ("arcs/0/longueur", "110")) if so != "tout" else ()) + (
                ("efforts/FX", "4"), ("efforts/FZ", "-9"), ("efforts/MY", "0,8"), ("position/z", "90"))
NATURES["contour IPE 200"] = (("prereglage", "profile"), ("efforts/FZ", "-30"), ("efforts/MX", "5"), ("efforts/FY", "12"))
NATURES["contour IPE 200 en G"] = NATURES["contour IPE 200"] + (("charge/enG", "1"),)
for cfg, var in (("C1", ()), ("C1", (("params/L_rec", "1400"),)), ("C1", (("params/lateraux", False), ("params/frontaux", "2"))), ("C2", ()), ("C2", (("params/jonction", "partielle"), ("params/p", "4"))),
                 ("C2", (("params/jonction", "partielle"), ("params/p", "5"))), ("C2", (("params/jonction", "pleine"),)), ("C2", (("params/troncons/on", True), ("params/troncons/n", "2"), ("params/troncons/l", "60"))),
                 ("C3", ()), ("C3", (("params/jonction", "partielle"), ("params/p", "4"))), ("C3", (("params/jonction", "pleine"), ("params/poteau", "plat"))),
                 ("C4", (("params/cotes/droite", True),)), ("C5", ()), ("C5", (("params/jonction_semelles", "pleine"), ("params/jonction_ame", "partielle"), ("params/p_w", "2"))),
                 ("C5", (("params/jonction_semelles", "partielle"), ("params/p_f", "4"))), ("C5", (("params/jonction_semelles", "partielle"), ("params/p_f", "6"))),
                 ("C6", ()), ("C6", (("params/profil", "CHS 88.9x4"), ("params/jonction", "pleine"))), ("C6", (("params/profil", "CHS 88.9x4"), ("params/troncons/on", True), ("params/troncons/n", "4"), ("params/troncons/l", "45"))),
                 ("C7", ()), ("C7", (("params/penetration", "partielle"), ("params/p", "4"))), ("C7", (("params/penetration", "partielle"), ("params/p", "7"))),
                 ("C7", (("params/penetration", "partielle"), ("params/deux_faces", False), ("params/p", "4"))),
                 ("C5", (("params/profil", "HEB 200"), ("params/jonction_semelles", "partielle"), ("params/p_f", "3")) + TRONCONS("troncons_semelles", 3, 40)),
                 ("C5", (("params/semelles", "extérieur"),)), ("C5", (("params/a_f", "7,5"), ("params/ame", False))),
                 ("C2", (("params/jonction", "partielle"), ("params/p", "3")) + TRONCONS("troncons", 2, 60)),
                 ("C1", TRONCONS("troncons", 3, 40)), ("C3", TRONCONS("troncons", 2, 60)), ("C4", (("params/cotes/droite", True),) + TRONCONS("troncons", 2, 50)),
                 ("C5", (("params/profil", "HEB 200"),) + TRONCONS("troncons_semelles", 2, 45)), ("C5", (("params/profil", "HEB 200"),) + TRONCONS("troncons_semelles", 4, 40) + TRONCONS("troncons_ame", 2, 45)),
                 ("C5", (("params/profil", "HEB 200"), ("params/semelles", "extérieur")) + TRONCONS("troncons_semelles", 3, 40)), ("C6", (("params/profil", "SHS 100x100x5"),) + TRONCONS("troncons", 4, 60))):
    ef = tuple((f"efforts/{k}", str(5 + 3 * i) if u == "kN" else str(0.4 + 0.2 * i).replace(".", ",")) for i, (k, _, u, _) in enumerate(CF.EFFORTS[cfg]))
    NATURES[f"{cfg} {dict(var)}"] = (("config", cfg),) + var + ef


def memes_reserves(nom, r0, r1):
    """Les mêmes réserves, mot pour mot ; par tronçons, le gabarit nomme la soudure (« semelles »), les cordons libres chaque cordon
    (« semelle sup. ext. ») : les mêmes sans ce nom."""
    sans_nom = lambda r: {x.split(" : ", 1)[-1] for x in reserves(r)}  # noqa: E731
    return reserves(r0) == reserves(r1) or ("troncons" in nom and sans_nom(r0) == sans_nom(r1))


def charges(e):
    """Les champs de charge que l'écran MONTRE, et leur valeur : {chemin : nombre}."""
    h = S.resultat(copy.deepcopy(e))["donnees"]
    out = {}
    for ch in sorted(set(re.findall(r'data-chemin="((?:efforts|plats/\d)/\w+)"', h))):
        t_ = ch.split("/")
        src = cas(e)["efforts"] if t_[0] == "efforts" else cas(e)["params"]["deux_plats"]["plats"][int(t_[1])]["efforts"]
        out[ch] = float(src.get(t_[-1], 0.0) or 0.0)
    return out


def torseur_montre(e):
    """Le torseur (V_x, V_y, N, M_x, M_y, M_z, en N et N·mm) que l'écran montre d'un cas en cordons libres sans pose : la charge
    du cas ; à deux plats, celle du plat que la carte nomme (la moitié du total, ou le plat qui gouverne)."""
    c, r = cas(e), res(e)
    dp = r.get("deux_plats")
    ef = c["efforts"]
    if dp:
        ef = next(p["efforts"] for p in dp["par_plat"] if p["nom"] == dp["gouverne"])
    return [float(ef.get(k, 0) or 0) * f for k, f in (("Vx", 1e3), ("Vy", 1e3), ("N", 1e3), ("Mx", 1e6), ("My", 1e6), ("Mz", 1e6))]


faux, n_double, n_torseur, n_perso = {"double": [], "torseur": [], "perso": []}, 0, 0, 0
for nom, gestes in NATURES.items():
    e = jeu(*gestes)
    r = res(e)
    etats = [("", e)]
    try:
        p = jeu(("prereglage", "perso"), etat=e)
    except Refuse as x:                                     # (ce que « Personnaliser » ne reprend pas est refusé en le nommant)
        if "tube carré" not in str(x):
            faux["perso"].append((nom, str(x)))
    else:
        rp = res(p)
        n_perso += 1
        if rp["statut"] != r["statut"] or not memes_reserves(nom, r, rp) or not pres(rp["taux_max"], r["taux_max"], 1e-9):
            faux["perso"].append((nom, r["statut"], pct(r), reserves(r), rp["statut"], pct(rp), reserves(rp)))
        etats.append((" → perso", p))
    for suf, x in etats:
        rx, ch = res(x), charges(x)
        d = jeu(*[(k, str(2 * v).replace(".", ",")) for k, v in ch.items() if v], etat=x)
        n_double += 1
        if not ch or rx["taux_max"] is None or not pres(res(d)["taux_max"], 2 * rx["taux_max"], 1e-9):
            faux["double"].append((nom + suf, pct(rx), pct(res(d))))
        if cas(x)["config"] == "C8" and cas(x)["params"].get("repere") != "chantier":
            t_ = rx["efforts"]
            n_torseur += 1
            if any(abs(u - v) > 1e-6 * max(1.0, abs(v)) for u, v in zip((t_.Vx, t_.Vy, t_.N, t_.Mx, t_.My, t_.Mz), torseur_montre(x))):
                faux["torseur"].append((nom + suf, torseur_montre(x)))
chk(f"{len(NATURES)} natures (tuiles, un ou deux plats, en G, tubes ronds et carrés dans leurs poses, gabarits et leurs jonctions), {n_double} états : charges montrées doublées, taux doublé",
    not faux["double"], faux["double"][:4])
chk(f"{n_torseur} états sans pose : le torseur du calcul est celui que l'écran montre", not faux["torseur"], faux["torseur"][:4])
chk(f"« Personnaliser » : {n_perso} natures, même taux à 10⁻⁹, même statut, mêmes réserves", n_perso >= len(NATURES) - 2 and not faux["perso"], faux["perso"][:4])


# ==================================================================== RELECTURE
print("\nRELECTURE (24/12/2026) · ce que la relecture indépendante a trouvé dans les gestes et les cordons libres")
# (1) L_j se mesure DANS LE SENS de l'effort (EN 1993-1-8 §4.11(3)) : un C1 tiré par V porte sur ses frontaux, longs de b. C'est le même joint,
#     tourné d'un quart de tour, qu'un C1 de b ↔ L_rec tiré par N. b 800, L_rec 100, a 3, V 1 000 : βLw,1 = 1,2 − 0,2·800/450 = 0,844


def c1(b, L, a, N, V, *suite):
    return (("config", "C1"), ("params/b", str(b)), ("params/L_rec", str(L)), ("params/tA", "20"), ("params/tB", "20"), ("params/a", str(a)), ("params/frontaux", "2"),
            ("efforts/N", str(N)), ("efforts/V", str(V))) + suite


def c1_main(b, L, a, N, V):
    w = blw(max(L, b if V else 0.0), a)
    return main(((a, b / 2, L - a, b / 2, a, w), (a, -b / 2, L - a, -b / 2, a, w), (0, a - b / 2, 0, b / 2 - a, a, w), (L, a - b / 2, L, b / 2 - a, a, w)), N * 1e3, V * 1e3, (L / 2, 0.0))


faux, lus = [], {}
for b, L, a, N, V in ((800, 100, 3, 0, 1000), (1200, 100, 5, 0, 2000), (3000, 100, 5, 0, 2700), (2000, 60, 4, 0, 1500), (900, 150, 4, 400, 900), (1200, 100, 5, 1500, 0), (600, 700, 4, 200, 300)):
    r1, r2 = res(jeu(*c1(b, L, a, N, V))), res(jeu(*c1(b, L, a, N, V, ("prereglage", "perso"))))
    lus[b, V] = (r1["taux_texte"], r1["statut"])
    if not (pres(r1["taux_max"], c1_main(b, L, a, N, V)) and pres(r2["taux_max"], r1["taux_max"]) and r2["statut"] == r1["statut"]):
        faux.append((b, L, a, N, V, pct(r1), pct(r2), 100 * c1_main(b, L, a, N, V)))
    if not N and not pres(r1["taux_max"], res(jeu(*c1(L, b, a, V, 0)))["taux_max"]):
        faux.append((b, L, a, V, "tourné d'un quart de tour", pct(r1), pct(res(jeu(*c1(L, b, a, V, 0))))))
chk("un recouvrement tiré en travers (V), sept C1 : le recalcul à la main, le même joint tourné sous N, « Personnaliser » — avant : βLw = 1 (b 800, a 3, V 1 000 : 90,3 % « Conforme » → "
    "106,9 % ; b 3000, V 2 700 : 42,2 % « Conforme » → 105,4 %) ; sous N seul, un frontal de 1 200 ne réduit rien", not faux and lus[800, 1000] == ("106,9 %", CT.NON_CONFORME)
    and lus[3000, 2700] == ("105,4 %", CT.NON_CONFORME) and res(jeu(*c1(1200, 100, 5, 1500, 0)))["beta_Lw"] == 1.0, (faux[:3], lus))
sans_lat = jeu(*c1(600, 100, 3, 0, 600, ("params/lateraux", False)))
chk("… les frontaux seuls aussi : b 600, a 3, βLw,1 = 0,933", pres(res(sans_lat)["beta_Lw"], blw(600, 3)), res(sans_lat)["beta_Lw"])
# (2) une pénétration partielle AVEC son cordon de renfort garde sa profondeur p : p₁ + p₂ ≥ t, la pièce gouverne (§4.7.1). C2 l 200, p 6 + 3, N 600,
#     t_B 20 → 10 : 600 000/(10 × 200) = 300 N/mm² contre f_y = 225 (A, 20 mm) : 133,3 % (avant : deux cordons d'angle a 9, 71,9 % « Conforme »)
C2_R = (("config", "C2"), ("params/l", "200"), ("params/tB", "20"), ("params/tA", "20"), ("params/jonction", "partielle"), ("params/p", "6"), ("params/renfort", "3"), ("efforts/N", "600"),
        ("efforts/M", "0"))
C3_R = (("config", "C3"), ("params/h", "200"), ("params/t", "20"), ("params/e", "200"), ("params/poteau_famille", "plat"), ("params/jonction", "partielle"), ("params/p", "6"),
        ("params/renfort", "3"), ("efforts/V", "80"))
faux, lus = [], {}
for quoi, gestes, cle in (("C2", C2_R, "params/tB"), ("C3", C3_R, "params/t"), ("C2 une face", C2_R[:7] + (("params/deux_cordons", False), ("efforts/N", "0"), ("efforts/Va", "100")), "params/tB")):
    for t in ("40", "20", "12,5", "12", "10", "6", "5"):
        r1, r2 = res(jeu(*gestes, (cle, t))), res(jeu(*gestes, ("prereglage", "perso"), ("params/tB", t)))
        lus[quoi, t] = (r2["taux_texte"], r2["statut"])
        if r1["statut"] != r2["statut"] or (r1["taux_max"] is None) != (r2["taux_max"] is None) or (r1["taux_max"] is not None and not pres(r1["taux_max"], r2["taux_max"], 1e-9)):
            faux.append((quoi, t, pct(r1), r1["statut"], pct(r2), r2["statut"]))
chk("C2 et C3, p 6 + renfort 3, « personnalisés », puis t_B de 40 à 5 mm (21 états) : le gabarit à cette épaisseur, refus compris (t_B 5 < p) ; C2 t_B 10 : 71,9 % « Conforme » → 133,3 %",
    not faux and lus["C2", "10"] == ("133,3 %", CT.NON_CONFORME) and lus["C3", "10"] == ("106,3 %", CT.NON_CONFORME) and lus["C2", "5"][1] == CT.IMPOSSIBLE, (faux[:4], lus))
e = jeu(*C2_R, ("prereglage", "perso"))
chk("… la phrase dit « p 6 + a 3 », comme le gabarit, et la carte du cordon aussi (avant : « a 9 »)", "2 cordons · p 6 + a 3 ·" in phrase(e) and "pénétration p 6 + cordon a 3" in
    re.sub(r"<[^>]+>", " ", S.resultat(copy.deepcopy(e))["donnees"]), phrase(e))
v = copy.deepcopy(e)
for el in cas(v)["params"]["elements"]:
    el.pop("p")
cas(v)["params"].pop("recouvrement")
n = S.normaliser(json.loads(json.dumps(v)))
chk("… une note d'avant (sans cette profondeur) la reçoit de son gabarit : t_B 10, 133,3 %", [el.get("p") for el in cas(n)["params"]["elements"]] == [6.0, 6.0]
    and pct(res(jeu(("params/tB", "10"), etat=n))) == 133.3, [el.get("p") for el in cas(n)["params"]["elements"]])
# (3) une soudure à pénétration se dessine DANS sa pièce, à sa profondeur — un cordon d'angle dehors, a·√2


def en_travers(e, axe=1):
    """[(min, max)] de chaque bande dessinée, en travers de la soudure (mm) : la scène commune à l'écran et à la note."""
    sc = SN.scene(cas(e), res(e))
    return [(round(min(p_[axe] for p_ in q), 3), round(max(p_[axe] for p_ in q), 3)) for c_ in sc["cordons"] for g in [c_["geo"]] + c_["efficaces"] for q in [SN.bande_cordon(c_, g, 0.0)]]


T20 = (("config", "C2"), ("params/l", "200"), ("params/tB", "20"), ("params/tA", "20"), ("efforts/N", "300"), ("efforts/M", "0"))
faux = []
for quoi, suite, voulu, axe in (("pleine, plat de 20", T20 + (("params/jonction", "pleine"),), {(-10.0, 10.0)}, 1), ("partielle p 6", T20 + (("params/jonction", "partielle"), ("params/p", "6")), {(4.0, 10.0), (-10.0, -4.0)}, 1),
                                ("angle a 5", T20 + (("params/a", "5"),), {(10.0, round(10 + 5 * math.sqrt(2.0), 3)), (round(-10 - 5 * math.sqrt(2.0), 3), -10.0)}, 1),
                                ("C7 p 5 des deux faces", (("config", "C7"), ("params/b", "200"), ("params/t", "12"), ("params/penetration", "partielle"), ("params/p", "5"), ("efforts/N", "300")), {(-2.5, 2.5)}, 0),
                                ("C7 pleine, t 12", (("config", "C7"), ("params/b", "200"), ("params/t", "12"), ("efforts/N", "300")), {(-6.0, 6.0)}, 0)):
    for perso in ((), (("prereglage", "perso"),)):
        vus = set(en_travers(jeu(*suite, *perso), axe))
        if vus != voulu:
            faux.append((quoi, bool(perso), vus, voulu))
chk("le croquis (écran et note), gabarits et cordons libres : une pénétration est dessinée dans sa pièce, à sa profondeur, un bout à bout sur son joint, un cordon d'angle dehors — "
    "avant : un plat de 20 à pleine pénétration portait 28 mm de soudure d'un seul côté", not faux, faux[:3])
faux = []
for jon, dedans, dehors in (("pleine", 74.15, 84.15), ("partielle", 78.15, 84.15)):                 # CHS 168,3 × 10 : la paroi de 74,15 à 84,15 ; p 6 depuis la face
    for perso in ((), (("prereglage", "perso"),)):
        e = jeu(("config", "C6"), ("params/profil", "CHS 168.3x10"), ("params/jonction", jon), ("params/p", "6"), ("efforts/N", "50"), *perso)
        rs = [math.hypot(*q) for c_ in SN.scene(cas(e), res(e))["cordons"] for g in [c_["geo"]] + c_["efficaces"] for q in SN.bande_cordon(c_, g, 0.0)]
        if not (pres(min(rs), dedans, 1e-6) and pres(max(rs), dehors, 1e-6)):
            faux.append((jon, bool(perso), min(rs), max(rs)))
chk("… un tube à pénétration : l'anneau de sa paroi, ou de sa profondeur p", not faux, faux)
# (4) deux plats, « efforts par plat », un plat sans charge : le plat chargé gouverne, l'autre est dit. V_x 150 sur deux cordons de 192, a 4 :
#     √3·150 000/(2·4·192)/360 = 47,0 % (avant : « 0,0 % À vérifier · plat arrière gouverne »)
DP_ = (("prereglage", "paralleles"), ("dims/b", "200"), ("dims/h", "100"), ("a", "4"), ("efforts/Vx", "300"), ("position/dy", "0"), ("deux_plats/mode", "par_plat"))
att = math.sqrt(3.0) * 150e3 / (2 * 4 * 192) / 360.0
faux = []
for k, vide, charge in ((1, "arrière", "avant"), (0, "avant", "arrière")):
    e = jeu(*DP_, (f"plats/{k}/Vx", "0"))
    r, t_ = res(e), carte(e)
    if not (pres(r["taux_max"], att) and r["statut"] == CT.A_VERIFIER and r["deux_plats"]["gouverne"] == f"plat {charge}" and "47,0 %" in t_ and f"plat {vide} : aucune charge" in t_):
        faux.append((k, pct(r), r["statut"], r["deux_plats"]["gouverne"], t_[:200]))
e2 = jeu(*DP_, ("plats/1/Vx", "0"), ("prereglage", "perso"))
chk("deux plats dont un sans charge : 47,0 % du plat chargé, « à vérifier », « plat arrière : aucune charge » ; « Personnaliser » s'ouvre sur le plat chargé ; les deux vides : comme avant",
    not faux and pct(res(e2)) == 47.0 and res(jeu(*DP_, ("plats/0/Vx", "0"), ("plats/1/Vx", "0")))["statut"] == CT.A_VERIFIER, (faux, pct(res(e2))))
# (5) un cordon trop court pour compter (§4.5.1(2)) n'entre pas dans βLw : 2 × 2 700 mm, a 5, V_x 1 000, βLw,1 = 0,48 ; un bout de 25 mm, a 3 (L_j = 900·a) faisait refuser le calcul
e = deux(2700, 5, 1000, ("recouvrement", "1"), ("gorge/mode", "par_cordon"), ("bords/gauche/actif", "1"), ("bords/gauche/longueur", "25"), ("bords/gauche/a", "3"))
chk("recouvrement de 2 700 mm et un bout de 25 mm qui ne compte pas : 37,3 %, βLw des seuls cordons comptés (avant : « Calcul impossible »)", pres(res(e)["taux_max"], paralleles(2700, 5, 5, 1000), 1e-9)
    and [a_ for a_, _ in res(e)["pieces"]["gorges"]] == [5.0] and res(e)["statut"] == CT.A_VERIFIER, (pct(res(e)), res(e)["messages"]))
# (6) βLw (§4.11) d'un gousset C4 : le choix écrit du bureau ne l'applique pas (SOUDURES.md § 10), le gabarit et son cas « personnalisé » le disent
#     de la même ligne au-delà de 150·a = 750 mm, et seul l'ingénieur « déclare »
C4_ = (("config", "C4"), ("params/by", "150"), ("params/a", "5"), ("efforts/V", "0"), ("efforts/H", "2000"))
dits = {}
for quoi, e in (("C4 de 1 000", jeu(*C4_, ("params/bx", "1000"))), ("C4 de 1 000, personnalisé", jeu(*C4_, ("params/bx", "1000"), ("prereglage", "perso"))),
                ("C4 de 750", jeu(*C4_, ("params/bx", "750"))), ("C4 de 750, personnalisé", jeu(*C4_, ("params/bx", "750"), ("prereglage", "perso"))),
                ("C2 personnalisé", jeu(*C2_LONG, ("prereglage", "perso"))), ("répondu à l'écran", deux(1200, 5, 300, ("recouvrement", "0")))):
    dits[quoi] = [c_["texte"] for c_ in res(e)["controles"] if c_["cle"] == "recouvrement"]
NON = "recouvrement : βLw ne réduit pas les cordons de plus de 150·a"
chk("un gousset C4 de plus de 150·a dit « βLw (§4.11) non appliqué », personnalisé ou non ; « déclaré » : la seule réponse de l'ingénieur (avant : une déclaration que personne n'a faite)",
    dits == {"C4 de 1 000": ["βLw (§4.11) non appliqué"], "C4 de 1 000, personnalisé": ["βLw (§4.11) non appliqué"], "C4 de 750": [], "C4 de 750, personnalisé": [],
             "C2 personnalisé": ["sans " + NON], "répondu à l'écran": ["déclaré sans " + NON]}, dits)
r1, r2 = res(jeu(*C4_, ("params/bx", "1000"))), res(jeu(*C4_, ("params/bx", "1000"), ("prereglage", "perso")))
chk("… le calcul du gousset ne change pas : 90,8 % « Conforme », personnalisé ou non", [(x["taux_texte"], x["statut"]) for x in (r1, r2)] == [("90,8 %", CT.CONFORME)] * 2, (r1["taux_texte"], r2["taux_texte"]))
# (7) le bord non soudé d'une tuile ne devient pas un cordon au moment de « Personnaliser » : chaque carte a un effet
REC3 = (("prereglage", "rectangle"), ("dims/b", "150"), ("dims/h", "200"), ("a", "5"), ("efforts/Vy", "-40"), ("position/e", "100"), ("bords/gauche/actif", "0"))
faux = []
for quoi, gestes, n in (("rectangle sans son bord gauche", REC3, 3), ("C ouvert à gauche", (("prereglage", "c_gauche"), ("efforts/Vy", "-30")), 3), ("deux parallèles", (("prereglage", "paralleles"), ("efforts/Vy", "-30")), 2),
                        ("un bord", (("prereglage", "ligne"), ("efforts/Vx", "30")), 1)):
    e0, e = jeu(*gestes), jeu(*gestes, ("prereglage", "perso"))
    don = S.resultat(copy.deepcopy(e))["donnees"]
    if not (len(cas(e)["params"]["elements"]) == n == len(res(e)["chaines"]) and don.count("sdr-el") == n and pres(res(e)["taux_max"], res(e0)["taux_max"], 1e-12) and phrase(e).startswith(f"Cordons libres · {n} cordon")):
        faux.append((quoi, len(cas(e)["params"]["elements"]), pct(res(e0)), pct(res(e)), phrase(e)))
    for i in range(n):                                          # chaque gorge change quelque chose
        if pres(res(jeu((f"params/elements/{i}/a", "9"), etat=copy.deepcopy(e)))["taux_max"], res(e)["taux_max"], 1e-6):
            faux.append((quoi, i, "gorge sans effet"))
v = jeu(*REC3, ("prereglage", "perso"))
cas(v)["params"]["elements"].append(copy.deepcopy(cas(jeu(*REC3))["params"]["elements"][3]))
n = S.normaliser(json.loads(json.dumps(v)))
don = S.resultat(copy.deepcopy(n))["donnees"]
chk("« Personnaliser » une tuile n'emporte que ses bords soudés, même taux, chaque gorge a son effet ; dans une note d'avant, le bord non soudé qui y est resté dit « non soudé », sans gorge, avec sa "
    "case « Soudé » : cochée, il compte (avant : une gorge que l'on changeait pour rien)", not faux and don.count("non soudé") == 1 and 'data-chemin="params/elements/3/a"' not in don
    and 'data-chemin="params/elements/3/actif"' in don and [len(res(x)["chaines"]) for x in (n, jeu(("params/elements/3/actif", True), etat=copy.deepcopy(n)))] == [3, 4], (faux[:3], don.count("non soudé")))
# (8) la note d'un recouvrement long écrit f_x et f_y avant de s'en servir, et βLw d'un seul arrondi : 332,2/0,6222 = 533,9
e = deux(1300, 5, 1500, ("gorge/mode", "par_cordon"), ("bords/haut/a", "8"), ("bords/bas/a", "3"), ("recouvrement", "1"))
lignes = [" ".join(D.colonnes(x)) for x in DV.lignes_flux(DV.resultat(cas(e), res(e))) if isinstance(x, D.Sub)]
chk("la note d'un recouvrement long : « fx = qx/βLw = 332,2/0,6222 = 533,9 », « fy = … », puis |f| au même βLw (avant : fx et fy jamais écrits, βLw 0,6222 puis 0,622)",
    [x for x in lignes if x[:3] in ("fx ", "fy ", "|f|")] == ["fx = qx/βLw = 332,2/0,6222 = 533,9 N/mm", "fy = qy/βLw = 63,63/0,6222 = 102,3 N/mm", "|f| = |q|/βLw = 338,2/0,6222 = 543,6 N/mm"],
    lignes[-5:])
# (9) la phrase, le titre de la note, dit une soudure discontinue et une semelle soudée d'un seul côté (avant : jamais)
T_ = lambda cle, n, l: ((f"params/{cle}/on", True), (f"params/{cle}/n", str(n)), (f"params/{cle}/l", str(l)))  # noqa: E731
C5_ = (("config", "C5"), ("params/profil", "HEB 200"), ("params/semelles", "extérieur")) + T_("troncons_semelles", 2, 60) + T_("troncons_ame", 2, "42,5")
faux = []
for quoi, gestes, mot, libre in (("C1", (("config", "C1"), ("params/L_rec", "400")) + T_("troncons", 3, 60), "a 5 · frontaux 1 · latéraux par tronçons 3 × 60 ·", "3 cordons dont 2 par tronçons 3 × 60 ·"),
                                 ("C2", (("config", "C2"), ("params/l", "600"), ("params/jonction", "partielle"), ("params/p", "4")) + T_("troncons", 3, 60), "p 4 · deux faces · par tronçons 3 × 60 ·",
                                  "2 cordons par tronçons 3 × 60 ·"),
                                 ("C4", (("config", "C4"), ("params/bx", "400"), ("params/by", "400")) + T_("troncons", 3, 60), "a 5 · gauche, haut, bas · par tronçons 3 × 60 ·", "3 cordons par tronçons 3 × 60 ·"),
                                 ("C5", C5_, "semelles a 5, extérieur seul, par tronçons 2 × 60 · âme a 4, par tronçons 2 × 42,5 ·", "4 cordons par tronçons 2 × 60 / 2 × 42,5 ·"),
                                 ("C6", (("config", "C6"),) + T_("troncons", 4, 40), "pourtour a 4 · par tronçons 4 × 40 ·", "8 cordons par tronçons 4 × 40 ·"),
                                 ("C2 pleine", (("config", "C2"), ("params/l", "600")) + T_("troncons", 3, 60) + (("params/jonction", "pleine"),), "pleine pénétration · deux faces · charge ? ·", "1 cordon · pleine pénétration t 10 ·"),
                                 ("C5 continu", (("config", "C5"),), "semelles a 5 · âme a 4 ·", "8 cordons · a 5 / 5 / 5 / 5 / 5 / 5 / 4 / 4 ·")):
    e = jeu(*gestes)
    p1, p2 = phrase(e), phrase(jeu(("prereglage", "perso"), etat=copy.deepcopy(e)))
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : le texte de la phrase garde l'insécable de « 3 × 60 » (part E3 : il ne se coupe pas non
    #  plus au titre de la note) ; ses mots se relisent à l'espace ordinaire, le titre de la note reste la phrase au caractère près)
    if f" · {mot}" not in p1.replace("\u00a0", " ") or f" · {libre}" not in p2.replace("\u00a0", " ") or NC.titre(cas(e), res(e)) != f"{cas(e)['nom']} — {p1}":
        faux.append((quoi, p1, p2))
    if "tronçons" in p1 and "\u00a0×\u00a0" not in SP.phrase_html(cas(e), res(e), "S1"):          # (« 3 × 60 » ne se coupe pas quand le mot se replie)
        faux.append((quoi, "« 3 × 60 » se coupe"))
chk("la phrase, à l'écran et au titre de la note, dit « par tronçons 3 × 60 » et « extérieur seul » : C1, C2, C4, C5, C6 et leurs cordons libres ; une soudure continue ne change pas d'un mot",
    not faux, faux[:2])

# (27/12/2026, réunion de l'étape 5 — le parcours du site a TROUVÉ) le mot de la CHARGE porte son symbole composé (« V<sub>y</sub> ») : dans la
# rangée qu'est un mot de la phrase (inline-flex), il tient en UN élément — nu, l'indice devenait une pièce à part, lue « Vy−32,5 kN »
import re                                                                                             # noqa: E402
e = jeu(("prereglage", "c_gauche"), ("efforts/Vy", "-32,5"), ("position/e", "260"))
mots_charge = re.findall(r'<button[^>]*data-sd-mot="charge"[^>]*>(.*?)</button>', SP.phrase_html(cas(e), res(e), "S1"), re.S)
nus = [m for m in mots_charge if re.search(r"(?<!<span>)[^<>]*<sub>", re.sub(r"<span>.*?</span>", "", m, flags=re.S))]
chk("la phrase : le mot de la charge écrit son symbole composé (« V<sub>y</sub> ») dans UN élément, jamais nu dans la rangée du mot",
    len(mots_charge) == 1 and "<span>V<sub>y</sub>" in mots_charge[0] and not nus, mots_charge[:1])


# (27/12/2026, réunion de l'étape 5 — le juge des dessins a TROUVÉ) le repère d'une pièce plane est AU POINT DE CHARGE : la flèche rouge
# d'un effort positif court le long de son axe et passait sur le nom de l'axe, gris sur rouge. Le nom s'écarte de la flèche
# (soudures_dessin._axes) ; sans flèche le long de son axe, il reste au bout.
from api_web import soudures_dessin as SDE                                                            # noqa: E402


def noms_sous_fleche(e_, toile=None):
    """Sur la vue « assemblage » : (les noms d'axes du repère — le groupe aria-hidden — à moins de 6 px d'une flèche de la charge,
    tous les noms, les flèches)."""
    svg_ = next(v_["svg"] for v_ in S.resultat(dict(copy.deepcopy(e_), **({"toile": toile} if toile else {})))["vues"] if v_["cle"] == "assemblage")
    k_ = float(re.search(r'viewBox="[-\d.]+ [-\d.]+ ([\d.]+)', svg_).group(1)) / float((toile or SDE.TOILE_DEFAUT)["largeur"])   # mm par px
    charge_ = re.search(r'<g data-sd-charge.*?</g>', svg_, re.S).group(0)
    traits = [tuple(float(v_) for v_ in m_)
              for m_ in re.findall(r'<line x1="([-\d.]+)" y1="([-\d.]+)" x2="([-\d.]+)" y2="([-\d.]+)" stroke="#[0-9A-Fa-f]+" stroke-width="2.6"', charge_)]
    repere = re.search(r'<g aria-hidden="true">(.*?)</g>', svg_, re.S).group(1)
    noms = [(t_, float(x_), float(y_)) for x_, y_, t_ in re.findall(r'<text x="([-\d.]+)" y="([-\d.]+)"[^>]*>([^<]+)</text>', repere)]
    return [(t_, round(x_, 1), round(y_, 1)) for t_, x_, y_ in noms
            if any(min(a_, c_) - 6 * k_ <= x_ <= max(a_, c_) + 6 * k_ and min(b_, d_) - 6 * k_ <= y_ <= max(b_, d_) + 6 * k_ for a_, b_, c_, d_ in traits)], noms, traits


_pos = jeu(("prereglage", "ligne"), ("efforts/Vx", "125,375"), ("efforts/Vy", "88,5"))
_neg = jeu(("prereglage", "ligne"), ("efforts/Vx", "-125,375"), ("efforts/Vy", "-88,5"))
_ax = {q_: noms_sous_fleche(e_, t_) for q_, e_, t_ in (("positifs, PC", _pos, None), ("positifs, téléphone", _pos, {"largeur": 358, "hauteur": 420}), ("négatifs", _neg, None))}
chk("le repère des soudures : aucun nom d'axe sous la flèche d'un effort (V_x et V_y positifs au PC et au téléphone, négatifs) ; "
    "les deux flèches et les trois noms sont bien dans le dessin",
    all(not sous_ and len(noms_) == 3 and len(traits_) == 2 for sous_, noms_, traits_ in _ax.values()), {q_: (v_[0], len(v_[1]), len(v_[2])) for q_, v_ in _ax.items()})
_bouts = {q_: {t_: (x_, y_) for t_, x_, y_ in v_[1]} for q_, v_ in _ax.items()}
chk("le repère : sans flèche le long de son axe (efforts négatifs), « x » et « y » restent au bout de leur flèche, sur l'axe ; avec, ils s'en écartent",
    abs(_bouts["négatifs"]["x"][1]) < 1e-6 and abs(_bouts["positifs, PC"]["x"][1]) > 1e-6
    and abs(_bouts["négatifs"]["y"][0]) < 1e-6 and abs(_bouts["positifs, PC"]["y"][0]) > 1e-6, _bouts)
_fl = SDE.fleches_charge
SDE.fleches_charge = lambda sc_, k_: []
try:
    _mut_ax = noms_sous_fleche(_pos)[0]
finally:
    SDE.fleches_charge = _fl
chk("le repère : MUTATION — les flèches de la charge ignorées : la garde voit « x » et « y » sous elles", {t_ for t_, _x, _y in _mut_ax} == {"x", "y"}, _mut_ax)


# (27/12/2026, réunion de l'étape 5 — le juge des dessins a TROUVÉ, avec la police de secours) l'encart « Élévation » d'un tube ou d'un
# profilé soudé au tour : « F_x +125,375 kN », écrit depuis x = 104 quelle que soit sa longueur, sortait de l'encart de 8 px au PC ; au
# téléphone, ancré à droite, il venait toucher « Z ↑ ». L'effort tient dans l'encart à sa largeur PRUDENTE, et « Z ↑ » lui laisse sa ligne.
def textes_elevation(e_, toile=None):
    """((largeur, hauteur) de l'encart « Élévation », {texte : (x1, y1, x2, y2)} de ses textes à leur largeur prudente) — vue « assemblage »."""
    svg_ = next(v_["svg"] for v_ in S.resultat(dict(copy.deepcopy(e_), **({"toile": toile} if toile else {})))["vues"] if v_["cle"] == "assemblage")
    m_ = re.search(r'<svg[^>]*data-sd-encart="elevation"[^>]*viewBox="0 0 ([\d.]+) ([\d.]+)"[^>]*>(.*?)</svg>', svg_, re.S)
    boites_ = {}
    for attrs_, t_ in re.findall(r"<text ([^>]*)>(.*?)</text>", m_.group(3), re.S):
        a_ = dict(re.findall(r'([\w-]+)="([^"]*)"', attrs_))
        t_ = html.unescape(re.sub(r"<[^>]+>", "", t_))
        fs_, x_, y_ = float(a_["font-size"]), float(a_["x"]), float(a_["y"])
        w_ = C.largeur_ecran(t_, fs_, float(a_.get("font-weight", 400)) >= 600)
        x0_ = x_ - w_ if a_.get("text-anchor") == "end" else (x_ - w_ / 2 if a_.get("text-anchor") == "middle" else x_)
        boites_[t_] = (x0_, y_ - 0.8 * fs_, x0_ + w_, y_ + 0.2 * fs_)
    return (float(m_.group(1)), float(m_.group(2))), boites_


def fautes_elevation(e_, toile=None):
    """Les textes de l'encart qui en sortent, et les paires qui se recouvrent (boîtes prudentes)."""
    (w_, h_), b_ = textes_elevation(e_, toile)
    hors_ = [t_ for t_, (x1_, y1_, x2_, y2_) in b_.items() if x1_ < 0 or x2_ > w_ or y1_ < 0 or y2_ > h_]
    noms_ = sorted(b_)
    sur_ = [(p_, q_) for i_, p_ in enumerate(noms_) for q_ in noms_[i_ + 1:]
            if b_[p_][0] < b_[q_][2] and b_[q_][0] < b_[p_][2] and b_[p_][1] < b_[q_][3] and b_[q_][1] < b_[p_][3]]
    return hors_, sur_, b_


_TEL = {"largeur": 358, "hauteur": 420}
_tube = jeu(("prereglage", "cercle"), ("efforts/FX", "125,375"), ("efforts/FY", "-88,5"), ("efforts/FZ", "42,25"))
_court = jeu(("prereglage", "cercle"), ("efforts/FX", "1"))
_el = {q_: fautes_elevation(e_, t_) for q_, e_, t_ in (("« +125,375 kN », PC", _tube, None), ("« +125,375 kN », téléphone", _tube, _TEL),
                                                         ("« +1 kN », PC", _court, None), ("« +1 kN », téléphone", _court, _TEL))}
chk("l'encart « Élévation » : aucun texte n'en sort ni n'en recouvre un autre, à la largeur prudente (un effort long et un court, PC et téléphone)",
    all(not h_ and not s_ and any(t_.startswith("Fx ") for t_ in b_) and "Z ↑" in b_ for h_, s_, b_ in _el.values()),
    {q_: (h_, s_) for q_, (h_, s_, _b) in _el.items() if h_ or s_} or {q_: sorted(b_) for q_, (_h, _s, b_) in _el.items()})
chk("l'encart : un effort court garde sa place d'avant (depuis x = 104 au PC ; « Z ↑ » sous le titre au téléphone)",
    abs(_el["« +1 kN », PC"][2]["Fx +1 kN"][0] - 104) < 1e-6 and _el["« +1 kN », téléphone"][2]["Z ↑"][3] < _el["« +1 kN », téléphone"][2]["Fx +1 kN"][3] + 4
    and _el["« +125,375 kN », téléphone"][2]["Z ↑"][1] > _el["« +125,375 kN », téléphone"][2]["Fx +125,375 kN"][3],
    {q_: {t_: tuple(round(v_, 1) for v_ in b_[t_]) for t_ in b_ if t_.startswith(("Fx", "Z"))} for q_, (_h, _s, b_) in _el.items()})
_bord = SDE.BORD_ENCART
SDE.BORD_ENCART = -1e9
try:
    _mut_el = {q_: fautes_elevation(_tube, t_)[:2] for q_, t_ in (("PC", None), ("téléphone", _TEL))}
finally:
    SDE.BORD_ENCART = _bord
chk("l'encart : MUTATION — la largeur de l'effort ignorée : la garde le voit sortir au PC et recouvrir « Z ↑ » au téléphone",
    _mut_el["PC"][0] == ["Fx +125,375 kN"] and ("Fx +125,375 kN", "Z ↑") in _mut_el["téléphone"][1], _mut_el)


print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s) · {time.time() - T0:.1f} s")
for n, i in KO:
    print("   -", n, "|", str(i)[:400])
sys.exit(1 if KO else 0)
