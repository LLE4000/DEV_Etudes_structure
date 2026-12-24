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
chk("L_j = 2700 = 900 × 3 : la résistance du cordon de 3 mm est nulle, refus nommé (EN 1993-1-8 §4.11)",
    res(e)["statut"] == CT.IMPOSSIBLE and any("trop long, L_j = 2700 mm ≥ 900·a = 2700 mm" in m for m in res(e)["messages"]), res(e)["messages"])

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
for quoi, gestes, attendu in (("C2 de 1500", C2_LONG, False), ("C1 frontal seul", C1_F, True)):
    a = jeu(*gestes, ("prereglage", "perso"))
    cas(a)["params"].pop("recouvrement")
    for el in cas(a)["params"]["elements"]:
        el.pop("frontal", None)
    n = S.normaliser(json.loads(json.dumps(a)))
    chk(f"une note d'avant ({quoi} personnalisé, sans réponse) : relue « {'oui' if attendu else 'non'} », même taux, même statut",
        cas(n)["params"]["recouvrement"] is attendu and not question(res(n))
        and pres(res(n)["taux_max"], res(jeu(*gestes))["taux_max"], 1e-9) and res(n)["statut"] == res(jeu(*gestes))["statut"], (cas(n)["params"].get("recouvrement"), res(n)["statut"]))


print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s) · {time.time() - T0:.1f} s")
for n, i in KO:
    print("   -", n, "|", str(i)[:400])
sys.exit(1 if KO else 0)
