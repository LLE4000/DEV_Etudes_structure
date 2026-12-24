# -*- coding: utf-8 -*-
"""La section quelconque, partie 2 : le TABLEAU PAR OPÉRATION (rdm/section_operations.py), les SIGNALEMENTS et leurs
zones, la TORSION dite avec son domaine (rdm/section_torsion.py), le CONTRÔLE INDÉPENDANT (rdm/section_controle.py), les
utilitaires de l'éditeur (entraxe, médiatrice : rdm/section_document.py) et le temps de calcul.

    /usr/bin/python3.12 tests/test_rdm_section_operations.py

Chaque ORACLE est écrit ICI, sans le moteur : anneaux, secteurs de couronne et rectangles en formes fermées, intervalles
à la main, série du rectangle (et celle du catalogue), formule de Bredt du catalogue. Puis les mutations : une zone
« ajoutée » prise pour la pièce entière, un outil qui enlève sa forme entière, une zone commune de deux trous enlevée
deux fois, un arc discrétisé dans le calcul exact — chacune doit faire rougir un contrôle.
"""
import json
import math
import os
import random
import subprocess
import sys
import time
import types

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)

from rdm import geometrie_frontiere as GF  # noqa: E402
from rdm import geometrie_plane as GP  # noqa: E402
from rdm import section_controle as SCO  # noqa: E402
from rdm import section_document as SD  # noqa: E402
from rdm import section_libre as SL  # noqa: E402
from rdm import section_operations as SO  # noqa: E402
from rdm import section_profils as PR  # noqa: E402
from rdm import section_torsion as ST  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def pres(a, b, rel=1e-9, absolu=0.0):
    return a is not None and b is not None and abs(a - b) <= max(rel * max(abs(a), abs(b)), absolu)


def doc(*objets, **cles):
    d = {"version": 2, "rho": 7850, "g": 9.81, "unite": "mm", "objets": list(objets)}
    d.update(cles)
    return d


def plein(i, forme, **k):
    return dict({"id": i, "role": "plein", "forme": forme}, **k)


def trou(i, forme, **k):
    return dict({"id": i, "role": "trou", "forme": forme}, **k)


def coupe(i, point, angle, enleve, **k):
    return dict({"id": i, "role": "coupe", "forme": {"type": "demi_plan", "point": point, "angle": angle, "enleve": enleve}}, **k)


def dans_rect(p, y0, y1, z0, z1):
    return p is not None and y0 < p[0] < y1 and z0 < p[1] < z1


def codes(r):
    return [s["code"] for s in r["signalements"]]


# ------------------------------------------------------------------ oracles écrits ici
def anneau(R, r):
    """(A, I propre) d'un anneau."""
    return math.pi * (R * R - r * r), math.pi * (R ** 4 - r ** 4) / 4


def secteur_couronne(ri, re, p1, p2):
    """A, centre (y, z) et inerties propres (I_y, I_z, I_yz) du secteur de couronne ri..re, p1..p2 (centre du cercle à
    l'origine), par les intégrales polaires."""
    d2, d3, d4 = (re ** 2 - ri ** 2) / 2, (re ** 3 - ri ** 3) / 3, (re ** 4 - ri ** 4) / 4
    A = d2 * (p2 - p1)
    qy, qz = d3 * (math.sin(p2) - math.sin(p1)), d3 * (math.cos(p1) - math.cos(p2))
    jyy = d4 * ((p2 - p1) / 2 + (math.sin(2 * p2) - math.sin(2 * p1)) / 4)
    jzz = d4 * ((p2 - p1) / 2 - (math.sin(2 * p2) - math.sin(2 * p1)) / 4)
    jyz = d4 * (math.sin(p2) ** 2 - math.sin(p1) ** 2) / 2
    y, z = qy / A, qz / A
    return A, y, z, jzz - A * z * z, jyy - A * y * y, jyz - A * y * z


T3 = ((50.0, 3.0, -150.0, 0.0), (50.0, 3.0, 150.0, 0.0), (40.0, 3.0, 0.0, 250.0))
DOC_MEMB = doc(*[plein(k + 1, {"type": "tube", "d": D, "t": t}, pos=[y, z]) for k, (D, t, y, z) in enumerate(T3)])
DOC_CHS = doc(plein(1, {"type": "tube", "d": 1100, "t": 10.2}),
              trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 150, "mesure": "arc", "rayon": "ext", "flancs": "radiaux"},
                   cibles=[1], repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}))
DOC_PLAT = {y2: doc(plein(1, {"type": "plat", "b": 200, "h": 20}), trou(2, {"type": "rect", "b": 22, "h": 20}, pos=[y2, 0]),
                    trou(3, {"type": "rect", "b": 22, "h": 20}, pos=[50, 0])) for y2 in (100.0, 50.0, 89.0)}

# ================================================================================================ 1 · le tableau par opération
print("=== 1 · Une ligne par opération : l'effet RÉEL, et la somme qui redonne les totaux")
r = SL.calculer(DOC_MEMB)
ops = r["operations"]
A_ = [anneau(D / 2, D / 2 - t) for D, t, _, _ in T3]
Atot = sum(a for a, _ in A_)
zG = sum(a * z for (a, _), (_, _, _, z) in zip(A_, T3)) / Atot
ok = len(ops) == 3 and all(op["effet"] == "ajoute" and op["n_copies"] == 1 for op in ops)
for op, (a, i), (_, _, y, z) in zip(ops, A_, T3):
    ok &= (pres(op["A"], a, 1e-12) and abs(op["y"] - y) < 1e-9 and abs(op["z"] - z) < 1e-9 and pres(op["Iy"], i, 1e-11) and pres(op["Iz"], i, 1e-11)
           and abs(op["Iyz"]) < 1e-12 * i and pres(op["Iy_transfert"], a * (z - zG) ** 2, 1e-10, 1e-6) and pres(op["Iz_transfert"], a * y * y, 1e-10, 1e-6))
chk("trois membrures : TROIS ANNEAUX — aire π(R² − r²), centre, inerties propres π(R⁴ − r⁴)/4, transferts A·(z − z_G)² et A·y² "
    "(carte : 442,9646 mm², 122 811,93 mm⁴, 2 208 563,3 et 9 966 702,7 mm⁴)", ok,
    [(op["A"], op["Iy"], op.get("Iy_transfert"), op.get("Iz_transfert")) for op in ops])
chk("trois membrures : valeurs de la carte (anneau 50 × 3 : A 442,9646 ; I 122 811,93 ; A·(z − z_G)² 2 208 563,3 ; A·y² 9 966 702,7)",
    abs(ops[0]["A"] - 442.9646) < 1e-4 and abs(ops[0]["Iy"] - 122811.93) < 1e-2 and abs(ops[0]["Iy_transfert"] - 2208563.3) < 0.1
    and abs(ops[0]["Iz_transfert"] - 9966702.7) < 0.1 and abs(ops[2]["Iy_transfert"] - 11221889.4) < 0.1)
s = r["somme_operations"]
chk("la SOMME des lignes redonne les totaux : Σ A_i = A, Σ A_i·y_i / A = y_G, Σ (I_i + transferts) = I_y, I_z, I_yz (écart ≤ 10⁻¹²)",
    s["ecart_relatif"] < 1e-12 and pres(s["A"], r["A"], 1e-13) and pres(s["Iy"], r["Iy"], 1e-12) and pres(s["Iz"], r["Iz"], 1e-12), s)

r = SL.calculer(DOC_CHS)
R, ri, th = 550.0, 539.8, 150.0 / 550.0
ops = r["operations"]
ok = len(ops) == 2 and ops[0]["effet"] == "ajoute" and pres(ops[0]["A"], anneau(R, ri)[0], 1e-12) and pres(ops[0]["Iy"], anneau(R, ri)[1], 1e-12)
ok &= ops[1]["effet"] == "enleve" and ops[1]["n_copies"] == 3 and len(ops[1]["copies"]) == 3
for k, li in enumerate(ops[1]["copies"]):
    c = math.radians(90 + 120 * k)
    a, y, z, iy, iz, iyz = secteur_couronne(ri, R, c - th / 2, c + th / 2)
    ok &= (li["effet"] == "enleve" and pres(li["A"], -a, 1e-12) and abs(li["y"] - y) < 1e-9 and abs(li["z"] - z) < 1e-9
           and pres(li["Iy"], -iy, 1e-9) and pres(li["Iz"], -iz, 1e-9) and abs(li["Iyz"] + iyz) < 1e-9 * abs(iy) and li["deborde"] == 0.0)
chk("CHS entaillé : le TUBE (anneau exact) puis l'entaille et ses TROIS COPIES, chacune un secteur de couronne retiré — aire −θ/2·(R² − r²), "
    "centre et inerties propres = intégrales polaires (10⁻⁹) ; rien ne déborde", ok,
    [(li["A"], li["y"], li["z"], li["Iy"]) for li in ops[1]["copies"]] if len(ops) > 1 else ops)
chk("CHS entaillé : la somme des lignes redonne A, I_y, I_z, I_yz (écart ≤ 10⁻¹²) ; G par les lignes à 10⁻⁹ mm de 0",
    r["somme_operations"]["ecart_relatif"] < 1e-12 and abs(r["somme_operations"]["yG_lignes"]) < 1e-9 and abs(r["somme_operations"]["zG_lignes"]) < 1e-9,
    r["somme_operations"])
chk("CHS entaillé : chaque secteur retiré a son REPÈRE (point intérieur, pour son numéro sur le dessin) entre r et R, dans son angle",
    all(ri < math.hypot(*li["repere"]) < R and abs((math.atan2(li["repere"][1], li["repere"][0]) - math.radians(90 + 120 * k) + math.pi) % (2 * math.pi) - math.pi) < th / 2
        for k, li in enumerate(ops[1]["copies"])), [li["repere"] for li in ops[1]["copies"]])
chk("une ligne porte la FRONTIÈRE de sa zone (arêtes exactes, pour la hachurer) : quatre arêtes par secteur, deux arcs",
    all(len(li["boucles"]) == 1 and len(li["boucles"][0]) == 4 and sum(e["type"] == "arc" for e in li["boucles"][0]) == 2 for li in ops[1]["copies"]))

r = SL.calculer(DOC_PLAT[100.0])
ops = r["operations"]
chk("Plat percé, 2ᵉ évidement à y = +100 : il n'enlève QUE la matière — 220 mm² (20 × 11), centre à y = 94,5 ; la ligne dit le débord (220 mm²)",
    pres(ops[1]["A"], -220.0, 1e-12) and abs(ops[1]["y"] - 94.5) < 1e-9 and pres(ops[1]["deborde"], 220.0, 1e-12) and ops[1]["deja_vide"] == 0.0
    and pres(ops[1]["A_propre"], 440.0, 1e-12) and "outil_sans_effet" not in codes(r), ops[1])
r = SL.calculer(DOC_PLAT[50.0])
ops = r["operations"]
sig = [x for x in r["signalements"] if x["code"] == "outil_sans_effet"]
chk("Plat percé, évidements CONFONDUS (y = +50) : le second n'enlève rien — ligne « sans effet », « déjà vide » 440 mm², signalé (attention) "
    "avec la zone à marquer DANS l'évidement",
    ops[2]["effet"] == "sans_effet" and ops[2]["A"] == 0.0 and pres(ops[2]["deja_vide"], 440.0, 1e-12) and len(sig) == 1 and sig[0]["objet"] == 3
    and sig[0]["niveau"] == "attention" and "déjà vide" in sig[0]["message"] and dans_rect(sig[0]["zone"], 39, 61, -10, 10), (ops[2], sig))
r = SL.calculer(DOC_PLAT[89.0])
chk("Plat percé à y = +89 : les deux évidements enlèvent chacun 440 mm² (A = 4 000 − 880)",
    [op["A"] for op in r["operations"]] == [4000.0, -440.0, -440.0] or all(pres(a, b, 1e-12) for a, b in zip([op["A"] for op in r["operations"]], [4000, -440, -440])))

r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), plein(2, {"type": "plat", "b": 100, "h": 100}, pos=[50, 50])))
sig = [x for x in r["signalements"] if x["code"] == "recouvrement"]
chk("deux pleins qui se recouvrent : la seconde ligne n'AJOUTE que 7 500 mm², le recouvrement (2 500) est dit — signalement « information », "
    "zone dans le carré commun [0 ; 50]²",
    pres(r["operations"][1]["A"], 7500.0, 1e-12) and pres(r["operations"][1]["recouvrement"], 2500.0, 1e-12) and len(sig) == 1
    and sig[0]["niveau"] == "information" and sig[0]["objet"] == 2 and pres(sig[0]["aire"], 2500.0, 1e-12) and dans_rect(sig[0]["zone"], 0, 50, 0, 50)
    and r["note_possible"], (r["operations"][1], sig))
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 200, "h": 100}), trou(2, {"type": "rect", "b": 40, "h": 40}),
                    trou(3, {"type": "rect", "b": 40, "h": 40}, pos=[20, 0])))
sig = [x for x in r["signalements"] if x["code"] == "recouvrement"]
chk("deux trous qui se recouvrent : le second n'enlève que 800 mm² ; la zone déjà vide (800 mm², [0 ; 20] × [−20 ; 20]) est dite et marquée",
    pres(r["operations"][2]["A"], -800.0, 1e-12) and pres(r["operations"][2]["deja_vide"], 800.0, 1e-12) and len(sig) == 1 and sig[0]["objet"] == 3
    and dans_rect(sig[0]["zone"], 0, 20, -20, 20), (r["operations"][2], sig))
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), plein(2, {"type": "rond", "d": 20})))
sig = [x for x in r["signalements"] if x["code"] == "piece_sans_effet"]
chk("une pièce ENTIÈREMENT dans la matière déjà posée : ligne « sans effet », signalée (attention), zone dans la pièce",
    r["operations"][1]["effet"] == "sans_effet" and len(sig) == 1 and dans_rect(sig[0]["zone"], -10, 10, -10, 10), sig)
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), coupe(2, [0, 80], 0, "gauche")))
sig = [x for x in r["signalements"] if x["code"] == "outil_sans_effet"]
chk("une coupe qui ne touche pas la matière : « n'enlève rien », zone = le point de sa droite (0 ; 80)",
    r["operations"][1]["effet"] == "sans_effet" and len(sig) == 1 and sig[0]["zone"] == [0.0, 80.0] and "coupe" in sig[0]["message"], sig)
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), trou(2, {"type": "rond", "d": 10}, pos=[20, 30], cibles=[7])))
sig = [x for x in r["signalements"] if x["code"] == "cible_absente"]
chk("cible absente : signalée (attention) AVEC sa zone (le point de référence de l'outil, (20 ; 30))",
    len(sig) == 1 and sig[0]["zone"] == [20.0, 30.0] and sig[0]["niveau"] == "attention", sig)
r = SL.calculer(doc(plein(1, {"type": "tube", "d": 100, "t": 10}), plein(2, {"type": "rond", "d": 40})))
chk("un îlot dans le vide d'un tube : aucun recouvrement, aucun signalement, deux lignes « ajoute »",
    not r["signalements"] and [op["effet"] for op in r["operations"]] == ["ajoute", "ajoute"] and r["operations"][1]["recouvrement"] == 0.0)
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), trou(2, {"type": "rect", "b": 300, "h": 300})))
sv = [x for x in r["signalements"] if x["code"] == "section_vide"]
chk("suppression totale : la section vide est BLOQUANTE (note impossible), MARQUÉE sur l'outil qui a tout enlevé (objet 2, zone dans sa forme) ; "
    "le tableau le chiffre (−10 000 mm²)",
    r["ok"] is False and r["note_possible"] is False and len(sv) == 1 and sv[0]["niveau"] == "bloquant" and sv[0]["objet"] == 2
    and dans_rect(sv[0]["zone"], -150, 150, -150, 150) and pres(r["operations"][1]["A"], -10000.0, 1e-12), (r["signalements"], r.get("operations")))
for nom, d, code in (("tube d'épaisseur impossible (t ≥ d/2)", doc(plein(1, {"type": "tube", "d": 100, "t": 60})), "forme_invalide"),
                     ("entaille plus large que le tube (corde ≥ diamètre)", doc(plein(1, {"type": "tube", "d": 100, "t": 5}), plein(3, {"type": "plat", "b": 10, "h": 10}, pos=[200, 0]),
                                                                              trou(2, {"type": "entaille", "hote": 1, "largeur": 120, "mesure": "corde"}, cibles=[1])), "forme_invalide"),
                     ("contour qui se recoupe", doc(plein(1, {"type": "contour", "sommets": [[0, 0], [100, 0], [0, 100], [100, 100]]})), "forme_invalide")):
    r = SL.calculer(d)
    s_ = [x for x in r["signalements"] if x["code"] == code]
    chk(f"{nom} : signalé BLOQUANT avec l'objet et la zone à marquer (note impossible)",
        s_ and s_[0]["niveau"] == "bloquant" and s_[0]["zone"] is not None and s_[0]["objet"] is not None and r.get("note_possible") is False, r["signalements"])
chk("chaque signalement a un niveau (bloquant, attention, information) — la table des niveaux couvre tous les codes émis",
    set(SL.NIVEAUX.values()) == {"bloquant", "attention", "information"}
    and {"section_vide", "forme_invalide", "cible_absente", "outil_sans_effet", "piece_sans_effet", "recouvrement"} <= set(SL.NIVEAUX))
r = SL.calculer(DOC_CHS)
chk("le tableau et la torsion se sérialisent en JSON (le contrat de l'éditeur et de la note)",
    json.loads(json.dumps({"o": r["operations"], "t": r["torsion"], "s": r["somme_operations"]}))["o"][1]["copies"][2]["copie"] == 2)

# ================================================================================================ 2 · torsion, gauchissement, cisaillement
print("\n=== 2 · Torsion, gauchissement, centre et aires de cisaillement : méthode et domaine")
r = SL.calculer(doc(plein(1, {"type": "profil", "famille": "HEA", "nom": "HEA 200"})))
t = r["torsion"]
fi = PR.fiche("HEA 200")
chk("HEA 200 ENTIER : I_t, I_w, A_v,z, A_v,y du catalogue (cm → mm), méthode du catalogue dite, centre de cisaillement en G",
    t["cas"] == "profil_catalogue" and pres(t["It"]["valeur"], fi["It"] * 1e4) and pres(t["Iw"]["valeur"], fi["Iw"] * 1e6)
    and pres(t["Av_z"]["valeur"], fi["Avz"] * 100) and pres(t["Av_y"]["valeur"], fi["Avy"] * 100) and "Saint-Venant" in t["It"]["methode"]
    and abs(t["centre_cisaillement"]["valeur"][0] - r["yG"]) < 1e-9 and abs(t["centre_cisaillement"]["valeur"][1] - r["zG"]) < 1e-9, t)
r = SL.calculer(doc(plein(1, {"type": "profil", "nom": "UPN 200"}, rot=90, pos=[10, 20])))
t = r["torsion"]
fi = PR.fiche("UPN 200")
chk("UPN 200 tourné de 90° et déplacé : centre de cisaillement = G + R(90°)·(y_s ; z_s) du catalogue (hors de l'âme, côté dos) ; A_v,y et A_v,z ÉCHANGÉES",
    t["cas"] == "profil_catalogue" and abs(t["centre_cisaillement"]["valeur"][0] - (r["yG"] - fi["z_s"])) < 1e-9
    and abs(t["centre_cisaillement"]["valeur"][1] - (r["zG"] + fi["y_s"])) < 1e-9 and pres(t["Av_z"]["valeur"], fi["Avy"] * 100) and pres(t["Av_y"]["valeur"], fi["Avz"] * 100), t)
r = SL.calculer(doc(plein(1, {"type": "profil", "nom": "HEA 200"}, rot=30)))
chk("profil tourné de 30° : I_t et I_w gardés (invariants), A_v non donnée avec la raison (elle suit l'âme et les ailes)",
    r["torsion"]["It"]["valeur"] is not None and r["torsion"]["Av_z"]["valeur"] is None and "tournée" in r["torsion"]["Av_z"]["raison"])
r = SL.calculer(doc(plein(1, {"type": "profil", "nom": "L 100x100x10"}, pos=[5, 7])))
t = r["torsion"]
chk("cornière L 100 × 100 × 10 : centre de cisaillement à l'intersection des lignes moyennes des ailes (talon + t/2), I_w non donnée (le catalogue non plus)",
    pres(t["centre_cisaillement"]["valeur"][0], 5 - 50 + 5, 1e-12) and pres(t["centre_cisaillement"]["valeur"][1], 7 - 50 + 5, 1e-12)
    and t["Iw"]["valeur"] is None and t["Av_z"]["valeur"] is None, t)
r = SL.calculer(doc(plein(1, {"type": "tube", "d": 200, "t": 8}, pos=[30, -40])))
t = r["torsion"]
A = math.pi * (100 ** 2 - 92 ** 2)
chk("tube rond ENTIER : I_t = π(R⁴ − r⁴)/2 (exact), I_w = 0, centre au centre du tube, A_v = 2A/π (EN 1993-1-1 § 6.2.6(3)(g))",
    t["cas"] == "anneau" and pres(t["It"]["valeur"], math.pi * (100 ** 4 - 92 ** 4) / 2) and t["Iw"]["valeur"] == 0.0
    and t["centre_cisaillement"]["valeur"] == [30.0, -40.0] and pres(t["Av_z"]["valeur"], 2 * A / math.pi) and "6.2.6(3)(g)" in t["Av_z"]["methode"], t)
chk("tube rond : même I_t que le catalogue pour CHS 508 × 10 (« exact (tube rond) »)",
    pres(ST.it_anneau(254.0, 244.0), PR.fiche("CHS 508x10")["It"] * 1e4, 1e-5))
r = SL.calculer(doc(plein(1, {"type": "rond", "d": 60})))
chk("rond plein : I_t = πR⁴/2, A_v non donnée avec sa raison", pres(r["torsion"]["It"]["valeur"], math.pi * 30 ** 4 / 2)
    and r["torsion"]["Av_z"]["valeur"] is None and "rond plein" in r["torsion"]["Av_z"]["raison"])
from acier.profiles import familles as FA  # noqa: E402  (l'oracle du catalogue : numpy, le test seulement)
from acier.profiles import geometrie as GE  # noqa: E402

beta = {1.0: 0.1406, 2.0: 0.2287, 3.0: 0.2633, 5.0: 0.2913, 10.0: 0.3123}       # Timoshenko et Goodier, tableau du § 109
chk("plat : la série exacte du rectangle = celle du catalogue (acier/profiles/familles, 30 termes) à 10⁻⁷, et les β de Timoshenko "
    "(b/t = 1, 2, 3, 5, 10) à 10⁻⁴",
    all(pres(ST.it_rectangle(b * 10, 10), FA._torsion_rectangle(b * 10, 10), 1e-7) and abs(ST.it_rectangle(b * 10, 10) / (b * 10 * 1000) - be) < 1e-4
        for b, be in beta.items()), [ST.it_rectangle(b * 10, 10) / (b * 10000) for b in beta])
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 200, "h": 20}, rot=90)))
chk("plat 200 × 20 tourné : I_t (série) invariant, I_w = 0 dit par la théorie de Vlasov",
    pres(r["torsion"]["It"]["valeur"], FA._torsion_rectangle(200, 20), 1e-7) and r["torsion"]["Iw"]["valeur"] == 0.0 and "Vlasov" in r["torsion"]["Iw"]["methode"])
re_, ri_ = PR.rayons_creux(8.0, "EN 10210")
r = SL.calculer(doc(plein(1, {"type": "tube_rect", "b": 100, "h": 200, "t": 8, "r_ext": re_, "r_int": ri_})))
t = r["torsion"]
fi = PR.fiche("RHS 200x100x8")
chk("tube rectangulaire 100 × 200 × 8 (coins EN 10210) : I_t de Bredt = la formule du catalogue (10⁻¹²) et sa valeur (RHS 200×100×8, 10⁻⁵) ; "
    "A_v = A·h/(b + h) et A·b/(b + h)",
    t["cas"] == "creux_rect" and pres(t["It"]["valeur"], GE.torsion_creux_rect(100, 200, 8, re_, ri_)[0], 1e-12) and pres(t["It"]["valeur"], fi["It"] * 1e4, 1e-5)
    and pres(t["Av_z"]["valeur"], r["A"] * 200 / 300, 1e-12) and pres(t["Av_y"]["valeur"], r["A"] * 100 / 300, 1e-12), (t["It"], fi["It"]))
r = SL.calculer(DOC_MEMB)
t = r["torsion"]
chk("trois membrures (pièces disjointes) : I_t = Σ π(R⁴ − r⁴)/2, la phrase « la rigidité d'ensemble du treillis dépend des diagonales et des liaisons », "
    "I_w, centre et A_v d'ensemble non calculés",
    t["cas"] == "pieces_disjointes" and pres(t["It"]["valeur"], 2 * math.pi * (25 ** 4 - 22 ** 4) / 2 + math.pi * (20 ** 4 - 17 ** 4) / 2)
    and t["phrase"] == "la rigidité d'ensemble du treillis dépend des diagonales et des liaisons" and t["Iw"]["valeur"] is None
    and t["centre_cisaillement"]["valeur"] is None and len(t["pieces"]) == 3, t)
for nom, d, mot in (("CHS entaillé (section ouverte)", DOC_CHS, "ouverte"),
                    ("HEA coupé", doc(plein(1, {"type": "profil", "nom": "HEA 200"}), coupe(2, [0, 20], 0, "gauche")), "catalogue"),
                    ("deux plats qui se touchent", doc(plein(1, {"type": "plat", "b": 100, "h": 10}), plein(2, {"type": "plat", "b": 10, "h": 100}, pos=[0, 55])), "touchent"),
                    ("deux plats qui se recouvrent", doc(plein(1, {"type": "plat", "b": 100, "h": 100}), plein(2, {"type": "plat", "b": 100, "h": 100}, pos=[50, 50])), "recouvrent"),
                    ("forme libre", doc(plein(1, {"type": "contour", "sommets": [[0, 0], [60, 0], [0, 90]]})), "forme libre")):
    t = SL.calculer(d)["torsion"]
    chk(f"{nom} : « non calculé », avec la raison ({mot})", t["cas"] == "non_calcule" and t["It"]["valeur"] is None and mot in t["It"]["raison"]
        and all(t[k]["valeur"] is None for k in ("Iw", "centre_cisaillement", "Av_y", "Av_z")), t["It"])

# ================================================================================================ 3 · contrôle indépendant
print("\n=== 3 · Contrôle indépendant (polygone fin et convergence ; forme fermée reconnue)")
CTRL = {}
for nom, d, cas, seuil in (("Plat percé y = +89", DOC_PLAT[89.0], "rectangles_alignes", 1e-12), ("CHS entaillé", DOC_CHS, "tube_entaille", 1e-12),
                           ("trois membrures", DOC_MEMB, "pieces_simples", 1e-12)):
    t0 = time.perf_counter()
    c = SCO.controler(d)
    CTRL[nom] = (c, time.perf_counter() - t0)
    p = c["polygone"]
    ea = [li["ecarts"]["A"] for li in p["lignes"]]
    chk(f"{nom} : polygone fin (64, 256, 1 024 côtés par tour) — l'écart à A, I, W DÉCROÎT et tombe sous 10⁻⁴ ; forme fermée « {cas} » à {seuil:.0e}",
        p["converge"] and p["ecart_max"] <= 1e-4 and all(b <= a * 1.0001 + 1e-15 for a, b in zip(ea, ea[1:])) and c["forme_fermee"]["cas"] == cas
        and c["forme_fermee"]["ecart_max"] <= seuil and c["tenu"], (p["ecart_max"], ea, c["forme_fermee"] and (c["forme_fermee"]["cas"], c["forme_fermee"]["ecart_max"])))
c = CTRL["CHS entaillé"][0]["polygone"]
chk("CHS entaillé : la convergence est en 1/n² (écart sur A divisé par plus de 10 de 256 à 1 024 côtés par tour) ; Richardson s'approche à 10⁻⁵",
    c["lignes"][1]["ecarts"]["A"] / max(c["lignes"][2]["ecarts"]["A"], 1e-300) > 10 and c["richardson"]["ecarts"]["A"] < 1e-5
    and c["richardson"]["ecarts"]["Wel_y_haut"] < 1e-5, [li["ecarts"] for li in c["lignes"]])
c = CTRL["trois membrures"][0]["polygone"]
chk("trois membrures : polygone à 1 024 côtés à 6,3·10⁻⁶ (1 − sin(2π/n)/(2π/n)) ; Richardson à 10⁻⁹",
    abs(c["lignes"][2]["ecarts"]["A"] - (1 - math.sin(2 * math.pi / 1024) / (2 * math.pi / 1024))) < 1e-9 and c["richardson"]["ecarts"]["A"] < 1e-9, c["lignes"][2]["ecarts"])
c = SCO.controler(doc(plein(1, {"type": "profil", "nom": "HEA 200"})))
chk("HEA 200 entier : forme fermée « profilé entier » (valeurs du catalogue, congés en 36 segments) à 5·10⁻⁴ ; polygone fin convergent",
    c["forme_fermee"]["cas"] == "profil_entier" and c["forme_fermee"]["ecart_max"] < 5e-4 and c["polygone"]["converge"] and c["tenu"], c["forme_fermee"])
c = SCO.controler(doc(plein(1, {"type": "profil", "nom": "HEA 200"}), coupe(2, [12, 20], 30, "gauche")))
chk("HEA 200 coupé à 30° (aucune forme fermée) : le polygone fin seul, convergent à 10⁻⁴", c["forme_fermee"] is None and c["polygone"]["converge"], c["polygone"]["ecart_max"])
c = SCO.controler(doc(plein(1, {"type": "tube", "d": 1100, "t": 10.2}),
                      trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 150, "flancs": "paralleles"}, cibles=[1],
                           repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120})))
chk("entaille à flancs PARALLÈLES (pas de forme fermée) : le polygone fin converge à 10⁻⁴", c["polygone"]["converge"], c["polygone"]["ecart_max"])


def entailles(angle, n, pas):
    """Le tube Ø 1 100 × 10,2 et n entailles de 60 (arc ext., flancs radiaux) tous les ``pas`` degrés depuis ``angle``."""
    return doc(plein(1, {"type": "tube", "d": 1100, "t": 10.2}),
               trou(2, {"type": "entaille", "hote": 1, "angle": angle, "largeur": 60, "mesure": "arc", "rayon": "ext", "flancs": "radiaux"},
                    cibles=[1], repeter={"type": "polaire", "n": n, "centre": [0, 0], "pas": pas}))


for angle_, n_, pas_ in ((90, 4, 90), (-90, 4, 90), (90, 12, 30)):
    c = SCO.controler(entailles(angle_, n_, pas_))
    chk(f"entailles ×{n_} tous les {pas_}° depuis {angle_}° (un arc au-delà de 2π ou sous 0) : le bord de l'entaille et celui du tube "
        "ont les MÊMES sommets — pas de copeau qui déplace la fibre de droite ; le polygone converge à 10⁻⁴, le contrôle tient",
        c["polygone"]["converge"] and c["tenu"] and c["polygone"]["lignes"][-1]["ecarts"]["Wel_z_droite"] < 1e-4,
        (c["polygone"]["ecart_max"], c["polygone"]["lignes"][-1]["ecarts"]))


# (24/12/2026) UN TUBE LARGEMENT OUVERT. La note disait « Le contrôle NE TIENT PAS : à signaler au bureau » d'un calcul juste. À la main,
# tube Ø 100 × 10 (R = 50, r = 40), entaille radiale de 200 mm d'arc centrée en haut : θ = 200/50 = 4 rad, il reste un secteur de
# demi-ouverture α = π − 2 = 1,1416 autour du bas.
#   A = (R² − r²)·α = 900·1,1416 = 1 027,4 mm² ; z_G = −(2/3)·(R³ − r³)·sin α/A = −40 667·0,9093/1 027,4 = −35,99 mm
#   I à l'axe = (R⁴ − r⁴)/4·(α + sin α·cos α) = 922 500·1,5200 = 1 402 195 mm⁴ ; I_y = 1 402 195 − 1 027,4·35,99² = 71 380 mm⁴
#   le bord de l'entaille est à 2 rad du haut, au-delà d'un quart de tour : le coin le plus haut est INTÉRIEUR, 40·cos 2 = −16,65 mm
#   (extérieur : 50·cos 2 = −20,81) ; W_haut = 71 380/(35,99 − 16,65) = 3 690 mm³ = 3,69 cm³. La formule de contrôle prenait −20,81 : 4,70.
def ouvert(d, t, *trous):
    """Un tube et ses entailles radiales [(angle °, arc extérieur mm)]."""
    return doc(plein(1, {"type": "tube", "d": d, "t": t}),
               *[trou(k + 2, {"type": "entaille", "hote": 1, "angle": a_, "largeur": l_, "mesure": "arc", "rayon": "ext", "flancs": "radiaux"}, cibles=[1])
                 for k, (a_, l_) in enumerate(trous)])


def w_haut_main(R, r, arc):
    """W du haut (mm³) d'un tube à une entaille radiale centrée en haut, intégrales polaires écrites ici."""
    al = math.pi - arc / R / 2.0
    A = (R * R - r * r) * al
    zg = -2.0 / 3.0 * (R ** 3 - r ** 3) * math.sin(al) / A
    Iy = (R ** 4 - r ** 4) / 4.0 * (al + math.sin(al) * math.cos(al)) - A * zg * zg
    c_ = math.cos(math.pi - al)
    return Iy / (max(R * c_, r * c_) - zg)


for d_, t_, arc_, w_ in ((100.0, 10.0, 200.0, 3.687), (100.0, 10.0, 157.0, 9.720), (168.3, 8.0, 280.0, 20.194)):
    r_ = SL.calculer(ouvert(d_, t_, (90, arc_)), controle=True)
    chk(f"tube Ø {d_:g} × {t_:g}, entaille de {arc_:g} mm en haut : W_haut = {w_:g} cm³ à la main, et le contrôle TIENT (forme fermée à 10⁻⁹, polygone à 10⁻⁴)",
        pres(r_["Wel_y_haut"], w_haut_main(d_ / 2, d_ / 2 - t_, arc_), 1e-12) and abs(r_["Wel_y_haut"] / 1000 - w_) < 6e-4
        and r_["controle"]["tenu"] and r_["controle"]["forme_fermee"]["cas"] == "tube_entaille",
        (r_["Wel_y_haut"], w_haut_main(d_ / 2, d_ / 2 - t_, arc_), r_["controle"]["polygone"]["ecart_max"], r_["controle"]["forme_fermee"]["ecart_max"]))
alea = random.Random(5)
OUVERTS = [ouvert(100, 10, (a_, math.radians(g_) * 50)) for g_ in (150, 178, 179, 179.9, 180.1, 200, 260, 320) for a_ in (90, 37, 0)]
for _ in range(16):
    d_, t_ = alea.choice([60.3, 100, 168.3, 273]), alea.choice([4, 8, 10])
    OUVERTS.append(ouvert(d_, t_, (round(alea.uniform(0, 360), 1), round(alea.uniform(0.2, 0.9) * math.pi * d_, 1))))
OUVERTS += [ouvert(168.3, 8, (round(alea.uniform(0, 80), 1), 60), (round(alea.uniform(150, 300), 1), round(alea.uniform(40, 160), 1))) for _ in range(6)]


def alertes(docs):
    """Les sections, justes, dont le contrôle dit « ne tient pas » ; (combien, pire écart du polygone, pire écart de la forme fermée)."""
    cs = [SCO.controler(x) for x in docs]
    return sum(not c_["tenu"] for c_ in cs), max(c_["polygone"]["ecart_max"] for c_ in cs), max(c_["forme_fermee"]["ecart_max"] for c_ in cs)


n_al, p_al, f_al = alertes(OUVERTS)
chk(f"{len(OUVERTS)} tubes entaillés de 72° à 324° (huit ouvertures × trois orientations, seize au hasard, six à deux entailles) : le contrôle TIENT pour "
    f"tous, seuils inchangés (10⁻⁴ ; 10⁻⁹)", len(OUVERTS) == 46 and n_al == 0 and SCO.SEUIL_POLYGONE == 1e-4 and SCO.FF.SEUIL_FERMEE == 1e-9, (n_al, p_al, f_al))
DOC_OUVERT = ouvert(100, 10, (90, 200))
vrai_r = SL.calculer(DOC_OUVERT)
passe = [k for k in ("A", "Iy", "Iz", "Wel_y_haut", "Wel_y_bas", "Wel_z_droite", "Wel_z_gauche")
         if SCO.controler(DOC_OUVERT, dict(vrai_r, **{k: vrai_r[k] * 1.001}))["tenu"]
         or SCO.convergence(SL.Modele(DOC_OUVERT), dict({x: vrai_r[x] for x in SCO.GRANDEURS}, taille=100.0, **{k: vrai_r[k] * 1.001}))["converge"]]
chk("et le contraire : A, I ou l'un des quatre W faussé exprès de 10⁻³, le contrôle dit « ne tient pas » — les deux ensemble, et le polygone seul", not passe, passe)


# (24/12/2026) QUATRE AUTRES FAUSSES ALERTES de la même note, toujours dans le contrôle, sur des calculs justes :
#   une POINTE taillée par deux coupes, un gousset (0 ; 0), (40 ; 0), (100 ; 80). À la main : A = 40·80/2 = 1 600 mm² ; y_G = 140/3 ;
#     I_z = A/18·(40² + 100² − 40·100) = 675 556 mm⁴ ; W_z,droite = 675 556/(100 − 46,67) = 12 667 mm³. Le polygone lisait la pointe à
#     mi-hauteur de sa bande, y = 70 : 28 952 ;
#   un outil qui AFFLEURE la pièce : le copeau d'arrondi (10⁻¹⁴ mm) passait pour la face enlevée, au polygone et à la grille ;
#   des entailles qui SE TOUCHENT : leur bord commun passait pour de la matière ;
#   une matière SANS ARC : l'écart n'est que l'arrondi (10⁻¹⁵), qui ne décroît pas — « NE CONVERGE PAS ».
def gousset():
    return doc(plein(1, {"type": "plat", "b": 100, "h": 80}, pos=[50, 40]),
               coupe(2, [100, 80], math.degrees(math.atan2(80, 100)), "gauche", cibles=[1]), coupe(3, [100, 80], math.degrees(math.atan2(80, 60)), "droite", cibles=[1]))


def affleure(b, h, e, rot):
    """Un plat b × h dont un trou rectangulaire enlève tout le bout droit, sur e ; l'ensemble tourné de rot degrés."""
    c_, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    y_ = (b - e) / 2.0
    return doc(plein(1, {"type": "plat", "b": b, "h": h}, rot=rot), trou(2, {"type": "plat", "b": e, "h": h}, cibles=[1], pos=[y_ * c_, y_ * s_], rot=rot))


def fausses(docs):
    return [i for i, x in enumerate(docs) if not SCO.controler(x)["tenu"]]


r_ = SL.calculer(gousset(), controle=True)
chk("un gousset en triangle taillé par deux coupes : I_z = 675 556 mm⁴, W_z,droite = 12 667 et W_z,gauche = 14 476 mm³ à la main, et le contrôle TIENT",
    pres(r_["A"], 1600.0, 1e-12) and pres(r_["Iz"], 1600.0 / 18.0 * 7600.0, 1e-12) and pres(r_["Wel_z_droite"], r_["Iz"] / (100.0 - 140.0 / 3.0), 1e-12)
    and pres(r_["Wel_z_gauche"], r_["Iz"] / (140.0 / 3.0), 1e-12) and r_["controle"]["tenu"], r_["controle"]["polygone"]["lignes"][-1])
COTES_B = [(round(alea.uniform(40, 300), 1), round(alea.uniform(20, 300), 1), round(alea.uniform(5, 16), 1)) for _ in range(60)]
AFFLEURENT = [affleure(b_, h_, e_, rot_) for k, (b_, h_, e_) in enumerate(COTES_B) for rot_ in (0.0, (15.0, 30.0, 45.0, 90.0, 137.0)[k % 5])]
GRILLE = [affleure(*x) for x in ((219.9, 71.4, 52.7, 0.0), (247.6, 159.0, 71.2, 0.0), (78.6, 124.8, 30.9, 90.0), (227.2, 61.0, 84.6, 90.0),
                                 (255.0, 65.5, 85.8, 90.0), (280.5, 21.3, 33.4, 90.0), (240.4, 235.7, 80.5, 90.0))]
main_ = [k for k, (b_, h_, e_) in enumerate(COTES_B) for r_ in [SL.calculer(AFFLEURENT[2 * k])]
         if not (pres(r_["A"], (b_ - e_) * h_, 1e-12) and pres(r_["Wel_z_droite"], h_ * (b_ - e_) ** 2 / 6.0, 1e-10) and pres(r_["Wel_y_haut"], (b_ - e_) * h_ * h_ / 6.0, 1e-10))]
f_ = fausses(AFFLEURENT + GRILLE)
chk(f"{len(AFFLEURENT + GRILLE)} plats dont un trou enlève tout un bout (il affleure trois faces), droits et tournés : le plat qui reste, à la main ; le contrôle TIENT pour tous",
    not main_ and not f_, (main_, f_[:10], len(f_)))
SE_TOUCHENT = [ouvert(100, 10, *[(90 + (k - (n_ - 1) / 2) * math.degrees(l_ / 50), l_) for k in range(n_)]) for n_, l_ in ((2, 60.0), (2, 40.0), (3, 35.0), (4, 25.0))]
r_, f_ = SL.calculer(SE_TOUCHENT[0]), fausses(SE_TOUCHENT)
chk("deux, trois ou quatre entailles qui se touchent, en haut d'un tube : deux de 60 mm font celle de 120 mm (W_haut à la main), le contrôle TIENT",
    pres(r_["Wel_y_haut"], w_haut_main(50.0, 40.0, 120.0), 1e-10) and not f_, (r_["Wel_y_haut"], w_haut_main(50.0, 40.0, 120.0), f_))
SANS_ARC = [doc(plein(1, {"type": "plat", "b": b_, "h": h_}, rot=rot_), trou(2, {"type": "rond", "d": d_}, cibles=[1], pos=[2 * (b_ + h_), 0]))
            for b_, h_, rot_, d_ in ((60, 70, 0, 35), (275, 170, 15, 137.5), (175, 155, 45, 87.5), (240, 95, 60, 120))]
chk("un plat et un trou rond posé à côté : la matière n'a pas d'arc, le polygone est exact à l'arrondi près, et le contrôle TIENT", not fausses(SANS_ARC), fausses(SANS_ARC))


# (24/12/2026) UNE TÔLE CINTRÉE, encore une fausse alerte : même à 1 024 côtés par tour, un arc presque plat n'avait que quelques cordes.
# À la main, 300 mm d'arc dehors à R = 2 000, r = 1 990 dedans : demi-ouverture α = 150/2 000 = 0,075 rad, sin α = 0,0749297.
#   A = (R² − r²)·α = 39 900·0,075 = 2 992,5 mm² ; z_G = (2/3)·(R³ − r³)·sin α/A = 5 964 455/2 992,5 = 1 993,134 mm du centre du cintre
#   I_y = (R⁴ − r⁴)/4·(α + sin α·cos α) − A·z_G² = 33 258 mm⁴ ; une bande mince de flèche f = 299,25²/(8·1 995) = 5,61 mm donne
#   L·t³/12 + L·t·4·f²/45 = 24 938 + 8 374 = 33 312, à 0,2 % près
#   W_haut = 33 258/(2 000 − 1 993,134) = 4 844 mm³ ; W_bas = 33 258/(1 993,134 − 1 990·cos α) = 33 258/8,729 = 3 810 mm³
def secteur(R, t, a1, a2):
    """La forme « contour » du secteur de couronne R − t..R entre les angles a1 < a2 (rad), le centre en (0 ; −R)."""
    b_ = math.tan((a2 - a1) / 4.0)
    return {"type": "contour", "sommets": [[x * math.cos(a), x * math.sin(a) - R] for x, a in ((R - t, a1), (R, a1), (R, a2), (R - t, a2))],
            "bulges": [0, b_, 0, -b_]}


def cintree(R, t, arc, part=0.0):
    """(le document, la main) d'une tôle cintrée de ``arc`` mm dehors, bombée vers le haut, dont un outil sur les MÊMES cercles enlève le
    bout droit, une ``part`` de l'arc."""
    a1, a2 = math.pi / 2.0 - arc / R / 2.0, math.pi / 2.0 + arc / R / 2.0
    a0 = a1 + part * (a2 - a1)
    return doc(plein(1, secteur(R, t, a1, a2)), *([trou(2, secteur(R, t, a1, a0), cibles=[1])] if part else [])), secteur_couronne(R - t, R, a0, a2)


r_, (A_, _, z_, Iy_, _, _) = SL.calculer(cintree(2000.0, 10.0, 300.0)[0], controle=True), cintree(2000.0, 10.0, 300.0)[1]
chk("une tôle cintrée R 2 000 × 10, 300 mm d'arc : A = 2 992,5 mm², I_y = 33 258 mm⁴, W_haut = 4 844 et W_bas = 3 810 mm³ à la main, et le contrôle TIENT",
    pres(r_["A"], A_, 1e-12) and pres(r_["Iy"], Iy_, 1e-9) and pres(r_["Wel_y_haut"], Iy_ / (2000.0 - z_), 1e-9)
    and pres(r_["Wel_y_bas"], Iy_ / (z_ - 1990.0 * math.cos(0.075)), 1e-9) and abs(A_ - 2992.5) < 1e-6 and abs(Iy_ - 33258.4) < 0.1
    and abs(r_["Wel_y_haut"] - 4844.2) < 0.1 and abs(r_["Wel_y_bas"] - 3810.3) < 0.1 and r_["controle"]["tenu"], (A_, Iy_, r_["Wel_y_haut"], r_["Wel_y_bas"], r_["controle"]["polygone"]))
alea_c, CINTREES = random.Random(6), []
for k in range(60):
    R_, t_ = 10 ** alea_c.uniform(2.3, 4.0), alea_c.uniform(4, 25)
    CINTREES.append(cintree(R_, t_, min(alea_c.uniform(60, 600), 0.6 * math.pi * R_), alea_c.uniform(0.1, 0.7) if k % 3 == 2 else 0.0))
# (I_y à la main est une différence de deux nombres de l'ordre de A·R² : son arrondi, 10⁻¹² de ce produit)
main_ = [k for k, (x, s_) in enumerate(CINTREES) for r_ in [SL.calculer(x)]
         if not (pres(r_["A"], s_[0], 1e-11) and pres(r_["Iy"], s_[3], 1e-9, 1e-12 * s_[0] * s_[2] ** 2) and pres(r_["Iz"], s_[4], 1e-9))]
f_ = fausses([x for x, _ in CINTREES])
chk("60 tôles cintrées au hasard (R de 200 à 10 000 mm), un outil sur les mêmes cercles enlevant le bout d'une sur trois : A, I_y, I_z à la main ; le contrôle TIENT pour toutes",
    not main_ and not f_, (main_, f_))
vrai = GF.Arrangement.matiere


def interdit(self, *a, **k):
    raise RuntimeError("l'arrangement est interdit au contrôle")


GF.Arrangement.matiere = interdit
try:
    m = SL.Modele(DOC_CHS)
    v = SCO.polygone_fin(m, 256)
    independant = v["A"] > 0
except RuntimeError:
    independant = False
finally:
    GF.Arrangement.matiere = vrai
chk("le polygone fin n'emprunte PAS l'arrangement du calcul exact (il tourne quand l'arrangement est interdit)", independant)

# ================================================================================================ 4 · mutations
print("\n=== 4 · Mutations : chacune doit être vue")


def controles():
    a = SL.calculer(DOC_PLAT[100.0])
    b = SL.calculer(doc(plein(1, {"type": "plat", "b": 200, "h": 100}), trou(2, {"type": "rect", "b": 40, "h": 40}),
                        trou(3, {"type": "rect", "b": 40, "h": 40}, pos=[20, 0])))
    c = SL.calculer(DOC_MEMB)
    return (a["somme_operations"]["ecart_relatif"] < 1e-12 and pres(a["operations"][1]["A"], -220.0) and pres(b["operations"][2]["A"], -800.0)
            and b["somme_operations"]["ecart_relatif"] < 1e-12 and c["somme_operations"]["ecart_relatif"] < 1e-12)


chk("les contrôles des mutations passent sur le moteur intact", controles())
vraie_ligne = SO.Historique.ligne


def mut_outil_entier(self, j):
    """Mutation : un outil enlève sa forme ENTIÈRE (l'ancien calcul), pas son effet réel."""
    li = vraie_ligne(self, j)
    if li["role"] == "trou" and li["A_propre"]:
        li["A"] = -li["A_propre"]
    return li


def mut_deja_vide(self, j):
    """Mutation : un trou enlève toute sa part sur ses cibles, même celle qu'un trou d'avant a déjà enlevée."""
    li = vraie_ligne(self, j)
    if li["role"] == "trou" and li["A_propre"] and li.get("deja_vide"):
        li["A"] -= li["deja_vide"]
    return li


for nom, attr, mutant in (("un outil enlève sa forme entière", "ligne", mut_outil_entier),
                          ("la zone commune de deux trous enlevée deux fois", "ligne", mut_deja_vide)):
    vrai_ = getattr(SO.Historique, attr)
    setattr(SO.Historique, attr, mutant)
    try:
        vu = not controles()
    except Exception:
        vu = True
    finally:
        setattr(SO.Historique, attr, vrai_)
    chk(f"mutation « {nom} » : vue", vu)
vrai_arc = GP.Arc.integrales


def mut_arc(self, oy=0.0, oz=0.0):
    pts = [self.point(k / 36) for k in range(37)]
    tot = [0.0] * 6
    for p1, p2 in zip(pts, pts[1:]):
        for k, v in enumerate(GP.Segment(p1, p2).integrales(oy, oz)):
            tot[k] += v
    return tuple(tot)


GP.Arc.integrales = mut_arc
try:
    c = SCO.controler(DOC_CHS)
    vu = not c["tenu"]
finally:
    GP.Arc.integrales = vrai_arc
chk("mutation « arc discrétisé dans le calcul exact » : le contrôle indépendant ne tient plus (forme fermée et polygone le voient)", vu)
vrai_anneau, vrais_cercles, tour = SCO._anneau, SCO._cercles, []


def cercles_notes(contours, n_tour, tol):
    """(le nombre de côtés par tour, que les deux mutations ci-dessous relisent)"""
    tour[:] = [n_tour]
    return vrais_cercles(contours, n_tour, tol)


def mut_anneau(contour, o, cercles, tol):
    """Mutation : les sommets d'un arc aux angles k·2π/n NON ramenés dans le tour (le contrôle d'avant le 04/12/2026)."""
    n_tour = tour[0]
    pas = 2.0 * math.pi / n_tour
    pts = []
    for e in contour:
        pts.append((e.a[0] - o[0], e.a[1] - o[1]))
        if not e.est_arc:
            continue
        lo, hi = min(e.t0, e.t0 + e.dt), max(e.t0, e.t0 + e.dt)
        angles = [k * pas for k in range(int(math.floor(lo / pas)) + 1, int(math.ceil(hi / pas))) if lo + 1e-9 * pas < k * pas < hi - 1e-9 * pas]
        if e.dt < 0.0:
            angles.reverse()
        pts.extend((e.c[0] + e.r * math.cos(t) - o[0], e.c[1] + e.r * math.sin(t) - o[1]) for t in angles)
    return pts


def sommets_hors_du_tube(document):
    """Combien de sommets des entailles, sur les deux cercles du tube, ne sont pas, AU BIT PRÈS, des sommets du tube ?"""
    m_ = SL.Modele(document)
    tol = SCO.TOL_SOMMET * m_.arrangement.taille
    cs = SCO._cercles([c_ for i in m_.instances for c_ in i["contours"]], 64, tol)
    tube, *autres = [[p for c_ in i["contours"] for p in SCO._anneau(c_, (0.0, 0.0), cs, tol)] for i in m_.instances]
    return sum(p not in set(tube) for q in autres for p in q), sum(len(q) for q in autres)


# (24/12/2026, le contrôle suit) la fibre ne se lit plus sur un copeau : la mutation se voit aux sommets eux-mêmes, au bit près
communs = [sommets_hors_du_tube(entailles(a_, n_, p_))[0] for a_, n_, p_ in ((90, 4, 90), (-90, 4, 90), (90, 12, 30))]
SCO._cercles = cercles_notes
try:
    SCO._anneau = mut_anneau
    vu, combien = sommets_hors_du_tube(entailles(90, 4, 90))
    # (24/12/2026) chaque contour ne connaît que ses propres bouts : le contrôle d'avant, un copeau au bord de l'entaille
    SCO._anneau = lambda contour, o, cercles, tol: vrai_anneau(contour, o, vrais_cercles([contour], tour[0], tol), tol)
    propre = alertes([ouvert(100, 10, (90, 157)), ouvert(100, 10, (90, math.radians(179.9) * 50))])
finally:
    SCO._anneau, SCO._cercles = vrai_anneau, vrais_cercles
chk("chaque sommet d'une entaille est, au bit près, un sommet de son tube, dans tous les tours", communs == [0, 0, 0], communs)
chk(f"mutation « les sommets d'un arc pris hors du tour » : {vu} des {combien} sommets des entailles ne sont plus ceux du tube", vu > 0, vu)
chk("mutation « chaque forme a ses propres sommets sur le cercle commun » : deux tubes ouverts d'un demi-tour redeviennent de fausses alertes",
    propre[0] == 2 and propre[1] > 1e-3 and propre[2] < 1e-9, propre)
with open(SCO.FF.__file__, encoding="utf-8") as fh:
    src_ff = fh.read()
assert src_ff.count(" for x in (R, r))") == 1, "le correctif a changé de forme : la mutation doit suivre"
mut_ff = types.ModuleType("rdm._formes_fermees_mutantes")
mut_ff.__package__ = "rdm"
exec(compile(src_ff.replace(" for x in (R, r))", " for x in (R,))"), SCO.FF.__file__, "exec"), mut_ff.__dict__)
vraie_ff = SCO.FF.forme_fermee
SCO.FF.forme_fermee = mut_ff.forme_fermee
try:
    ext_seul = SCO.controler(DOC_OUVERT)
finally:
    SCO.FF.forme_fermee = vraie_ff
chk("mutation « seul le rayon extérieur au bord d'une entaille » : la forme fermée du tube ouvert de 229° s'écarte de plus de 10 %, le contrôle ne tient plus",
    not ext_seul["tenu"] and ext_seul["forme_fermee"]["ecart_max"] > 0.1 and ext_seul["polygone"]["converge"], ext_seul["forme_fermee"])
for nom_, mod_, attr_, faux_, docs_, mini_ in (
        ("deux lignes voisines de la grille gardées toutes les deux", SCO.FF, "_lignes", sorted, GRILLE, 7),
        ("un copeau d'arrondi compté comme de la matière au polygone", SCO, "COPEAU", 0.0, AFFLEURENT[1::2], 3),
        ("le bord commun de deux entailles gardé", SCO.FF, "_ouvertures", list, SE_TOUCHENT, 4),
        ("l'écart doit décroître jusque dans l'arrondi", SCO, "SEUIL_FERMEE", 1e-15, SANS_ARC, 1),
        ("un arc presque plat n'a que les côtés de son tour", SCO, "ARC_PLAT", 0.0, [x for x, _ in CINTREES], 40)):
    vraie_ = getattr(mod_, attr_)
    setattr(mod_, attr_, faux_)
    try:
        n_ = len(fausses(docs_))
    finally:
        setattr(mod_, attr_, vraie_)
    chk(f"mutation « {nom_} » : les fausses alertes reviennent ({n_} sur {len(docs_)})", n_ >= mini_, n_)
with open(SCO.__file__, encoding="utf-8") as fh:
    src_co = fh.read()
assert src_co.count("ext[1] = max(ext[1], p, q)") == 1, "le correctif a changé de forme : la mutation doit suivre"
mut_co = types.ModuleType("rdm._controle_mutant")
mut_co.__package__ = "rdm"
exec(compile(src_co.replace("ext[1] = max(ext[1], p, q)", "ext[1] = max(ext[1], m)"), SCO.__file__, "exec"), mut_co.__dict__)
c = mut_co.controler(gousset())
chk("mutation « la fibre de droite lue à mi-hauteur de sa bande » : la pointe du gousset est perdue (W_z,droite à plus de 100 %), le contrôle ne tient plus",
    not c["tenu"] and c["polygone"]["lignes"][-1]["ecarts"]["Wel_z_droite"] > 1.0, c["polygone"]["lignes"][-1]["ecarts"])
chk("le moteur est rétabli après les mutations", controles() and SCO.controler(DOC_CHS)["tenu"] and SCO.controler(entailles(90, 4, 90))["tenu"]
    and SCO.controler(DOC_OUVERT)["tenu"] and not fausses([gousset()] + AFFLEURENT[:6] + SE_TOUCHENT + SANS_ARC))

# ================================================================================================ 5 · utilitaires de l'éditeur
print("\n=== 5 · Entraxe, médiatrice, symétrie rompue")
d = doc(plein(1, {"type": "tube", "d": 50, "t": 3}, pos=[-150, 0], repeter={"type": "lineaire", "n": 2, "pas": [300, 0]}),
        plein(3, {"type": "tube", "d": 40, "t": 3}, pos=[37, 99]))
chk("entraxe des deux tubes bas (copies d'une répétition linéaire) : 300 mm", pres(SD.entraxe(d, [1, 0], [1, 1]), 300.0, 1e-12))
d2 = SD.poser_sur_mediatrice(d, 3, [1, 0], [1, 1], 250)
cm = SD.cote_mediatrice(d2, 3, [1, 0], [1, 1])
r2 = SL.calculer(d2)
chk("le tube haut ACCROCHÉ sur la médiatrice à 250 mm de la ligne des centres : (0 ; 250), sans coordonnée calculée à la main ; même A et z_G que le cahier",
    d2["objets"][1]["pos"] == [0.0, 250.0] and abs(cm["decalage"]) < 1e-12 and pres(cm["hauteur"], 250.0, 1e-12)
    and abs(r2["A"] / 100 - 12.34646) < 5e-6 and abs(r2["zG"] - 70.61069) < 5e-6, (d2["objets"][1]["pos"], cm))
d3 = SD.regler_entraxe(d2, [1, 0], [1, 1], 400, fixe="milieu")
chk("régler l'entraxe à 400 mm, milieu fixe : le PAS de la répétition devient 400, l'original passe à −200 ; le tube haut reste sur la médiatrice",
    d3["objets"][0]["repeter"]["pas"] == [400.0, 0.0] and d3["objets"][0]["pos"] == [-200.0, 0.0] and abs(SD.cote_mediatrice(d3, 3, [1, 0], [1, 1])["decalage"]) < 1e-12)
d4 = SD.regler_entraxe(d2, [1, 0], 3, 100, fixe="a")
chk("régler l'entraxe de deux objets (a fixe) : b glisse sur la droite qui les joint jusqu'à 100 mm", pres(SD.entraxe(d4, [1, 0], 3), 100.0, 1e-9))
try:
    SD.regler_entraxe(d2, [1, 1], 3, 100, fixe="b")
    refus = False
except SD.ErreurDocument as ex:
    refus = "détacher" in str(ex)
chk("une copie ne se déplace pas seule : refus qui dit « la détacher d'abord »", refus)
d5 = SD.detacher(d2, 1)
d5 = SD.regler_entraxe(d5, 1, 3, SD.entraxe(d5, 1, 3) + 20, fixe="b")
r5 = SL.calculer(d5)
chk("symétrie ROMPUE : détacher la copie, éloigner le tube gauche de 20 mm — y_G quitte l'axe, I_yz apparaît, la torsion reste « pièces disjointes »",
    abs(r5["yG"]) > 1.0 and abs(r5["Iyz"]) > 1.0 and r5["torsion"]["cas"] == "pieces_disjointes", (r5["yG"], r5["Iyz"]))

# ================================================================================================ 6 · temps, chemin sans numpy
print("\n=== 6 · Temps de calcul (CPython) et chemin sans numpy")
temps = {}
for nom, dd in (("Plat percé", DOC_PLAT[89.0]), ("CHS entaillé", DOC_CHS), ("trois membrures", DOC_MEMB)):
    meilleur = math.inf
    for _ in range(3):
        t0 = time.perf_counter()
        SL.calculer(dd)
        meilleur = min(meilleur, time.perf_counter() - t0)
    temps[nom] = round(meilleur * 1000, 1)
chk(f"les trois cas du § 6, tableau par opération et torsion compris, en moins de 300 ms chacun (ms : {temps})", max(temps.values()) < 300.0, temps)
tc = {k: round(v[1] * 1000) for k, v in CTRL.items()}
chk(f"le contrôle indépendant (trois finesses de polygone et la forme fermée) en moins de 1 s par cas (ms : {tc})", max(tc.values()) < 1000, tc)
sonde = ("import sys\nclass R:\n    def find_spec(self, n, p=None, t=None):\n"
         "        if n.split('.')[0] in ('numpy','scipy','streamlit','matplotlib','reportlab','pandas'):\n"
         "            raise ImportError(n)\nsys.meta_path.insert(0, R())\n"
         f"sys.path.insert(0, {RACINE!r})\nfrom rdm import section_libre as SL, section_controle as SC\n"
         "d = {'version': 2, 'objets': [{'id': 1, 'forme': {'type': 'profil', 'nom': 'HEA 200'}}, {'id': 2, 'forme': {'type': 'tube', 'd': 1100, 't': 10.2}, 'pos': [2000, 0]},"
         " {'id': 3, 'role': 'trou', 'forme': {'type': 'entaille', 'hote': 2, 'angle': 90, 'largeur': 150}, 'cibles': [2]}]}\n"
         "r = SL.calculer(d)\nc = SC.controler(d, r, (64, 256))\n"
         "print(r['ok'], 'numpy' in sys.modules, len(r['operations']), r['torsion']['cas'], c['polygone']['converge'])")
rr_ = subprocess.run([sys.executable, "-c", sonde], capture_output=True, text=True)
chk("tableau, torsion et contrôle indépendant tournent SANS numpy ni scipy (sous-processus qui les refuse)",
    rr_.returncode == 0 and rr_.stdout.split()[:2] == ["True", "False"], (rr_.stdout, rr_.stderr[-400:]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
