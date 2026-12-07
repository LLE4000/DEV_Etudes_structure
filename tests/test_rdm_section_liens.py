# -*- coding: utf-8 -*-
"""Le LIEN « médiatrice » du document v2 (rdm/section_liens.py, résolu par rdm/section_document.lire) : les trois
membrures du cahier (§ 2, § 6) — un CHS 40 × 3 à 250 mm au-dessus de la ligne des centres de deux CHS 50 × 3 à 300 mm
d'entraxe —, posé sans calculer ses coordonnées, qui SUIT quand un tube bas bouge, que « Détacher » ne casse pas, et
dont on ROMPT la symétrie par un décalage. Et ce qui arrive quand une référence disparaît.

    /usr/bin/python3.12 tests/test_rdm_section_liens.py

Les ORACLES sont écrits ici, sans le moteur : trois anneaux en formes fermées (A = π(R² − r²), I = π(R⁴ − r⁴)/4),
Huygens-Steiner, axes principaux par la formule du cercle de Mohr, fibres extrêmes au bord des anneaux. Chaque règle
importante a sa MUTATION (une phrase du code changée le temps d'un contrôle) qui doit faire rougir un contrôle.
"""
import copy
import math
import os
import sys

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mutation_source import muter  # noqa: E402
from rdm import section_document as SD  # noqa: E402
from rdm import section_exemples as EX  # noqa: E402
from rdm import section_libre as SL  # noqa: E402
from rdm import section_liens as SLI  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def pres(a, b, rel=1e-9, absolu=1e-9):
    return a is not None and b is not None and abs(a - b) <= max(rel * max(abs(a), abs(b)), absolu)


def ob(d, i):
    return next(o for o in d["objets"] if o["id"] == i)


# ------------------------------------------------------------------ oracle : des anneaux
def anneaux(liste):
    """Les caractéristiques d'anneaux disjoints [(D, t, y, z)] : A, yG, zG, Iy, Iz, Iyz, I1, I2, α (°), W haut, bas,
    droite, gauche — tout à la main."""
    a = [(math.pi * ((D / 2) ** 2 - (D / 2 - t) ** 2), math.pi * ((D / 2) ** 4 - (D / 2 - t) ** 4) / 4, D / 2, y, z) for D, t, y, z in liste]
    A = sum(x[0] for x in a)
    yG = sum(x[0] * x[3] for x in a) / A
    zG = sum(x[0] * x[4] for x in a) / A
    Iy = sum(I + Ai * (z - zG) ** 2 for Ai, I, R, y, z in a)
    Iz = sum(I + Ai * (y - yG) ** 2 for Ai, I, R, y, z in a)
    Iyz = sum(Ai * (y - yG) * (z - zG) for Ai, I, R, y, z in a)
    m, rr = (Iy + Iz) / 2, math.hypot((Iy - Iz) / 2, Iyz)
    alpha = 0.5 * math.degrees(math.atan2(-2 * Iyz, Iy - Iz))
    return {"A": A, "yG": yG, "zG": zG, "Iy": Iy, "Iz": Iz, "Iyz": Iyz, "I1": m + rr, "I2": m - rr, "alpha": alpha,
            "haut": Iy / (max(z + R for _, _, R, _, z in a) - zG), "bas": Iy / (zG - min(z - R for _, _, R, _, z in a)),
            "droite": Iz / (max(y + R for _, _, R, y, _ in a) - yG), "gauche": Iz / (yG - min(y - R for _, _, R, y, _ in a))}


def conforme(r, o, cles=("A", "yG", "zG", "Iy", "Iz", "Iyz"), rel=1e-9):
    ref = max(abs(o["Iy"]), abs(o["Iz"]))
    for k in cles:
        if k in ("yG", "zG"):
            if abs(r[k] - o[k]) > 1e-9:
                return False
        elif k == "Iyz":
            if abs(r[k] - o[k]) > rel * ref:
                return False
        elif not pres(r[k], o[k], rel):
            return False
    return True


TUBE50, TUBE40 = {"type": "tube", "d": 50, "t": 3}, {"type": "tube", "d": 40, "t": 3}
LIEN = {"type": "mediatrice", "a": [1, 0], "b": [1, 1], "hauteur": 250, "decalage": 0}
DOC = {"version": 2, "objets": [{"id": 1, "forme": TUBE50, "pos": [-150, 0], "repeter": {"type": "miroir", "axe": {"point": [0, 0], "angle": 90}}},
                                {"id": 2, "forme": TUBE40, "pos": [37, 99], "lien": LIEN}]}        # pos périmé : le lien décide
O3 = anneaux([(50, 3, -150, 0), (50, 3, 150, 0), (40, 3, 0, 250)])

# ================================================================================================ 1 · résolution
print("=== 1 · Le lien posé, sans coordonnée calculée à la main")
chk("oracle : les trois anneaux redonnent le cahier (12,34646 cm² ; z_G 70,61069 mm ; Iy 1 594,47064 ; Iz 2 023,90957 cm⁴)",
    abs(O3["A"] / 100 - 12.34646) < 5e-6 and abs(O3["zG"] - 70.61069) < 5e-6 and abs(O3["Iy"] / 1e4 - 1594.47064) < 5e-5
    and abs(O3["Iz"] / 1e4 - 2023.90957) < 5e-5, O3)
lu, sig = SD.lire(DOC)


def resolu():
    lu_, _ = SD.lire(DOC)
    return ob(lu_, 2)["pos"] == [0.0, 250.0] and conforme(SL.calculer(DOC), O3)


chk("le tube haut est À LA PLACE de son lien : (0 ; 250), quel que soit le pos écrit (37 ; 99) ; le calcul est celui des trois anneaux",
    resolu(), (ob(lu, 2)["pos"], sig))
sans_lien = copy.deepcopy(DOC)
ob(sans_lien, 2).pop("lien")
pose = ob(SD.poser_sur_mediatrice(sans_lien, 2, [1, 0], [1, 1], 250.0, 0.0), 2)["pos"]
chk("R2 : pos = poser_sur_mediatrice(…) à 10⁻⁹ près — la projection du lien est la règle de RS6, une seule source",
    all(abs(a - b) <= 1e-9 for a, b in zip(ob(lu, 2)["pos"], pose)), (ob(lu, 2)["pos"], pose))
r0 = SL.calculer(DOC)
li = r0["liens"][0] if r0.get("liens") else {}
chk("le résultat nomme le lien résolu : entraxe 300, milieu (0 ; 0), pied (0 ; 0), centre (0 ; 250), hauteur 250, décalage 0",
    pres(li.get("entraxe"), 300.0) and all(abs(x) < 1e-9 for x in li.get("milieu", [1]) + li.get("pied", [1]))
    and pres(li["centre"][1], 250.0) and abs(li["centre"][0]) < 1e-9 and li["hauteur"] == 250.0 and li["decalage"] == 0.0, li)
chk("le lien est normalisé dans le document lu (références [objet, copie], nombres) et aucun signalement",
    ob(lu, 2)["lien"] == {"type": "mediatrice", "a": [1, 0], "b": [1, 1], "hauteur": 250.0, "decalage": 0.0} and not sig, (ob(lu, 2), sig))
ex = SL.calculer(EX.exemple("trois_membrures"))
chk("l'exemple « trois membrures » (rdm/section_exemples.py) est ce document : mêmes caractéristiques, aucun signalement",
    conforme(ex, O3) and not ex["signalements"], ex["signalements"])

# ================================================================================================ 2 · suivre
print("\n=== 2 · Déplacer un tube bas déplace le haut")
monte = copy.deepcopy(DOC)
ob(monte, 1)["pos"] = [-150, 40]
r1 = SL.calculer(monte)
chk("la paire du bas monte de 40 mm : le tube haut suit, toujours à 250 au-dessus de leurs centres (0 ; 290)",
    ob(SD.lire(monte)[0], 2)["pos"] == [0.0, 290.0] and conforme(r1, anneaux([(50, 3, -150, 40), (50, 3, 150, 40), (40, 3, 0, 290)])))
d_det = SD.detacher(DOC, 1)
d160 = SD.regler_entraxe(d_det, 1, 3, 310.0, fixe="a")
o160 = anneaux([(50, 3, -150, 0), (50, 3, 160, 0), (40, 3, 5, 250)])
r160 = SL.calculer(d160)


def suit():
    return ob(SD.lire(d160)[0], 2)["pos"] == [5.0, 250.0] and conforme(SL.calculer(d160), o160)


chk("tube droit détaché puis porté à y = 160 : le tube haut reste sur la médiatrice, il passe à y = 5 ; G (5,00 ; 70,61)",
    suit() and abs(r160["yG"] - 5.0) < 1e-9 and abs(r160["zG"] - 70.61069) < 5e-6, (ob(SD.lire(d160)[0], 2)["pos"], r160["yG"]))
chk("… et W droite = W gauche = 119,95 cm³ (oracle des anneaux, fibres au bord des tubes bas)",
    pres(r160["fibres"]["droite"]["W"], o160["droite"]) and pres(r160["fibres"]["gauche"]["W"], o160["gauche"])
    and abs(o160["droite"] / 1e3 - 119.95) < 5e-3, (r160["fibres"]["droite"]["W"], o160["droite"]))
chk("le document rendu par l'opération porte déjà la place du tube haut (pos écrit (5 ; 250)) : il ne dépend pas d'un recalcul",
    ob(d160, 2)["pos"] == [5.0, 250.0], ob(d160, 2))

# ================================================================================================ 3 · détacher
print("\n=== 3 · Détacher")


def detache_garde():
    d = SD.detacher(DOC, 1)
    li_ = ob(d, 2).get("lien") or {}
    r = SL.calculer(d)
    return li_.get("a") == [1, 0] and li_.get("b") == [3, 0] and conforme(r, O3) and not r["signalements"]


chk("détacher la paire : la copie devient l'objet 3, le lien vise [1, 0] et [3, 0] (renommé), la géométrie ne bouge pas",
    detache_garde(), (ob(SD.detacher(DOC, 1), 2), SL.calculer(SD.detacher(DOC, 1))["signalements"]))
dd = SD.detacher(DOC, 1)
chk("la copie détachée ne prend pas le lien de l'original (elle reste à sa place)", "lien" not in ob(dd, 3), ob(dd, 3))
libre = SD.appliquer_liens(copy.deepcopy(DOC))
ob(libre, 2).pop("lien")
chk("« Détacher » le tube haut (retirer son lien d'un document tenu) : il garde sa place (0 ; 250), le calcul ne change pas",
    ob(libre, 2)["pos"] == [0.0, 250.0] and conforme(SL.calculer(libre), O3), ob(libre, 2))

# ================================================================================================ 4 · rompre la symétrie
print("\n=== 4 · Rompre la symétrie : un décalage non nul (le lien reste)")
d25 = copy.deepcopy(d160)
ob(d25, 2)["lien"]["decalage"] = 25.0
o25 = anneaux([(50, 3, -150, 0), (50, 3, 160, 0), (40, 3, 30, 250)])
r25 = SL.calculer(d25)


def rompu():
    r = SL.calculer(d25)
    return ob(SD.lire(d25)[0], 2)["pos"] == [30.0, 250.0] and conforme(r, o25, ("A", "yG", "zG", "Iy", "Iz", "Iyz", "I1", "I2"))


chk("décalage 25 après 160 : le tube haut à (30 ; 250) ; A, G, Iy, Iz, Iyz, I1, I2 des trois anneaux", rompu(),
    (ob(SD.lire(d25)[0], 2)["pos"], r25["yG"], r25["Iyz"]))
chk("… les chiffres du parcours P8 : G (12,06 ; 70,61), Iz 2 174,65, Iyz 156,39, I1 2 214,12, I2 1 555,00 cm⁴, α −75,84°",
    abs(r25["yG"] - 12.06) < 5e-3 and abs(r25["Iz"] / 1e4 - 2174.65) < 5e-3 and abs(r25["Iyz"] / 1e4 - 156.39) < 5e-3
    and abs(r25["I1"] / 1e4 - 2214.12) < 5e-3 and abs(r25["I2"] / 1e4 - 1555.00) < 5e-3 and abs(r25["alpha_deg"] - o25["alpha"]) < 1e-9
    and abs(o25["alpha"] + 75.84) < 5e-3, (r25["yG"], r25["Iz"] / 1e4, r25["Iyz"] / 1e4, r25["alpha_deg"]))
chk("… W droite 125,75 et W gauche 116,25 cm³ (oracle), et le lien est GARDÉ (le tube haut suit toujours)",
    pres(r25["fibres"]["droite"]["W"], o25["droite"]) and pres(r25["fibres"]["gauche"]["W"], o25["gauche"])
    and abs(o25["droite"] / 1e3 - 125.75) < 5e-3 and abs(o25["gauche"] / 1e3 - 116.25) < 5e-3 and ob(SD.lire(d25)[0], 2).get("lien"))
encore = SD.regler_entraxe(d25, 1, 3, 330.0, fixe="b")
chk("le décalage se garde quand un tube bas bouge encore : le tube gauche à −170, le haut à (−5 + 25 ; 250) = (20 ; 250)",
    ob(SD.lire(encore)[0], 2)["pos"] == [20.0, 250.0], ob(SD.lire(encore)[0], 2)["pos"])
d_sym = copy.deepcopy(DOC)
ob(d_sym, 2)["lien"]["decalage"] = 25.0
chk("décalage 25 sur la paire symétrique (sans détacher) : le tube haut à (25 ; 250)", ob(SD.lire(d_sym)[0], 2)["pos"] == [25.0, 250.0])

# ================================================================================================ 5 · déplacer la pièce liée
print("\n=== 5 · Déplacer, tourner, poser la pièce liée : son lien est réglé sur sa nouvelle place")


def tourne_garde():
    d = SD.tourner_autour(DOC, 2, [0, 0], 10.0)
    p = ob(SD.lire(d)[0], 2)["pos"]
    li_ = ob(d, 2)["lien"]
    c, s_ = math.cos(math.radians(10)), math.sin(math.radians(10))
    return (abs(p[0] + 250 * s_) < 1e-9 and abs(p[1] - 250 * c) < 1e-9 and abs(li_["hauteur"] - 250 * c) < 1e-9
            and abs(li_["decalage"] + 250 * s_) < 1e-9)


chk("tourner le tube haut de 10° autour de O : il reste où on l'a mis (−43,41 ; 246,20), son lien vaut hauteur 246,20, décalage −43,41",
    tourne_garde(), ob(SD.tourner_autour(DOC, 2, [0, 0], 10.0), 2))
dp = SD.poser_sur_mediatrice(DOC, 2, [1, 0], [1, 1], 300.0, 10.0)
chk("poser_sur_mediatrice avec un décalage : (10 ; 300), et le lien de la pièce prend ces valeurs",
    ob(SD.lire(dp)[0], 2)["pos"] == [10.0, 300.0] and ob(dp, 2)["lien"]["hauteur"] == 300.0 and ob(dp, 2)["lien"]["decalage"] == 10.0, ob(dp, 2))

# ================================================================================================ 6 · liens rompus, indéfinis
print("\n=== 6 · Une référence qui disparaît : le lien est retiré, et c'est dit")


def rompu_garde_place():
    d = SD.regler_entraxe(SD.detacher(DOC, 1), 1, 3, 310.0, fixe="a")          # refait ici : la mutation doit le voir
    d["objets"] = [o for o in d["objets"] if o["id"] != 3]
    lu_, s_ = SD.lire(d)
    return ("lien" not in ob(lu_, 2) and ob(lu_, 2)["pos"] == [5.0, 250.0]
            and [(x["code"], x["raison"], x["references"], x["objet"]) for x in s_] == [("lien_rompu", "reference_absente", [[3, 0]], 2)])


chk("tube droit supprimé : signalement « lien_rompu » (raison reference_absente, [3, 0]) ; le tube haut GARDE sa dernière place (5 ; 250)",
    rompu_garde_place())
d_nrep = copy.deepcopy(DOC)
ob(d_nrep, 1).pop("repeter")
_, s_nrep = SD.lire(d_nrep)
chk("la copie [1, 1] disparaît (répétition retirée) : lien_rompu, référence [1, 1]",
    [(x["code"], x["references"]) for x in s_nrep] == [("lien_rompu", [[1, 1]])], s_nrep)
r_rompu = SL.calculer(d_nrep)
chk("le signalement arrive dans le résultat du calcul, niveau « attention » (la note reste possible)",
    any(x["code"] == "lien_rompu" and x["niveau"] == "attention" for x in r_rompu["signalements"]) and r_rompu["note_possible"], r_rompu["signalements"])
d_ill = copy.deepcopy(DOC)
ob(d_ill, 2)["lien"] = {"type": "mediatrice", "a": "gauche", "b": [1, 1], "hauteur": 250}
d_cyc = {"version": 2, "objets": [{"id": 1, "forme": {"type": "rond", "d": 10}, "lien": {"type": "mediatrice", "a": 2, "b": 3, "hauteur": 5}},
                                  {"id": 2, "forme": {"type": "rond", "d": 10}, "pos": [-50, 0], "lien": {"type": "mediatrice", "a": 1, "b": 3, "hauteur": 5}},
                                  {"id": 3, "forme": {"type": "rond", "d": 10}, "pos": [50, 0]}]}
d_ent = {"version": 2, "objets": [{"id": 1, "forme": {"type": "tube", "d": 100, "t": 5}}, {"id": 4, "forme": {"type": "rond", "d": 5}, "pos": [200, 0]},
                                  {"id": 2, "role": "trou", "forme": {"type": "entaille", "hote": 1, "angle": 90, "largeur": 10}, "cibles": [1],
                                   "lien": {"type": "mediatrice", "a": 1, "b": 4, "hauteur": 5}}]}
chk("un lien illisible, un lien circulaire, un lien posé sur une entaille : lien_rompu, raisons illisible, circulaire (×2), entaille",
    [x["raison"] for x in SD.lire(d_ill)[1]] == ["illisible"] and [x["raison"] for x in SD.lire(d_cyc)[1]] == ["circulaire", "circulaire"]
    and [x["raison"] for x in SD.lire(d_ent)[1]] == ["entaille"], (SD.lire(d_ill)[1], SD.lire(d_cyc)[1], SD.lire(d_ent)[1]))
d_conf = {"version": 2, "objets": [{"id": 1, "forme": {"type": "rond", "d": 10}}, {"id": 3, "forme": {"type": "rond", "d": 10}},
                                   {"id": 2, "forme": {"type": "rond", "d": 10}, "pos": [7, 7], "lien": {"type": "mediatrice", "a": 1, "b": 3, "hauteur": 5}}]}
lu_c, s_c = SD.lire(d_conf)
chk("deux centres confondus : « lien_indefini », le lien est GARDÉ et la pièce ne bouge pas (elle suivra quand ils se sépareront)",
    [x["code"] for x in s_c] == ["lien_indefini"] and ob(lu_c, 2)["pos"] == [7.0, 7.0] and ob(lu_c, 2).get("lien"), (s_c, ob(lu_c, 2)))
chk("le moteur ne compose aucun texte de signalement de lien (R3) : message vide, raison et références nommées",
    all(x["message"] is None and x["raison"] and isinstance(x["references"], list) for x in SD.lire(d_ill)[1] + s_c + s_nrep))

# ================================================================================================ 7 · mutations
print("\n=== 7 · Mutations : chaque règle importante fait rougir un contrôle")
with muter(SLI, "resoudre", "    objets = doc[\"objets\"]\n", "    objets = doc[\"objets\"]\n    return []\n"):
    vu = not resolu()
chk("mutation « le lien n'est pas résolu à la lecture » : le tube haut reste au pos périmé, le contrôle rougit", vu)
with muter(SLI, "renommer_copies", "                li[cle] = [nouveaux[r[1] - 1], 0]", "                pass"):
    vu = not detache_garde()
chk("mutation « détacher ne renomme pas les références » : le lien vise une copie disparue, le contrôle rougit", vu)
with muter(SLI, "recaler", "    objet_brut[\"lien\"] = dict(", "    return\n    objet_brut[\"lien\"] = dict("):
    vu = not tourne_garde()
chk("mutation « déplacer une pièce liée ne règle pas son lien » : elle revient sur la médiatrice, le contrôle rougit", vu)
with muter(SD, "appliquer_liens", "        if x.get(\"lien\"):\n            o[\"pos\"] = list(x[\"pos\"])", "        if False:\n            pass"):
    vu = not rompu_garde_place()
chk("mutation « les opérations n'écrivent pas la place des pièces liées » : la référence supprimée, le tube haut saute au pos périmé", vu)
with muter(SD, "poser_sur_mediatrice", "hauteur * n[0] + decalage * u[0]", "hauteur * n[0]"):
    vu = not rompu()
chk("mutation « le décalage est oublié » : la symétrie ne se rompt plus, le contrôle rougit", vu)
chk("le moteur est rétabli après les mutations", resolu() and detache_garde() and tourne_garde() and rompu_garde_place() and rompu() and suit())

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
