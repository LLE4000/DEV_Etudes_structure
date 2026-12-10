# -*- coding: utf-8 -*-
"""Les PROPOSITIONS après la dernière opération (rdm/section_suggestions.py, spec § 6.4) : « la même, trois fois autour
du centre » pour une entaille ou un trou sur un tube ; « symétrique » pour une pièce posée d'un côté de l'axe z quand
la section est symétrique ; et RIEN quand rien n'est évident.

    /usr/bin/python3.12 tests/test_rdm_section_suggestions.py

Les ORACLES sont écrits ici : la proposition attendue de chaque cas (le centre du tube, n, le pas 360°/n), et le
résultat de son acceptation — le CHS 1 100 × 10,2 à trois entailles du cahier : A = (1 − 3θ/2π)·π(R² − r²). Chaque
règle importante a sa MUTATION.
"""
import copy
import math
import os
import sys

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mutation_source import muter  # noqa: E402
from rdm import section_libre as SL  # noqa: E402
from rdm import section_suggestions as SSG  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def doc(*objets):
    return {"version": 2, "objets": [copy.deepcopy(o) for o in objets]}


def sug(*objets):
    r, m = SL.calculer_modele(doc(*objets))
    return SSG.suggestions(m, r)


TUBE = {"id": 1, "forme": {"type": "tube", "d": 1100, "t": 10.2}}
ENT = {"id": 2, "role": "trou", "forme": {"type": "entaille", "hote": 1, "angle": 90, "largeur": 150}, "cibles": [1]}
HEA = {"id": 1, "forme": {"type": "profil", "nom": "HEA 200"}}

# ================================================================================================ 1 · polaire
print("=== 1 · Une entaille ou un trou sur un tube : « ×3 autour du centre »")
s = sug(TUBE, ENT)


def entaille_x3():
    x = sug(TUBE, ENT)
    return (len(x) == 1 and x[0]["type"] == "polaire" and x[0]["objet"] == 2 and x[0]["n"] == 3 and x[0]["pas"] == 120.0
            and x[0]["centre"] == [0.0, 0.0] and x[0]["centre_section"] == [0.0, 0.0] and x[0]["hote"] == 1 and x[0]["cle"] == "2:polaire")


chk("l'entaille posée sur le CHS : ×3, pas 120°, autour du centre du tube (le centre de la répétition, dans le repère du tube : [0, 0])",
    entaille_x3(), s)
acc = doc(TUBE, dict(ENT, repeter=s[0]["repeter"]))
R, r = 550.0, 539.8
chk("accepter (écrire « repeter » tel quel) donne le CHS du cahier : A = (1 − 3θ/2π)·π(R² − r²) = 303,744 cm²",
    abs(SL.calculer(acc)["A"] - (1 - 3 * (150 / R) / (2 * math.pi)) * math.pi * (R * R - r * r)) < 1e-9 * 30374.38)
s2 = sug(dict(TUBE, pos=[2000, 0], rot=30), ENT)
chk("le tube déplacé (2 000 ; 0) et tourné : le centre de la répétition reste [0, 0] (repère du tube), les fantômes tournent autour de (2 000 ; 0)",
    s2 and s2[0]["centre"] == [0.0, 0.0] and s2[0]["centre_section"] == [2000.0, 0.0] and s2[0]["pas_section"] == 120.0, s2)
s3 = sug(dict(TUBE, miroir=True), ENT)
chk("le tube retourné (miroir) : les fantômes tournent en sens inverse dans la section (pas_section −120°)", s3 and s3[0]["pas_section"] == -120.0, s3)
s4 = sug(TUBE, {"id": 2, "role": "trou", "forme": {"type": "rond", "d": 30}, "pos": [0, 545]})
chk("un trou rond dans la paroi : ×3 autour du centre du tube, centre écrit dans la section (0 ; 0)",
    s4 and s4[0]["type"] == "polaire" and s4[0]["centre"] == [0.0, 0.0] and s4[0]["hote"] == 1, s4)
s5 = sug({"id": 1, "forme": {"type": "tube", "d": 200, "t": 10}, "pos": [300, 100]}, {"id": 2, "role": "trou", "forme": {"type": "rond", "d": 10}, "pos": [395, 100]})
chk("un trou sur un tube posé ailleurs : le centre de la répétition est celui du tube, (300 ; 100)", s5 and s5[0]["centre"] == [300.0, 100.0], s5)
s6 = sug({"id": 5, "forme": {"type": "tube", "d": 200, "t": 10}, "pos": [3000, 0]},
         {"id": 6, "role": "trou", "forme": {"type": "entaille", "hote": 5, "angle": 0, "largeur": 20}, "cibles": [5],
          "repeter": {"type": "polaire", "n": 4, "centre": [0, 0], "pas": 90}}, TUBE, dict(ENT, id=7))
chk("n = le dernier n employé dans la section (4 ici), pas 90°", s6 and s6[0]["n"] == 4 and s6[0]["pas"] == 90.0, s6)
s7 = sug({"id": 1, "forme": {"type": "profil", "nom": "CHS 508x10"}}, dict(ENT, forme=dict(ENT["forme"], largeur=60)))
chk("une entaille sur un CHS du catalogue : ×3 aussi", s7 and s7[0]["type"] == "polaire" and s7[0]["hote"] == 1, s7)

# ================================================================================================ 2 · miroir
print("\n=== 2 · Une pièce posée d'un côté de l'axe z, la section symétrique : « symétrique »")


def miroir_hea():
    x = sug(HEA, {"id": 2, "forme": {"type": "plat", "b": 20, "h": 100}, "pos": [120, 0]})
    return (len(x) == 1 and x[0]["type"] == "miroir" and x[0]["axe"] == {"point": [0.0, 0.0], "angle": 90.0}
            and x[0]["repeter"] == {"type": "miroir", "axe": {"point": [0.0, 0.0], "angle": 90.0}} and x[0]["cle"] == "2:miroir")


chk("un plat posé à droite d'un HEA (symétrique) : « symétrique » autour de l'axe z", miroir_hea())
chk("le premier tube des membrures posé à (−150 ; 0), la section vide avant lui : « symétrique »",
    [x["type"] for x in sug({"id": 1, "forme": {"type": "tube", "d": 50, "t": 3}, "pos": [-150, 0]})] == ["miroir"])


def rien_upn():
    return sug({"id": 1, "forme": {"type": "profil", "nom": "UPN 200"}}, {"id": 2, "forme": {"type": "plat", "b": 20, "h": 100}, "pos": [120, 0]}) == []


chk("un plat à droite d'un UPN (pas symétrique par rapport à z) : RIEN", rien_upn())
chk("un plat à cheval sur l'axe z : RIEN (le retourner le recouvrirait)",
    sug(HEA, {"id": 2, "forme": {"type": "plat", "b": 220, "h": 12}, "pos": [5, 101]}) == [])
chk("une pièce posée SUR l'axe z : RIEN", sug(HEA, {"id": 2, "forme": {"type": "plat", "b": 220, "h": 12}, "pos": [0, 101]}) == [])
chk("symetrique() : le HEA, la paire de tubes, le CHS à trois entailles (autour de son axe) oui ; l'UPN non",
    all(SSG.symetrique(SL.calculer_modele(doc(*o))[1]) for o in ((HEA,), ({"id": 1, "forme": {"type": "tube", "d": 50, "t": 3}, "pos": [-150, 0],
                                                                          "repeter": {"type": "miroir", "axe": {"point": [0, 0], "angle": 90}}},),
                                                                (TUBE, dict(ENT, repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}))))
    and not SSG.symetrique(SL.calculer_modele(doc({"id": 1, "forme": {"type": "profil", "nom": "UPN 200"}}))[1]))

# ================================================================================================ 3 · rien
print("\n=== 3 · Rien quand rien n'est évident")
chk("une section vide, une coupe, un objet déjà répété, une pièce liée : RIEN",
    sug() == [] and sug(HEA, {"id": 2, "role": "coupe", "forme": {"type": "demi_plan", "point": [0, 0], "angle": 0, "enleve": "gauche"}}) == []
    and sug(TUBE, dict(ENT, repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120})) == []
    and sug({"id": 1, "forme": {"type": "rond", "d": 10}, "pos": [-50, 0]}, {"id": 3, "forme": {"type": "rond", "d": 10}, "pos": [50, 0]},
            {"id": 2, "forme": {"type": "rond", "d": 10}, "pos": [80, 9], "lien": {"type": "mediatrice", "a": 1, "b": 3, "hauteur": 50}}) == [])


def rien_centre():
    return sug({"id": 1, "forme": {"type": "tube", "d": 100, "t": 10}}, {"id": 2, "role": "trou", "forme": {"type": "rond", "d": 30}}) == []


chk("un trou AU CENTRE de son tube : RIEN (le répéter le superposerait)", rien_centre())
chk("un trou dans un plat (aucun tube) : RIEN", sug({"id": 1, "forme": {"type": "plat", "b": 200, "h": 20}},
                                                    {"id": 2, "role": "trou", "forme": {"type": "rond", "d": 10}, "pos": [50, 0]}) == [])
chk("une entaille sans tube hôte : RIEN", sug({"id": 1, "forme": {"type": "plat", "b": 200, "h": 20}}, dict(ENT, cibles=None)) == [])
chk("aucun texte dans une proposition (R3) : des clés, des nombres, des références",
    all(isinstance(v, (int, float, list, dict, type(None))) or k in ("type", "cle") for x in s + s4 for k, v in x.items()))

# ================================================================================================ 4 · mutations
print("\n=== 4 · Mutations : chaque règle importante fait rougir un contrôle")
with muter(SSG, "_miroir", "    if inst[\"rang\"] > 0 and not symetrique(modele, inst[\"rang\"] - 1):\n        return []\n", ""):
    vu = not rien_upn()
chk("mutation « la symétrie de la section n'est pas jugée » : un UPN reçoit une fausse proposition, le contrôle rougit", vu)
with muter(SSG, "symetrique", "            q = (2.0 * axe_y - p[0], p[1])", "            q = (p[0], p[1])"):
    vu = not rien_upn()
chk("mutation « le point d'essai n'est pas retourné » : toute section paraît symétrique, le contrôle rougit", vu)
with muter(SSG, "_polaire", "            if tol < d < R:", "            if d < R:"):
    vu = not rien_centre()
chk("mutation « un trou au centre de son tube est proposé » : le contrôle rougit", vu)
with muter(SSG, "_polaire", "        centre, centre_section = [0.0, 0.0], base.point((0.0, 0.0))", "        centre = centre_section = base.point((0.0, 0.0))"):
    vu = not (s2 == sug(dict(TUBE, pos=[2000, 0], rot=30), ENT))
chk("mutation « le centre d'une entaille écrit dans la section au lieu du repère du tube » : le tube déplacé rougit", vu)
with muter(SSG, "_dernier_n", "    return N_DEFAUT", "    return 4"):
    vu = not entaille_x3()
chk("mutation « n par défaut faux » : la proposition ×3 rougit", vu)
chk("le moteur est rétabli après les mutations", entaille_x3() and miroir_hea() and rien_upn() and rien_centre())

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
