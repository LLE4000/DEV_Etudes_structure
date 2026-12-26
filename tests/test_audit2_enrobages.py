# -*- coding: utf-8 -*-
"""L'audit du 23/12/2026, béton armé, les ENROBAGES (bibliothèque, panneau d'une poutre, ancien module) : pour chaque constat,
l'état qui était faux, ses bornes et une relation générale balayée. Les valeurs attendues sont calculées ICI, à la main, sans
rien reprendre des moteurs ; chaque contrôle rougit quand on retire sa correction (essayé dans une copie détachée).

BETO-08, BETO-10 et SECT-07 · bibliothèque, Enrobages : c_nom se mesure au nu de l'armature la plus proche du parement
  (étrier, nappe extérieure), et chaque armature demande au moins son Ø, compté depuis SON nu — l'extérieure :
  c ≥ max(Ø_ext ; c_min,dur ; 10) + Δc_dev ; la barre derrière elle : c + Ø_ext ≥ Ø + Δc_dev. En C25/30, Δc_dev 10 :
    poutre XC1 (S4 : 15), Ø25, étrier 8 : max(8 ; 15 ; 10 ; 25 − 8 = 17) + 10 = 27 mm (avant : 25 + 10 = 35) ;
    poteau XC1, Ø32, étrier 10 : 22 + 10 = 32 (42) ; poutre XC3 (S4 : 25), Ø32, étrier 10 : 25 + 10 = 35 (42) ;
    dalle XC1 (S3 : 10), Ø10, nappe 16 : 16 + 10 = 26 (20) ; Ø12, nappe 20 : 30 (22) ;
    voile XC1 (S4 : 15), Ø12, nappe 16 : 26 (25) ; Ø16, nappe 20 : 30 (26) ; poutre X0 (10), Ø10, étrier 12 : 22 (20).

BETO-09 · le panneau « Bibliothèque » d'une poutre écrit UN enrobage pour toutes ses sections. Feu, poutre sur appuis
  simples de b = 300 mm (tableau 5.5) : R 120, a = 55, barres d'angle a_sd = 55 + 10 = 65 ; R 90, a = 40, a_sd = 50.
  c = a_sd − Ø/2 − Ø_étrier pour le premier lit inférieur de CHAQUE section :
    A 2Ø25 / étrier 12, B 2Ø12 / étrier 8, R 120 : A 65 − 12,5 − 12 = 40,5 ; B 65 − 6 − 8 = 51 → 51 mm (avant : 40,5, le lit de
    B à 40,5 + 8 + 6 = 54,5 mm du parement pour 65) ;
    A 2Ø20, B 2Ø12, étriers 8, R 90 : 50 − 6 − 8 = 36 (32) ; une section, Ø12 en bas et Ø25 en haut, étrier 8, R 90 : 36 (35).

SECT-09 · dalle dont les DEUX nappes portent : a est à l'axe du lit inférieur, la nappe extérieure ; c = a − Ø_ext/2 :
    plancher-dalle h 250, REI 120 (a = 35), Ø12 et 12 : 35 − 6 = 29 mm (avant : 22, le lit inférieur à 28 mm) ;
    plancher-dalle h 300, REI 180 (45), 16 et 16 : 37 (26) ; deux directions, l_y/l_x de 1,5 à 2, h 200, REI 180 (40),
    10 et 10 : 35 (25) ; l_y/l_x ≤ 1,5, h 220, REI 240 (40), 12 et 12 : 34 (22) ; continue, h 200, REI 180 (30), 10 et 10 : 25 (20).

R-beton-01 (relecture du 24/12/2026) · regarder un autre type d'élément, puis revenir : chacun retrouve LES SIENS. La poutre du
  constat BETO-09 (A 2Ø25 / étrier 12, B 2Ø12 / étrier 8, b 300, R 120) reste à 51 mm (avant : 47 après « Dalle », 43 avec un Ø 20
  tapé pour elle, 36 avec un côté de 500 tapé pour un poteau) ; ce qui était tapé pour la poutre reste : étrier 6, 65 − 6 − 6 = 53
  (47) ; largeur 200 (a = 65, a_sd = 75), 75 − 6 − 8 = 61 (47) ; son béton aussi : C25/30, XC1, sans feu, 15 + 10 = 25 (20, le C50/60
  tapé pour un voile). Sur la page, sans note : poutre b 200, Ø12, étrier 12, R 120 : 75 − 6 − 12 = 57 (51) ; plancher-dalle, 12 et
  12, REI 120 : 35 − 6 = 29 (22) ; voile à deux faces exposées, REI 180 (270/55), Ø20 : 55 − 10 = 45 (40) ; poteau de 450, R 90
  (450/40), Ø20, étrier 8 : 40 − 10 − 8 = 22 (35, relu à 300). De même dans un élément : poteau 350, Ø20, étrier 8, R 120, formule
  (5.7), μ_fi 0,5, l_0,fi 5 m : 30 + (120 − 41,5 − 0 − 31,5)/1,6 = 59,4 → 60, 60 − 10 − 8 = 42 mm après un détour par le tableau
  (30 : l_0,fi relue à 3 m, a = 48) ; le voile, décoché « porteur » puis recoché : 45 (40, une seule face).

R-beton-02 · le granulat réglé dans la poutre (d_g > 32 mm : c_min,b + 5 mm, tableau 4.2) arrive à la bibliothèque : d_g 40, 2Ø25 /
  étrier 8, XC1 : max(8 ; 25 − 8) + 5 + 10 = 32 mm (avant : 27, refusés par la poutre). De même son γ_s, dans la rubrique « Aciers » :
  1,5, f_yd = 500/1,5 = 333,3 MPa (avant : 1,15, 434,8).

R-beton-03 · la fiche mise dans la note écrit le calcul de c_min,b (« max(8 ; 25 − 8) = 17 mm »), de c_nom,feu (« 65 − 6 − 8 = 51 mm »)
  et des termes de la formule (5.7) : le test relit chaque calcul écrit et le refait.

    /usr/bin/python3.12 tests/test_audit2_enrobages.py
"""
import collections
import html
import json
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import commun as C  # noqa: E402
from api_web import poutre as PO  # noqa: E402
from api_web import routeur as RT  # noqa: E402
from beton.bibliotheque import enrobage as BE  # noqa: E402
from beton.enrobage import moteur as ME  # noqa: E402
from beton.poutre import moteur as MB  # noqa: E402

OK, KO = [], []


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
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment)))


# ====================================================================== BETO-08, BETO-10, SECT-07
print("\n=== BETO-08, BETO-10, SECT-07 · bibliothèque, Enrobages : l'adhérence au nu de l'armature la plus extérieure ===")
# c_min,dur (mm) du tableau 4.4N en C25/30, sous les seuils du tableau 4.3N : (S4 : poutre, poteau, voile ; S3 : dalle)
C_DUR = {"X0": (10, 10), "XC1": (15, 10), "XC3": (25, 20), "XC4": (30, 25), "XD1": (35, 30)}
A_ETRIER = ("poutre", "poteau")


def req(**q):
    """Une requête de l'écran, par le routeur ; le refus est une erreur."""
    r = json.loads(RT.traiter(json.dumps(q)))
    assert r.get("ok"), r.get("erreur")
    return r


def bib(**params):
    """La rubrique « Enrobages » (onglet Calcul) de la page, en C25/30 et XC1 sauf mention : la réponse de l'écran."""
    return req(action="consulter", bibliotheque="beton", rubrique="enrobages", params={"onglet": "calcul", "classe": "C25/30", "exposition": "XC1", **params})


def terme(r, symbole):
    """(valeur, règle) d'une ligne de la fiche (ce que la note reçoit)."""
    return next((x["valeur"], x["regle"]) for x in r["fiche"]["lignes"] if x["symbole"] == symbole)


def enrobage_a_la_main(element, phi, ext, expo, dg=20, dev=10):
    """Le plus petit c entier (mm, au nu de l'armature extérieure) qui laisse à CHAQUE armature son enrobage, compté depuis
    son propre nu : cherché millimètre par millimètre."""
    maj, c_dur = (5 if dg > 32 else 0), C_DUR[expo][element == "dalle"]
    return next(c for c in range(200) if c >= max(c_dur, 10) + dev and c + ext >= phi + maj + dev and (not ext or c >= ext + maj + dev))


ATTENDUS8 = (("poutre", 25, 8, "XC1", 27), ("poteau", 32, 10, "XC1", 32), ("poutre", 32, 10, "XC3", 35), ("dalle", 10, 16, "XC1", 26), ("dalle", 12, 20, "XC1", 30),
             ("voile", 12, 16, "XC1", 26), ("voile", 16, 20, "XC1", 30), ("poutre", 10, 12, "X0", 22), ("dalle", 10, 0, "XC1", 20), ("voile", 20, 0, "XC1", 30))
obtenus8 = [bib(element=el, phi=phi, exposition=expo, **{"phi_etrier" if el in A_ETRIER else "phi_ext": ext})["fiche"]["valeur"] for el, phi, ext, expo, _ in ATTENDUS8]
chk("BETO-08/10 · l'écran, états des constats : poutre Ø25 / étrier 8, 27 mm (avant 35) ; poteau Ø32 / 10, 32 (42) ; dalle Ø10 et nappe 16, 26 (20) ; "
    "voile Ø16 et nappe 20, 30 (26) ; poutre X0 Ø10 / étrier 12, 22 (20) ; sans nappe extérieure, rien ne change (20 et 30)",
    obtenus8 == [a[4] for a in ATTENDUS8], obtenus8)
voile7 = bib(element="voile", e=200, phi=10, phi_ext=16, classe="C30/37")
chk("SECT-07 · voile C30/37, XC1, Ø10 et nappe extérieure Ø16 : 26 mm (avant 20) ; la feuille de calcul écrit « max(Ø_ext ; Ø − Ø_ext) = max(16 ; 10 − 16) », "
    "et la règle nomme l'armature la plus extérieure",
    lambda: voile7["fiche"]["valeur"] == 26 and terme(voile7, "c_min,b")[0] == 16 and "la plus extérieure" in terme(voile7, "c_min,b")[1]
    and "max(Øext ; Ø − Øext)= max(16 ; 10 − 16)" in net(voile7["tableau"]).replace("\xa0", " "))
faux8, n8 = [], 0
for el in ("poutre", "poteau", "dalle", "voile"):
    for phi in (8, 10, 12, 14, 16, 20, 25, 32, 40):
        for ext in (0, 6, 8, 10, 12, 16, 20):
            for expo in C_DUR:
                for dg, dev in ((20, 10), (40, 10), (20, 5)):
                    if not ext and el in A_ETRIER:
                        continue
                    n8 += 1
                    c = BE.calculer({"element": el, "phi": phi, "phi_etrier" if el in A_ETRIER else "phi_ext": ext, "exposition": expo, "classe": "C25/30", "dg": dg, "delta_dev": dev})["c_nom"]
                    if c != enrobage_a_la_main(el, phi, ext, expo, dg, dev):
                        faux8.append((el, phi, ext, expo, dg, dev, c, enrobage_a_la_main(el, phi, ext, expo, dg, dev)))
chk(f"BETO-08/10 · {n8} situations (quatre éléments, Ø 8 à 40, étrier ou nappe 0 à 20, cinq expositions, granulat 20 et 40) : c_nom est le plus petit "
    "enrobage qui laisse à chaque armature le sien, cherché mm par mm (avant : trop sévère ou trop faible)", not faux8 and n8 > 3000, faux8[:4])


def enrobages_poutre(phi, etr, mm):
    """Les deux contrôles d'enrobage du module Poutres (« enrobage », « enrobage_etrier ») pour 3 Ø phi en bas, 2 Ø phi en haut."""
    p = PO.EN.nouvelle_poutre()
    p.update(b=60.0, h=80.0, enrobage=mm / 10.0)
    p["sections"][0].update(inf=[{"n": 3, "d": phi}], sup=[{"n": 2, "d": phi}], etriers=[{"type": "etrier", "d": etr}])
    items = MB.verifier(p)["sections"][0]["dispositions"]["items"]
    return [next(it["etat"] for it in items if it["cle"] == k) for k in ("enrobage", "enrobage_etrier")]


ecrits, n_b = [], 0
for phi in (10, 12, 16, 20, 25, 32, 40):
    for etr in (6, 8, 10, 12):
        for expo in ("X0", "XC1", "XC3"):
            r = BE.calculer({"element": "poutre", "phi": phi, "phi_etrier": etr, "exposition": expo, "classe": "C25/30"})
            if enrobages_poutre(phi, etr, r["c_nom"]) != ["ok", "ok"]:
                ecrits.append((phi, etr, expo, r["c_nom"], "refusé par la poutre"))
            if r["durabilite"]["terme_c_min"] == "c_min,b":
                n_b += 1
                if "nok" not in enrobages_poutre(phi, etr, r["c_nom"] - 1):
                    ecrits.append((phi, etr, expo, r["c_nom"], "1 mm de moins tiendrait"))
chk(f"BETO-08 · les deux modules disent la même chose : la valeur de la bibliothèque, écrite dans la poutre, y est conforme (84 situations) ; quand "
    f"l'adhérence gouverne ({n_b}), 1 mm de moins ne l'est plus", not ecrits and n_b > 25, ecrits[:4])
chk("SECT-07 · l'ancien module Enrobage (masqué, encore servi) : un étrier plus gros que la barre a son enrobage — poutre Ø10, étrier 16, XC1, S1 : "
    "26 mm (avant 20) ; plus aucun état sous Ø étrier + Δc_dev",
    lambda: ME.calculer({"diam_barre": 10, "diam_etrier": 16, "classe_expo": "XC1", "classe_struct": "S1"})["c_nom"] == 26
    and all(ME.calculer({"type": t, "diam_barre": b, "diam_etrier": e, "classe_expo": x, "classe_struct": s})["c_nom"] >= e + 10
            for t in ("Poutre", "Poteau", "Dalle", "Voile") for b in (8, 12, 20) for e in (6, 10, 16, 25) for x in ("X0", "XC1", "XC4") for s in ("S1", "S4")))


# ====================================================================== BETO-09
print("\n=== BETO-09 · le panneau « Bibliothèque » d'une poutre : un enrobage qui tient au feu dans toutes ses sections ===")
# EN 1992-1-2, tableau 5.5, combinaisons (b_min, a) ; a_sd = a + 10 jusqu'à la largeur de la troisième
T_5_5 = {"R60": ((120, 40), (160, 35), (200, 30), (300, 25)), "R90": ((150, 55), (200, 45), (300, 40), (400, 35)),
         "R120": ((200, 65), (240, 60), (300, 55), (500, 50)), "R180": ((240, 80), (300, 70), (400, 65), (600, 60))}


def a_exige(r, b):
    return min(a for b_min, a in T_5_5[r] if b >= b_min) + (10 if b <= T_5_5[r][2][0] else 0)


def poutre9(b, sections):
    """Une poutre saisie comme à l'écran ; ``sections`` = [(Ø inférieur, Ø supérieur, Ø étrier), …], deux barres par lit."""
    e = PO.nouvel_etat()
    saisies = [(["beton"], "C30/37"), (["b"], C.nb(b / 10)), (["h"], "60")] + [(["sections", "+"], None)] * (len(sections) - 1)
    for k, (inf, sup, etr) in enumerate(sections):
        saisies += [(["sections", k, "inf", 0, "d"], str(inf)), (["sections", k, "inf", 0, "n"], "2"), (["sections", k, "sup", 0, "d"], str(sup)),
                    (["sections", k, "sup", 0, "n"], "2"), (["sections", k, "etriers", 0, "d"], str(etr))]
    for chemin, valeur in saisies:
        m = PO.modifier(e, chemin, valeur)
        assert m is None, (chemin, valeur, m)
    return e


def panneau(e, **params):
    return req(module="poutre", action="bibliotheque", etat=e, rubrique="enrobages", params=params)


def axes(e, mm):
    """La distance RÉELLE du parement à l'axe du premier lit inférieur de chaque section (mm), l'enrobage écrit par le bouton."""
    x = req(module="poutre", action="modifier", etat=e, chemin=["enrobage"], valeur=mm / 10.0)["etat"]["poutres"][0]
    return [s["geometrie"]["inf"]["lits"][0]["reel"] * 10 for s in MB.verifier({k: v for k, v in x.items() if k != "verrou"})["sections"]]


e9 = poutre9(300, ((25, 12, 12), (12, 12, 8)))
p9 = panneau(e9, exposition="XC1", feu="R120")
t9 = net(p9["bande"]).replace("\xa0", " ")
chk("BETO-09 · l'état du constat (A 2Ø25 / étrier 12, B 2Ø12 / étrier 8, b 300, R 120) : 51 mm, le panneau ouvert sur le couple de la section B et le disant "
    "(avant : 40,5 mm, calculés pour Ø25 / étrier 12, les barres de B à 54,5 mm du parement pour 65)",
    lambda: p9["fiche"]["valeur"] == 51 and p9["params"]["phi"] == 12 and p9["params"]["phi_etrier"] == 8 and "section B : Ø 12 / étrier 8" in t9
    and p9["cibles"][0]["valeur"] == 5.1 and [round(x, 6) for x in axes(e9, 51)] == [75.5, 65.0], (p9["fiche"]["valeur"], t9))
cas9 = [(panneau(poutre9(300, s), exposition="XC1", feu="R90")["fiche"]["valeur"], w) for s, w in ((((20, 12, 8), (12, 12, 8)), 36), (((12, 25, 8),), 36))]
chk("BETO-09 · les deux autres états : Ø20 et Ø12, R 90 : 36 mm (avant 32) ; une seule section, Ø12 en bas et Ø25 en haut : 36 (35)",
    all(proche(a, w) for a, w in cas9), cas9)
sans9 = panneau(e9, exposition="XC1")
chk("BETO-09 · sans feu, c'est la plus GROSSE barre qui gouverne (l'adhérence : Ø25 sous un étrier 12, max(12 ; 13) + 10 = 23 mm ; Ø12 / étrier 8 : 20) — le "
    "couple affiché change avec la durée, et une poutre d'une seule section n'en nomme aucune",
    lambda: (sans9["params"]["phi"], sans9["params"]["phi_etrier"], sans9["fiche"]["valeur"]) == (25, 12, 23) and "section A : Ø 25 / étrier 12" in net(sans9["bande"]).replace("\xa0", " ")
    and "section" not in panneau(poutre9(300, ((12, 25, 8),)), feu="R90")["fiche"]["phrase"])
suite9 = panneau(e9, **{**p9["params"], "feu": "R60"})
main9 = panneau(e9, **{**p9["params"], "phi": 25})
main9b = panneau(e9, **{**main9["params"], "feu": "R90"})
chk("BETO-09 · l'écran renvoie les Ø affichés : ils suivent encore le calcul quand seule la durée change (R 60, b 300 : a = a_sd = 25, B 25 − 6 − 8 = 11 ; "
    "l'adhérence de A reprend la main, 23 mm) ; un Ø changé à la main prime, et le reste (Ø25 / étrier 8, R 90 : 50 − 12,5 − 8 = 29,5)",
    lambda: suite9["params"]["couple"] == "25/12" and suite9["fiche"]["valeur"] == 23
    and main9["params"]["phi"] == 25 and main9["params"]["phi_etrier"] == 8 and main9["params"]["couple"] == "" and "section" not in main9["fiche"]["phrase"]
    and main9b["params"]["phi"] == 25 and main9b["fiche"]["valeur"] == 29.5, (suite9["params"], main9["params"], main9b["fiche"]["valeur"]))
chk("BETO-09 · rien d'interne ne sort du panneau : la fiche ne porte pas « couple », et la page de la bibliothèque (sans note) ne le connaît pas",
    lambda: "couple" not in p9["fiche"]["params"] and "couples" not in p9["params"] and "couple" not in bib(element="poutre", feu="R120")["params"]
    and bib(element="poutre", feu="R120", couples="x", couple="20/8")["ok"])
e9n = req(module="poutre", action="dupliquer", etat=e9, index=0)["etat"]
chk("BETO-09 · plusieurs poutres dans la note : la section est nommée avec sa poutre", lambda: "· V1 (copie), section B : Ø 12 / étrier 8 ·"
    in net(panneau(e9n, exposition="XC1", feu="R120")["bande"]).replace("\xa0", " "), net(panneau(e9n, feu="R120")["bande"])[:200])
rnd = random.Random(1202)
pres9, larges9, n9 = [], [], 0
while n9 < 120:
    b, r = rnd.choice((200, 250, 300, 350, 400)), rnd.choice(tuple(T_5_5))
    if b < T_5_5[r][0][0]:
        continue
    secs = tuple((rnd.choice((12, 16, 20, 25)), rnd.choice((10, 12, 16, 20, 25)), rnd.choice((8, 8, 10, 12))) for _ in range(rnd.choice((1, 2, 2, 3))))
    n9 += 1
    e = poutre9(b, secs)
    c = panneau(e, exposition="XC1", feu=r)["cibles"][0]["valeur"] * 10
    # au feu, le premier lit inférieur de chaque section ; à l'adhérence, sa plus grosse barre et son étrier (C30/37, XC1 : c_min,dur 10)
    besoin = max([a_exige(r, b) - i / 2 - et for i, _, et in secs] + [max(10, et, max(i, s) - et) + 10 for i, s, et in secs])
    if min(axes(e, c)) < a_exige(r, b) - 1e-6:
        pres9.append((b, r, secs, c))
    if not proche(c, besoin):
        larges9.append((b, r, secs, c, besoin))
chk("BETO-09 · 120 poutres tirées au sort (1 à 3 sections, R 60 à R 180) : la valeur du bouton laisse au premier lit inférieur de chaque section la distance "
    "exigée (avant : 48 % en manquaient, jusqu'à 10,5 mm), et c'est la plus petite qui convienne à toutes ses barres", not pres9 and not larges9, (pres9[:2], larges9[:2]))


# ====================================================================== R-beton-01
print("\n=== R-beton-01 · regarder un autre type d'élément, puis revenir : chacun retrouve les siens ===")


def suivre(ouvrir, *pas):
    """La réponse après ces réglages, faits comme la page (js/biblio.js) : les paramètres rendus, puis UNE clé changée."""
    r = ouvrir({})
    for cle, valeur in pas:
        r = ouvrir({**r["params"], cle: valeur})
    return r


def de_note(etat):
    return lambda q: req(module="poutre", action="bibliotheque", etat=etat, rubrique="enrobages", params=q)


def de_page(q):
    return req(action="consulter", bibliotheque="beton", rubrique="enrobages", params=q)


def lus(r, *cles):
    return tuple(r["params"].get(k) for k in cles)


R120, RETOUR = ("feu", "R120"), ("element", "poutre")
DETOURS1 = {"Dalle": (("element", "dalle"),), "Voile": (("element", "voile"),), "Dalle, Ø 20 tapé": (("element", "dalle"), ("phi", "20")),
            "Poteau, étrier 12 et côté 500 tapés": (("element", "poteau"), ("phi_etrier", "12"), ("b", "500")),
            "Voile, C50/60 et granulat 40 tapés": (("element", "voile"), ("classe", "C50/60"), ("dg", "40")),
            "Dalle, puis Poteau, puis Voile, Ø 32 tapé": (("element", "dalle"), ("element", "poteau"), ("element", "voile"), ("phi", "32"))}
apres1 = {k: suivre(de_note(e9), R120, *d, RETOUR) for k, d in DETOURS1.items()}
chk("R-beton-01 · l'état du constat, six détours : 51 mm au retour, « section B : Ø 12 / étrier 8 », le béton, le granulat et la largeur de la poutre, 5,1 cm sous le "
    "bouton (avant : 47 mm après « Dalle » ou « Voile », 36 après un « Poteau » de 500, sans un mot)",
    lambda: all(r["fiche"]["valeur"] == 51 and lus(r, "phi", "phi_etrier", "couple", "b", "classe", "dg") == (12, 8, "12/8", 300, "C30/37", 20) and r["message"] is None
                and "section B : Ø 12 / étrier 8" in net(r["bande"]).replace("\xa0", " ") and r["cibles"][0]["valeur"] == 5.1 for r in apres1.values()),
    {k: (r["fiche"]["valeur"], lus(r, "phi", "phi_etrier", "b", "classe")) for k, r in apres1.items()})
main1 = {k: (suivre(de_note(e9), R120, d, ("element", "dalle"), ("phi", "20"), RETOUR), w) for k, d, w in (("étrier 6", ("phi_etrier", "6"), 53), ("largeur 200", ("b", "200"), 61))}
chk("R-beton-01 · ce qui était tapé POUR LA POUTRE reste au retour : étrier 6, 53 mm ; largeur 200, 61 (avant : 47 les deux, le premier étrier et la largeur de la note)",
    lambda: all(r["fiche"]["valeur"] == w for r, w in main1.values()) and lus(main1["étrier 6"][0], "phi", "phi_etrier", "couple") == (12, 6, "")
    and lus(main1["largeur 200"][0], "b", "couple") == (200, "12/8"), {k: (r["fiche"]["valeur"], lus(r, "phi", "phi_etrier", "b")) for k, (r, _) in main1.items()})
r = suivre(de_note(e9), R120)
vite1 = suivre(lambda q: de_note(e9)(q or {**r["params"], "phi": "16", "element": "dalle"}), RETOUR)
seule1 = suivre(lambda q: de_note(e9)(q or {"feu": "R120", "element": "dalle", "phi": "20"}), RETOUR)
chk("R-beton-01 · un Ø 16 tapé pour la poutre et « Dalle » cliqué avant la réponse (la page envoie les deux) : le Ø reste à la poutre, 65 − 8 − 8 = 49 mm ; un panneau "
    "ouvert d'emblée sur une dalle rend, sur « Poutre », les barres de la note : 51",
    lambda: vite1["fiche"]["valeur"] == 49 and lus(vite1, "phi", "phi_etrier", "couple") == (16, 8, "") and seule1["fiche"]["valeur"] == 51
    and lus(seule1, "phi", "phi_etrier", "b") == (12, 8, 300), (vite1["fiche"]["valeur"], seule1["fiche"]["valeur"], lus(seule1, "phi", "phi_etrier")))
e25 = poutre9(300, ((12, 12, 8),))
assert PO.modifier(e25, ["beton"], "C25/30") is None
beton1 = suivre(de_note(e25), ("element", "voile"), ("classe", "C50/60"), RETOUR)
feu1 = suivre(de_note(e9), R120, ("element", "poteau"), ("feu", ""), RETOUR)
chk("R-beton-01 · … son béton aussi (C25/30, 25 mm ; avant 20, le C50/60 tapé pour un voile) ; ce qui est COMMUN aux quatre éléments suit, lui : la durée au feu ôtée "
    "sur « Poteau » l'est au retour, et la plus grosse barre reprend la main (A, Ø 25 / étrier 12 : 23 mm)",
    lambda: beton1["fiche"]["valeur"] == 25 and lus(beton1, "classe") == ("C25/30",) and feu1["fiche"]["valeur"] == 23 and lus(feu1, "phi", "phi_etrier", "feu") == (25, 12, ""),
    (beton1["fiche"]["valeur"], feu1["fiche"]["valeur"], lus(feu1, "phi", "phi_etrier")))
PAGE1 = (("poutre b 200, Ø 12, étrier 12, R 120 : 57", (R120, ("phi", "12"), ("phi_etrier", "12"), ("b", "200")), "dalle", 57),
         ("plancher-dalle, nappes 12 et 12, REI 120 : 29", (R120, ("element", "dalle"), ("phi", "12"), ("phi_ext", "12"), ("portee", "plancher_dalle")), "voile", 29),
         ("voile de 280 à deux faces exposées, REI 180 : 45", (("feu", "R180"), ("element", "voile"), ("e", "280"), ("faces", "2")), "poutre", 45),
         ("poteau de 450, R 90 : 22", (("feu", "R90"), ("element", "poteau"), ("b", "450")), "dalle", 22))
page1 = [(nom, suivre(de_page, *pas)["fiche"]["valeur"], suivre(de_page, *pas, ("element", autre), ("phi", "32"), ("element", dict(pas).get("element", "poutre")))["fiche"]["valeur"], w)
         for nom, pas, autre, w in PAGE1]
chk("R-beton-01 · la page de la bibliothèque, sans note, avait le même oubli : 57, 29, 45 et 22 mm, avant comme après le détour (avant : 51, 22, 40 et 35)",
    all(a == b == w for _, a, b, w in page1), page1)
commun1 = suivre(de_page, ("element", "voile"), ("classe", "C50/60"), RETOUR)
chk("R-beton-01 · … et sans note, le béton reste commun aux quatre éléments, comme avant ; un élément regardé pour la première fois part de ce qui est à l'écran",
    lambda: lus(commun1, "classe") == ("C50/60",) and lus(suivre(de_page, ("phi", "14"), ("element", "dalle")), "phi", "h") == (14, 200)
    and lus(suivre(de_note(e9), R120, ("element", "poteau")), "phi", "phi_etrier", "b") == (12, 8, 300))
C_DUR_30 = {"XC1": 10, "XC3": 25}                    # c_min,dur d'une poutre en C30/37 (S3 en XC1, S4 en XC3 ; tableaux 4.3N et 4.4N)
rnd1, faux1, n1 = random.Random(17), [], 0
TAPES = {"poteau": (("phi", (10, 16, 32)), ("phi_etrier", (6, 12)), ("b", (200, 500)), ("classe", ("C20/25", "C50/60")), ("dg", (16, 40))),
         "dalle": (("phi", (8, 14, 25)), ("phi_ext", (10, 20)), ("h", (120, 300)), ("portee", ("plancher_dalle", "continue")), ("classe", ("C20/25", "C50/60"))),
         "voile": (("phi", (8, 14, 25)), ("phi_ext", (10, 20)), ("e", (150, 300)), ("faces", (1, 2)), ("dg", (16, 40)))}
for _ in range(150):
    b, secs = rnd1.choice((200, 250, 300, 400)), tuple((rnd1.choice((12, 16, 20, 25)), rnd1.choice((10, 16, 25)), rnd1.choice((8, 10, 12))) for _ in range(rnd1.choice((1, 2, 3))))
    pas1, el = [], "poutre"
    for _ in range(rnd1.randint(2, 7)):
        cle, val = rnd1.choice((("feu", rnd1.choice(("", "R60", "R90", "R120"))), ("exposition", rnd1.choice(("XC1", "XC3"))), ("onglet", rnd1.choice(("calcul", "tableaux"))),
                                ("element", rnd1.choice(("poutre", *TAPES))), ("tape", None)))
        if cle == "tape":
            if el == "poutre":
                continue
            cle, vals = rnd1.choice(TAPES[el])
            val = rnd1.choice(vals)
        el = val if cle == "element" else el
        pas1.append((cle, val))
    r = suivre(de_note(poutre9(b, secs)), *pas1, RETOUR)
    fe, ex = lus(r, "feu", "exposition")
    besoin = max([max(C_DUR_30[ex], 10, et, max(i, s) - et) + 10 for i, s, et in secs] + ([a_exige(fe, b) - i / 2 - et for i, _, et in secs] if fe else []))
    n1 += 1
    if not proche(r["fiche"]["valeur"], besoin) or lus(r, "b", "classe", "dg") != (b, "C30/37", 20):
        faux1.append((b, secs, pas1, r["fiche"]["valeur"], besoin))
chk(f"R-beton-01 · {n1} parcours au hasard dans le panneau (jusqu'à sept réglages, des Ø, des nappes, des côtés, des bétons et des granulats tapés pour les autres éléments) : "
    "au retour sur la poutre, l'enrobage de SES barres, calculé à la main", not faux1, faux1[:2])
POTEAU1 = (("feu", "R120"), ("element", "poteau"), ("b", "350"), ("methode", "formule"), ("mu_fi", "0,5"), ("l0_fi", "5"))
VOILE1 = (("feu", "R180"), ("element", "voile"), ("e", "280"), ("faces", "2"))
lectures1 = [suivre(de_page, *pas)["fiche"]["valeur"] for pas in (POTEAU1, (*POTEAU1, ("methode", "tableau"), ("methode", "formule")),
             (*POTEAU1, ("methode", "tableau"), ("element", "dalle"), ("element", "poteau"), ("methode", "formule")), VOILE1, (*VOILE1, ("porteur", "0"), ("porteur", "1")))]
chk("R-beton-01 · le même oubli dans un élément : le poteau à la formule (l_0,fi 5 m) reste à 42 mm après un détour par le tableau, une dalle vue ou non entre les deux "
    "(avant 30, l_0,fi relue à 3 m) ; le voile à deux faces reste à 45 quand « porteur » est décoché puis recoché (40)", lectures1 == [42, 42, 42, 45, 45], lectures1)
REFUS1 = (("feu", "R90"), ("element", "poteau"), ("methode", "formule"), ("h_grand", "2000"))
refus1 = [suivre(de_page, *REFUS1), suivre(de_page, *REFUS1, ("methode", "formule"))]
chk("R-beton-01 · … une saisie que la formule refuse (h = 2000 pour b = 300) ne revient pas avec elle : la formule se rouvre",
    lambda: "refusée" in refus1[0]["message"] and lus(refus1[0], "methode") == ("tableau",) and refus1[1]["message"] is None and lus(refus1[1], "methode", "h_grand") == ("formule", None),
    [(x["message"], lus(x, "methode", "h_grand")) for x in refus1])
SIENS1 = {"poutre": (("phi", (12, 25)), ("phi_etrier", (6, 12)), ("b", (200, 400)), ("appuis", ("simples", "continue"))),
          "poteau": (("phi", (16, 32)), ("phi_etrier", (6, 12)), ("b", (300, 400)), ("expo_feu", ("un", "plusieurs")), ("mu_fi", (0.2, 0.5, 0.7)), *[("methode", ("formule", "tableau"))] * 4,
                     ("l0_fi", (2.5, 5)), ("barres", ("4", "plus")), ("h_grand", (400, 450))),
          "dalle": (("phi", (8, 25)), ("phi_ext", (10, 20)), ("h", (120, 300)), ("portee", ("plancher_dalle", "continue"))),
          "voile": (("phi", (8, 25)), ("phi_ext", (10, 20)), ("e", (150, 300)), ("faces", (1, 2)), ("mu_voile", (0.35, 0.7)), *[("porteur", (False, True))] * 2)}
rnd1, perdus1, n1, n1b = random.Random(29), [], 0, 0
for quels, poids in ((tuple(SIENS1), 4),) * 40 + ((("poteau", "voile"), 1),) * 20:          # d'un élément à l'autre ; puis surtout DANS un poteau ou un voile
    r, el, su = suivre(de_page), "poutre", {}                     # su : pour chaque élément, la dernière valeur de chacun de ses réglages à l'écran
    for _ in range(16):
        montres = [x for x in SIENS1[el] if x[0] in r["params"]]
        cle, vals = rnd1.choice((*montres, ("feu", ("", "R90", "R120")), *[("element", quels)] * poids))
        avant1, r = r, de_page({**r["params"], cle: rnd1.choice([v for v in vals if v != r["params"].get(cle)])})
        vu1, el = su.get(el, {}), r["params"]["element"]
        lu1 = {k: r["params"][k] for k, _ in SIENS1[el] if k in r["params"]}
        n1 += cle == "element" and el in su
        n1b += cle in ("methode", "porteur") and any(k in vu1 and k not in avant1["params"] for k in lu1)
        seul = de_page({k: v for k, v in r["params"].items() if k != "memoire"}) if cle == "element" else r
        if "refusée" in (r["message"] or ""):                     # (la formule ne vaut pas pour un seul côté exposé : le message le dit, le tableau est lu)
            su[el] = lu1
        if any(k != cle and k in su.get(el, {}) and v != su[el][k] for k, v in lu1.items()) or seul["fiche"]["valeur"] != r["fiche"]["valeur"]:
            perdus1.append((cle, el, su.get(el), lu1))
        su[el] = {**su.get(el, {}), **lu1}
chk(f"R-beton-01 · 60 parcours sur la page, {n1} retours sur un élément déjà regardé et {n1b} sur une lecture quittée : ses Ø, son étrier ou sa nappe, sa dimension, ses appuis, sa portée, "
    "ses faces, sa méthode, sa longueur au feu… sont les derniers vus à l'écran, et la valeur est celle qu'ils donnent", not perdus1 and n1 > 100 and n1b > 15, (n1, n1b, perdus1[:3]))
chk("R-beton-01 · ce que la rubrique garde ne sort pas de la page : ni dans la fiche ; une mémoire abîmée est oubliée, sans erreur",
    lambda: "memoire" in apres1["Dalle"]["params"] and "memoire" not in apres1["Dalle"]["fiche"]["params"]
    and all(de_page({"element": "poutre", "feu": "R120", "memoire": m})["fiche"]["valeur"] == bib(element="poutre", feu="R120", classe="C30/37")["fiche"]["valeur"]
            for m in ("x", [1], {"vu": ["dalle"]}, {"vu": "dalle", "poutre": "x"}, {"vu": "dalle", "poutre": {"phi": {"a": 1}, "zz": 3}})))


# ====================================================================== R-beton-02
print("\n=== R-beton-02 · le granulat de la poutre arrive à la bibliothèque (+ 5 mm d'adhérence au-delà de 32 mm) ===")


def avec_dg(dg, sections):
    e = poutre9(300, sections)
    assert PO.modifier(e, ["dg"], C.nb(dg)) is None, dg
    return e


def refus(e, mm):
    """Les enrobages que la poutre dit non conformes, la valeur du bouton écrite : {(le contrôle, ce qui manque en mm)}."""
    x = req(module="poutre", action="modifier", etat=e, chemin=["enrobage"], valeur=mm / 10.0)["etat"]["poutres"][0]
    return {(it["cle"], round(it["mini"] - it["libre"], 6)) for s in MB.verifier({k: v for k, v in x.items() if k != "verrou"})["sections"]
            for it in s["dispositions"]["items"] if it["cle"].startswith("enrobage") and it["etat"] == "nok"}


g40, g36 = avec_dg(40, ((25, 16, 8),)), avec_dg(36, ((32, 16, 10), (16, 16, 8)))
v40, v36 = panneau(g40, exposition="XC1"), panneau(g36, exposition="XC1")
chk("R-beton-02 · les états du constat : granulat 40, 2Ø25 / étrier 8 : max(8 ; 17) + 5 + 10 = 32 mm (avant 27, que la poutre refusait : 35 mm pour 40) ; granulat 36, Ø32 / "
    "étrier 10 et Ø16 / étrier 8 : 37 (32). La poutre les accepte et en refuse 1 mm de moins",
    lambda: (v40["fiche"]["valeur"], v36["fiche"]["valeur"]) == (32, 37) and lus(v40, "dg") == (40,) and v40["message"] is None
    and refus(g40, 32) == refus(g36, 37) == set() and refus(g40, 31) == refus(g36, 36) == {("enrobage", 1.0)}, (v40["fiche"]["valeur"], v36["fiche"]["valeur"], refus(g40, 27)))
seuils2 = [(dg, *lus(r, "dg"), r["fiche"]["valeur"], r["message"]) for dg in (2, 20, 31.5, 32, 32.5, 80) for r in (panneau(avec_dg(dg, ((25, 16, 8),)), exposition="XC1"),)]
chk("R-beton-02 · le seuil des 32 mm est gardé par l'arrondi au-dessus : 31,5 et 32 → 27 mm, 32,5 → 32 ; un granulat hors de la rubrique (2, 80) y est lu 4 et 63, sans message",
    seuils2 == [(2, 4, 27, None), (20, 20, 27, None), (31.5, 32, 27, None), (32, 32, 27, None), (32.5, 33, 32, None), (80, 63, 32, None)], seuils2)
rnd2, faux2, n2 = random.Random(41), [], 0
for _ in range(120):
    dg, secs = rnd2.choice((16, 20, 31.5, 36, 40, 63)), tuple((rnd2.choice((10, 12, 16, 20, 25, 32)), rnd2.choice((10, 12, 16, 25)), rnd2.choice((6, 8, 10, 12))) for _ in range(rnd2.choice((1, 2))))
    e = avec_dg(dg, secs)
    c, maj = panneau(e, exposition="XC1")["fiche"]["valeur"], 5 if dg > 32 else 0
    w = max(max(10, max(et, max(i, s) - et) + maj) + 10 for i, s, et in secs)
    # (écart écrit, BIBLIOTHEQUES § 9 : au-delà de 32 mm, sous un étrier Ø 6 ou 8, la poutre majore aussi son plancher de 10 mm — 25 demandés)
    attendu = {("enrobage_etrier", 25 - w)} if maj and w < 25 else set()
    n2 += 1
    if c != w or refus(e, c) != attendu:
        faux2.append((dg, secs, c, w, refus(e, c)))
chk(f"R-beton-02 · {n2} poutres tirées au sort (granulat 16 à 63) : la valeur du panneau est celle du calcul à la main, et la poutre l'accepte — sauf, au-delà de 32 mm, "
    "sous un étrier Ø 6 ou 8, où elle demande encore 4 mm de plus au plus (écrit, côté sûr)", not faux2, faux2[:3])


def aciers(gs, **q):
    e = PO.nouvel_etat()
    assert PO.modifier(e, ["gamma_s"], gs) is None, gs
    r = req(module="poutre", action="bibliotheque", etat=e, rubrique="aciers", params=q)
    return round(r["fiche"]["valeur"], 1), r["params"]["gamma_s"], r["message"]


chk("R-beton-02 · le même oubli dans la rubrique « Aciers » : elle prend le γ_s de la poutre — 1,5 : f_yd = 500/1,5 = 333,3 MPa, celle de la note (avant : 434,8, γ_s 1,15) ; 1,15 : 434,8 ; "
    "un γ_s changé dans le panneau prime ; 1,6, qu'elle n'a pas : 1,15, et elle le dit",
    lambda: aciers("1,5") == (333.3, 1.5, None) and aciers("1,15") == (434.8, 1.15, None) and aciers("1,5", gamma_s="1.15") == (434.8, 1.15, None)
    and aciers("1,6")[:2] == (434.8, 1.15) and "1,6 n'est pas proposé" in aciers("1,6")[2], [aciers(g) for g in ("1,5", "1,15", "1,6")])


# ====================================================================== R-beton-03
print("\n=== R-beton-03 · la fiche mise dans la note écrit de quoi refaire ses nombres à la main ===")
CALCUL3 = "max(Ø_étrier ; Ø − Ø_étrier) = max(8 ; 25 − 8) = 17 mm, au nu de l'armature la plus extérieure"
f3 = panneau(poutre9(300, ((25, 16, 8),)), exposition="XC1")
note3 = req(module="poutre", action="fiches", etat=poutre9(300, ((25, 16, 8),)), quoi="ajouter",
            fiche={**f3["fiche"], "sorte": "fiche", "rubrique": f3["rubrique"], "bibliotheque": f3["bibliotheque"]})["etat"]["fiches"][0]
chk("R-beton-03 · l'état du constat : c_min,b = 17 mm, « max(Ø_étrier ; Ø − Ø_étrier) = max(8 ; 25 − 8) = 17 mm », dans « Pourquoi ? » comme dans la fiche que la note garde "
    "(avant : « au nu de l'armature la plus extérieure : son Ø, et celui de la barre derrière elle », sans soustraction)",
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : « Pourquoi ? » écrit « Ø_étrier » avec son indice, « Ø<sub>étrier</sub> »
    #  (E3) ; le moteur et la fiche de la note gardent le texte nommé)
    lambda: terme(f3, "c_min,b") == (17, CALCUL3 + " — §4.4.1.1(1)P et §4.4.1.2(3), tableau 4.2")
    and CALCUL3.replace("Ø_étrier", "Øétrier") in net(f3["pourquoi"]) and f3["pourquoi"].count("Ø<sub>étrier</sub>") >= 2
    and CALCUL3 in next(li["regle"] for li in note3["lignes"] if li["symbole"] == "c_min,b"), terme(f3, "c_min,b"))


def refait(regle):
    """Le calcul écrit en tête d'une règle, « symboles = valeurs[ = résultat mm] », refait : la valeur de ses nombres ; None quand la règle
    ne commence pas par un calcul (un contrôle rouge, pas un arrêt de la suite)."""
    valeurs = re.split(r" = |, | : | — ", regle.split(" = ", 1)[1])[0] if " = " in regle else ""
    t = valeurs.replace(",", ".").replace(" ; ", ", ").replace("−", "-").replace("·", "*").replace("^", "**").replace("[", "(").replace("]", ")")
    if not re.fullmatch(r"(max|[0-9().,+\-*/ ])+", t):
        return None
    return eval(t, {"__builtins__": {}, "max": max})          # noqa: S307 — des nombres, des opérateurs et max, rien d'autre


ETATS3 = ([dict(element="poutre", phi=phi, phi_etrier=et, dg=dg, feu=r, b=b) for phi, et in ((12, 8), (25, 8), (10, 12)) for dg in (20, 40) for r, b in (("", 300), ("R90", 300), ("R120", 500), ("R30", 80))]
          + [dict(element="dalle", phi=16, phi_ext=ext, feu="R120", portee=po, h=250) for ext in (0, 10, 20) for po in ("une", "deux_15", "plancher_dalle")]
          + [dict(element="voile", phi=12, phi_ext=ext, feu=r, e=220) for ext in (0, 16) for r in ("R30", "R180")]
          + [dict(element="poteau", phi=phi, phi_etrier=8, feu=r, b=b, methode=me, mu_fi=mu, l0_fi=l0, barres=ba)
             for phi, r, b, me, mu, l0, ba in ((20, "R90", 350, "tableau", 0.7, 3, "4"), (20, "R90", 350, "formule", 0.5, 3, "4"), (25, "R60", 300, "formule", 0.7, 2.5, "plus"),
                                               (16, "R120", 450, "formule", 0.3, 4, "plus"), (32, "R120", 400, "formule", 0.6, 3.5, "4"))])
faux3, n3 = [], collections.Counter()
for x in ETATS3:
    r = bib(**x)
    formule = x.get("methode") == "formule"
    doivent = {"c_nom,feu"} | ({"c_min,b"} if x.get("phi_etrier") or x.get("phi_ext") else set()) | ({"R_ηfi", "R_l", "R_b", "ΣR", "a", "R", "b′"} if formule else set())
    for li in r["fiche"]["lignes"]:
        if li["symbole"] not in doivent:
            continue
        # (« a » à la formule : la valeur calculée, arrondie ensuite ; ses termes sont écrits au dixième)
        a_brut = re.search(r"= ([\d,]+) mm, arrondi", li["regle"]) if li["symbole"] == "a" else None
        brut = float(a_brut.group(1).replace(",", ".")) if a_brut else li["valeur"]
        n3[li["symbole"]] += 1
        ecrit = refait(li["regle"])
        if ecrit is None or abs(ecrit - brut) > (0.2 if li["symbole"] == "a" else 0.006 * brut if li["symbole"] == "R" else 0.051):
            faux3.append((x, li["symbole"], li["valeur"], li["regle"]))
chk(f"R-beton-03 · {len(ETATS3)} fiches (quatre éléments, avec et sans étrier ou nappe, granulat 20 et 40, tableaux et formule (5.7)) : {sum(n3.values())} calculs écrits, chacun refait "
    "depuis son texte, rend le nombre de sa ligne — c_min,b, c_nom,feu, et les termes de la formule d'un poteau (avant : « R_b 31,5 » sans un mot de calcul)",
    not faux3 and min(n3[k] for k in ("c_min,b", "c_nom,feu", "R_ηfi", "R_l", "R_b", "ΣR", "a", "R")) >= 3, (dict(n3), faux3[:3]))


# ====================================================================== SECT-09
print("\n=== SECT-09 · enrobages au feu : une dalle dont les deux nappes portent se lit à l'axe du lit inférieur ===")
# EN 1992-1-2, tableaux 5.8 (deux directions, l_y/l_x ≤ 1,5 puis ≤ 2) et 5.9 (planchers-dalles) : a (mm)
A_DALLE = {"deux_15": {"R60": 10, "R90": 15, "R120": 20, "R180": 30, "R240": 40}, "deux_20": {"R60": 15, "R90": 20, "R120": 25, "R180": 40, "R240": 50},
           "plancher_dalle": {"R60": 15, "R90": 25, "R120": 35, "R180": 45, "R240": 50}, "une": {"R60": 20, "R90": 30, "R120": 40, "R180": 55, "R240": 65}}
A_DALLE["continue"] = A_DALLE["deux_15"]
dalle9 = lambda portee, r, h, phi, ext: bib(element="dalle", portee=portee, feu=r, h=h, phi=phi, phi_ext=ext, classe="C30/37")          # noqa: E731
ETATS9 = (("plancher_dalle", "R120", 250, 12, 29), ("plancher_dalle", "R180", 300, 16, 37), ("deux_20", "R180", 200, 10, 35), ("deux_15", "R240", 220, 12, 34),
          ("continue", "R180", 200, 10, 25))
vus9 = [dalle9(p, r, h, d, d) for p, r, h, d, _ in ETATS9]
chk("SECT-09 · les cinq états du constat : 29, 37, 35, 34 et 25 mm (avant : 22, 26, 25, 22 et 20, « atteinte », le lit inférieur ne donnant que REI 90 ou 120) — "
    "la distance obtenue est celle du lit inférieur, égale à a",
    [v["fiche"]["valeur"] for v in vus9] == [e[4] for e in ETATS9] and all(terme(v, "a_réel")[0] == A_DALLE[e[0]][e[1]] for v, e in zip(vus9, ETATS9)),
    [(v["fiche"]["valeur"], terme(v, "a_réel")[0]) for v in vus9])
f9 = net(vus9[0]["tableau"]).replace("\xa0", " ")
chk("SECT-09 · la feuille de calcul et le dessin le disent : « a − Ø_ext/2 = 35 − 6 », « c_nom + Ø_ext/2 = 29 + 6 », a_réel coté 29 + 6 = 35 ; la règle nomme le lit "
    "inférieur, et pour une dalle continue pourquoi",
    lambda: "a − Øext/2= 35 − 6" in f9 and "cnom + Øext/2= 29 + 6" in f9 and "29 + 6 = 35" in f9 and "35 − 6 − 12" not in f9
    and all("à l'axe du lit inférieur" in terme(v, "a")[1] for v in vus9) and "dalle continue, une ou deux directions : côté sûr" in terme(vus9[4], "a")[1]
    and "dalle continue" not in terme(vus9[0], "a")[1], f9[:600])
faux9, n_9 = [], 0
for portee, par_r in A_DALLE.items():
    for r, a in par_r.items():
        for phi in (8, 12, 16, 20, 25):
            for ext in (0, 8, 12, 16, 20, 25):
                n_9 += 1
                x = BE.calculer({"element": "dalle", "phi": phi, "phi_ext": ext, "exposition": "XC1", "classe": "C25/30", "feu": {"r": r, "portee": portee, "h": 400}})
                # l'axe de chaque nappe PORTEUSE à a au moins : les deux, sauf la répartition d'une dalle à une direction
                besoin = max(a - ext - phi / 2, a - ext / 2 if ext and portee != "une" else 0, enrobage_a_la_main("dalle", phi, ext, "XC1"))
                if not proche(x["c_nom"], besoin):
                    faux9.append((portee, r, phi, ext, x["c_nom"], besoin))
chk(f"SECT-09 · {n_9} dalles (cinq portées, REI 60 à 240, Ø 8 à 25, nappe extérieure 0 à 25) : c_nom met l'axe de chaque nappe porteuse à la distance a, au plus juste ; "
    "une dalle à une direction (la nappe extérieure est la répartition) et une nappe non déclarée ne changent pas", not faux9, faux9[:4])
chk("SECT-09 · le voile, la poutre et le poteau gardent leur lecture : a à l'axe des barres principales, derrière la nappe ou l'étrier",
    [BE.calculer({"element": "voile", "phi": 12, "phi_ext": 10, "feu": {"r": "R180", "e": 250}})["c_nom_feu"], BE.calculer({"element": "poutre", "phi": 20, "feu": {"r": "R90", "b": 400}})["c_nom_feu"],
     BE.calculer({"element": "poteau", "phi": 20, "feu": {"r": "R90", "b": 350}})["c_nom_feu"]] == [50 - 10 - 6, 35 - 8 - 10, 53 - 8 - 10])


print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
