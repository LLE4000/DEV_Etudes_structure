# -*- coding: utf-8 -*-
"""LA RELECTURE ADVERSE du moteur de la section quelconque (refonte, partie 4/4) : chercher à le CASSER, avec un oracle
écrit à part (tests/oracle_bandes.py : bandes VERTICALES, géométrie décrite à la main, aucun import du moteur ni de
l'oracle par tranches de la partie 3) et des formes fermées.

    /usr/bin/python3.12 tests/test_rdm_section_relecture.py

§ 0  l'oracle par bandes éprouvé sur des formes fermées (rectangle, CHS entaillé et trois membrures du cahier) ;
§ 1  les cas difficiles, chacun confronté à l'oracle (A, G, Iy, Iz, Iyz, I1, I2, les quatre fibres, Wpl et leurs axes à
     10⁻⁹) : outils tangents, arêtes et trous confondus, entailles qui touchent l'autre paroi, arcs à cheval sur 0° et
     180°, contours en 8 (refusés), pièce dans un trou, coupes par un sommet ou un centre d'arc, très grandes et très
     petites cotes (1 100 mm et 0,5 mm), fibres enlevées, Wpl dissymétriques, jeux et recouvrements de quelques tol,
     rotation de 33° d'une section complète ;
§ 2  les QUATRE DÉFAUTS trouvés et corrigés, chacun contre sa forme fermée (ou son signalement) :
       1. l'axe plastique d'un arc TANGENT à la droite de coupe en son milieu (W_pl,y +9,6 %, insécurité) ;
       2. les copies d'une entaille répétée qui ne suivaient pas leur tube déplacé (deux entailles sur trois perdues,
          A +10 %, insécurité) ;
       3. les arcs presque plats (« bulge » ≤ 10⁻⁸) calculés depuis un centre lointain : coupes fausses, faux
          recouvrements, contours simples refusés ;
       4. les données illisibles ou hors d'échelle (bulge texte, sommet NaN, cote 10²⁰⁰, hôte en liste…) qui ARRÊTAIENT
          le calcul au lieu d'être signalées ;
§ 3  les MUTATIONS : chaque défaut rétabli fait rougir au moins un contrôle du § 2 ;
§ 4  les 1 419 profilés du catalogue, entiers, contre les valeurs du catalogue (A, Iy, Iz, Iyz à 0,5 % ; l'écart est
     imprimé par famille : les congés du catalogue sont des polygones de 36 côtés).
"""
import json
import math
import os
import sys
import time

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.normpath(os.path.join(ICI, ".."))
sys.path.insert(0, RACINE)
sys.path.insert(0, ICI)

import oracle_bandes as OB  # noqa: E402  (l'oracle : aucun import du moteur)
from rdm import geometrie_plane as GP  # noqa: E402
from rdm import section_document as SD  # noqa: E402
from rdm import section_formes as SF  # noqa: E402
from rdm import section_libre as SL  # noqa: E402

OK, KO = [], []
DEBUT = time.time()
SEUIL = 1e-9


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:600]}"))


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def doc(*objets, **k):
    d = {"version": 2, "rho": 7850, "g": 9.81, "unite": "mm", "objets": list(objets)}
    d.update(k)
    return d


def plein(i, forme, **k):
    return dict({"id": i, "role": "plein", "forme": forme}, **k)


def trou(i, forme, **k):
    return dict({"id": i, "role": "trou", "forme": forme}, **k)


def coupe(i, point, angle, enleve, **k):
    return dict({"id": i, "role": "coupe", "forme": {"type": "demi_plan", "point": list(point), "angle": angle, "enleve": enleve}}, **k)


def ecarts(r, o):
    """Écarts moteur / oracle : relatifs (A, Wpl), rapportés à Iy + Iz (inerties) ou à la taille (G, fibres, axes)."""
    taille = max(r["boite"][1] - r["boite"][0], r["boite"][3] - r["boite"][2])
    e = {"A": rel(r["A"], o["A"]), "yG": abs(r["yG"] - o["yG"]) / taille, "zG": abs(r["zG"] - o["zG"]) / taille}
    for k in ("Iy", "Iz", "Iyz", "I1", "I2"):
        e[k] = abs(r[k] - o[k]) / (o["Iy"] + o["Iz"])
    for k, v in o["v"].items():
        e["v " + k] = abs(r["fibres"][k]["v"] - v) / taille
    if "Wpl_y" in o:
        e["Wpl,y"], e["Wpl,z"] = rel(r["Wpl_y"], o["Wpl_y"]), rel(r["Wpl_z"], o["Wpl_z"])
        if not r["plastique_y"]["palier"]:
            e["z_pl"] = abs(r["z_pl"] - o["z_pl"]) / taille
        if not r["plastique_z"]["palier"]:
            e["y_pl"] = abs(r["y_pl"] - o["y_pl"]) / taille
    return e


PIRE = {"ecart": 0.0, "cas": ""}


def confronter(nom, d, feuilles, expr, codes=(), v=None, seuil=SEUIL, plastique=True):
    """Le moteur contre l'oracle par bandes ; ``codes`` : les signalements attendus (None : non jugés) ; ``v`` : des
    fibres données en forme fermée (une pointe de tangence, que l'oracle ne lit qu'à 10⁻⁶ × la taille près)."""
    r = SL.calculer(d)
    o = OB.tout(OB.Matiere(feuilles, expr), plastique=plastique)
    if v:
        o["v"].update(v)
    e = ecarts(r, o) if r["ok"] else {"ok": 1.0}
    k = max(e, key=e.get)
    if e[k] > PIRE["ecart"]:
        PIRE.update(ecart=e[k], cas=f"{nom} ({k})")
    sig = sorted({s["code"] for s in r["signalements"]})
    ouvertes = sum(b["ouverte"] for b in r["frontiere"]["boucles"])
    somme = r.get("somme_operations", {}).get("ecart_relatif", 0.0)
    chk(f"{nom} : = oracle (pire {k} {e[k]:.1e})" + (f", signalements {sig}" if codes else ""),
        e[k] <= seuil and (codes is None or sig == sorted(codes)) and not ouvertes and somme <= 1e-9,
        {"écarts": {kk: f"{vv:.1e}" for kk, vv in e.items() if vv > seuil}, "signalements": sig, "ouvertes": ouvertes, "somme": somme})
    return r, o


def vide(nom, d):
    r = SL.calculer(d)
    chk(f"{nom} : section vide, signalée bloquante", not r["ok"] and "section_vide" in {s["code"] for s in r["signalements"]}
        and not r["note_possible"], [s["code"] for s in r["signalements"]])


def refuse(nom, d):
    r = SL.calculer(d)
    chk(f"{nom} : refusé « forme invalide »", not r["ok"] and "forme_invalide" in {s["code"] for s in r["signalements"]},
        (r.get("A"), [s["message"] for s in r["signalements"]]))


R_, D_, A_, T_ = OB.rectangle, OB.disque, OB.anneau, OB.secteur
PLAT = {"type": "plat", "b": 200, "h": 100}
RPLAT = R_(0, 0, 200, 100)
TUBE = plein(1, {"type": "tube", "d": 200, "t": 20})
ATUBE = A_((0, 0), 100, 80)


def moins(a):
    return a[0] and not any(a[1:])


def reunion(a):
    return any(a)


# ================================================================================================ 0 · l'oracle
print("=== 0 · L'oracle par bandes verticales, éprouvé sur des formes fermées")
o = OB.tout(OB.Matiere([R_(17, -3, 200, 10)], reunion))
chk("rectangle 200 × 10 décentré : A, G, Iy = b·h³/12, Iz = h·b³/12, fibres ±5 et ±100, Wpl = b·h²/4 et h·b²/4 à 10⁻¹³",
    rel(o["A"], 2000) < 1e-14 and abs(o["yG"] - 17) < 1e-12 and rel(o["Iy"], 200 * 1000 / 12) < 1e-13 and rel(o["Iz"], 10 * 200 ** 3 / 12) < 1e-13
    and abs(o["v"]["haut"] - 5) < 1e-11 and abs(o["v"]["gauche"] - 100) < 1e-11 and rel(o["Wpl_y"], 5000) < 1e-13 and rel(o["Wpl_z"], 100000) < 1e-13, o)
R, r, th = 550.0, 539.8, 150 / 550
f = 1 - 3 * th / (2 * math.pi)
FEUILLES_CHS = [A_((0, 0), R, r)] + [T_((0, 0), r, R, math.radians(a) - th / 2, math.radians(a) + th / 2) for a in (90, 210, 330)]
o = OB.tout(OB.Matiere(FEUILLES_CHS, moins))
I_chs = f * math.pi * (R ** 4 - r ** 4) / 4
chk("CHS 1 100 × 10,2 entaillé 3 × 150 mm (cahier § 6) : A = 303,744 cm², Iy = Iz = 450 971,49 cm⁴, fibre haute R·cos(θ/2), "
    "W 8 276,31 et 8 199,48 cm³, Wpl 10 439,51 et 10 632,07 cm³ (carte § C.1)",
    rel(o["A"], f * math.pi * (R * R - r * r)) < 1e-13 and rel(o["Iy"], I_chs) < 1e-13 and rel(o["Iz"], I_chs) < 1e-13
    and abs(o["v"]["haut"] - R * math.cos(th / 2)) < 1e-9 and abs(I_chs / o["v"]["haut"] / 1e3 - 8276.31) < 0.005
    and abs(I_chs / o["v"]["bas"] / 1e3 - 8199.48) < 0.005 and abs(o["Wpl_y"] / 1e3 - 10439.51) < 0.005 and abs(o["Wpl_z"] / 1e3 - 10632.07) < 0.005,
    (o["A"] / 100, o["Iy"] / 1e4, o["v"], o["Wpl_y"] / 1e3, o["Wpl_z"] / 1e3))
o = OB.tout(OB.Matiere([A_((-150, 0), 25, 22), A_((150, 0), 25, 22), A_((0, 250), 20, 17)], reunion))
chk("trois membrures (cahier § 6) : A 12,34646 cm², z_G 70,61069 mm, Iy 1 594,47064, Iz 2 023,90957 cm⁴, Wpl 97,998 et 137,005 cm³",
    abs(o["A"] / 100 - 12.34646) < 5e-6 and abs(o["zG"] - 70.61069) < 5e-6 and abs(o["Iy"] / 1e4 - 1594.47064) < 5e-6
    and abs(o["Iz"] / 1e4 - 2023.90957) < 5e-6 and abs(o["Wpl_y"] / 1e3 - 97.998) < 5e-4 and abs(o["Wpl_z"] / 1e3 - 137.005) < 5e-4,
    (o["A"] / 100, o["zG"], o["Iy"] / 1e4, o["Iz"] / 1e4, o["Wpl_y"] / 1e3, o["Wpl_z"] / 1e3))

# ================================================================================================ 1 · les cas difficiles
print("=== 1 · Les cas difficiles, contre l'oracle par bandes")
print("--- outils tangents")
confronter("trou Ø 40 tangent au bord haut, par dedans", doc(plein(1, PLAT), trou(2, {"type": "rond", "d": 40}, pos=[0, 30])), [RPLAT, D_((0, 30), 20)], moins)
confronter("trou Ø 40 tangent à deux bords (le coin)", doc(plein(1, PLAT), trou(2, {"type": "rond", "d": 40}, pos=[-80, 30])), [RPLAT, D_((-80, 30), 20)], moins)
confronter("trou tangent par dehors", doc(plein(1, PLAT), trou(2, {"type": "rond", "d": 40}, pos=[0, 70])), [RPLAT], reunion, codes=["outil_sans_effet"])
confronter("deux trous tangents entre eux", doc(plein(1, PLAT), trou(2, {"type": "rond", "d": 40}, pos=[-20, 0]), trou(3, {"type": "rond", "d": 40}, pos=[20, 0])),
           [RPLAT, D_((-20, 0), 20), D_((20, 0), 20)], moins)
s = 100 / math.sqrt(2)
confronter("carré inscrit retiré d'un rond (quatre lunules qui se touchent aux coins)", doc(plein(1, {"type": "rond", "d": 100}), trou(2, {"type": "plat", "b": s, "h": s})),
           [D_((0, 0), 50), R_(0, 0, s, s)], moins)
# deux pointes de tangence : la fibre est à leur bout (la matière s'y effile), en forme fermée
confronter("trou Ø 20 tangent aux DEUX parois d'un tube (anneau pincé ; fibre haute à la pointe, z = 100)",
           doc(TUBE, trou(2, {"type": "rond", "d": 20}, pos=[0, 90])), [ATUBE, D_((0, 90), 10)], moins, v={"haut": 100.0 + 90.0 * 100.0 / 3500.0})                           # z_G = −90·100π/3500π
confronter("trou Ø 40 tangent intérieurement à un rond Ø 100 (fibre droite à la pointe, y = 50)",
           doc(plein(1, {"type": "rond", "d": 100}), trou(2, {"type": "rond", "d": 40}, pos=[30, 0])), [D_((0, 0), 50), D_((30, 0), 20)], moins,
           v={"droite": 50 + 30 * 400 / (2500 - 400)})
confronter("coupe tangente à un rond, côté vide (sans effet)", doc(plein(1, {"type": "rond", "d": 100}), coupe(2, (0, 50), 0, "gauche")), [D_((0, 0), 50)], reunion, codes=["outil_sans_effet"])
vide("coupe tangente à un rond, côté matière", doc(plein(1, {"type": "rond", "d": 100}), coupe(2, (0, 50), 0, "droite")))
confronter("deux ronds tangents", doc(plein(1, {"type": "rond", "d": 60}, pos=[-30, 0]), plein(2, {"type": "rond", "d": 60}, pos=[30, 0])), [D_((-30, 0), 30), D_((30, 0), 30)], reunion)
confronter("fente 20 mm à travers la paroi haute d'un tube, fond TANGENT au cercle intérieur en bas (« touche l'autre paroi »)",
           doc(TUBE, trou(2, {"type": "rect", "b": 20, "h": 200}, pos=[0, 20])), [ATUBE, R_(0, 20, 20, 200)], moins)
confronter("même fente, fond enfoncé de 0,5 mm dans la paroi basse", doc(TUBE, trou(2, {"type": "rect", "b": 20, "h": 200.5}, pos=[0, 19.75])), [ATUBE, R_(0, 19.75, 20, 200.5)], moins)

print("--- arêtes confondues")
confronter("deux plats bord à bord (100 × 40)", doc(plein(1, {"type": "plat", "b": 100, "h": 20}), plein(2, {"type": "plat", "b": 100, "h": 20}, pos=[0, 20])), [R_(0, 10, 100, 40)], reunion)
confronter("bord commun partiel", doc(plein(1, {"type": "plat", "b": 100, "h": 20}), plein(2, {"type": "plat", "b": 60, "h": 20}, pos=[20, 20])),
           [R_(0, 0, 100, 20), R_(20, 20, 60, 20)], reunion)
confronter("encoche à ras du bord", doc(plein(1, PLAT), trou(2, {"type": "plat", "b": 40, "h": 30}, pos=[0, 35])), [RPLAT, R_(0, 35, 40, 30)], moins)
vide("trou égal au plat", doc(plein(1, PLAT), trou(2, PLAT)))
confronter("trou à ras de trois bords", doc(plein(1, PLAT), trou(2, {"type": "plat", "b": 200, "h": 60}, pos=[0, 20])), [R_(0, -30, 200, 40)], reunion)
confronter("rond qui remplit exactement le vide d'un tube (cercles confondus)", doc(TUBE, plein(2, {"type": "rond", "d": 160})), [D_((0, 0), 100)], reunion)
confronter("deux ronds identiques", doc(plein(1, {"type": "rond", "d": 100}), plein(2, {"type": "rond", "d": 100})), [D_((0, 0), 50)], reunion, codes=["piece_sans_effet"])
confronter("coupe le long du bord, côté vide", doc(plein(1, PLAT), coupe(2, (0, 50), 0, "gauche")), [RPLAT], reunion, codes=["outil_sans_effet"])
vide("coupe le long du bord, côté matière", doc(plein(1, PLAT), coupe(2, (0, 50), 0, "droite")))
confronter("secteur collé sur l'arc d'un rond (même cercle)", doc(plein(1, {"type": "rond", "d": 100}), plein(2, {"type": "secteur", "r_int": 50, "r_ext": 60, "angle": 30, "ouverture": 90})),
           [D_((0, 0), 50), T_((0, 0), 50, 60, math.radians(-15), math.radians(75))], reunion)
confronter("trou secteur qui enlève un quart de rond (arcs confondus)", doc(plein(1, {"type": "rond", "d": 100}), trou(2, {"type": "secteur", "r_int": 0, "r_ext": 50, "angle": 45, "ouverture": 90})),
           [D_((0, 0), 50), T_((0, 0), 0, 50, 0, math.pi / 2)], moins)

print("--- trous confondus (le second « n'enlève rien : la zone est déjà vide »)")
confronter("deux trous ronds identiques", doc(plein(1, PLAT), trou(2, {"type": "rond", "d": 30}, pos=[10, 5]), trou(3, {"type": "rond", "d": 30}, pos=[10, 5])),
           [RPLAT, D_((10, 5), 15)], moins, codes=["outil_sans_effet"])
confronter("répétition polaire qui revient sur elle-même (n 4, pas 180°)", doc(plein(1, PLAT), trou(2, {"type": "rond", "d": 30}, pos=[40, 0], repeter={"type": "polaire", "n": 4, "centre": [0, 0], "pas": 180})),
           [RPLAT, D_((40, 0), 15), D_((-40, 0), 15)], moins, codes=["outil_sans_effet"])
confronter("miroir d'un trou symétrique sur son axe", doc(plein(1, PLAT), trou(2, {"type": "plat", "b": 30, "h": 20}, pos=[0, 10], repeter={"type": "miroir", "axe": {"point": [0, 0], "angle": 90}})),
           [RPLAT, R_(0, 10, 30, 20)], moins, codes=["outil_sans_effet"])
confronter("deux entailles identiques", doc(TUBE, trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 30}), trou(3, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 30})),
           [ATUBE, T_((0, 0), 80, 100, math.pi / 2 - 0.15, math.pi / 2 + 0.15)], moins, codes=["outil_sans_effet"])

print("--- entailles qui touchent l'autre paroi, presque tout le tour, bord à bord")


def fente(angle_deg, w):
    """La fente à flancs parallèles : anneau ∩ {|ξ| < w/2} ∩ {x > 0} dans le repère de son axe."""
    a = math.radians(angle_deg)
    u = (math.cos(a), math.sin(a))
    n = (-u[1], u[0])
    return [OB.DemiPlan(n, -w / 2), OB.DemiPlan((-n[0], -n[1]), -w / 2), OB.DemiPlan(u, 0.0)]


for w in (20.0, 159.0, 159.999, 160 - 1e-6):
    confronter(f"fente à flancs parallèles w = {w:g} mm (le cercle intérieur fait 160 : les flancs le frôlent)",
               doc(TUBE, trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": w, "mesure": "corde", "flancs": "paralleles"})),
               [ATUBE] + fente(90, w), lambda a: a[0] and not (a[1] and a[2] and a[3]))
for deg in (300.0, 359.0):
    t = math.radians(deg)
    confronter(f"entaille radiale de {deg:g}°", doc(TUBE, trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": t * 100})),
               [ATUBE, T_((0, 0), 80, 100, math.pi / 2 - t / 2, math.pi / 2 + t / 2)], moins)
confronter("deux entailles radiales bord à bord (flanc commun)", doc(TUBE, trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 40}),
                                                                       trou(3, {"type": "entaille", "hote": 1, "angle": 90 + math.degrees(0.4), "largeur": 40})),
           [ATUBE, T_((0, 0), 80, 100, math.pi / 2 - 0.2, math.pi / 2 + 0.6)], moins)
confronter("entaille d'un tube déplacé, tourné et retourné (elle suit son tube)",
           doc(plein(1, {"type": "tube", "d": 200, "t": 20}, pos=[30, -40], rot=25, miroir=True), trou(2, {"type": "entaille", "hote": 1, "angle": 30, "largeur": 40, "rayon": "moy"})),
           [A_((30, -40), 100, 80), T_((30, -40), 80, 100, math.radians(175) - 2 / 9, math.radians(175) + 2 / 9)], moins)
confronter("fente parallèle sous un plat soudé qui s'enfonce de 5 mm", doc(TUBE, plein(2, {"type": "plat", "b": 20, "h": 40}, pos=[0, 115]),
                                                                          trou(3, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 10, "mesure": "corde", "flancs": "paralleles"})),
           [ATUBE, R_(0, 115, 20, 40)] + fente(90, 10), lambda a: (a[0] or a[1]) and not (a[0] and a[2] and a[3] and a[4]), codes=["recouvrement"])

print("--- arcs à cheval sur 0° et sur 180°")
confronter("secteur de couronne −45° … +45°", doc(plein(1, {"type": "secteur", "r_int": 30, "r_ext": 60, "angle": 0, "ouverture": 90})), [T_((0, 0), 30, 60, -math.pi / 4, math.pi / 4)], reunion)
confronter("secteur de couronne 135° … 225°", doc(plein(1, {"type": "secteur", "r_int": 30, "r_ext": 60, "angle": 180, "ouverture": 90})), [T_((0, 0), 30, 60, 3 * math.pi / 4, 5 * math.pi / 4)], reunion)
confronter("secteur de disque de 300° centré sur 0°", doc(plein(1, {"type": "secteur", "r_int": 0, "r_ext": 50, "angle": 0, "ouverture": 300})), [T_((0, 0), 0, 50, -5 * math.pi / 6, 5 * math.pi / 6)], reunion)
confronter("entaille centrée sur 0°, cote d'arc au rayon 300 mm", doc(TUBE, trou(2, {"type": "entaille", "hote": 1, "angle": 0, "largeur": 30, "rayon": 300})),
           [ATUBE, T_((0, 0), 80, 100, -0.05, 0.05)], moins)
for som, bul, nom in (([[-40, -40], [40, -40], [40, 40], [-40, 40]], [0, 0.3, 0, 0.2], "contour à arcs bombés traversant 0° et 180°"),
                      ([[-40, -40], [40, -40], [40, 40], [-40, 40]], [0, -0.3, 0, -0.2], "mêmes arcs rentrants"),
                      ([[0, -30], [0, 30]], [1, 1], "disque fait de deux demi-arcs (bulge 1)"),
                      ([[-10, 0], [10, 0], [10, -20], [-10, -20]], [-10.0, 0, 0, 0], "arc presque complet (345°) au-dessus d'un plat"),
                      ([[0, 0], [100, 0], [100, 20], [0, 20]], [0, 0, 1.5, 0], "arc majeur qui déborde des deux côtés sans recouper (accepté)"),
                      ([[0, 0], [60, 0], [60, 60], [0, 60]], [0, -2.5, 0, 0], "arc majeur qui CONTOURNE le carré sans le recouper (accepté)")):
    confronter(nom, doc(plein(1, {"type": "contour", "sommets": som, "bulges": bul})), [OB.contour_bulges(som, bul)], reunion)

print("--- contours en 8 (refusés)")
for nom, som, bul in (("nœud papillon", [[0, 0], [100, 100], [100, 0], [0, 100]], []),
                      ("8 pincé en un sommet", [[0, 0], [100, 0], [50, 50], [100, 100], [0, 100], [50, 50]], []),
                      ("8 de deux cercles (bulges)", [[0, 0], [40, 0], [0, 0], [-40, 0]], [1, 1, 1, 1]),
                      ("sommet posé sur une autre arête", [[0, 0], [100, 0], [100, 100], [50, 0.0], [0, 100]], []),
                      ("épine aller-retour", [[0, 0], [100, 0], [100, 100], [50, 100], [50, 150], [50, 100], [0, 100]], []),
                      ("arc du bas qui passe au-dessus de l'arête haute", [[0, 0], [100, 0], [100, 50], [0, 50]], [-1.2, 0, 0, 0]),
                      ("deux arcs qui se croisent", [[0, 0], [100, 0], [100, 100], [0, 100]], [0, -1.0, 0, -1.0])):
    refuse(f"contour {nom}", doc(plein(1, {"type": "contour", "sommets": som, "bulges": bul})))

print("--- pièce dans un trou")
confronter("rond au centre du vide d'un tube (îlot)", doc(TUBE, plein(2, {"type": "rond", "d": 50})), [ATUBE, D_((0, 0), 25)], reunion)
confronter("plat posé APRÈS le trou, dans le trou (îlot, pas percé)", doc(plein(1, PLAT), trou(2, {"type": "plat", "b": 100, "h": 60}), plein(3, {"type": "plat", "b": 40, "h": 20})),
           [RPLAT, R_(0, 0, 100, 60), R_(0, 0, 40, 20)], lambda a: (a[0] and not a[1]) or a[2])
confronter("plat posé AVANT le trou, dans le trou (enlevé)", doc(plein(1, PLAT), plein(3, {"type": "plat", "b": 40, "h": 20}), trou(2, {"type": "plat", "b": 100, "h": 60})),
           [RPLAT, R_(0, 0, 100, 60)], moins, codes=["piece_sans_effet"])
confronter("plat posé avant, trou qui ne vise que le 1 : le plat reste", doc(plein(1, PLAT), plein(3, {"type": "plat", "b": 40, "h": 20}), trou(2, {"type": "plat", "b": 100, "h": 60}, cibles=[1])),
           [RPLAT, R_(0, 0, 100, 60), R_(0, 0, 40, 20)], lambda a: (a[0] and not a[1]) or a[2], codes=["piece_sans_effet"])
confronter("trou dans le vide d'un tube", doc(TUBE, trou(2, {"type": "rond", "d": 50})), [ATUBE], reunion, codes=["outil_sans_effet"])
confronter("tube dans le vide d'un tube, tangent intérieurement", doc(TUBE, plein(2, {"type": "tube", "d": 60, "t": 5}, pos=[50, 0])), [ATUBE, A_((50, 0), 30, 25)], reunion)

print("--- coupes par un sommet, par un centre d'arc")
a_diag = math.degrees(math.atan2(100, 200))
confronter("coupe par deux coins opposés", doc(plein(1, PLAT), coupe(2, (-100, -50), a_diag, "gauche")), [RPLAT, OB.demi_plan_garde((-100, -50), a_diag, "droite")], lambda a: a[0] and a[1])
confronter("coupe par un coin seul, à 30°", doc(plein(1, PLAT), coupe(2, (100, 50), 30, "droite")), [RPLAT, OB.demi_plan_garde((100, 50), 30, "gauche")], lambda a: a[0] and a[1])
confronter("coupe qui ne touche qu'un coin", doc(plein(1, PLAT), coupe(2, (100, 50), -30, "gauche")), [RPLAT], reunion, codes=["outil_sans_effet"])
confronter("rond coupé par son centre", doc(plein(1, {"type": "rond", "d": 100}), coupe(2, (0, 0), 0, "droite")), [D_((0, 0), 50), OB.demi_plan_garde((0, 0), 0, "gauche")], lambda a: a[0] and a[1])
confronter("tube coupé par son centre à 33°", doc(TUBE, coupe(2, (0, 0), 33, "gauche")), [ATUBE, OB.demi_plan_garde((0, 0), 33, "droite")], lambda a: a[0] and a[1])
confronter("tube coupé par son centre à 0° (par les jonctions de ses demi-arcs)", doc(TUBE, coupe(2, (0, 0), 0, "gauche")), [ATUBE, OB.demi_plan_garde((0, 0), 0, "droite")], lambda a: a[0] and a[1])


def profil_i(h, b, tw, tf, rc):
    """Un profil en I à congés, indépendant du moteur : semelles, âme, et quatre carrés de congé privés de leur disque."""
    fe = [R_(0, h / 2 - tf / 2, b, tf), R_(0, -h / 2 + tf / 2, b, tf), R_(0, 0, tw, h - 2 * tf)]
    for sy in (1, -1):
        for sz in (1, -1):
            fe += [R_(sy * (tw / 2 + rc / 2), sz * (h / 2 - tf - rc / 2), rc, rc), D_((sy * (tw / 2 + rc), sz * (h / 2 - tf - rc)), rc)]
    return fe


def matiere_i(a):
    return a[0] or a[1] or a[2] or any(a[3 + 2 * i] and not a[4 + 2 * i] for i in range(4))


HEA = {"type": "profil", "famille": "HEA", "nom": "HEA 200"}
FI = profil_i(190.0, 200.0, 6.5, 10.0, 18.0)
confronter("HEA 200 entier (oracle à congés écrit à part)", doc(plein(1, HEA)), FI, matiere_i)
for nom, pt, ang, cote in (("à z = 67 : par les centres des congés hauts ET les bouts de leurs arcs (tangents à l'âme)", (0, 67), 0, "gauche"),
                           ("à y = 21,25 : par les centres des congés droits et les bouts des arcs sur la semelle", (21.25, 0), 90, "droite"),
                           ("à z = 85 : le long du dessous de la semelle (arêtes confondues)", (0, 85), 0, "gauche"),
                           ("par la diagonale des centres de congés (21,25 ; 67) et (−21,25 ; −67)", (21.25, 67), math.degrees(math.atan2(67, 21.25)), "gauche")):
    garde = "droite" if cote == "gauche" else "gauche"
    confronter(f"HEA 200 coupé {nom}", doc(plein(1, HEA), coupe(2, pt, ang, cote)), FI + [OB.demi_plan_garde(pt, ang, garde)], lambda a: matiere_i(a) and a[11])

print("--- très grandes et très petites cotes (1 100 mm et 0,5 mm)")
CHS = plein(1, {"type": "tube", "d": 1100, "t": 10.2})
ACHS = A_((0, 0), 550, 539.8)
confronter("CHS 1 100 × 10,2 percé d'un trou Ø 0,5 dans la paroi", doc(CHS, trou(2, {"type": "rond", "d": 0.5}, pos=[0, 545])), [ACHS, D_((0, 545), 0.25)], moins)
confronter("trou Ø 0,5 tangent à la paroi extérieure du CHS", doc(CHS, trou(2, {"type": "rond", "d": 0.5}, pos=[0, 549.75])), [ACHS, D_((0, 549.75), 0.25)], moins)
confronter("plat 1 100 × 20 fendu de 0,5 mm", doc(plein(1, {"type": "plat", "b": 1100, "h": 20}), trou(2, {"type": "plat", "b": 0.5, "h": 30}, pos=[123.4, 0])),
           [R_(0, 0, 1100, 20), R_(123.4, 0, 0.5, 30)], moins)
th = 150 / 550
confronter("tube 1 100 × 0,5 entaillé 3 × 150 mm", doc(plein(1, {"type": "tube", "d": 1100, "t": 0.5}), trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 150},
                                                                                                   repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120})),
           [A_((0, 0), 550, 549.5)] + [T_((0, 0), 549.5, 550, math.radians(a) - th / 2, math.radians(a) + th / 2) for a in (90, 210, 330)], moins)
confronter("carré 0,5 × 0,5 posé sur le CHS (contact en un point)", doc(CHS, plein(2, {"type": "plat", "b": 0.5, "h": 0.5}, pos=[0, 550.25])), [ACHS, R_(0, 550.25, 0.5, 0.5)], reunion)
confronter("carré 0,5 × 0,5 enfoncé de 0,1 mm dans le CHS", doc(CHS, plein(2, {"type": "plat", "b": 0.5, "h": 0.5}, pos=[0, 550.15])), [ACHS, R_(0, 550.15, 0.5, 0.5)], reunion, codes=["recouvrement"])
confronter("section entière de 0,5 mm (plat 0,5 × 0,2 percé Ø 0,1)", doc(plein(1, {"type": "plat", "b": 0.5, "h": 0.2}), trou(2, {"type": "rond", "d": 0.1}, pos=[0.1, 0.0])),
           [R_(0, 0, 0.5, 0.2), D_((0.1, 0), 0.05)], moins)
confronter("CHS 1 100 et rond Ø 0,5 détaché à 1 m", doc(CHS, plein(2, {"type": "rond", "d": 0.5}, pos=[1000, 0])), [ACHS, D_((1000, 0), 0.25)], reunion)

print("--- fibres enlevées, Wpl dissymétriques")
confronter("rond Ø 100 : son sommet enlevé par un trou 20 × 10 (fibre à √2400)", doc(plein(1, {"type": "rond", "d": 100}), trou(2, {"type": "plat", "b": 20, "h": 10}, pos=[0, 50])),
           [D_((0, 0), 50), R_(0, 50, 20, 10)], moins)
confronter("rond posé sur un plat, son sommet enlevé (fibre sur l'arc, à y = ±10)", doc(plein(1, PLAT), plein(2, {"type": "rond", "d": 60}, pos=[0, 50]), trou(3, {"type": "plat", "b": 20, "h": 30}, pos=[0, 75])),
           [RPLAT, D_((0, 50), 30), R_(0, 75, 20, 30)], lambda a: (a[0] or a[1]) and not a[2], codes=["recouvrement"])
confronter("cornière soudée, talon percé", doc(plein(1, {"type": "plat", "b": 100, "h": 10}, pos=[50, 5]), plein(2, {"type": "plat", "b": 10, "h": 150}, pos=[5, 75]), trou(3, {"type": "rond", "d": 30}, pos=[10, 150])),
           [R_(50, 5, 100, 10), R_(5, 75, 10, 150), D_((10, 150), 15)], lambda a: (a[0] or a[1]) and not a[2], codes=["recouvrement"])
confronter("plat dont toute la fibre droite est enlevée par une coupe à 60°", doc(plein(1, {"type": "plat", "b": 200, "h": 20}), coupe(2, (90, 0), 60, "droite")),
           [R_(0, 0, 200, 20), OB.demi_plan_garde((90, 0), 60, "gauche")], lambda a: a[0] and a[1])
confronter("T soudé 200 × 20 + 20 × 180 (axe d'égales aires dans la semelle)", doc(plein(1, {"type": "plat", "b": 200, "h": 20}, pos=[0, 90]), plein(2, {"type": "plat", "b": 20, "h": 180}, pos=[0, -10])),
           [R_(0, 90, 200, 20), R_(0, -10, 20, 180)], reunion)
confronter("T dont l'axe d'égales aires est EXACTEMENT à la jonction", doc(plein(1, {"type": "plat", "b": 100, "h": 20}, pos=[0, 10]), plein(2, {"type": "plat", "b": 20, "h": 100}, pos=[0, -50])),
           [R_(0, 10, 100, 20), R_(0, -50, 20, 100)], reunion)
confronter("plat, rond décentré et trou (dissymétrique dans les deux sens)", doc(plein(1, {"type": "plat", "b": 150, "h": 30}), plein(2, {"type": "rond", "d": 60}, pos=[55, 35]), trou(3, {"type": "rond", "d": 20}, pos=[-40, 0])),
           [R_(0, 0, 150, 30), D_((55, 35), 30), D_((-40, 0), 10)], lambda a: (a[0] or a[1]) and not a[2], codes=["recouvrement"])

print("--- jeux et recouvrements de quelques tolérances (tol = 10⁻⁹ × la taille)")
tol = 1e-9 * 40.0
for nom, k in (("jeu de 3 tol", 3.0), ("jeu de 0,5 tol", 0.5), ("recouvrement de 3 tol", -3.0), ("recouvrement de 0,5 tol", -0.5)):
    confronter(f"deux plats, {nom}", doc(plein(1, {"type": "plat", "b": 100, "h": 20}), plein(2, {"type": "plat", "b": 100, "h": 20}, pos=[0, 20 + k * tol])),
               [R_(0, 0, 100, 20), R_(0, 20 + k * tol, 100, 20)], reunion, codes=None, seuil=1e-8)
confronter("trou qui laisse une peau de 2 tol", doc(plein(1, PLAT), trou(2, {"type": "plat", "b": 100, "h": 50}, pos=[0, 25 - 2 * 2e-7])),
           [RPLAT, R_(0, 25 - 4e-7, 100, 50)], moins, seuil=1e-8)

print("--- rotation de 33° d'une section complète")
base = doc(plein(1, HEA), plein(2, {"type": "plat", "b": 200, "h": 10}, pos=[0, -100]), plein(3, {"type": "tube", "d": 100, "t": 8}, pos=[160, -45]),
           trou(4, {"type": "entaille", "hote": 3, "angle": 0, "largeur": 30}), trou(5, {"type": "rond", "d": 40}, pos=[0, 20], cibles=[1]),
           coupe(6, (60, 95), -40, "gauche", cibles=[1]))
C0, PHI = (13.0, -7.0), 33.0
tourne = base
for ob in base["objets"]:
    if ob["forme"]["type"] != "entaille":                 # l'entaille suit son tube : la tourner en plus la tournerait deux fois
        tourne = SD.tourner_autour(tourne, ob["id"], C0, PHI)


def feuilles_section(rot):
    fe = FI + [R_(0, -100, 200, 10), A_((160, -45), 50, 42), T_((160, -45), 42, 50, -0.3, 0.3), D_((0, 20), 20), OB.demi_plan_garde((60, 95), -40, "droite")]
    if not rot:
        return fe
    a = math.radians(rot)
    c, s = math.cos(a), math.sin(a)
    return OB.transformer(fe, lambda p: (C0[0] + c * (p[0] - C0[0]) - s * (p[1] - C0[1]), C0[1] + s * (p[0] - C0[0]) + c * (p[1] - C0[1])), rot=a)


def matiere_section(a):
    return (matiere_i(a) and not a[14] and a[15]) or a[11] or (a[12] and not a[13])


r0, _ = confronter("section complète : HEA percé et coupé, plat, tube entaillé", base, feuilles_section(0), matiere_section)
r1, _ = confronter("la même, tournée de 33° autour de (13 ; −7)", tourne, feuilles_section(PHI), matiere_section)
p = math.radians(PHI)
cp, sp = math.cos(p), math.sin(p)
ref = r0["Iy"] + r0["Iz"]
inv = {"A": rel(r1["A"], r0["A"]), "Ip": abs(r1["Ip"] - r0["Ip"]) / ref, "I1": abs(r1["I1"] - r0["I1"]) / ref, "I2": abs(r1["I2"] - r0["I2"]) / ref,
       "Iy (tenseur)": abs(r1["Iy"] - (r0["Iy"] * cp * cp + r0["Iz"] * sp * sp + 2 * r0["Iyz"] * sp * cp)) / ref,
       "Iyz (tenseur)": abs(r1["Iyz"] - ((r0["Iz"] - r0["Iy"]) * sp * cp + r0["Iyz"] * (cp * cp - sp * sp))) / ref,
       "α + 33° (mod 180°)": abs(((r1["alpha_deg"] - r0["alpha_deg"] - PHI) + 90.0) % 180.0 - 90.0) / 180.0}
# α ∈ ]−90° ; 90°] : 66,78° + 33° devient −80,22° — l'axe 1 change de sens, « 1+ » et « 1− » (« 2+ » et « 2− ») s'échangent
v0 = sorted(r0["fibres"][k]["v"] for k in ("1+", "1-", "2+", "2-"))
v1 = sorted(r1["fibres"][k]["v"] for k in ("1+", "1-", "2+", "2-"))
inv["fibres principales"] = max(abs(x - y) for x, y in zip(v0, v1)) / 400.0
chk("rotation de 33° : A, Ip, I1, I2 invariants, Iy et Iyz suivent la loi du tenseur, α tourne de 33°, fibres principales "
    "invariantes (leurs signes suivent α, pris dans ]−90° ; 90°]) — à 10⁻¹¹", max(inv.values()) < 1e-11, {k: f"{x:.1e}" for k, x in inv.items()})

# ================================================================================================ 2 · les trois défauts
print("=== 2 · Les quatre défauts trouvés et corrigés, contre leurs formes fermées")
P1 = doc(plein(1, {"type": "plat", "b": 200, "h": 20}), trou(2, {"type": "rond", "d": 20}, pos=[50, -10]))
# (le rond tourné de 90° : un cercle est fait de deux demi-arcs joints à 0° et 180° de son repère ; tourné, ses jonctions
# passent en haut et en bas, et son point droit, tangent à l'axe vertical cherché, est au MILIEU d'un demi-arc)
P1V = doc(plein(1, {"type": "plat", "b": 20, "h": 200}), trou(2, {"type": "rond", "d": 20}, pos=[-10, -50], rot=90))
P5 = doc(plein(1, {"type": "plat", "b": 40, "h": 10}, pos=[-10, 0]), trou(2, {"type": "rond", "d": 20}, pos=[0, -10]))
DOC_CHS = doc(plein(1, {"type": "tube", "d": 1100, "t": 10.2}), trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 150, "mesure": "arc", "rayon": "ext"},
                                                                      cibles=[1], repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}))


def carre_bombe(b, *outils):
    return doc(plein(1, {"type": "contour", "sommets": [[0, 0], [100, 0], [100, 100], [0, 100]], "bulges": [0, b, 0, 0]}), *outils)


def controles_defauts():
    """Les contrôles des trois défauts : [(nom, vrai si conforme, info)] — rejoués sous chaque mutation (§ 3)."""
    out = []
    # 1 · l'arc tangent en son milieu à la droite de la dichotomie. Plat 200 × 20 (z de −10 à 10), trou Ø 20 centré sur
    # le bord bas : un demi-disque enlevé, de sommet z = 0 — la première droite de la dichotomie. A = 4 000 − 50π ;
    # au-dessus de 0, 2 000 > A/2 : l'axe est dans le plein, 200·(10 − c) = A/2 → c = π/8 ; W_pl = ∫|z − c| dA =
    # 20 000 + 200c² − (50π·c + 50π·(10 − 40/(3π))) (le demi-disque, de centre de gravité −10 + 4R/(3π), est sous c)
    try:
        r = SL.calculer(P1)
        c = math.pi / 8
        w = 20000.0 + 200.0 * c * c - (50.0 * math.pi * c + 50.0 * math.pi * (10.0 - 40.0 / (3.0 * math.pi)))
        out.append((f"W_pl,y d'un plat 200 × 20 percé d'un trou Ø 20 au bord bas (sommet du trou à mi-hauteur) = {w:.3f} mm³ "
                    "(forme fermée), axe à π/8 mm, moitiés égales (avant : 20 904,13 mm³, +9,6 %, axe à 0)",
                    rel(r["Wpl_y"], w) < 1e-12 and abs(r["z_pl"] - c) < 1e-12 and abs(r["plastique_y"]["ecart_moities"]) < 1e-9 * r["A"],
                    (r["Wpl_y"], r["z_pl"], r["plastique_y"]["ecart_moities"])))
        # le même, tourné d'un quart de tour : plat 20 × 200, trou au bord GAUCHE (son point droit à mi-largeur) — l'axe
        # vertical passe par l'échange y ↔ z et le même découpage
        r = SL.calculer(P1V)
        out.append((f"W_pl,z du même plat tourné de 90° (20 × 200, trou au bord gauche) = {w:.3f} mm³, axe à π/8 mm",
                    rel(r["Wpl_z"], w) < 1e-12 and abs(r["y_pl"] - c) < 1e-12, (r["Wpl_z"], r["y_pl"])))
        # plat 40 × 10 (z de −5 à 5) moins le disque (0 ; −10) R 10 : un segment de hauteur 5 (demi-angle π/3) enlevé
        r = SL.calculer(P5)
        a_seg = 100.0 * math.pi / 3.0 - 5.0 * math.sqrt(75.0)
        z_seg = -10.0 + 4.0 * 10.0 * math.sin(math.pi / 3) ** 3 / (3.0 * (2.0 * math.pi / 3.0 - math.sin(2.0 * math.pi / 3.0)))
        c = 5.0 - (400.0 - a_seg) / 80.0
        w = 20.0 * ((5.0 - c) ** 2 + (5.0 + c) ** 2) - a_seg * (c - z_seg)
        out.append((f"W_pl,y d'un plat 40 × 10 entamé par un cercle tangent à sa mi-hauteur = {w:.4f} mm³ (forme fermée ; avant : 1 181,17, +48,5 %)",
                    rel(r["Wpl_y"], w) < 1e-12 and abs(r["z_pl"] - c) < 1e-12, (r["Wpl_y"], w, r["z_pl"], c)))
    except Exception as e:                                             # une mutation peut casser le calcul : c'est rouge
        out.append(("plastique : calcul", False, repr(e)))
    # 2 · les copies d'une entaille suivent leur tube (le cahier : « un tube se sélectionne, se déplace et se modifie en
    # une pièce »). A = f·π(R² − r²) = 303,744 cm², Iy = Iz = f·π(R⁴ − r⁴)/4 quel que soit le mouvement du tube
    try:
        R, r_, th = 550.0, 539.8, 150.0 / 550.0
        f = 1.0 - 3.0 * th / (2.0 * math.pi)
        A, I = f * math.pi * (R * R - r_ * r_), f * math.pi * (R ** 4 - r_ ** 4) / 4.0
        deplace = json.loads(json.dumps(DOC_CHS))
        deplace["objets"][0]["pos"] = [2000.0, 0.0]                     # la cote tapée par l'éditeur
        for nom, d, centre in (("déplacé de 2 m (pos tapée)", deplace, (2000.0, 0.0)),
                               ("tourné de 30° autour de (500 ; 0)", SD.tourner_autour(DOC_CHS, 1, (500.0, 0.0), 30.0), (500.0 - 500.0 * math.cos(math.radians(30)), -500.0 * math.sin(math.radians(30)))),
                               ("retourné par l'axe vertical y = 300", SD.retourner_autour(DOC_CHS, 1, (300.0, 0.0), 90.0), (600.0, 0.0)),
                               ("détaché après le déplacement", SD.detacher(deplace, 2), (2000.0, 0.0))):
            r = SL.calculer(d)
            centres = [[e["centre"] for e in i["contours"][0] if e["type"] == "arc"][0] for i in r["instances"] if i["role"] == "trou"]
            ok = (rel(r["A"], A) < 1e-12 and rel(r["Iy"], I) < 1e-11 and rel(r["Iz"], I) < 1e-11 and abs(r["yG"] - centre[0]) < 1e-9 and abs(r["zG"] - centre[1]) < 1e-9
                  and len(centres) == 3 and all(math.hypot(c[0] - centre[0], c[1] - centre[1]) < 1e-9 for c in centres)
                  and not any(s["code"] == "outil_sans_effet" for s in r["signalements"]))
            out.append((f"CHS 1 100 × 10,2 aux trois entailles, tube {nom} : les trois entailles le suivent, A = 303,744 cm², Iy = Iz = 450 971,49 cm⁴ "
                        "(avant : une seule entaille, A = 334,060 cm², +10 %)", ok, (r["A"] / 100, centres, [s["code"] for s in r["signalements"]])))
        # le pas d'une répétition LINÉAIRE d'entaille se lit dans le repère du tube : l'entraxe réglé reste juste sur un tube tourné
        dl = doc(plein(1, {"type": "tube", "d": 400, "t": 30}, pos=[100, 50], rot=90), trou(2, {"type": "entaille", "hote": 1, "angle": 0, "largeur": 20},
                                                                                       repeter={"type": "lineaire", "n": 2, "pas": [0, 40]}))
        d2 = SD.regler_entraxe(dl, [2, 0], [2, 1], 60.0, fixe="b")
        out.append(("entaille répétée linéairement sur un tube tourné de 90° : entraxe 40 → 60 mm, la copie 1 reste en place",
                    abs(SD.entraxe(d2, [2, 0], [2, 1]) - 60.0) < 1e-9 and math.dist(SD.centre(d2, [2, 1]), SD.centre(dl, [2, 1])) < 1e-9,
                    (SD.entraxe(d2, [2, 0], [2, 1]), SD.centre(d2, [2, 1]), SD.centre(dl, [2, 1]))))
    except Exception as e:
        out.append(("entaille : calcul", False, repr(e)))
    # 3 · les arcs presque plats. Carré 100 × 100, côté droit bombé (« bulge » b, flèche s = 50·b) : A = 10 000 + (2/3)·100·s ;
    # coupé par la droite (0 ; 30) à 10° (le haut enlevé) : A = 3 000 + 5 000·tan 10° + 4s·100·(t²/2 − t³/3), t = z0/100,
    # z0 = 30 + 100·tan 10° (la flèche parabolique, exacte à (s/100)² près)
    try:
        t0 = (30.0 + 100.0 * math.tan(math.radians(10.0))) / 100.0
        pire, refus, faux = 0.0, [], []
        for b in (1e-16, 1e-14, 1e-12, -1e-12, 1e-10, 1e-9, -1e-9, 1e-8, 1e-7, 1e-6, 1e-5):
            s = 50.0 * b
            for d, attendu in ((carre_bombe(b), 10000.0 + 2.0 / 3.0 * 100.0 * s),
                               (carre_bombe(b, coupe(2, (0, 30), 10, "gauche")), 3000.0 + 5000.0 * math.tan(math.radians(10.0)) + 400.0 * s * (t0 * t0 / 2 - t0 ** 3 / 3))):
                r = SL.calculer(d)
                if not r["ok"]:
                    refus.append(b)
                    continue
                pire = max(pire, rel(r["A"], attendu))
                faux += [b for x in r["signalements"] if x["code"] == "recouvrement"]
        # (la ligne brisée d'un arc de rayon > 10⁵ × la taille s'écarte de lui de tol/4 au plus : A à 2·10⁻¹⁰ près à b = 10⁻⁶)
        out.append((f"carré au côté presque droit (bulge de 10⁻¹⁶ à 10⁻⁵), entier et coupé à 10° : jamais refusé, aucun faux recouvrement, "
                    f"A = forme fermée à la tolérance 10⁻⁹ (pire {pire:.1e} ; avant : refusé à −10⁻⁹ et 10⁻¹⁶, coupé faux de 1,5·10⁻⁶ à 10⁻¹², "
                    "de 2·10⁻³ à 10⁻¹⁴, « recouvert par lui-même » à 10⁻⁸)",
                    not refus and not faux and pire < 1e-9, {"refusés": refus, "faux recouvrements": faux, "pire": pire}))
    except Exception as e:
        out.append(("arcs plats : calcul", False, repr(e)))
    # 4 · une donnée illisible ou hors d'échelle est SIGNALÉE (objet écarté, le reste calculé) — elle arrêtait le calcul
    # (ValueError, TypeError, OverflowError : l'écran n'aurait reçu qu'une erreur Python)
    arretes = []
    for nom, objet in ILLISIBLES:
        try:
            r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 10}), dict(objet, id=2)))
            codes = {x["code"] for x in r["signalements"] if x.get("objet") == 2}
            if not (r["ok"] and abs(r["A"] - 1000.0) < 1e-9 and codes & {"forme_invalide", "objet_illisible"}):
                arretes.append(f"{nom} : {sorted(codes)}")
        except Exception as e:
            arretes.append(f"{nom} : {type(e).__name__} {e}")
    out.append((f"{len(ILLISIBLES)} objets illisibles ou hors d'échelle (bulge texte ou None, sommet infini ou NaN, cote 10²⁰⁰, pas 10³⁰⁰, "
                "hôte ou nom de profilé non textuels…) : chacun signalé et écarté, le plat voisin calculé (avant : 11 arrêtaient le calcul, "
                "et l'arc démesuré rendait A = 675 mm² au lieu de 1 000, frontière ouverte)",
                not arretes, arretes))
    return out


ILLISIBLES = (
    ("bulge texte", {"forme": {"type": "contour", "sommets": [[0, 0], [10, 0], [10, 10]], "bulges": ["abc"]}}),
    ("bulge None", {"forme": {"type": "contour", "sommets": [[0, 0], [10, 0], [10, 10]], "bulges": [None, 0, 0]}}),
    ("bulges non listés", {"forme": {"type": "contour", "sommets": [[0, 0], [10, 0], [10, 10]], "bulges": 0.5}}),
    ("bulge 10²⁰⁰ (arc démesuré)", {"forme": {"type": "contour", "sommets": [[0, 0], [10, 0], [10, 10]], "bulges": [0, 1e200, 0]}}),
    ("sommet infini", {"forme": {"type": "contour", "sommets": [[0, 0], [1e400, 0], [10, 10]]}}),
    ("sommet NaN", {"forme": {"type": "contour", "sommets": [[0, 0], [float("nan"), 0], [10, 10]]}}),
    ("rond de 10³⁰⁰ mm", {"forme": {"type": "rond", "d": 1e300}}),
    ("plat de 10²⁰⁰ mm", {"forme": {"type": "plat", "b": 1e200, "h": 10}}),
    ("pas linéaire de 10³⁰⁰ mm", {"forme": {"type": "rond", "d": 5}, "repeter": {"type": "lineaire", "n": 2, "pas": [1e300, 0]}}),
    ("position à 10³⁰⁰ mm", {"forme": {"type": "rond", "d": 5}, "pos": [1e300, 0]}),
    ("nom de profilé en liste", {"forme": {"type": "profil", "nom": ["HEA 200"]}}),
    ("hôte d'entaille en liste", {"role": "trou", "forme": {"type": "entaille", "hote": [1], "largeur": 10}}),
)


for nom, ok, info in controles_defauts():
    chk(nom, ok, info)
r = SL.calculer(carre_bombe(1e-6))
n_cordes = sum(1 for c in r["instances"][0]["contours"] for e in c if e["type"] == "segment") - 3
chk(f"un arc de rayon > 10⁵ × la taille devient la ligne brisée de ses cordes ({n_cordes} cordes pour une flèche de 50 nm sur 100 mm), "
    "un arc de rayon 10⁴ × la taille reste un arc", n_cordes == math.ceil(math.sqrt(4 * 5e-5 / 1e-7))
    and any(e["type"] == "arc" for c in SL.calculer(carre_bombe(2.5e-5))["instances"][0]["contours"] for e in c), n_cordes)

# ================================================================================================ 3 · les mutations
print("=== 3 · Mutations : chaque défaut rétabli fait rougir un contrôle du § 2")


def ancien_morceaux_au_dessus(aretes, c):
    """L'ancien découpage : le côté lu sur le MILIEU de chaque morceau, même quand ce milieu est sur la droite."""
    out = []
    for e in aretes:
        us = e.coupes_horizontales(c)
        bornes = [0.0] + us + [1.0]
        pts = [e.a] + [(e.point(u)[0], c) for u in us] + [e.b]
        for k in range(len(bornes) - 1):
            m = e.point(0.5 * (bornes[k] + bornes[k + 1])) if e.est_arc else (0.5 * (pts[k][0] + pts[k + 1][0]), 0.5 * (pts[k][1] + pts[k + 1][1]))
            if m[1] >= c:
                out.append(e if len(bornes) == 2 else e.entre(bornes[k], bornes[k + 1], pts[k], pts[k + 1]))
    return out


def anciennes_instances(doc_lu):
    """L'ancienne règle : la répétition lue dans le repère de la SECTION (mouvement ∘ base ∘ propre)."""
    par_id = {o["id"]: o for o in doc_lu["objets"]}
    out = []
    for rang, o in enumerate(doc_lu["objets"]):
        p = SD.placement(o, par_id)
        for k, m in enumerate(SD.mouvements(o.get("repeter"))):
            out.append({"objet": o["id"], "copie": k, "rang": rang, "role": o["role"], "forme": o["forme"], "placement": m.apres(p),
                        "cibles": None if o.get("cibles") is None else set(o["cibles"])})
    return out


def ancien_point(v, cle):
    """L'ancienne lecture d'un point : deux nombres, finis ou non."""
    try:
        return (float(v[0]), float(v[1]))
    except (TypeError, ValueError, IndexError):
        raise SF.ErreurForme(f"{cle} : point [y, z] attendu") from None


def muter(*remplacements):
    """Les contrôles du § 2 rouges sous les remplacements (module, nom, valeur), le code rétabli ensuite."""
    anciens = [(m, n, getattr(m, n)) for m, n, _ in remplacements]
    for m, n, v in remplacements:
        setattr(m, n, v)
    try:
        return [x for x in controles_defauts() if not x[1]]
    finally:
        for m, n, v in anciens:
            setattr(m, n, v)


for titre, remplacements in (("1 · le côté d'un arc tangent lu sur son milieu", [(GP, "morceaux_au_dessus", ancien_morceaux_au_dessus)]),
                             ("2 · la répétition d'une entaille lue dans le repère de la section", [(SD, "instances", anciennes_instances)]),
                             ("3 · les arcs presque plats gardés en arcs (rayon sans limite)", [(SF, "RAYON_MAX_RELATIF", math.inf)]),
                             ("4a · aucune borne d'échelle", [(SF, "COTE_MAX", math.inf), (SD, "COTE_MAX", math.inf)]),
                             ("4b · les bulges convertis sans contrôle", [(SF, "_bulges", lambda bulges, n: [float(b) for b in (bulges or [])] + [0.0] * n)]),
                             ("4c · un sommet infini ou NaN accepté", [(SF, "_point", ancien_point)]),
                             ("4d · l'hôte cherché tel quel", [(SD, "_hote", lambda forme, par_id: par_id.get(forme.get("hote")))])):
    rouges = muter(*remplacements)
    chk(f"mutation {titre} : {len(rouges)} contrôle(s) rouge(s)", len(rouges) >= 1, "aucun contrôle ne voit la mutation")
    for x in rouges[:2]:
        print(f"       rougit : {x[0][:110]}")
chk("les contrôles redeviennent verts une fois le code rétabli", all(x[1] for x in controles_defauts()))

# ================================================================================================ 4 · le catalogue
print("=== 4 · Les profilés du catalogue, entiers, contre les valeurs du catalogue")
t_cat = time.time()
catalogue = json.load(open(os.path.join(RACINE, "acier", "donnees", "profiles.json"), encoding="utf-8"))["profils"]
pires, hors, refuses = {}, [], []
for p in catalogue:
    r = SL.calculer(doc(plein(1, {"type": "profil", "nom": p["nom"]})))
    if not r["ok"]:
        refuses.append(p["nom"])
        continue
    for k, f in (("A", 100.0), ("Iy", 1e4), ("Iz", 1e4)) + ((("Iyz", 1e4),) if abs(p.get("Iyz") or 0.0) > 1e-6 else ()):
        e = (r[k] / f - p[k]) / abs(p[k])
        cle = (p["famille"], k)
        if abs(e) > abs(pires.get(cle, (0.0, ""))[0]):
            pires[cle] = (e, p["nom"])
        if abs(e) > 5e-3:
            hors.append((p["nom"], k, e))
familles = sorted({k[0] for k in pires})
for fam in familles:
    print("       " + fam.ljust(6) + "  ".join(f"{k} {pires[(fam, k)][0]:+.1e}" for k in ("A", "Iy", "Iz", "Iyz") if (fam, k) in pires)
          + f"   (pire : {max((pires[(fam, k)] for k in ('A', 'Iy', 'Iz', 'Iyz') if (fam, k) in pires), key=lambda x: abs(x[0]))[1]})")
pire_cat = max(pires.values(), key=lambda x: abs(x[0]))
chk(f"{len(catalogue)} profilés entiers : A, Iy, Iz (et Iyz des cornières) à 0,5 % du catalogue — pire {pire_cat[0]:+.1e} ({pire_cat[1]}), "
    f"{time.time() - t_cat:.0f} s", not hors and not refuses, {"hors tolérance": hors[:10], "refusés": refuses[:10]})

print(f"\nPire écart moteur / oracle par bandes, § 1 : {PIRE['ecart']:.1e} ({PIRE['cas']}) ; durée {time.time() - DEBUT:.0f} s")
print(f"RÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
