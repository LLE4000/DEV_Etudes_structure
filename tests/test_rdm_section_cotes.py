# -*- coding: utf-8 -*-
"""Les COTES et les ACCROCHES nommées par le moteur (rdm/section_cotes.py) sur les trois cas du cahier (§ 6 : plat
percé, CHS 1 100 × 10,2 entaillé ×3, trois membrures), sur les coupes d'atelier (« 95 du bas », « 50 jusqu'au bord »),
et la saisie d'une cote (``regler``, ``choisir``) appliquée par le moteur.

    /usr/bin/python3.12 tests/test_rdm_section_cotes.py

Les ORACLES sont écrits ici, sans le moteur : la géométrie du document (cotes tapées, centres, bords), la cote d'arc
de l'entaille en forme fermée (θ = 150/550 rad ; corde 2·550·sin(θ/2) = 149,536 mm), l'aire du tube entaillé
A = (1 − 3θ/2π)·π(R² − r²) (cahier § 6), des anneaux pour les membrures. Chaque règle importante a sa MUTATION.
"""
import copy
import math
import os
import sys

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mutation_source import muter  # noqa: E402
from rdm import section_cotes as SCT  # noqa: E402
from rdm import section_exemples as EX  # noqa: E402
from rdm import section_libre as SL  # noqa: E402

OK, KO = [], []


def _refus(f, texte: str) -> bool:
    """Vrai si ``f()`` est refusé par le moteur, et sa raison contient ``texte``."""
    try:
        f()
    except ValueError as e:
        return texte in str(e)
    return False


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def pres(a, b, rel=1e-9, absolu=1e-9):
    return a is not None and b is not None and abs(a - b) <= max(rel * max(abs(a), abs(b)), absolu)


def proche(p, q, tol=1e-9):
    return p is not None and q is not None and math.hypot(p[0] - q[0], p[1] - q[1]) <= tol


def cotes(doc):
    r, m = SL.calculer_modele(doc)
    return {c["cle"]: c for c in SCT.cotes(m)}, SCT.accroches(m, r), r


def a_point(acc, typ, p, tol=1e-6, **plus):
    return any(x["type"] == typ and proche(x["point"], p, tol) and all(x.get(k) == v for k, v in plus.items()) for x in acc["points"])


PLAT = {"version": 2, "objets": [{"id": 1, "forme": {"type": "plat", "b": 200, "h": 20}},
                                 {"id": 2, "role": "trou", "forme": {"type": "rect", "b": 22, "h": 20}, "pos": [89, 0]},
                                 {"id": 3, "role": "trou", "forme": {"type": "rect", "b": 22, "h": 20}, "pos": [50, 0]}]}
CHS = EX.exemple("chs_entaille")
MEMB = EX.exemple("trois_membrures")
R, r_int = 550.0, 550.0 - 10.2
THETA = 150.0 / R
PHI = THETA / 2

# ================================================================================================ 1 · plat percé
print("=== 1 · Plat percé (deuxième évidement à y = +89)")
c, acc, rp = cotes(PLAT)
chk("1:b « Plat 200 × 20 » : désignation au repos, 200 mm, mesurée sur le bord bas (−100 ; −10) → (100 ; −10), chemin forme.b, puis h",
    c["1:b"]["sorte"] == "designation" and c["1:b"]["valeur"] == 200.0 and c["1:b"]["repos"] and c["1:b"]["unite"] == "mm"
    and c["1:b"]["points"] == [[-100.0, -10.0], [100.0, -10.0]] and c["1:b"]["chemin"] == ["objets", 0, "forme", "b"] and c["1:b"]["suivante"] == "1:h", c["1:b"])
chk("1:h = 20 sans pastille (atteinte par « Suivant ») ; la pièce posée à l'origine n'a pas de cote de position visible",
    c["1:h"]["valeur"] == 20.0 and c["1:h"]["cache"] and c["1:y"]["cache"] and c["1:z"]["cache"])
chk("2:y = 89 : la position du trou ②, depuis l'axe z, en sélection (pas au repos) ; c'est la première cote du trou",
    c["2:y"]["valeur"] == 89.0 and c["2:y"]["sorte"] == "position" and not c["2:y"]["repos"] and not c["2:y"]["cache"]
    and c["2:y"]["points"] == [[0.0, 0.0], [89.0, 0.0]] and c["2:y"]["ref"] == {"type": "axe", "axe": "z"}
    and [k for k in c if k.startswith("2:")][0] == "2:y", c["2:y"])
chk("2:y règle pos[0] (chemin) et déplace le trou de (1 ; 0) par mm (aperçu) ; 2:z = 0 sans pastille, puis 2:b = 22, 2:h = 20",
    c["2:y"]["chemin"] == ["objets", 1, "pos", 0] and c["2:y"]["deplace"] == [{"objet": 2, "copie": 0, "vecteur": [1.0, 0.0]}]
    and c["2:z"]["cache"] and c["2:z"]["valeur"] == 0.0 and c["2:b"]["valeur"] == 22.0 and c["2:h"]["valeur"] == 20.0 and c["2:z"]["suivante"] == "2:b")
chk("3:y = 50 (le troisième évidement)", c["3:y"]["valeur"] == 50.0)
chk("accroches : centres (0 ; 0), (89 ; 0), (50 ; 0) ; coins (−100 ; ±10), (78 ; ±10), (39 ; ±10), (61 ; ±10), (100 ; ±10)",
    all(a_point(acc, "centre", p) for p in ((0, 0), (89, 0), (50, 0)))
    and all(a_point(acc, "extremite", (y, z)) for y in (-100, 78, 39, 61, 100) for z in (-10, 10)), acc["points"])
chk("accroches : milieux (0 ; ±10), (±100 ; 0), (89 ; ±10), (78 ; 0), (50 ; ±10), (39 ; 0), (61 ; 0) ; deux accroches confondues n'en font qu'une",
    all(a_point(acc, "milieu", p) for p in ((0, 10), (0, -10), (100, 0), (-100, 0), (89, 10), (89, -10), (78, 0), (50, 10), (50, -10), (39, 0), (61, 0)))
    and len(acc["points"]) == 24, len(acc["points"]))
chk("droites : les axes y et z seulement (aucune pièce ronde) ; « posé sur » : la boîte du plat",
    [(d["type"], d.get("axe")) for d in acc["droites"]] == [("axe", "y"), ("axe", "z")]
    and acc["pieces"] == [{"objet": 1, "copie": 0, "boite": [-100.0, 100.0, -10.0, 10.0]}])

# ================================================================================================ 2 · CHS entaillé
print("\n=== 2 · CHS Ø 1 100 × 10,2, trois entailles de 150 mm en arc extérieur")
c, acc, rc = cotes(CHS)
L = c["2:largeur"]
p0 = (R * math.cos(math.pi / 2 - PHI), R * math.sin(math.pi / 2 - PHI))
p1 = (R * math.cos(math.pi / 2 + PHI), R * math.sin(math.pi / 2 + PHI))
chk("2:largeur : une cote d'ARC, 150 mm, au rayon extérieur 550, centre (0 ; 0) — ce qu'on lit « ⌒ 150 · R ext 550 »",
    L["sorte"] == "arc" and L["valeur"] == 150.0 and L["rayon"] == R and L["centre"] == [0.0, 0.0] and L["ref"]["rayon"] == "ext"
    and L["ref"]["mesure"] == "arc" and L["repos"], L)
chk("ses deux points de mesure sur le cercle de 550, à 90° ± θ/2 (θ = 150/550 rad) : (±74,768 ; 544,894) ; angles 82,187° → 97,813°",
    proche(L["points"][0], p0, 1e-9) and proche(L["points"][1], p1, 1e-9) and pres(L["angles"][0], 90 - math.degrees(PHI))
    and pres(L["angles"][1], 90 + math.degrees(PHI)), (L["points"], L["angles"]))
chk("la même ouverture mesurée en corde : 149,536 mm (2·550·sin(θ/2)) ; en arc : 150 ; l'arc entre les deux points = 150",
    pres(L["corde"], 2 * R * math.sin(PHI)) and abs(L["corde"] - 149.536) < 5e-4 and pres(L["arc"], 150.0)
    and pres(R * math.radians(L["angles"][1] - L["angles"][0]), 150.0), (L["corde"], L["arc"]))
chk("ses puces : mesure arc|corde (arc), rayon ext|moy|int (ext), flancs radiaux|paralleles (radiaux) ; borne : < 2π·550 ; puis l'angle",
    L["choix"] == [{"groupe": "mesure", "options": ["arc", "corde"], "actif": "arc"}, {"groupe": "rayon", "options": ["ext", "moy", "int"], "actif": "ext"},
                   {"groupe": "flancs", "options": ["radiaux", "paralleles"], "actif": "radiaux"}]
    and L["min"] == 0.0 and pres(L["max"], 2 * math.pi * R) and L["suivante"] == "2:angle" and L["chemin"] == ["objets", 1, "forme", "largeur"])
A_ = c["2:angle"]
chk("2:angle = 90° au repos, depuis +y (0°) jusqu'à l'axe de l'entaille (90°), autour du centre du tube ; puis n",
    A_["valeur"] == 90.0 and A_["unite"] == "°" and A_["repos"] and A_["centre"] == [0.0, 0.0] and pres(A_["angles"][0], 0.0)
    and pres(A_["angles"][1], 90.0) and A_["suivante"] == "2:n", A_)
N_ = c["2:n"]
chk("2:n = 3, la répétition « ×3 · 120° » au repos, autour du centre du tube, de l'original (90°) à la première copie (210°)",
    N_["valeur"] == 3 and N_["sorte"] == "repetition" and N_["entier"] and N_["pas"] == 120.0 and N_["centre"] == [0.0, 0.0]
    and pres(N_["angles"][0], 90.0) and pres(N_["angles"][1], 210.0) and N_["repos"] and N_["min"] == 1, N_)
chk("2:pas = 120° sans pastille ; 1:d = 1 100 (désignation) ; 1:t = 10,2, borne t < d/2 = 550",
    c["2:pas"]["valeur"] == 120.0 and c["2:pas"]["cache"] and c["1:d"]["valeur"] == 1100.0 and c["1:d"]["sorte"] == "designation"
    and c["1:t"]["valeur"] == 10.2 and c["1:t"]["max"] == 550.0 and c["1:t"]["cache"] and c["1:d"]["suivante"] == "1:t")
chk("accroches : le centre (0 ; 0) ; les quadrants extérieurs et intérieurs à 0°, 180°, 270° ; un coin de l'entaille (74,768 ; 544,894)",
    a_point(acc, "centre", (0, 0)) and all(a_point(acc, "quadrant", (rr * math.cos(math.radians(q)), rr * math.sin(math.radians(q))), angle=q, cercle=ce)
                                           for q in (0, 180, 270) for rr, ce in ((R, "ext"), (r_int, "int")))
    and a_point(acc, "extremite", p0) and a_point(acc, "extremite", (r_int * math.cos(math.pi / 2 - PHI), r_int * math.sin(math.pi / 2 - PHI))))
chk("accroches : à 90°, le milieu de l'arc de l'entaille (0 ; 550) l'emporte sur le quadrant (priorité : milieu avant quadrant)",
    a_point(acc, "milieu", (0, R)) and not a_point(acc, "quadrant", (0, R)))
chk("accroches : les coins des trois entailles (12), les milieux de leurs flancs et de leurs arcs (12)",
    sum(1 for x in acc["points"] if x["type"] == "extremite") == 12 and sum(1 for x in acc["points"] if x["type"] == "milieu") == 12)
ch, _, rch = cotes(SCT.choisir(CHS, "2:largeur", "mesure", "corde"))
Lc = ch["2:largeur"]
chk("« corde » : la cote devient une CORDE de 150 entre ses deux points (distance 150), à 90° ± asin(150/1100)",
    Lc["sorte"] == "corde" and pres(math.hypot(Lc["points"][1][0] - Lc["points"][0][0], Lc["points"][1][1] - Lc["points"][0][1]), 150.0)
    and pres(Lc["angles"][1] - 90.0, math.degrees(math.asin(150 / 1100))) and pres(Lc["max"], 2 * R), Lc)
th_c = 2 * math.asin(150 / 1100)
chk("… et A = (1 − 3θ'/2π)·π(R² − r²) avec θ' = 2·asin(150/1100) : 303,60 cm² (au lieu de 303,74 en arc)",
    pres(rch["A"], (1 - 3 * th_c / (2 * math.pi)) * math.pi * (R ** 2 - r_int ** 2)) and abs(rch["A"] / 100 - 303.60) < 5e-3, rch["A"])
cm_, _, _ = cotes(SCT.choisir(CHS, "2:largeur", "rayon", "moy"))
chk("« moy » : la cote se mesure au rayon moyen 544,9 mm", pres(cm_["2:largeur"]["rayon"], 544.9) and cm_["2:largeur"]["ref"]["rayon"] == "moy")

# ================================================================================================ 3 · membrures
print("\n=== 3 · Trois membrures : entraxe 300, 250 au-dessus des centres")
c, acc, rm = cotes(MEMB)
E_ = c["1:entraxe"]
chk("1:entraxe = 300 au repos, entre les centres (−150 ; 0) et (150 ; 0), mesuré depuis l'axe de symétrie z ; règle pos",
    pres(E_["valeur"], 300.0) and E_["repos"] and proche(E_["points"][0], (-150, 0)) and proche(E_["points"][1], (150, 0))
    and E_["ref"]["type"] == "axe_symetrie" and pres(E_["ref"]["angle"], 90.0) and E_["chemin"] == ["objets", 0, "pos"], E_)
chk("… par mm d'entraxe, le tube gauche part de ½ mm vers la gauche, sa copie de ½ mm vers la droite (aperçu)",
    proche(E_["deplace"][0]["vecteur"], (-0.5, 0)) and proche(E_["deplace"][1]["vecteur"], (0.5, 0)), E_["deplace"])
H_ = c["2:hauteur"]
chk("2:hauteur = 250 au repos : du pied (0 ; 0) sur la ligne des centres au centre du tube haut (0 ; 250), réf. ligne des centres [1,0]–[1,1]",
    H_["valeur"] == 250.0 and H_["repos"] and proche(H_["points"][0], (0, 0)) and proche(H_["points"][1], (0, 250))
    and H_["ref"] == {"type": "ligne_des_centres", "a": [1, 0], "b": [1, 1]} and H_["chemin"] == ["objets", 1, "lien", "hauteur"]
    and proche(H_["deplace"][0]["vecteur"], (0, 1)) and H_["suivante"] == "2:decalage", H_)
chk("2:decalage = 0 : en sélection seulement (au repos quand il n'est pas nul), le long de la ligne des centres",
    c["2:decalage"]["valeur"] == 0.0 and not c["2:decalage"]["repos"] and proche(c["2:decalage"]["deplace"][0]["vecteur"], (1, 0)))
chk("aucune cote y/z pour le tube lié (sa place est son lien) ; le z de la paire n'a pas de pastille (0)",
    "2:y" not in c and "2:z" not in c and "1:y" not in c and c["1:z"]["cache"])
chk("désignations « Ø 50 × 3 » (1:d = 50, t = 3, borne 25) et « Ø 40 × 3 » (2:d = 40)",
    c["1:d"]["valeur"] == 50.0 and c["1:t"]["valeur"] == 3.0 and c["1:t"]["max"] == 25.0 and c["2:d"]["valeur"] == 40.0)
med = [d for d in acc["droites"] if d["type"] == "mediatrice"]
m_bas = [d for d in med if d["a"] == [1, 0] and d["b"] == [1, 1]]
chk("droites : axes y et z ; la médiatrice des deux tubes bas : par (0 ; 0), verticale, a = le tube gauche [1, 0], b = [1, 1]",
    len(med) == 3 and len(m_bas) == 1 and proche(m_bas[0]["point"], (0, 0)) and proche(m_bas[0]["direction"], (0, 1))
    and sum(1 for d in acc["droites"] if d["type"] == "alignement") == 3, acc["droites"])
chk("accroches : les trois centres et les 24 quadrants (3 tubes × 2 cercles × 4)",
    all(a_point(acc, "centre", p) for p in ((-150, 0), (150, 0), (0, 250))) and sum(1 for x in acc["points"] if x["type"] == "quadrant") == 24)

# ================================================================================================ 4 · coupes
print("\n=== 4 · Coupes dans la langue de l'atelier")
HEA = {"version": 2, "objets": [{"id": 1, "forme": {"type": "profil", "famille": "HEA", "nom": "HEA 200"}},
                                {"id": 2, "role": "coupe", "forme": {"type": "demi_plan", "point": [0, 0], "angle": 0, "enleve": "gauche"}, "cibles": [1]}]}
c, _, _ = cotes(HEA)
chk("demi-HEA 200 coupé sur l'axe y, le haut enlevé : « 95 du bas » au repos (la partie gardée, depuis le bord bas de la pièce entière)",
    c["2:du_bas"]["valeur"] == 95.0 and c["2:du_bas"]["repos"] and not c["2:du_haut"]["repos"] and c["2:du_haut"]["valeur"] == 95.0
    and c["2:du_bas"]["points"] == [[100.0, -95.0], [100.0, 0.0]] and c["2:du_bas"]["boite"] == [-100.0, 100.0, -95.0, 95.0], c["2:du_bas"])
d120 = SCT.regler(HEA, "2:du_bas", 120)
c120, _, _ = cotes(d120)
chk("taper 120 « du bas » : la coupe passe à z = 25, elle garde cette cote pour référence",
    d120["objets"][1]["forme"]["point"][1] == 25.0 and d120["objets"][1]["forme"]["ref"] == "du_bas" and c120["2:du_bas"]["valeur"] == 120.0)
d50h = SCT.regler(HEA, "2:du_haut", 50)
c50h, _, _ = cotes(d50h)
chk("taper 50 « du haut » : la coupe passe à z = 45, et « du haut » devient la cote de référence (au repos)",
    d50h["objets"][1]["forme"]["point"][1] == 45.0 and c50h["2:du_haut"]["repos"] and not c50h["2:du_bas"]["repos"])
OBL = copy.deepcopy(HEA)
OBL["objets"].append({"id": 3, "role": "coupe", "forme": {"type": "demi_plan", "point": [50, -95], "angle": 45, "enleve": "droite"}, "cibles": [1]})
c, _, _ = cotes(OBL)
J = c["3:jusqu_au_bord"]
chk("coupe à 45° par le bas de l'aile droite : « 50 jusqu'au bord » au repos, du croisement (50 ; −95) au coin (100 ; −95) ; 45° au repos",
    pres(J["valeur"], 50.0) and J["repos"] and proche(J["points"][0], (50, -95)) and proche(J["points"][1], (100, -95))
    and J["ref"]["bord"] == "bas" and c["3:angle"]["valeur"] == 45.0 and c["3:angle"]["repos"] and J["suivante"] == "3:angle", J)
d30 = SCT.regler(OBL, "3:jusqu_au_bord", 30)
q = d30["objets"][2]["forme"]["point"]
chk("taper 30 « jusqu'au bord » : la coupe croise le bas à (70 ; −95), même angle", proche(q, (70, -95)) and d30["objets"][2]["forme"]["angle"] == 45)
da = SCT.regler(OBL, "3:angle", 30)
chk("taper 30° : la coupe tourne autour de son croisement (50 ; −95)", proche(da["objets"][2]["forme"]["point"], (50, -95)) and da["objets"][2]["forme"]["angle"] == 30.0)
VER = {"version": 2, "objets": [HEA["objets"][0], {"id": 2, "role": "coupe", "forme": {"type": "demi_plan", "point": [60, 0], "angle": 90, "enleve": "gauche"}, "cibles": [1]}]}
c, _, _ = cotes(VER)
chk("coupe verticale à y = 60, la gauche enlevée : « 40 du bord droit » au repos (100 − 60), « 160 du bord gauche » en sélection",
    c["2:du_droit"]["valeur"] == 40.0 and c["2:du_droit"]["repos"] and c["2:du_gauche"]["valeur"] == 160.0 and not c["2:du_gauche"]["repos"])

# ================================================================================================ 5 · régler une cote
print("\n=== 5 · Régler une cote : le moteur applique, la géométrie suit")


def meme(d1, d2):
    a, b = SL.calculer(d1), SL.calculer(d2)
    return all(pres(a[k], b[k], 1e-12, 1e-9) for k in ("A", "yG", "zG", "Iy", "Iz", "Iyz"))


aller_retour = []
for nom, d in (("plat", PLAT), ("chs", CHS), ("membrures", MEMB), ("demi-HEA", HEA), ("oblique", OBL), ("verticale", VER)):
    cc, _, _ = cotes(d)
    for k, x in cc.items():
        if x["editable"] and isinstance(x["valeur"], (int, float)) and x["sorte"] != "angle" or (x["sorte"] == "angle" and k.endswith(":angle")):
            try:
                if not meme(d, SCT.regler(d, k, x["valeur"])):
                    aller_retour.append((nom, k))
            except Exception as e:  # noqa: BLE001
                aller_retour.append((nom, k, repr(e)))
chk("toute cote retapée à sa valeur laisse la section identique (A, G, Iy, Iz, Iyz à 10⁻¹²) — la cote dit vraiment ce que le document règle",
    not aller_retour, aller_retour)
A0 = math.pi * (R ** 2 - r_int ** 2)
chk("« 200 » sur la largeur de l'entaille : les trois suivent, A = (1 − 3·(200/550)/2π)·π(R² − r²) = 288,59 cm²",
    pres(SL.calculer(SCT.regler(CHS, "2:largeur", "200"))["A"], (1 - 3 * (200 / R) / (2 * math.pi)) * A0)
    and abs((1 - 3 * (200 / R) / (2 * math.pi)) * A0 / 100 - 288.59) < 5e-3)
d4 = SCT.regler(CHS, "2:n", 4)
chk("« ×4 » : n = 4, le pas suit (90°, un tour complet reste un tour complet) ; A = (1 − 4θ/2π)·π(R² − r²)",
    d4["objets"][1]["repeter"]["n"] == 4 and d4["objets"][1]["repeter"]["pas"] == 90.0 and pres(SL.calculer(d4)["A"], (1 - 4 * THETA / (2 * math.pi)) * A0))


def entraxe_regle():
    d400 = SCT.regler(MEMB, "1:entraxe", 400)
    r400, m400 = SL.calculer_modele(d400)
    cc, _, _ = cotes(d400)
    return (proche(m400.document["objets"][0]["pos"], (-200, 0), 1e-9) and abs(r400["yG"]) < 1e-9 and pres(r400["zG"], rm["zG"])
            and proche(m400.document["objets"][1]["pos"], (0, 250), 1e-9) and pres(cc["1:entraxe"]["valeur"], 400.0))


chk("« entraxe 400 » : les tubes bas à ±200 (l'axe de symétrie reste), le tube haut reste sur la médiatrice à 250 (y_G = 0, z_G inchangé)",
    entraxe_regle())
d300 = SCT.regler(MEMB, "2:hauteur", "300")
chk("« 300 » sur la hauteur : le tube haut à (0 ; 300)", SL.calculer_modele(d300)[1].document["objets"][1]["pos"] == [0.0, 300.0])
d25 = SCT.regler(MEMB, "2:decalage", "25")
c25, _, _ = cotes(d25)
chk("« décalage 25 » : le tube haut à (25 ; 250), et la cote du décalage s'écrit au repos",
    SL.calculer_modele(d25)[1].document["objets"][1]["pos"] == [25.0, 250.0] and c25["2:decalage"]["repos"])
dprof = SCT.regler(EX.exemple("hea_plat"), "1:profil", "HEB 200")
chk("le nom d'un profilé se règle aussi (HEB 200, famille posée)", dprof["objets"][0]["forme"] == {"type": "profil", "famille": "HEB", "nom": "HEB 200"})
refus = []
for args in ((PLAT, "9:b", 3), (PLAT, "2:hauteur", 3), (MEMB, "2:y", 3), (CHS, "2:largeur", "x")):
    try:
        SCT.regler(*args)
        refus.append(args[1:])
    except Exception:  # noqa: BLE001
        pass
chk("une cote inconnue, un objet sans lien, une pièce liée réglée en y, un nombre illisible : refusés", not refus, refus)

# ================================================================================================ 6 · mutations
print("\n=== 6 · Mutations : chaque règle importante fait rougir un contrôle")


def arc_juste():
    cc, _, _ = cotes(CHS)
    x = cc["2:largeur"]
    return proche(x["points"][0], p0, 1e-9) and x["rayon"] == R and pres(x["corde"], 2 * R * math.sin(PHI))


def entraxe_juste():
    cc, _, _ = cotes(MEMB)
    return pres(cc["1:entraxe"]["valeur"], 300.0) and proche(cc["1:entraxe"]["deplace"][0]["vecteur"], (-0.5, 0))


def coupe_juste():
    cc, _, _ = cotes(HEA)
    return cc["2:du_bas"]["valeur"] == 95.0 and cc["2:du_bas"]["repos"] and SCT.regler(HEA, "2:du_bas", 120)["objets"][1]["forme"]["point"][1] == 25.0


def accroches_justes():
    _, ac, _ = cotes(PLAT)
    return len(ac["points"]) == 24 and a_point(ac, "milieu", (100, 0))


with muter(SCT, "_cotes_entaille", "0.5 * info[\"theta\"]", "info[\"theta\"]"):
    vu = not arc_juste()
chk("mutation « points de mesure à θ au lieu de θ/2 » : la cote d'arc rougit", vu)
with muter(SCT, "_cotes_entaille", "rayon=rho, angles=ag", "rayon=R, angles=ag"):
    vu1 = not arc_juste()
with muter(SCT, "_cotes_entaille", "rho, R, r = info[\"rho\"], info[\"R\"], info[\"r\"]", "rho, R, r = info[\"r\"], info[\"R\"], info[\"r\"]"):
    vu2 = not arc_juste()
chk("mutation « rayon de mesure faux » (le rayon intérieur au lieu du rayon de mesure) : la cote d'arc rougit", vu1 or vu2)
with muter(SCT, "_cotes_repetition", "math.hypot(c1[0] - c0[0], c1[1] - c0[1])", "0.5 * math.hypot(c1[0] - c0[0], c1[1] - c0[1])"):
    vu = not entraxe_juste()
chk("mutation « entraxe = la moitié de la distance des centres » : l'entraxe rougit", vu)
with muter(SCT, "_regler_repetition", "o[\"pos\"] = [SD._net(pied[0] + 0.5 * v * nu[0])", "o[\"pos\"] = [SD._net(pied[0] + v * nu[0])"):
    vu = not entraxe_regle()
chk("mutation « entraxe tapé posé comme la distance à l'axe » : l'entraxe réglé rougit", vu)
with muter(SCT, "analyse_coupe", "\"du_bas\" if e[0] > 0.0 else \"du_haut\"", "\"du_haut\" if e[0] > 0.0 else \"du_bas\""):
    vu = not coupe_juste()
chk("mutation « la cote de référence mesure la chute au lieu de la partie gardée » : la coupe rougit", vu)
with muter(SCT, "_regler_coupe", "P = (q[0], z0 + v)", "P = (q[0], v)"):
    vu = not coupe_juste()
chk("mutation « 120 du bas » posé depuis l'axe au lieu du bord bas : la coupe rougit", vu)
with muter(SCT, "_dedoublonner", "        if g.proche(p):\n            continue\n", ""):
    vu = not accroches_justes()
chk("mutation « deux accroches confondues gardées » : les accroches rougissent", vu)

# ================================================================================================ le contour libre (P13)
# spec § 6.6, parcours P13 (relecture du 07/12/2026 : le contour ne se traçait qu'en segments) — un contour de 4 sommets
# (−50 ; 0), (50 ; 0), (50 ; 50), (−50 ; 50), l'arête du haut cintrée en R = 50 : 100 × 50 + un demi-disque de rayon 50 —
# forme fermée (Huygens-Steiner à la main) : A = 5 000 + π·50²/2 ; z_G = (5 000·25 + 3 927·(50 + 4·50/3π)) / A ;
# I_y = Σ (I propre + A·d²) ; I_z = 100³·50/12 + π·50⁴/8.
CARRE = {"version": 2, "objets": [{"id": 1, "role": "plein", "forme": {"type": "contour", "sommets": [[-50, 0], [50, 0], [50, 50], [-50, 50]],
                                                                       "bulges": [0, 0, 0, 0]}, "pos": [0, 0]}]}
Ar, Ad = 5000.0, math.pi * 50.0 ** 2 / 2.0
zd = 50.0 + 4.0 * 50.0 / (3.0 * math.pi)
A13 = Ar + Ad
zG13 = (Ar * 25.0 + Ad * zd) / A13
Iy13 = 100.0 * 50.0 ** 3 / 12.0 + Ar * (25.0 - zG13) ** 2 + (math.pi / 8.0 - 8.0 / (9.0 * math.pi)) * 50.0 ** 4 + Ad * (zd - zG13) ** 2
Iz13 = 50.0 * 100.0 ** 3 / 12.0 + math.pi * 50.0 ** 4 / 8.0


def p13(doc) -> bool:
    r = SL.calculer(doc)
    return (r["ok"] and abs(r["A"] / A13 - 1) < 1e-12 and abs(r["yG"]) < 1e-9 and abs(r["zG"] - zG13) < 1e-9
            and abs(r["Iy"] / Iy13 - 1) < 1e-12 and abs(r["Iz"] / Iz13 - 1) < 1e-12)


d13 = SCT.regler(CARRE, "1:R2", 50)
r13 = SL.calculer(d13)
chk(f"P13 : l'arête du haut tapée « R 50 » → A {A13 / 100:.2f} cm², G (0,00 ; {zG13:.2f}), I_y {Iy13 / 1e4:.2f}, I_z {Iz13 / 1e4:.2f} cm⁴ "
    "(la forme fermée, 10⁻¹²) — arc vers l'extérieur, bulge 1", p13(d13) and d13["objets"][0]["forme"]["bulges"][2] == 1.0,
    (r13["A"], r13["zG"], r13["Iy"], r13["Iz"], d13["objets"][0]["forme"]["bulges"]))
chk("P13 : la poignée du milieu de l'arête tirée à (0 ; 100) donne le même arc (bulge = 2 · flèche / corde)", p13(SCT.cintrer(CARRE, 1, 2, [0, 100], 1.0)))
chk("P13 : ramenée à moins de la tolérance de la corde, l'arête redevient droite", SCT.cintrer(d13, 1, 2, [0.3, 50.6], 1.0)["objets"][0]["forme"]["bulges"][2] == 0.0)
chk("P13 : « R 0 » redresse l'arête ; R < corde/2 est refusé avec la borne (« R ≥ 50 mm »)",
    SCT.regler(d13, "1:R2", 0)["objets"][0]["forme"]["bulges"][2] == 0.0 and _refus(lambda: SCT.regler(CARRE, "1:R2", 20), "R ≥ 50"))
dd13 = SCT.regler(SCT.regler(CARRE, "1:y0", -60), "1:z0", -5)
chk("la table « Sommets » : y et z d'un sommet se tapent (repère de la section)", dd13["objets"][0]["forme"]["sommets"][0] == [-60.0, -5.0], dd13["objets"][0]["forme"]["sommets"])
dt13 = dict(CARRE, objets=[dict(CARRE["objets"][0], pos=[100, 20], rot=90.0)])
g0 = SCT.regler(dt13, "1:y0", 75.0)
gy = [c for c in SCT.cotes(SL.calculer_modele(g0)[1]) if c["cle"] == "1:y0"][0]["valeur"]
chk("contour déplacé et tourné de 90° : la table parle dans le repère de la SECTION (« y0 = 75 » relu 75)", abs(gy - 75.0) < 1e-9, gy)
cc13 = {c["cle"]: c for c in SCT.cotes(SL.calculer_modele(d13)[1])}
chk("les cotes du contour : y, z de chaque sommet, R de chaque arête (« R 50 » sur l'arc, sans pastille sur un segment), chaînées y → z → R",
    cc13["1:R2"]["valeur"] == 50.0 and not cc13["1:R2"]["cache"] and cc13["1:R0"]["valeur"] is None and cc13["1:R0"]["cache"]
    and cc13["1:y0"]["suivante"] == "1:z0" and cc13["1:z0"]["suivante"] == "1:R0" and cc13["1:R0"]["suivante"] == "1:y1"
    and cc13["1:R2"]["poignee"] == [0.0, 100.0], {k: (v["valeur"], v["cache"]) for k, v in cc13.items() if k[2:3] in "yzR"})
with muter(SCT, "_regler_contour", "                signe = 1 if aire2 > 0.0 else -1", "                signe = -1 if aire2 > 0.0 else 1"):
    vu = not p13(SCT.regler(CARRE, "1:R2", 50))
chk("mutation « l'arc tapé vers l'intérieur » : P13 rougit", vu)
with muter(SCT, "_regler_contour", "math.tan(math.asin(min(1.0, c / (2.0 * v))) / 2.0)", "math.tan(math.asin(min(1.0, c / (2.0 * v))))"):
    vu = not p13(SCT.regler(CARRE, "1:R2", 50))
chk("mutation « bulge = tan(θ/2) au lieu de tan(θ/4) » : P13 rougit", vu)
with muter(SCT, "cintrer", "2.0 * fl / c", "fl / c"):
    vu = not p13(SCT.cintrer(CARRE, 1, 2, [0, 100], 1.0))
chk("mutation « bulge = flèche / corde » : la poignée rougit", vu)
chk("le moteur est rétabli après les mutations", arc_juste() and entraxe_juste() and coupe_juste() and accroches_justes() and entraxe_regle())

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
