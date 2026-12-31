# -*- coding: utf-8 -*-
"""Les BRANCHES RARES : des chemins du site qu'aucune autre suite ne parcourait (audit d'après migration, 30/12/2026,
docs/site/mesures/2026-12-30_audit_apres_migration.md : 48 unités jamais exécutées). Celles que l'utilisateur peut
atteindre sont jouées ici, chacune contre une valeur connue d'avance — jamais contre ce que le code rend aujourd'hui :

  1. la note riche dont un groupe insécable est plus large que sa ligne : coupé à son insécable, rien ne se perd ;
  2. une courbe de Bézier dans un dessin repris par la note (« C », « Q », absolues et relatives) : ses points sont ceux
     de la formule ;
  3. un engin sur chenilles : deux chenilles, un bras par stabilisateur, aux bonnes places ;
  4. une fente plus large que le diamètre intérieur d'un tube : refusée, avec ses deux nombres ;
  5. « Retirer la demande » d'un loueur : le dossier la perd, l'historique le dit, une seconde fois ne fait rien ;
  6. un tableau de calcul trop large pour sa colonne : la formule la plus large se replie, entière.

    python3 tests/test_branches_rares.py"""
import copy
import datetime as dt
import json
import math
import os
import re
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.note_a3 import page as P  # noqa: E402
from acier.note_a3 import tableau_calcul as TC  # noqa: E402
from grues.prix import import_loueur as IL  # noqa: E402
from ndc_pdf import charte as CHARTE  # noqa: E402
from ndc_pdf import riche as RI  # noqa: E402
from ndc_pdf import svg as SV  # noqa: E402
from ndc_pdf.kit import Doc, Frame  # noqa: E402
from ndc_pdf.styles import Encre  # noqa: E402
from plancher.charges import symboles as SY  # noqa: E402
from rdm import section_formes as SF  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def proche(a, b, tol=1e-9):
    return abs(a - b) <= tol


# ------------------------------------------------------------------ 1 · le repli de secours du texte riche
INS = "\u00a0"
S = Encre()
MESURE = Doc(None, (595.0, 842.0))                  # (le document de mesure : il inscrit les polices des notes)
GROUPE = INS.join(["trois", "cent", "quarante", "mètres", "linéaires", "comptés"])          # un seul mot pour la ligne
LIGNES = RI.envelopper(GROUPE, S.f_b, 8.0, 7.0, 70.0)
TEXTES = [RI.texte_jetons(l) for l in LIGNES]
chk("un groupe insécable plus large que sa ligne passe à la ligne à une insécable : plusieurs lignes, chacune dans la largeur",
    len(LIGNES) >= 2 and all(RI.largeur_ligne(l, S.f_b, 8.0, 7.0) <= 70.01 for l in LIGNES), TEXTES)
chk("et rien ne s'y perd : les lignes mises bout à bout redonnent les six mots, dans l'ordre",
    " ".join(TEXTES).replace(INS, " ").split() == GROUPE.split(INS), TEXTES)


# ------------------------------------------------------------------ 2 · les courbes de Bézier d'un dessin
def bezier3(p, t):
    return tuple((1 - t) ** 3 * p[0][i] + 3 * (1 - t) ** 2 * t * p[1][i] + 3 * (1 - t) * t * t * p[2][i] + t ** 3 * p[3][i] for i in (0, 1))


C3 = SV._chemin("M 0 0 C 0 10 10 10 10 0")[0][0]
chk("« C » : dix segments, du point de départ au point d'arrivée, le milieu à (5 ; 7,5)",
    len(C3) == 11 and C3[0] == (0.0, 0.0) and C3[-1] == (10.0, 0.0) and proche(C3[5][0], 5.0) and proche(C3[5][1], 7.5), C3)
chk("« C » : chaque point est celui de la formule de Bernstein",
    all(proche(C3[k][i], bezier3([(0, 0), (0, 10), (10, 10), (10, 0)], k / 10)[i]) for k in range(1, 11) for i in (0, 1)), C3)
Q2 = SV._chemin("M 0 0 Q 10 20 20 0")[0][0]
chk("« Q » : le sommet de la parabole à (10 ; 10), symétrique", len(Q2) == 11 and proche(Q2[5][0], 10.0) and proche(Q2[5][1], 10.0)
    and all(proche(Q2[k][1], Q2[10 - k][1]) and proche(Q2[k][0] + Q2[10 - k][0], 20.0) for k in range(11)), Q2)
for nom, absolu, relatif in (("c", "M 5 7 C 5 17 15 17 15 7 L 0 0", "M 5 7 c 0 10 10 10 10 0 L 0 0"), ("q", "M 5 7 Q 15 27 25 7", "M 5 7 q 10 20 20 0")):
    A, R_ = SV._chemin(absolu)[0][0], SV._chemin(relatif)[0][0]
    chk(f"« {nom} » relatif au point courant : les points de la commande absolue", len(A) == len(R_)
        and all(proche(a[i], b[i]) for a, b in zip(A, R_) for i in (0, 1)), (A, R_))

# ------------------------------------------------------------------ 3 · l'engin sur chenilles
APPUIS = [{"dx": sx * 1.5, "dy": sy * 1.2} for sx in (-1, 1) for sy in (-1, 1)]
SVG = SY.symbole({"type_appuis": "chenilles", "appuis": APPUIS, "silhouette": {"longueur": 2.8, "largeur": 0.9, "fleche": 3.2}})
RECTS = [{k: float(v) for k, v in re.findall(r'(?<![-\w])(x|y|width|height)="(-?[\d.]+)"', t)} for t in re.findall(r"<rect[^>]*>", SVG)]
LONGS = [r for r in RECTS if proche(r["width"], 2800.0, 0.6)]
chk("un engin sur chenilles : deux chenilles de sa longueur (2,80 m), de part et d'autre de l'axe, et un caisson plus court",
    len(RECTS) == 3 and len(LONGS) == 2 and proche(sum(r["y"] + r["height"] / 2 for r in LONGS), 0.0, 0.6)
    and all(abs(r["y"] + r["height"] / 2) > 300 for r in LONGS), RECTS)
POLYS = [[tuple(float(v) for v in p.split(",")) for p in pts.split()] for pts in re.findall(r'<polygon points="([^"]+)"', SVG)]


def touche(appui):
    """Un bras finit sur l'appui : le milieu d'un de ses petits côtés y est (mm)."""
    x, y = appui["dx"] * 1e3, appui["dy"] * 1e3
    return sum(1 for p in POLYS for i in range(len(p)) if math.hypot((p[i][0] + p[(i + 1) % len(p)][0]) / 2 - x, (p[i][1] + p[(i + 1) % len(p)][1]) / 2 - y) < 1.5)


chk("un bras par stabilisateur, qui finit sur lui ; et la flèche, jusqu'à 3,20 m", len(POLYS) == 5 and all(touche(a) == 1 for a in APPUIS)
    and proche(max(x for p in POLYS for x, _ in p), 3200.0, 0.6), POLYS)


# ------------------------------------------------------------------ 4 · la fente plus large que le tube
def refus(**f):
    try:
        SF.entaille(f, 50.0, 40.0)
    except SF.ErreurForme as e:
        return str(e)
    return ""


R_FENTE = refus(angle=0, largeur=85.0, mesure="corde", flancs="paralleles")
chk("un tube 100 × 10, une fente de 85 mm à flancs parallèles : refusée, ses 85 mm et les 80 mm du diamètre intérieur écrits",
    "85" in R_FENTE and "80" in R_FENTE and "diamètre intérieur" in R_FENTE, R_FENTE)
chk("à 80 mm tout juste, refusée aussi ; à 79 mm, acceptée", bool(refus(angle=0, largeur=80.0, mesure="corde", flancs="paralleles"))
    and not refus(angle=0, largeur=79.0, mesure="corde", flancs="paralleles"))

# ------------------------------------------------------------------ 5 · la demande retirée
BASE = json.load(open(os.path.join(ICI, "donnees", "prix_grues_base_test.json"), encoding="utf-8"))
JOUR = dt.date(2026, 12, 30)
AVANT = copy.deepcopy(BASE)
IL.marquer_demande(BASE, "Loueur A", 2027, "TT", "2027-01-31", "TT", JOUR)
chk("la demande envoyée est au dossier", BASE["dossiers"]["Loueur A"]["demande"]["annee"] == 2027)
N_HIST = len(BASE.get("historique") or [])
DIT = IL.annuler_demande(BASE, "Loueur A", "TT", JOUR)
chk("« Retirer la demande » : le dossier la perd, l'écran le dit, l'historique garde une ligne de plus",
    "demande" not in BASE["dossiers"]["Loueur A"] and DIT == "Loueur A : demande retirée" and len(BASE["historique"]) == N_HIST + 1
    and "annulée" in json.dumps(BASE["historique"], ensure_ascii=False), (DIT, BASE["dossiers"].get("Loueur A")))
FIGE = json.dumps(BASE, ensure_ascii=False, sort_keys=True)
chk("une seconde fois, ou pour un loueur sans dossier : rien ne change", IL.annuler_demande(BASE, "Loueur A", "TT", JOUR) == "Aucune demande en cours"
    and IL.annuler_demande(BASE, "Loueur B", "TT", JOUR) == "Aucune demande en cours" and json.dumps(BASE, ensure_ascii=False, sort_keys=True) == FIGE)
chk("ni les prix ni les grues n'ont bougé", all(BASE[k] == AVANT[k] for k in AVANT if k not in ("dossiers", "historique")),
    [k for k in AVANT if k not in ("dossiers", "historique") and BASE[k] != AVANT[k]])


# ------------------------------------------------------------------ 6 · le tableau de calcul trop large
class _Note:
    """Ce que ``tableau_calcul.dessiner`` lit de la mise en page : le style et la liste des avertissements."""

    def __init__(self):
        self.S, self.warnings, self.tableaux_imprimes = S, [], []


def mesurer(largeur):
    note, vues = _Note(), []
    vraie = TC._Colonne.replier

    def espion(self):
        r = vraie(self)
        vues.append((r, list(self.formule), self.largeur))
        return r
    TC._Colonne.replier = espion
    try:
        h = TC.dessiner(note, MESURE, Frame(40.0, 700.0, largeur, 40.0), TAB, dessiner=False)
    finally:
        TC._Colonne.replier = vraie
    return h, vues, note.warnings


FORMULE = "R·(bras + Δx) + N·(excentricité + Δz)"
TAB = P.TableauCalcul(colonnes=[P.Colonne("V", "", "kN"), P.Colonne("M", FORMULE, "kN·m"), P.Colonne("W", "b·h²/6", "cm³")],
                      rangees=[P.Rangee("1", ["12,5", "1,234", "45,6"], "61,2 %", True), P.Rangee("2", ["8,0", "0,987", "45,6"], "48,9 %", True)],
                      entete="Coupe", taux="η = σ/f")
H_LARGE, V_LARGE, _ = mesurer(500.0)
H_ETROIT, V_ETROIT, _ = mesurer(190.0)
PLIEES = [v for v in V_ETROIT if v[0]]
chk("un tableau qui tient ne replie rien ; à l'étroit, la formule la plus large passe sur deux lignes",
    not V_LARGE and PLIEES and len(PLIEES[0][1]) == 2, (V_LARGE, V_ETROIT))
chk("la formule repliée est entière, coupée à une espace, et sa colonne plus étroite", bool(PLIEES) and " ".join(PLIEES[0][1]) == FORMULE
    and PLIEES[0][2] < MESURE.w(FORMULE, S.f_b, TC.S_ENTETE) - 0.5, PLIEES)
chk("l'en-tête prend une ligne de plus, rien d'autre", bool(PLIEES) and proche(H_ETROIT - H_LARGE, TC.LEAD_ENTETE, 1e-6), (H_LARGE, H_ETROIT))
COLONNE = TC._Colonne(MESURE, S.f_b, "M =", "M/W", "MPa", ["1,2"])
chk("une formule sans espace permise ne se replie pas, et reste entière", COLONNE.replier() is False and COLONNE.formule == ["M/W"], COLONNE.formule)
chk("les notes nomment leurs polices par la charte (le gras du tableau est celui de la charte)", TC.BOLD == CHARTE.GRAS)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom_, info_ in KO:
    print("   -", nom_, "|", str(info_)[:300])
sys.exit(1 if KO else 0)
