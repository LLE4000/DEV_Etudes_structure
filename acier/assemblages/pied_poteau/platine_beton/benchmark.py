# -*- coding: utf-8 -*-
"""Benchmark du pied de poteau : EXEMPLES PUBLIÉS rejoués (BENCH), CALCULS
MANUELS INDÉPENDANTS, formule par formule, sur le cas par défaut (VAL-A) et
la répartition élastique de l'exemple de l'étude du 30/10/2026 (VAL-B, massif
large : fjd = 34 MPa) — l'étude l'avait chiffrée, comme le domaine, sans ce
module. Ses valeurs prenaient pour une tige la raideur de deux (k16 vaut pour
une rangée) : VAL-B est recalculée depuis le 24/12/2026 par une grille de
ressorts de 1 mm, hors du moteur, avec E·As/Lb par tige (avant : p max
14,9 MPa, C = 349,6 kN en (57 ; 115), T = 49,6 kN — la même grille les
retrouve avec la raideur double).

Les exemples publiés (lot de clôture, 27/11/2026) : MSB Part 5 §6.5 et SCI
P358, exemples 1 à 3 des pieds de poteau (compression centrée, appui direct :
fjd, épaisseur minimale de la platine) ; SCI P398, annexe E, exemple E.1
(N + M : bande c, tronçon en T comprimé, aile du poteau, charnière droite
0,5·bp, tronçon en T tendu). Leurs chiffres sont dans
docs/validation/exemples_publies.json, COPIÉS des guides avec leur page —
aucun nombre n'est reconstitué de mémoire, aucun guide n'est dans le dépôt.
Seuils : écart ≤ 1 % sur une valeur publiée, sinon un écart EXPLIQUÉ (modèle
plus sévère du moteur, arrondi du guide) ; ≤ 0,5 % sur un calcul manuel
(formules exactes), sinon « À CONTRÔLER ».
"""
import json
import math
import os

from acier.assemblages import materiau as MT    # ce que chaque cas dit de son matériau (texte_exemple)
from acier.js import mx
from .moteur import compute

PI = math.pi
FICHES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "docs", "validation",
                      "exemples_publies.json")

# Validation croisée indépendante du 31/10/2026 (tools/validation_pied_poteau.py,
# rapport docs/validation/pied_poteau_validation_2026-10-31.md) : écarts
# maximaux du moteur à une grille de ressorts (répartition) et à un programme
# linéaire (domaine) sur 40 configurations, 468 directions. Mesure datée.
VALIDATION_CROISEE = dict(
    date="31/10/2026", configurations=40, directions=468,
    ecarts=[("Résultante comprimée C (grille de ressorts, pas 4 mm)", "0,012 %", "0,2 %"),
            ("Position de C", "0,03 mm", "1 mm"),
            ("Pression maximale", "0,020 %", "0,5 %"),
            ("Effort de chaque tige (rapporté à T max)", "0,29 ‰", "5 ‰"),
            ("Fonction d'appui du domaine (polygone / programme linéaire)", "0,042 %", "1 %"),
            ("Capacité sur le rayon (moteur / programme linéaire)", "0,042 %", "1 %"),
            ("Niveau 1 au-delà du programme linéaire", "0 direction / 468", "0")],
    figures=["pied_validation_A_repartition.png", "pied_validation_B_domaines.png", "pied_validation_ecarts.png"],
    rapport="docs/validation/pied_poteau_validation_2026-10-31.md")


def _valeur(R, cle):
    """Lecture d'une grandeur du moteur désignée par une fiche : « fjd »,
    « ck:ncp » (Rd), « ed:ncp » (Ed), « FC_Rd:x+ » (N → kN), « MRd1:x+ »,
    « zC:x+ » (mm), « kN:Ft_EC3 » (force de R, N → kN), « plaque:t_N »
    (épaisseurs requises), « rangee:0:FT_Rd » (N → kN), « rangee:0:Mpl1 »
    (N·mm → kNm), « rangee:0:leff1 » (mm)."""
    if cle.startswith("ck:"):
        return R.ck[cle[3:]].Rd
    if cle.startswith("ed:"):
        return R.ck[cle[3:]].Ed
    if cle.startswith("FC_Rd:"):
        return R.FC_Rd[cle[6:]] / 1e3
    if cle.startswith("MRd1:"):
        return R.MRd1[cle[5:]]
    if cle.startswith("zC:"):
        return R.zC[cle[3:]]
    if cle.startswith("kN:"):
        return R[cle[3:]] / 1e3
    if cle.startswith("plaque:"):
        return R.plaque[cle[7:]]
    if cle.startswith("rangee:"):
        _, i, k = cle.split(":")
        v = R.rangees[int(i)][k]
        return v / 1e3 if k.startswith("FT") else (v / 1e6 if k.startswith("Mpl") else v)
    return R[cle]


def fiches_publiees():
    """Les fiches d'exemples publiés (docs/validation/exemples_publies.json) :
    celles qui sont complètes alimentent BENCH, les autres sont listées
    « à compléter »."""
    try:
        with open(FICHES, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    return list(data.get("fiches", []))


def _bench_depuis_fiches():
    out = []
    for f in fiches_publiees():
        if not f.get("complet") or not f.get("rows"):
            continue
        rows = []
        for page, lab, ref, cle, unit, exp in f["rows"]:
            if ref is None:
                continue
            rows.append([page, lab, float(ref), (lambda R, c=cle: _valeur(R, c)), unit, exp])
        out.append(dict(id=f["id"], titre=f["titre"], data=f.get("data", ""), inp=dict(f.get("inp", {})), rows=rows))
    return out


def rd(k):
    return lambda R: R.ck[k].Rd


def ed(k):
    return lambda R: R.ck[k].Ed


def va(k):
    return lambda R: R[k]


SRC = dict(
    titre="Exemples publiés rejoués (MSB Part 5 §6.5 ; SCI P358, pieds de poteau, exemples 1 à 3 ; SCI P398, exemple "
          "E.1) et calculs manuels (VAL-A, VAL-B)",
    org="ArcelorMittal / Peiner Träger / Corus (2008) ; SCI / BCSA (2013, 2014) ; Bureau d'Études Valens — étude de "
        "méthode du 30/10/2026 (docs/assemblages/PIED_POTEAU_ETUDE.md)",
    annee="2008 – 2026",
    norme="EN 1993-1-8:2005 §6.2.5, §6.2.4, §6.2.8, §6.2.2 ; EN 1992-1-1 §6.7 ; EN 1992-4:2018 §7.2 ; "
          "γM0 = 1,00 (ANB), γM2 = 1,25, γMc = 1,5, αcc = 0,85 (hypothèse)",
    url="")

BENCH = _bench_depuis_fiches()

NOCOVER = [
    ["Ce que les exemples publiés ne chiffrent pas",
     "Les cinq exemples rejoués ancrent fjd, la bande c, l'épaisseur minimale de la platine, le tronçon en T comprimé, "
     "l'aile du poteau et le tronçon en T tendu d'un pied UNIAXIAL. Aucun ne vérifie les tiges au cisaillement (ils "
     "comptent sur le frottement), ni le béton d'ancrage (EN 1992-4), ni la flexion biaxiale ; leurs cordons ne "
     "reprennent que l'effort tranchant, sur une longueur choisie (le moteur vérifie le contour entier). Ces lignes "
     "restent ancrées par VAL-A (calcul manuel) et par la validation croisée indépendante (ci-dessous)."],
    ["Flexion biaxiale (niveau 2, domaine exact)",
     "Validée NUMÉRIQUEMENT le 31/10/2026 contre un programme linéaire (écart 0,04 %) : le domaine est bien "
     "l'exact du modèle. Le MODÈLE (bloc fjd, tiges à leur résistance) reste une borne inférieure non codifiée : "
     "le niveau 1 garde le verdict."],
    ["Tiges de coin et latérales (longueur efficace plafonnée)",
     "Aucune source publiée, aucune validation numérique ici : il y faut un calcul de plaque élasto-plastique "
     "hors outil. Modèle d'ingénieur signalé en alerte."],
    ["Profils creux circulaires (CHS), raidisseurs, bêche",
     "Hors V1 : l'aire efficace d'un CHS est un anneau (pas une union de rectangles) et aucun tableau de l'EC3 ne "
     "donne la longueur efficace d'un tronçon en T autour d'un tube."],
]

# --- VAL-A : cas par défaut, recalculé à la main (N, mm, MPa)
_fcd = 0.85 * 30 / 1.5
_ratio = math.sqrt(900 * 900 / (500 * 500))                 # Ac0 = platine, Ac1 = 900 × 900 (massif, 3·Ac0 et hc non atteints)
_fjd = 2 / 3 * _fcd * _ratio
_c = 25 * math.sqrt(345 / (3 * _fjd * 1.0))
_A_eff = 2 * (300 + 2 * _c) * (14 + 2 * _c) + (8.5 + 2 * _c) * (290 - 2 * 14 - 2 * _c)
_NRd = _fjd * _A_eff / 1000
_m = 200 - 145 - 0.8 * 8 * math.sqrt(2)
_leff1 = 2 * 0.25 * 300                                     # tiges de coin : plafond 0,25·b par tige
_Mpl1 = 0.25 * _leff1 * 25 ** 2 * 345 / 1.0
_Lb = 8 * 24 + 30 + 25 + 0.6 * 24
_Lb_star = 8.8 * _m ** 3 * 353 / (_leff1 * 25 ** 3)
_Ft_EC3 = 0.9 * 800 * 353 / 1.25 / 1000
_NRd_s = 353 * 800 / max(1.4, 1.2 * 800 / 640) / 1000
_FT_row = min(2 * _Mpl1 / _m / 1000, 2 * min(_Ft_EC3, _NRd_s))   # Lb > Lb* : mode 1-2 sans effet de levier
_F2vb = (0.44 - 0.0003 * 640) * 800 * 353 / 1.25 / 1000
_N0 = 7.7 * math.sqrt(30) * 300 ** 1.5
_T1, _T2 = 30.37, 1.55                                       # tiges (−200 ; −200) et (200 ; −200) : grille de ressorts autonome
_eN = 200 * (_T1 - _T2) / (_T1 + _T2)
_cone = _N0 * (900 * 700) / (900 * 900) * (0.7 + 0.3 * 250 / 450) / (1 + 2 * _eN / 900) / 1.5 / 1000
_pull = 7.5 * PI / 4 * (40 ** 2 - 24 ** 2) * 30 / 1.5 / 1000
_lf = min(300, 12 * 24)
_alpha, _beta = 0.1 * math.sqrt(_lf / 250), 0.1 * (24 / 250) ** 0.2
_V0 = 1.7 * 24 ** _alpha * _lf ** _beta * math.sqrt(30) * 250 ** 1.5
_edge = _V0 * (900 * 375) / (4.5 * 250 ** 2) * (0.7 + 0.3 * 250 / 375) / 1.5 / 1000
_pry = 2 * _N0 * 1.0 * (0.7 + 0.3 * 250 / 450) / 1.5 / 1000
_FC = _fjd * (300 + 2 * _c) * (14 + 2 * _c) / 1000
_zC = 145 - 7
_M1x = ((300 + _FT_row) * _zC + _FT_row * 200) / 1000           # tiges à leur résistance (N + ΣT ≤ FC,Rd)
_zCy = (150 + _c) / 2
_M1y = ((300 + _FT_row) * _zCy + _FT_row * 200) / 1000

VALID = [
    dict(id="VAL-A", titre="Cas par défaut (HEA 300, platine 500×500×25 S355, 4 × M24 8.8 en coin, C30/37, "
                           "massif 900×900×600, N = 300 kN, Mx = 50 kNm, My = 30 kNm, Vy = 40 kN)",
         inp={}, rows=[
        ["fjd = βj·fcd·√(Ac1/Ac0), Ac0 = platine, Ac1 = massif", _fjd, 20.40, va("fjd"), "MPa"],
        ["c = tp·√(fy/(3·fjd·γM0)), fy = 345 (tp = 25 > 16)", _c, 59.36, va("c"), "mm"],
        ["Aeff = 2 ailes + âme élargies de c (dans la platine)", _A_eff, 129367, va("A_eff"), "mm²"],
        ["NRd = fjd·Aeff", _NRd, 2639.1, rd("ncp"), "kN"],
        ["Tronçon en T de coin : m = 200 − 145 − 0,8·a·√2", _m, 45.95, lambda R: R.rangees[0]["m"], "mm"],
        ["Σleff,1 plafonnée à 0,25·b par tige (coin)", _leff1, 150, lambda R: R.rangees[0]["leff1"], "mm"],
        ["Lb* = 8,8·m³·As/(Σleff,1·tp³) (< Lb = 261 : sans effet de levier)", _Lb_star, 128.6,
         lambda R: R.rangees[0]["Lb_star"], "mm"],
        ["FT,Rd rangée = min(2·Mpl,1/m ; 2·Ft,anc)", _FT_row, 351.96, lambda R: R.rangees[0]["FT_Rd"] / 1000, "kN"],
        ["Ft,Rd = 0,9·fub·As/γM2 (Tableau 3.4)", _Ft_EC3, 203.33, lambda R: R.Ft_EC3 / 1000, "kN"],
        ["NRd,s = As·fuk/γMs,N, γMs,N = 1,2·fuk/fyk = 1,5 (EN 1992-4)", _NRd_s, 188.27, rd("ta"), "kN"],
        ["F2,vb,Rd = αb·fub·As/γM2, αb = 0,44 − 0,0003·fyb", _F2vb, 56.03, lambda R: R.F2vb / 1000, "kN"],
        ["Cône : N⁰Rk,c·(Ac,N/A⁰c,N)·ψs,N·ψec,N/γMc (deux tiges tendues, 30,4 et 1,6 kN : Ac,N = 900 × 700, eN = 181 mm)",
         _cone, 70.27, rd("cone"), "kN"],
        ["Arrachement : k2·Ah·fck/γMc (k2 = 7,5, dh = 40)", _pull, 120.64, rd("pull"), "kN"],
        ["Bord : V⁰Rk,c·(Ac,V/A⁰c,V)·ψs,V/γMc (c1 = 250, rangée de 2 à 400)", _edge, 53.13, rd("edge"), "kN"],
        ["Pry-out : k8·NRk,c(groupe)/γMc (k8 = 2)", _pry, 253.23, rd("pry"), "kN"],
        ["Niveau 1, axe x : (N + ΣT)·zC + ΣT·zT, zC = h/2 − tf/2", _M1x, 160.36, lambda R: R.MRd1["x+"], "kNm"],
        ["Niveau 1, axe y : zC = (b/2 + c)/2 (demi-bandes d'aile)", _M1y, 138.64, lambda R: R.MRd1["y+"], "kNm"]]),
    dict(id="VAL-B", titre="Répartition élastique de l'exemple de l'étude (grille de ressorts autonome, 24/12/2026) — massif "
                           "large, fjd = 34 MPa, c = 46 mm, kc = Ecm/(1,275·√(beff·leff)), kb = E·As/Lb par tige",
         inp=dict(bc_u=3000, lc_u=3000, hc_u=2000), rows=[
        ["fjd (√(Ac1/Ac0) plafonné à 3)", 34.0, 34.0, va("fjd"), "MPa"],
        ["c", 46.0, 46.0, lambda R: round(R.c, 1), "mm"],
        ["Pression maximale (coin comprimé)", 17.3, 17.3, lambda R: round(R.pmax, 1), "MPa"],
        ["Résultante comprimée C", 336.1, 336.1, lambda R: round(R.C, 1), "kN"],
        ["Position xC", 68.0, 68.0, lambda R: round(R.xC), "mm"],
        ["Position yC", 127.0, 127.0, lambda R: round(R.yC), "mm"],
        ["Tige tendue (−200 ; −200)", 35.9, 35.9, lambda R: round(R.tiges[0]["T"], 1), "kN"],
        ["Sa voisine (200 ; −200)", 0.2, 0.2, lambda R: round(R.tiges[1]["T"], 1), "kN"],
        ["Les deux autres tiges", 0.0, 0.0, lambda R: round(sum(t["T"] for t in R.tiges[2:]), 3), "kN"]]),
]


def run_bench():
    """Rejoue les exemples publiés (fiches complètes) et les calculs manuels ;
    retourne ``bench``, ``valid``, ``worst``, ``ok`` et ``statut``. ``worst``
    est le plus grand écart NON expliqué (un écart expliqué — modèle plus
    sévère, arrondi du guide — est affiché avec son explication)."""
    out, worst, n_unexp = [], 0.0, 0
    for b in BENCH:
        R = compute(b["inp"])
        rows = []
        for r in b["rows"]:
            v = r[3](R)
            ec = (v - r[2]) / r[2] if r[2] else 0.0
            a = abs(ec)
            st = "OK" if a <= 0.01 else ("Écart expliqué" if r[5] else "À expliquer") if a <= 0.03 \
                else ("Écart > 3 % documenté" if r[5] else "À vérifier")
            if a > 0.01 and not r[5]:
                n_unexp += 1
            if not r[5]:
                worst = mx(worst, a)
            rows.append(dict(page=r[0], lab=r[1], ref=r[2], val=v, unit=r[4], ec=ec, st=st, exp=r[5]))
        out.append(dict(id=b["id"], titre=b["titre"], data=MT.avec_exemple(b["data"], R, MT.SOURCE_TABLE), rows=rows))
    nv, val = 0, []
    for c in VALID:
        R = compute(c["inp"])
        rows = []
        for lab, main, ref, fn, unit in c["rows"]:
            v = fn(R)
            ec = (v - main) / main if main else abs(v)
            ok = abs(ec) <= 0.005
            nv += 0 if ok else 1
            worst = mx(worst, abs(ec))
            rows.append(dict(lab=lab, main=main, ref=ref, val=v, unit=unit, ec=ec, ok=ok))
        val.append(dict(id=c["id"], titre=MT.avec_exemple(c["titre"], R, MT.SOURCE_TABLE), rows=rows))
    ok = n_unexp == 0 and nv == 0
    statut = ("VALIDÉ" if BENCH else "VALIDÉ (calculs manuels et validation croisée, aucun exemple publié)") \
        if ok else "À CONTRÔLER"
    return dict(bench=out, valid=val, worst=worst, ok=ok, statut=statut,
                fiches=[f for f in fiches_publiees() if not f.get("complet")], croisee=VALIDATION_CROISEE)
