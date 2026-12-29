# -*- coding: utf-8 -*-
"""Les ÉTIQUETTES CHIFFRÉES de la vue en plan du pied de poteau (vérification complète et platine à la main) : aucune
n'en couvre une autre, aucune tige ne la couvre (NA3 4/7, 12/12/2026).

Ce qui a été VU sur les notes A3 : au cas BM2 (4 files à 150 mm), les quatre « T = 166 kN » se couvraient — le cadre
de l'étiquette suivante masquait le « kN » de la précédente — et « C = 1015 kN » passait sous deux tiges ; à VAL-M2
(platine à la main), les « T = 25 kN » se chevauchaient. Les défauts étaient déjà sur la note A4 et à l'écran
(b58c506) : la colonne du dessin de l'A3 les a seulement montrés en grand. Le contrôle des chevauchements des notes
(texte contre texte, ``test_note_a3``) ne voyait pas BM2 : le texte ne touche pas le texte, c'est le CADRE de
l'étiquette, son halo, qui le couvre. On mesure donc ce que l'œil voit : le cadre de chaque étiquette chiffrée
(« C = », « T = », « mEd », « m = ») contre les autres cadres (l'étiquette des efforts de l'écran comprise) et contre
les rondelles des tiges. Le balayage a trouvé, en plus, à l'écran : l'étiquette des efforts sur les « T = » des tiges
du haut (VAL-M1, VAL-M2, une rangée tendue serrée), et « m = 61 » au bord des rondelles (VAL-M2, écran et A4).

Garanties (chacune rougit si on retire la correction) :
  1. aucune étiquette chiffrée n'en couvre une autre ni n'est couverte par une rondelle — à l'écran, sur la note A4
     et sur les vues que la note A3 imprime (à 7 pt) — pour le défaut des deux modes, chaque exemple publié, des
     grilles serrées (4 à 6 files), deux grands massifs et deux calculs manuels ; « AN », l'axe neutre, comprise (24/12/2026 :
     avec la raideur corrigée d'une tige, elle passait sous la tige (200 ; −200) au défaut, sous « C = 101 kN » sur une grande
     dalle, et, au calcul manuel, sur le « T = 4,1 kN » d'une tige de coin qui se met à tirer) ;
  2. une étiquette qui ne gêne rien reste où elle était : « C = », « T = » et l'étiquette des efforts gardent leur
     place ;
  3. MUTATIONS : ``_place`` qui rend toujours son premier candidat (le placement d'avant) fait rougir BM2, VAL-M2 et les deux
     calculs manuels ; ``poser_an`` qui laisse « AN » à sa première place, le défaut, la grande dalle et un calcul manuel ;
     ``poser_efforts`` qui laisse l'étiquette des efforts à sa place, VAL-M1 et la rangée tendue — sur la scène d'avant la
     passe commune ; celle-ci (étape 5 du lot DH) les range toutes, même placées ainsi.

Lancement : python3 tests/test_pied_poteau_etiquettes.py
"""
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, RACINE)

from api_web import registre  # noqa: E402
registre.module("assemblages")
from api_web import assemblages as A  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import entrees as E_, moteur as MC, schemas as SC, note_a3 as NA3  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.manuel import moteur as MM, schemas as SM  # noqa: E402
from acier.etiquettes import ranger  # noqa: E402
from rdm.placement import largeur_prudente  # noqa: E402

OK, KO = [], []
INFOS = {"nom_projet": "Essai", "partie": "A1", "indice": "A", "date": "12/12/2026"}


def chk(nom, cond, info=""):
    (OK if cond else KO).append(nom)
    print(("  OK  " if cond else "  KO  ") + nom + ("" if cond or not info else f"  [{info}]"))


def cadres(corps, dx=0.0, dy=0.0):
    """Les étiquettes d'une vue (cadre x1, y1, x2, y2 dans le repère de la scène ; texte ; chiffrée ?) et ses
    rondelles (cx, cy, r) : une étiquette est un groupe dont le premier enfant est son cadre (« hit »)."""
    eti, ron = [], []
    for p in corps:
        if p["t"] == "g":
            x, y = dx + (p.get("x") or 0.0), dy + (p.get("y") or 0.0)
            e = p["enfants"]
            if e and e[0]["t"] == "rect" and "hit" in e[0]["cls"]:
                h = e[0]
                eti.append(((x + h["x"], y + h["y"], x + h["x"] + h["w"], y + h["y"] + h["h"]),
                            e[1].get("txt", ""), "calc" in p["cls"] or "ef" in p["cls"] or e[1].get("txt") == "AN"))
            else:
                a, b = cadres(e, x, y)
                eti += a
                ron += b
        elif p["t"] == "circle" and "bw" in p["cls"]:
            ron.append((dx + p["cx"], dy + p["cy"], p["r"]))
    return eti, ron


def peint(dessin):
    """La vue telle que les peintres la posent, écran et note : ses étiquettes rangées ensemble (lot DH, étape 5 —
    ``acier/etiquettes.py``, appelé par ``vers_svg`` et par les notes)."""
    return ranger(dessin, largeur_prudente, 7.0 / dessin.fs)


def fautes(dessin):
    """Ce que l'œil verrait : deux cadres d'étiquettes chiffrées qui se recouvrent, une rondelle sur un cadre."""
    eti, ron = cadres(peint(dessin).corps)
    chiffrees = [(c, t) for c, t, ch in eti if ch]
    out = []
    for i, (a, ta) in enumerate(chiffrees):
        for b, tb in chiffrees[i + 1:]:
            if min(a[2], b[2]) - max(a[0], b[0]) > 1e-6 and min(a[3], b[3]) - max(a[1], b[1]) > 1e-6:
                out.append(f"« {ta} » / « {tb} »")
        for cx, cy, r in ron:
            qx, qy = min(max(cx, a[0]), a[2]), min(max(cy, a[1]), a[3])
            if (qx - cx) ** 2 + (qy - cy) ** 2 < (r - 1e-6) ** 2:
                out.append(f"« {ta} » sous la tige ({cx:.0f}, {cy:.0f})")
    return out


def vues_a3(R):
    """Les vues en plan que la note A3 imprime : celle du calcul, la DERNIÈRE que le gabarit a essayée (à 7 pt), puis celle du plan de
    principe — dessinée après elle, et sans étiquette au calcul manuel : prise seule, elle n'y contrôlait rien (24/12/2026)."""
    S = SM if R.get("mode") == "manuel" else SC
    vues, plan = [], S.plan

    def espion(R_, opt):
        vues.append((opt.fabrication, plan(R_, opt)))
        return vues[-1][1]
    S.plan = espion
    try:
        NA3.generer_note(R, INFOS)
    finally:
        S.plan = plan
    return (("note A3", [v for f, v in vues if not f][-1]), ("plan de principe", [v for f, v in vues if f][-1]))


def vues(R):
    S = SM if R.get("mode") == "manuel" else SC
    return (("écran", S.plan(R, S.options_ecran(R))), ("note A4", S.plan(R, S.options_rapport()))) + vues_a3(R)


def bilan(saisies):
    el = A.nouvel_assemblage("platine_beton", "A1")
    e = {"version": 1, "assemblages": [el], "actif": 0}
    for ch, v in saisies:
        assert A.modifier(e, ch, v) is None, (ch, v)
    el = e["assemblages"][0]
    return A._bilan(A._cfg(el), el)["R"]


COMPLET = (["v", "mode"], "Vérification complète EN 1993-1-8 + EN 1992-4 (grille régulière)")
CAS = [("défaut (platine à la main)", bilan([])), ("défaut (vérification complète)", bilan([COMPLET]))]
CAS += [(f"exemple {i}", bilan([(["exemple"], i)])) for i, _lab, _d in A.exemples(A.CONFIGS["platine_beton"])]
CAS += [(f"grille {nx} files × 2 à wx = {wx}, N = {n}, Mx = {mx}",
         MC.compute(dict(n_ax=nx, w_x=wx, bp_u=wx + 150, lp_u=600, w_y=450, bc_u=wx + 450, lc_u=900, N_Ed=n, Mx_Ed=mx)))
        for nx, wx in ((4, 450), (5, 450), (5, 600), (6, 700)) for n, mx in ((-300, 0), (350, 350), (100, 250))]
CAS += [("grande dalle, Mx = 40", MC.compute(dict(perim=E_.PERIM_TOUT, tp_u=30, a_w=10, d_h=60, bc_u=2000, lc_u=2000, hc_u=200, N_Ed=0, Mx_Ed=40,
                                                  My_Ed=0, Vy_Ed=0))),
        ("tube loin de ses tiges", MC.compute(dict(forme=E_.FORME_RHS, h_u=250, b_u=150, t_u=8, bp_u=550, lp_u=410, tp_u=15, ancr="M20", w_x=470,
                                                   w_y=290, bc_u=2500, lc_u=2500, hc_u=1200, hef=600, N_Ed=50, Mx_Ed=0, My_Ed=60, Vy_Ed=0)))]
# le calcul manuel : six boulons sans grille, deux éléments et un raidisseur (« AN », « T = 4,1 kN » et « m = 56 » s'y couvraient) ; un
# poteau large sur une platine courte (« m = 31 » et « mEd » y passaient sous les boulons)
CAS += [("calcul manuel, disposition libre", MM.compute(dict(
            tiges=[dict(x=x, y=y) for x, y in ((-215, -180), (210, -200), (-200, 190), (180, 210), (0, -215), (40, 205))],
            elems=[dict(E_.element_defaut(), x=-40, y=20), dict(E_.element_defaut(E_.TYPE_PLAT), b=150, t=12, x=160, y=-60, rot=90)],
            raid=[dict(x=110, y=165, dir="+y", L=60, t=10)], N_Ed=250, Mx_Ed=70, My_Ed=-45, Vx_Ed=30, Vy_Ed=20, T_Ed=5, xN=-40, yN=20))),
        ("calcul manuel, HEB 260", MM.compute(dict(
            bp_u=360, lp_u=460, tp_u=50, elems=[dict(E_.element_defaut(), profil="HEB 260")], bc_u=560, lc_u=660, hc_u=600, N_Ed=200, Mx_Ed=135,
            My_Ed=0, tiges=[dict(x=x, y=y) for x in (-120, 120) for y in (-170, 170)])))]
PAR_NOM = dict(CAS)


def balayer(cas):
    return {f"{nom} · {v}": f for nom, R in cas for v, d in vues(R) for f in [fautes(d)] if f}


# ================================================================
print("\n=== 1. Aucune étiquette chiffrée couverte (écran, note A4, note A3, plan de principe) ===")
tout = balayer(CAS)
chk(f"{len(CAS)} cas × 4 vues : aucun cadre sur un autre, aucune rondelle sur un cadre", not tout,
    " ; ".join(f"{k} : {v[:2]}" for k, v in list(tout.items())[:4]))
n_t = sum(1 for _n, R in CAS for t in R.tiges if t.get("T", 0) > 1e-6)
chk(f"le balayage voit des étiquettes : {n_t} tiges tendues, BM2 et VAL-M2 compris",
    n_t > 50 and "exemple BM2" in PAR_NOM and "exemple VAL-M2" in PAR_NOM)

# ================================================================
print("\n=== 2. Une étiquette qui ne gêne rien reste où elle était ===")
# (24/12/2026, la suite SUIT la raideur d'une tige : au défaut, C 343 → 332 kN et sa résultante s'écarte de l'axe ; au-dessus d'elle,
#  l'étiquette toucherait la rondelle de la tige (200 ; 200) et passe dessous. Étape 5 du lot DH — SUIT : C et T s'écrivent au dixième,
#  comme les résultats de l'écran ; plus large, « C = 375,1 kN » (N = 350 kN) toucherait elle aussi une rondelle. Rien ne gêne à
#  N = 500 kN : tout y garde sa place.)
for quoi, R0, textes, dyC in (("N = 500 kN : « C = 514,8 kN » au-dessus de la résultante, « T = 14,8 kN » sous sa tige — les places d'avant",
                               MC.compute(dict(N_Ed=500)), {"C = 514,8 kN", "T = 14,8 kN"}, -0.75),
                              ("défaut complet : « C = 331,9 kN » sous la résultante — au-dessus, elle toucherait une tige —, « T = 30,3 kN » et "
                               "« T = 1,6 kN » sous les leurs", PAR_NOM["défaut (vérification complète)"],
                               {"C = 331,9 kN", "T = 30,3 kN", "T = 1,6 kN"}, 1.55)):
    d0 = SC.plan(R0, SC.options_ecran(R0))
    fs0 = d0.fs
    pos = {p["enfants"][1]["txt"]: (p["x"], p["y"]) for p in d0.corps
           if p["t"] == "g" and "calc" in p["cls"] and p["enfants"][1].get("txt", "")[:4] in ("C = ", "T = ")}
    tg = [t for t in R0.tiges if t["T"] > 1e-6]
    rw = R0.d_w / 2
    attendu = {"C = " + SC.F(R0.C, 1) + " kN": (R0.xC, -R0.yC + dyC * fs0)}
    attendu.update({"T = " + SC.F(t["T"], 1) + " kN": (t["x"], -t["y"] + rw + 1.25 * fs0) for t in tg})
    chk(quoi, set(pos) == set(attendu) == textes and all(abs(pos[k][0] - attendu[k][0]) < 1e-9 and abs(pos[k][1] - attendu[k][1]) < 1e-9
                                                         for k in attendu), f"{pos} ≠ {attendu}")
places = []
for nom in ("défaut (platine à la main)", "défaut (vérification complète)"):
    R = PAR_NOM[nom]
    S = SM if R.get("mode") == "manuel" else SC
    d = S.plan(R, S.options_ecran(R))
    ef = [p for p in d.corps if p["t"] == "g" and "ef" in p["cls"]]
    places.append(len(ef) == 1 and abs(ef[0]["y"] - (-R.u.lp_u / 2 - 0.9 * d.fs)) < 1e-9 and ef[0]["x"] == 0)
chk("les deux défauts : l'étiquette des efforts de l'écran à sa place, au-dessus de la platine", all(places), places)

# ================================================================
print("\n=== 3. Mutation : le placement d'avant (toujours le premier candidat) ===")
place, passe = SC._place, peint
CAS_1 = [(n, PAR_NOM[n]) for n in ("exemple BM2", "exemple VAL-M2")]
CAS_2 = [(n, PAR_NOM[n]) for n in ("exemple VAL-M1", "grille 4 files × 2 à wx = 450, N = -300, Mx = 0")]
try:
    SC._place = SM._place = lambda S, candidats, *a: candidats[0]
    rangees = balayer(CAS_1)
    peint = lambda d: d                                  # noqa: E731  (la scène d'avant la passe commune)
    mut = balayer(CAS_1)
finally:
    SC._place = SM._place = place
    peint = passe
# (24/12/2026, la suite SUIT la raideur d'une tige : BM2, T 166 → 157 kN et C 1015 → 978 kN ; étape 5 du lot DH : au dixième)
chk("sans la correction, BM2 (4 « T = 156,9 kN » et « C = 977,6 kN ») et VAL-M2 (« T = 25,0 kN ») rougissent",
    any(k.startswith("exemple BM2") for k in mut) and any(k.startswith("exemple VAL-M2") for k in mut)
    and any(f.startswith("« C = 977,6 kN »") for k, v in mut.items() for f in v) and any("T = 156,9 kN" in f for k, v in mut.items() for f in v)
    and any("T = 25,0 kN" in f for k, v in mut.items() if k.startswith("exemple VAL-M2") for f in v),
    [f for v in mut.values() for f in v if "C =" in f][:4])
chk("les mêmes places, la passe commune en plus (ce que peignent l'écran et la note) : aucune ne se couvre", not rangees, " ; ".join(rangees)[:300])
# (réunion de l'étape 5, 26/12/2026 : comme plus haut, chaque mutation se lit sur la scène d'AVANT la passe commune ; avec elle,
#  rien ne se couvre — elle écarte « AN » et les étiquettes du calcul manuel comme les autres)
poser = SC.poser_an
CAS_AN = [(n, PAR_NOM[n]) for n in ("défaut (vérification complète)", "grande dalle, Mx = 40", "calcul manuel, disposition libre")]
try:
    SC.poser_an = lambda S, bouts, ordre, fs, cercles, poses: poser(S, bouts, ordre[:1], fs, [], [])
    rangees = balayer(CAS_AN)
    peint = lambda d: d                                  # noqa: E731
    mut = balayer(CAS_AN)
finally:
    SC.poser_an = poser
    peint = passe
# (le dessin a l'axe y vers le bas : la tige (200 ; −200) y est en (200, 200))
chk("« AN » à sa place d'avant : sous la tige (200 ; −200) au cas par défaut, sous « C = 101,4 kN » sur une grande dalle, sur « T = 4,1 kN » "
    "au calcul manuel", any("« AN » sous la tige (200, 200)" in f for k, v in mut.items() if k.startswith("défaut") for f in v)
    and any("AN" in f and "C = 101,4 kN" in f for k, v in mut.items() if k.startswith("grande dalle") for f in v)
    and any("AN" in f and "T = 4,1 kN" in f for k, v in mut.items() if "libre" in k for f in v), str(mut)[:900])
chk("« AN » à sa place d'avant, la passe commune en plus : elle ne couvre plus rien", not rangees, " ; ".join(rangees)[:300])
place = SC._place
CAS_M = [(n, PAR_NOM[n]) for n in ("calcul manuel, disposition libre", "calcul manuel, HEB 260")]
try:
    SC._place = SM._place = lambda S, candidats, *a: candidats[0]
    rangees = balayer(CAS_M)
    peint = lambda d: d                                  # noqa: E731
    mut = balayer(CAS_M)
finally:
    SC._place = SM._place = place
    peint = passe
chk("sans la correction, au calcul manuel, « T = 4,1 kN » et « m = 56 » se couvrent, « m = 31 » passe sous un boulon",
    any("m = 56" in f and "T = 4,1 kN" in f for k, v in mut.items() if "libre" in k for f in v)
    and any("« m = 31 » sous la tige" in f for k, v in mut.items() if "HEB" in k for f in v), str(mut)[:600])
chk("le calcul manuel placé comme avant, la passe commune en plus : rien ne se couvre", not rangees, " ; ".join(rangees)[:300])
poser = SC.poser_efforts
try:
    SC.poser_efforts = SM.poser_efforts = lambda S, u, fs, y, *a: SC.etiquette_efforts(S, u, fs, 0, y)
    peint = lambda d: d                                  # noqa: E731
    mut = balayer(CAS_2)
finally:
    SC.poser_efforts = SM.poser_efforts = poser
    peint = passe
chk("sans la correction, l'étiquette des efforts de l'écran couvre les « T = » des tiges du haut (VAL-M1, rangée "
    "tendue de 4 files)", any(k.startswith("exemple VAL-M1 · écran") for k in mut)
    and any(k.startswith("grille 4 files") for k in mut), " ; ".join(mut)[:300])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
