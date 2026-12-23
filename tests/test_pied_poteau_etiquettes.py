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
     et sur la vue que la note A3 imprime (à 7 pt) — pour le défaut des deux modes, chaque exemple publié et des
     grilles serrées (4 à 6 files) ;
  2. une étiquette qui ne gêne rien reste où elle était : au cas par défaut, « C = », « T = » et l'étiquette des
     efforts gardent leur place ;
  3. MUTATIONS : ``_place`` qui rend toujours son premier candidat (le placement d'avant) fait rougir BM2 et VAL-M2,
     ``poser_efforts`` qui laisse l'étiquette des efforts à sa place fait rougir VAL-M1 et la rangée tendue — sur la
     scène d'avant la passe commune ; celle-ci (étape 5 du lot DH) les range toutes, même placées ainsi.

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
from acier.assemblages.pied_poteau.platine_beton import moteur as MC, schemas as SC, note_a3 as NA3  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.manuel import schemas as SM  # noqa: E402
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
                            e[1].get("txt", ""), "calc" in p["cls"] or "ef" in p["cls"]))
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


def vue_a3(R):
    """La vue en plan que la note A3 imprime : la DERNIÈRE fabriquée, celle que le gabarit a retenue à 7 pt."""
    S = SM if R.get("mode") == "manuel" else SC
    vues, plan = [], S.plan

    def espion(R_, opt):
        vues.append(plan(R_, opt))
        return vues[-1]
    S.plan = espion
    try:
        NA3.generer_note(R, INFOS)
    finally:
        S.plan = plan
    return vues[-1]


def vues(R):
    S = SM if R.get("mode") == "manuel" else SC
    return (("écran", S.plan(R, S.options_ecran(R))), ("note A4", S.plan(R, S.options_rapport())),
            ("note A3", vue_a3(R)))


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
PAR_NOM = dict(CAS)


def balayer(cas):
    return {f"{nom} · {v}": f for nom, R in cas for v, d in vues(R) for f in [fautes(d)] if f}


# ================================================================
print("\n=== 1. Aucune étiquette chiffrée couverte (écran, note A4, note A3) ===")
tout = balayer(CAS)
chk(f"{len(CAS)} cas × 3 vues : aucun cadre sur un autre, aucune rondelle sur un cadre", not tout,
    " ; ".join(f"{k} : {v[:2]}" for k, v in list(tout.items())[:4]))
n_t = sum(1 for _n, R in CAS for t in R.tiges if t.get("T", 0) > 1e-6)
chk(f"le balayage voit des étiquettes : {n_t} tiges tendues, BM2 et VAL-M2 compris",
    n_t > 50 and "exemple BM2" in PAR_NOM and "exemple VAL-M2" in PAR_NOM)

# ================================================================
print("\n=== 2. Une étiquette qui ne gêne rien reste où elle était ===")
R0 = PAR_NOM["défaut (vérification complète)"]
d0 = SC.plan(R0, SC.options_ecran(R0))
fs0 = d0.fs
pos = {p["enfants"][1]["txt"]: (p["x"], p["y"]) for p in d0.corps
       if p["t"] == "g" and "calc" in p["cls"] and p["enfants"][1].get("txt", "")[:4] in ("C = ", "T = ")}
tg = [t for t in R0.tiges if t["T"] > 1e-6]
rw = R0.d_w / 2
# (étape 5 du lot DH — SUIT : C et T s'écrivent au dixième, comme les résultats de l'écran ; plus large, « C = 343,2 kN »
#  toucherait la rondelle voisine au-dessus de la résultante : elle passe dessous, sa seconde place)
attendu = {"C = 343,2 kN": (R0.xC, -R0.yC + 1.55 * fs0)}
attendu.update({"T = " + SC.F(t["T"], 1) + " kN": (t["x"], -t["y"] + rw + 1.25 * fs0) for t in tg})
chk("défaut complet : « C = 343,2 kN » sous la résultante, « T = 43,2 kN » sous sa tige — leur première place libre",
    set(pos) == set(attendu) and all(abs(pos[k][0] - attendu[k][0]) < 1e-9 and abs(pos[k][1] - attendu[k][1]) < 1e-9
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
chk("sans la correction, BM2 (4 « T = 166 kN » et « C = 1\u202f015,1 kN ») et VAL-M2 (« T = 25 kN ») rougissent",
    any(k.startswith("exemple BM2") for k in mut) and any(k.startswith("exemple VAL-M2") for k in mut)
    and any(f.startswith("« C = 1\u202f015,1 kN »") for k, v in mut.items() for f in v), [f for v in mut.values() for f in v if "C =" in f][:4])
chk("les mêmes places, la passe commune en plus (ce que peignent l'écran et la note) : aucune ne se couvre", not rangees, " ; ".join(rangees)[:300])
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
