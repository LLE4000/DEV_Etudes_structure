# -*- coding: utf-8 -*-
"""Les constats du cahier « Soudures » corrigés (chantier RS4, 03/12/2026) : chaque correction a son contrôle, qui dit
l'ANCIEN et le NOUVEAU résultat dans son intitulé et qui ROUGIT si on retire la correction (une mutation rejoue le
contrôle avec l'ancien code, en mémoire, et le contrôle doit alors échouer).

  0. PRIORITÉ 0 — le hors-plan d'un groupe EN LIGNE quelle que soit sa direction (groupe.flexion) : la composante
     compatible se résout, la composante portée par la ligne est REFUSÉE avec sa direction ; même logique pour une
     torsion sur un groupe d'inertie polaire nulle.
  2. Le plafond σ⊥ ≤ 0,9·fu/γM2 SIGNÉ (criteres.directionnelle) et la convention interne nommée, désactivée par défaut.
  4. Le statut à familles de contrôles (controles.py), la portée, a ≥ 3 mm, l_eff ≥ max(30 ; 6a), §4.3.2.2 « détail à
     vérifier » sur un tube, la borne de bonne pratique des gorges proposées ; le garde-corps suit.
  5. Une seule écriture du taux (affichage.taux_texte) pour l'écran, le ◉ et la note ; les légendes signées ; un seul
     jeu de seuils de couleur ; « ATTENTION » n'est plus un statut.

(Les constats 1 — doublons — et 3 — arcs exacts — sont d'autres parts du chantier : leurs contrôles viendront ici.)

Lancement : python3 tests/test_soudures_constats.py (depuis la racine du dépôt).
"""
import html
import math
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import numpy as np  # noqa: E402
import pymupdf  # noqa: E402

from acier import formats as FMT  # noqa: E402
from acier.garde_corps import etat as GE  # noqa: E402
from acier.garde_corps import fixation as FX  # noqa: E402
from acier.soudures import affichage as AF  # noqa: E402
from acier.soudures import controles as CT  # noqa: E402
from acier.soudures import cordon as CO  # noqa: E402
from acier.soudures import criteres as K  # noqa: E402
from acier.soudures import dessin as DS  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import formules as FO  # noqa: E402
from acier.soudures import groupe as G  # noqa: E402
from acier.soudures import methode as ME  # noqa: E402
from acier.soudures import note as NT  # noqa: E402
from acier.soudures import schemas as SC  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import soudures as S  # noqa: E402

OK, KO = [], []

# (lot DH, étape 5, E2 — le harnais SUIT) le kit de dessin compose l'indice d'un symbole (« V_y » : le y plus petit et abaissé, comme
# dans les formules) : cette suite lit les légendes À PLAT, « V_y = −50,0 kN »
_svg_compose = SC.svg


def _a_plat(*a, **k):
    svg = re.sub(r'<tspan dy="[\d.]+" font-size="[\d.]+">([^<]*)</tspan>', r"_\1", _svg_compose(*a, **k))
    return re.sub(r'<tspan dy="-[\d.]+">([^<]*)</tspan>', r"\1", svg)


SC.svg = _a_plat


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:400]}]" if info and not cond else ""))


def pres(a, b, tol=1e-9):
    return a is not None and abs(a - b) <= tol * max(1.0, abs(b))


def cas_(cfg, params=None, efforts=None, methode=None):
    c = ET.nouveau_cas(cfg)
    c["params"].update(params or {})
    if efforts is not None:
        c["efforts"] = dict(efforts)
    c["methode"].update(methode or {})
    return c


ZERO8 = {"N": 0.0, "Vx": 0.0, "Vy": 0.0, "Mx": 0.0, "My": 0.0, "Mz": 0.0}


def c8(elements, **efforts):
    return cas_("C8", {"elements": elements}, dict(ZERO8, **efforts))


def segment(nom, x1, y1, x2, y2, a=5.0, cote=1, **kw):
    return dict({"type": "segment", "nom": nom, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "a": a, "cote": cote}, **kw)


def mutation(cible, nom, remplacant, controle):
    """Rejoue ``controle()`` avec ``cible.nom`` remplacé (l'ancien code, en mémoire) : rend son résultat, puis remet."""
    avant = getattr(cible, nom)
    setattr(cible, nom, remplacant)
    try:
        return controle()
    finally:
        setattr(cible, nom, avant)


def texte_pdf(pdf: bytes) -> str:
    """Le texte de la note (NA4 4/7, le test SUIT la note A3 : la garde, puis les pages du cas)."""
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        return "\n".join(p.get_text() for p in d)


# ====================================================================== 0. Priorité 0 — le hors-plan d'un groupe en ligne
print("=== 0. Priorité 0 — un groupe EN LIGNE, quelle que soit sa direction : composante compatible résolue, l'autre refusée ===")
OBLIQUE = [segment("oblique", 0, 0, 100, 100)]
L_EFF = 100 * math.sqrt(2) - 10
F_PERP = 6 * math.sqrt(2) * 1e6 / L_EFF ** 2            # |M| = √2 kN·m ⊥ à la ligne : f = 6·|M|/l² au bout efficace
ETA_PERP = math.sqrt(2) * F_PERP / 5 / 360.0            # σ⊥ = τ⊥ = f/(a√2) → σ_c = √2·f/a ; fu/(βw·γM2) = 360


def ctl_oblique():
    r1 = ET.verifier(c8(OBLIQUE, Mx=1, My=1))
    r2 = ET.verifier(c8(OBLIQUE, Mx=1, My=-1))
    return r1, r2


r_axe, r_perp = ctl_oblique()


def ok_axe(r):
    return (r["statut"] == ET.IMPOSSIBLE and r["taux_max"] is None
            and any("autour de l'axe des cordons" in m and "direction (0,707 ; 0,707)" in m for m in r["messages"]))


def ok_perp(r):
    # (24/12/2026, SOUD-13 : le statut suit, « conforme » → « à vérifier » — un cordon d'angle SEUL, tiré hors du plan d'un bout :
    #  l'excentricité locale du §4.12(2) n'est pas comptée, elle se dit ; le taux ne change pas)
    return (r["statut"] == CT.A_VERIFIER and [c["cle"] for c in r["controles"] if c["etat"] != CT.OK] == ["une_face:cordon"]
            and pres(r["taux_max"], ETA_PERP, 1e-9) and pres(r["gouvernant"]["f"], F_PERP, 1e-9))


chk("P0 · segment OBLIQUE (0,0)→(100,100), a 5, M_x = M_y = 1 kN·m (moment selon l'axe du cordon) — avant : 0,0 % « ok » (NON "
    "conservatif) ; après : REFUS, « moment autour de l'axe des cordons, direction (0,707 ; 0,707) »", ok_axe(r_axe), (r_axe["statut"], r_axe["messages"]))
chk(f"P0 · même segment, M_x = 1, M_y = −1 kN·m (moment ⊥ à la ligne) — avant : 77,20 % (le double) ; après : "
    f"{ETA_PERP * 100:.2f} % = forme fermée √2·(6·|M|/l²)/(a·360), f = {F_PERP:.1f} N/mm", ok_perp(r_perp), (r_perp["taux_max"], ETA_PERP))


def bilan(cas):
    """Résidus normalisés de ∫f ds = F et ∫(P − G) × f ds = M_G (Simpson : f linéaire le long d'un cordon, exact)."""
    res = ET.verifier(cas)
    pr, e = res["proprietes"], res["efforts"]
    Gp = np.array([pr["xG"], pr["yG"], 0.0])
    F, MG = e.F(), e.M() + np.cross(np.array(e.reference) - Gp, e.F())
    sF, sM = np.zeros(3), np.zeros(3)
    for c in res["cordons"]:
        pts = sorted((p for p in res["points"] if p["cordon"] == c["nom"]), key=lambda p: p["s"])
        w = (1 / 6, 4 / 6, 1 / 6)
        for k, p in enumerate(pts):
            f = np.array(p["f_vec"])
            sF += w[k] * c["l_eff"] * f
            sM += w[k] * c["l_eff"] * np.cross(np.array(p["point"]) - Gp, f)
    echF = max(1.0, float(np.linalg.norm(F)))
    echM = max(1.0, float(np.linalg.norm(MG)), float(np.linalg.norm(F)) * math.sqrt(pr["J"] / pr["A_w"]))
    return float(np.linalg.norm(sF - F)) / echF, float(np.linalg.norm(sM - MG)) / echM, sM, MG


bF, bM, sM, MG = bilan(c8(OBLIQUE, Mx=1, My=-1))
chk("P0 · bilan du segment oblique sous M ⊥ : ∫(P − G) × f ds = M_G — avant : 2·M_G ; après : résidus ≤ 10⁻¹² (force et moment)",
    bF < 1e-12 and bM < 1e-12, (bF, bM, sM, MG))
DEUX = [segment("a", 0, 0, 60, 60), segment("b", 100, 100, 180, 180)]
rd_axe = ET.verifier(c8(DEUX, Mx=1, My=1))
bF2, bM2, _, _ = bilan(c8(DEUX, Mx=1, My=-1, N=20))
chk("P0 · deux cordons COLINÉAIRES obliques : moment selon leur axe refusé avec sa direction, moment ⊥ et N résolus (bilan ≤ 10⁻¹²)",
    rd_axe["statut"] == ET.IMPOSSIBLE and any("direction (0,707 ; 0,707)" in m for m in rd_axe["messages"]) and bF2 < 1e-12 and bM2 < 1e-12,
    (rd_axe["messages"], bF2, bM2))
VERT = [segment("v", 0, -100, 0, 100)]
rv_my = ET.verifier(c8(VERT, My=1))
rv_mx = ET.verifier(c8(VERT, Mx=1))
chk("P0 · ligne parallèle à y : M_y (autour de son axe) refusé « sur y, direction (0,00 ; 1,00) » ; M_x résolu, f = 6·M/l_eff² (inchangé)",
    rv_my["statut"] == ET.IMPOSSIBLE and any("sur y" in m and "direction (0,00 ; 1,00)" in m and "M_y = 1,00 kN·m" in m for m in rv_my["messages"])
    and pres(rv_mx["gouvernant"]["f"], 6e6 / 190 ** 2, 1e-9), (rv_my["messages"], rv_mx["gouvernant"]["f"]))
# la torsion sur un groupe sans inertie polaire, et la flexion d'un groupe réduit à un point (le cas limite de ``ligne``)
gp = G.Groupe([CO.cordon_angle("s", (0, -100), (0, 100), 5.0, retours=True)])
gp._pr = dict(gp.proprietes(), Ix=0.0, Iy=0.0, Ixy=0.0, J=0.0)
refus_tz, refus_pt = "", ""
try:
    gp.forces(G.Efforts(Mz=1e6))
except ValueError as e:
    refus_tz = str(e)
try:
    gp.forces(G.Efforts(Mx=1e6, My=1e6))
except ValueError as e:
    refus_pt = str(e)
chk("P0 · torsion M_z sur un groupe d'inertie polaire nulle : refus « direction (0 ; 0 ; 1) » ; flexion d'un groupe réduit à un point : "
    "refus avec la direction du moment", "direction (0 ; 0 ; 1)" in refus_tz and "direction (0,707 ; 0,707)" in refus_pt, (refus_tz, refus_pt))
chk("P0 · ligne() : (I_x, I_y, I_xy) d'une ligne oblique → direction (1/√2 ; 1/√2), I₀ = I_x + I_y ; un rectangle → None (inversible)",
    G.ligne(50.0, 50.0, 50.0) is not None and pres(G.ligne(50.0, 50.0, 50.0)[0][0], 1 / math.sqrt(2)) and pres(G.ligne(50.0, 50.0, 50.0)[1], 100.0)
    and G.ligne(100.0, 40.0, 0.0) is None)


def flexion_avant(self, e):
    """L'ANCIENNE branche singulière (groupe.py jusqu'au 03/12/2026) : M_x·Y/I_x − M_y·X/I_y, refus pour une ligne parallèle à x ou y."""
    pr = self.proprietes()
    MG = self.moment_G(e)
    Ix, Iy, Ixy = pr["Ix"], pr["Iy"], pr["Ixy"]
    det = Ix * Iy - Ixy * Ixy
    if det > 1e-9 * max(1.0, (Ix + Iy) ** 2):
        return (-(MG[1] * Ix + MG[0] * Ixy) / det, (MG[0] * Iy + MG[1] * Ixy) / det)
    if Ix <= 1e-9 and abs(MG[0]) > 1e-9:
        raise ValueError("cordons alignés sur x")
    if Iy <= 1e-9 and abs(MG[1]) > 1e-9:
        raise ValueError("cordons alignés sur y")
    return (-(MG[1] / Iy) if Iy > 1e-9 else 0.0, (MG[0] / Ix) if Ix > 1e-9 else 0.0)


m_axe, m_perp = mutation(G.Groupe, "flexion", flexion_avant, ctl_oblique)
chk(f"P0 · MUTATION « l'ancienne formule » : les deux contrôles rougissent (moment selon l'axe : statut {m_axe['statut']} à "
    f"{(m_axe['taux_max'] or 0) * 100:.2f} % ; moment ⊥ : {(m_perp['taux_max'] or 0) * 100:.2f} %)",
    not ok_axe(m_axe) and not ok_perp(m_perp) and pres(m_perp["taux_max"], 2 * ETA_PERP, 1e-9), (m_axe["statut"], m_perp["taux_max"]))

# ====================================================================== 2. le plafond σ⊥ signé
print("\n=== 2. Plafond σ⊥ ≤ 0,9·fu/γM2 SIGNÉ (EN 1993-1-8 §4.5.3.2(6), éq. (4.1), traction > 0) ===")
DEUX_LIGNES = [segment("ligne 1", -50, -100, -50, 100), segment("ligne 2", 50, -100, 50, 100)]
S_PERP = 198 * math.sqrt(2)                      # |σ⊥| = a·|F|/(A·a·√2)… = 990·2/(5·√2) = 198√2 N/mm²


def ctl_compression():
    rc = ET.verifier(c8(DEUX_LIGNES, N=-376.2, Vx=376.2))
    rt = ET.verifier(c8(DEUX_LIGNES, N=376.2, Vx=-376.2))
    return rc, rt


rc, rt = ctl_compression()


def ok_compression(rc):
    g = rc["gouvernant"]
    return (rc["statut"] == ET.CONFORME and pres(rc["taux_max"], S_PERP / 360.0, 1e-9) and pres(g["sigma_perp"], -S_PERP, 1e-9)
            and g["critere"] == "σ_c ≤ fu/(βw·γM2)")


chk(f"C2 · compression (N −376,2 ; V_x +376,2) — avant : 108,03 % non conforme (|σ⊥|/259,2) ; après : {S_PERP / 360 * 100:.2f} % conforme, "
    "σ⊥ = −198√2 = −280,01 N/mm², critère combiné", ok_compression(rc), (rc["statut"], rc["taux_max"], rc["gouvernant"]["critere"]))
chk(f"C2 · traction (efforts inversés) — avant comme après : {S_PERP / 259.2 * 100:.2f} % non conforme, critère « σ⊥ ≤ 0,9·fu/γM2 »",
    rt["statut"] == ET.NON_CONFORME and pres(rt["taux_max"], S_PERP / 259.2, 1e-9) and rt["gouvernant"]["critere"] == "σ⊥ ≤ 0,9·fu/γM2",
    (rt["taux_max"], rt["gouvernant"]["critere"]))
ro = ET.verifier(cas_("C8", {"elements": DEUX_LIGNES}, dict(ZERO8, N=-376.2, Vx=376.2), {"plafond_compression": True}))
chk("C2 · l'option NOMMÉE « plafond aussi en compression (convention interne) » : 108,03 %, critère « |σ⊥| … (convention interne) » ; "
    "désactivée par défaut (méthode d'un cas neuf, d'une note d'avant relue)",
    pres(ro["taux_max"], S_PERP / 259.2, 1e-9) and "convention interne" in ro["gouvernant"]["critere"]
    and ET.nouveau_cas("C3")["methode"]["plafond_compression"] is False and K.Methode().plafond_compression is False
    and ET.depuis_json('{"cas": [{"config": "C3"}]}')["cas"][0]["methode"]["plafond_compression"] is False, ro["gouvernant"]["critere"])
chk("C2 · K.directionnelle : σ⊥ = −100 en compression → η⊥ = 0 ; +100 en traction → 100/259,2 ; avec la convention interne → 100/259,2",
    K.directionnelle(-100, 0, 0, 360, 0.8)["taux_perp"] == 0.0 and pres(K.directionnelle(100, 0, 0, 360, 0.8)["taux_perp"], 100 / 259.2)
    and pres(K.directionnelle(-100, 0, 0, 360, 0.8, plafond_compression=True)["taux_perp"], 100 / 259.2))
subs = {s.nom: s for s in FO.critere(rc, rc["gouvernant"])}
ligne = FO.ecrire(subs["η⊥"])
chk("C2 · la substitution de la note : « η⊥ = max(σ⊥, 0)/lim_⊥ = max(−280, 0)/259,2 = 0,0 % », ré-évaluée (formules.verifier) — avant : "
    "« |σ⊥|/lim_⊥ = |−280|/259,2 = 108,0 % »", "max(" in ligne and "0,0 %" in ligne and FO.verifier(subs["η⊥"])[0] and "|" not in ligne, ligne)
subs_o = {s.nom: s for s in FO.critere(ro, ro["gouvernant"])}
chk("C2 · avec la convention interne, la substitution écrit « |σ⊥| » et se ré-évalue", "|" in FO.ecrire(subs_o["η⊥"]) and FO.verifier(subs_o["η⊥"])[0],
    FO.ecrire(subs_o["η⊥"]))
textes_methode = " ".join(p for sec in ME.SECTIONS for p in sec["paragraphes"])
chk("C2 · les textes : la vue Méthode et la page 2 disent le plafond signé, sa source (« ANB : à confirmer sur le texte ; édition 2024 non "
    "vérifiée ») et l'option nommée ; le critère de la note « et, en traction, σ⊥ ≤ … »",
    K.SOURCE_PLAFOND in textes_methode and K.PLAFOND_COMPRESSION in textes_methode and "ANB : à confirmer sur le texte" in K.SOURCE_PLAFOND
    and "2024 non vérifiée" in K.SOURCE_PLAFOND and "en traction" in FO.CRITERES_MATH["directionnelle"]
    and "convention interne" in FO.CRITERES_MATH["directionnelle_abs"])
e_c = S.nouvel_etat()
e_c["cas"][0] = c8(DEUX_LIGNES, N=-376.2, Vx=376.2)
e_c["cas"][0]["nom"] = "S1"
html_c = S.resultat(e_c)["resultat"] + S.resultat(e_c)["volets"]
# (04/12/2026, RS5 partie 1/3 — le test SUIT l'écran « phrase » : la carte écrit la gorge et le critère dans « Pourquoi »,
#  plus de ligne « Contrainte normale (traction) » ; ce que le contrôle garantit reste le même)


def lu(h: str) -> str:
    """Le texte d'un fragment, les indices recollés (σ<sub>⊥</sub> → σ⊥)."""
    import html as _html
    return re.sub(r"\s+", " ", _html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"</?(?:sub|sup)>", "", h)))).strip()


t_c = lu(html_c)
# (26/12/2026, réunion de l'étape 5 — la suite SUIT : les arguments d'une fonction se séparent par « ; » — la virgule est celle des
#  décimales, « max(−280 ; 0) » et non « max(−280, 0) » — E3)
chk("C2 · l'écran : σ⊥ SIGNÉE (−280,0), le plafond en traction « max(σ⊥ ; 0) », le verdict « σc = 280,0 ≤ 360,0 » à 77,8 % — avant : "
    "« |σ⊥| = 280,0 > 259,2 » à 108 %", "σ⊥ −280,0" in t_c and "σc = 280,0 ≤ 360,0" in t_c and "max(−280 ; 0)" in t_c and "77,8 %" in t_c
    and "|σ⊥|" not in t_c, re.findall(r"σ⊥[^·]{0,30}|σc = [^N]{0,30}", t_c)[:4])
_directionnelle = K.directionnelle


def directionnelle_avant(sp, tp, tpar, fu, bw, gamma_M2=K.GAMMA_M2, plafond_compression=False):
    """L'ANCIEN plafond (criteres.py jusqu'au 03/12/2026) : |σ⊥| / (0,9·fu/γM2), quel que soit le signe."""
    return _directionnelle(sp, tp, tpar, fu, bw, gamma_M2, True)


m_c = mutation(K, "directionnelle", directionnelle_avant, ctl_compression)[0]
chk(f"C2 · MUTATION « |σ⊥| » (l'ancien plafond) : le contrôle de la compression rougit ({m_c['taux_max'] * 100:.2f} % {m_c['statut']})",
    not ok_compression(m_c) and pres(m_c["taux_max"], S_PERP / 259.2, 1e-9))

# ====================================================================== 4. statut et portée
print("\n=== 4. Statut à familles de contrôles, portée, gorge et longueur, §4.3.2.2 sur un tube ===")
CHS = {"profil": "CHS 88.9x8", "a": 4.0, "jonction": "angle", "tp": 15.0}
r6 = ET.verifier(cas_("C6", dict(CHS, troncons={"n": 1, "l": 40.0}), {"N": 0, "Vz": 1, "Vy": 0, "My": 0, "Mz": 0, "T": 0}, {"ec": "simplifiee"}))
cles6 = {c["cle"]: c for c in r6["controles"]}
chk("C4 · C6 CHS 88,9 × 8, a 4, UN tronçon de 40 mm, V_z +1 kN, simplifiée — avant : « Conforme 4 % » + « espacement 238 mm […] DÉPASSÉ » ; "
    "après : « à vérifier » 3,76 %, secteur unique (§4.12) et ambiance (§4.3.2.2(1)) en réserves, plus aucun « DÉPASSÉ »",
    r6["statut"] == ET.A_VERIFIER and pres(r6["taux_max"], 31.25 / (360 / (math.sqrt(3) * 0.8 * 1.25) * 4), 1e-9)
    and cles6["secteur:pourtour"]["etat"] == CT.A_VERIFIER_DETAIL and "§4.12" in cles6["secteur:pourtour"]["ref"]
    and cles6["ambiance"]["etat"] == CT.MANQUANT and not any("DÉPASSÉ" in m for m in r6["messages"]),
    (r6["statut"], [(c["cle"], c["etat"]) for c in r6["controles"]], r6["messages"]))
chk("C4 · familles et états : chaque contrôle est {famille, texte, etat, ref} dans les listes du modèle ; statut dans les cinq",
    all(c["famille"] in CT.FAMILLES and c["etat"] in CT.ETATS and c["texte"] and "ref" in c for c in r6["controles"])
    and set(CT.STATUTS) == {"conforme", "non_conforme", "a_verifier", "a_corriger", "impossible"})
chk("C4 · la PORTÉE (une phrase, pas une réserve) : « Vérifié ici : les cordons … Hors de ce calcul : le tube, la platine, les ancrages et leur support »",
    r6["portee"].startswith("Vérifié ici : les cordons") and "le tube, la platine, les ancrages et leur support" in r6["portee"]
    and not any(c["texte"] == r6["portee"] for c in r6["controles"]), r6["portee"])
r6b = ET.verifier(cas_("C6", dict(CHS, profil="SHS 100x100x5", troncons={"n": 3, "l": 40.0}), {"N": 0, "Vz": 1, "Vy": 0, "My": 0, "Mz": 0, "T": 0}))
esp = next(c for c in r6b["controles"] if c["cle"].startswith("espacement"))
chk("C4 · tube par tronçons au-delà de la fig. 4.1 (SHS 100 × 5, 3 × 40 mm, espacement 87 > 16 t = 80) : « détail à vérifier » (la figure "
    "vise les éléments composés), pas « DÉPASSÉ »",
    esp["etat"] == CT.A_VERIFIER_DETAIL and "éléments composés" in esp["texte"] and r6b["statut"] == ET.A_VERIFIER, esp["texte"])
r3 = ET.verifier(cas_("C3", {"troncons": {"n": 1, "l": 60.0}}, {"V": 5, "N": 0}))
chk("C4 · un tronçon seul, centré, sur un chemin ouvert (C3) : §4.3.2.2(4) VIOLÉ (règle applicable) → « non conforme » même à taux faible — avant : "
    "une simple note, statut au seul taux", r3["statut"] == ET.NON_CONFORME and r3["taux_max"] < 1.0
    and any(c["cle"].startswith("bouts:") and c["etat"] == CT.DEPASSE for c in r3["controles"]), (r3["statut"], r3["taux_max"]))
r2 = ET.verifier(cas_("C2", {"l": 250.0, "troncons": {"n": 2, "l": 50.0}}, {"N": 1, "Va": 0, "Vp": 0, "M": 0}))
chk("C4 · C2 l 250, 2 tronçons de 50 (espacement 150 > 12 t = 120) — avant : « DÉPASSÉ en compression ou en cisaillement » (message) ; après : "
    "contrôle « détail à vérifier » qui dit les deux limites, statut « à vérifier »",
    r2["statut"] == ET.A_VERIFIER and any(c["cle"].startswith("espacement") and c["etat"] == CT.A_VERIFIER_DETAIL and "120 mm" in c["texte"]
                                           for c in r2["controles"]), [c["texte"][-160:] for c in r2["controles"] if c["etat"] != "ok"])
rg = ET.verifier(c8([segment("long", 0, -100, 0, 100), segment("mince", 50, -100, 50, 100, a=2.5)], Vy=-10))
chk("C4 · une gorge de 2,5 mm parmi d'autres cordons (§4.5.2(2), règle applicable) — avant : « ok », le cordon ignoré en silence du statut ; "
    "après : « non conforme »", rg["statut"] == ET.NON_CONFORME and rg["taux_max"] < 1.0
    and any(c["cle"] == "gorge:mince" and c["etat"] == CT.DEPASSE for c in rg["controles"]), [(c["cle"], c["etat"]) for c in rg["controles"]])
rl = ET.verifier(c8([segment("long", 0, -100, 0, 100), segment("court", 50, 0, 50, 35)], Vy=-10))
chk("C4 · un cordon trop court parmi d'autres (l_eff 25 < 30 mm, §4.5.1(2)) : le calcul l'ignore → « à vérifier » (avant : « ok ») ; "
    "seul, plus rien ne porte → « calcul impossible » avec le contrôle « depasse »",
    rl["statut"] == ET.A_VERIFIER and any(c["cle"] == "longueur:court" and c["etat"] == CT.A_VERIFIER_DETAIL for c in rl["controles"])
    and ET.verifier(c8([segment("court", 50, 0, 50, 35)], Vy=-10))["statut"] == ET.IMPOSSIBLE
    and any(c["cle"] == "longueur:court" and c["etat"] == CT.DEPASSE for c in ET.verifier(c8([segment("court", 50, 0, 50, 35)], Vy=-10))["controles"]))
r0 = ET.verifier(cas_("C3", {}, {"V": 0, "N": 0}))
chk("C4 · aucun effort saisi — avant : « Conforme 0 % » ; après : « à vérifier », donnée manquante « aucun effort saisi »",
    r0["statut"] == ET.A_VERIFIER and any(c["cle"] == "efforts" and c["etat"] == CT.MANQUANT for c in r0["controles"]))


def chs_T(eta):
    """Le CHS 88,9 × 8 sous T seul, le moment choisi pour que le taux vaille ``eta`` (η est linéaire en T)."""
    base = cas_("C6", CHS, {"N": 0, "Vz": 0, "Vy": 0, "My": 0, "Mz": 0, "T": 10.0}, {"ec": "simplifiee"})
    eta0 = ET.verifier(base)["taux_max"]
    base["efforts"]["T"] = 10.0 * eta / eta0
    return base


r_sur, r_sous = ET.verifier(chs_T(1.0004)), ET.verifier(chs_T(0.9996))
chk("C4 · le statut se décide sur la valeur BRUTE : 100,04 % non conforme, 99,96 % conforme (aucun arrondi avant le statut)",
    r_sur["statut"] == ET.NON_CONFORME and r_sous["statut"] == ET.CONFORME, (r_sur["taux_max"], r_sous["taux_max"]))
chk("C4 · CT.statut : impossible > à corriger (donnée contradictoire) > non conforme > à vérifier > conforme",
    CT.statut([], False) == CT.IMPOSSIBLE
    and CT.statut([CT.controle(CT.DONNEES, "x", "x", CT.DEPASSE), CT.controle(CT.RESISTANCE, "g", "g", CT.DEPASSE)], True) == CT.A_CORRIGER
    and CT.statut([CT.controle(CT.CONSTRUCTIF, "x", "x", CT.A_VERIFIER_DETAIL), CT.controle(CT.RESISTANCE, "g", "g", CT.DEPASSE)], True) == CT.NON_CONFORME
    and CT.statut([CT.controle(CT.DONNEES, "x", "x", CT.MANQUANT)], True) == CT.A_VERIFIER
    and CT.statut([CT.controle(CT.RESISTANCE, "g", "g", CT.OK)], True) == CT.CONFORME
    and CT.le_plus_grave([CT.CONFORME, CT.A_VERIFIER, CT.NON_CONFORME]) == CT.NON_CONFORME)


def statut_avant(controles, calcule):
    """L'ANCIEN statut (etat._statut jusqu'au 03/12/2026) : le seul taux décide, les dispositions restent des messages."""
    if not calcule:
        return CT.IMPOSSIBLE
    return CT.NON_CONFORME if any(c["famille"] in (CT.RESISTANCE, CT.PIECE) and c["etat"] == CT.DEPASSE for c in controles) else CT.CONFORME


m6 = mutation(CT, "statut", statut_avant, lambda: ET.verifier(cas_("C6", dict(CHS, troncons={"n": 1, "l": 40.0}),
                                                                       {"N": 0, "Vz": 1, "Vy": 0, "My": 0, "Mz": 0, "T": 0}, {"ec": "simplifiee"})))
m3 = mutation(CT, "statut", statut_avant, lambda: ET.verifier(cas_("C3", {"troncons": {"n": 1, "l": 60.0}}, {"V": 5, "N": 0})))
chk(f"C4 · MUTATION « le statut au seul taux » (l'ancien) : le tube à un tronçon redevient « {m6['statut']} », le tronçon centré « {m3['statut']} » "
    "— les contrôles du statut rougissent", m6["statut"] == CT.CONFORME and m3["statut"] == CT.CONFORME and m6["statut"] != r6["statut"])
# l'écran suit
e6 = S.nouvel_etat()
e6["cas"][0] = cas_("C6", dict(CHS, troncons={"n": 1, "l": 40.0}), {"N": 0, "Vz": 1, "Vy": 0, "My": 0, "Mz": 0, "T": 0}, {"ec": "simplifiee"})
e6["cas"][0]["nom"] = "S1"
rep6 = S.resultat(e6)
h6 = rep6["resultat"]
chk("C4 · l'écran : la carte « À vérifier » (niveau v ; plus « Conforme »), sa tête « 3,8 % · À vérifier », réserves (excentricité locale), portée "
    "dite, la ligne « Tube soudé » ne prête plus au tube le taux des cordons (« hors de ce calcul ») — avant : « Conforme · 4 % », « Tube soudé 4 % »",
    'data-statut="a_verifier"' in h6 and 'data-niveau="v"' in h6
    and re.search(r'<span class="sdr-taux"[^>]*>3,8 %</span><span class="sdr-statut">À vérifier</span>', h6) is not None and "Conforme" not in lu(h6)
    and "excentricité locale" in h6 and "Hors de ce calcul" in h6 and "hors de ce calcul" in h6
    and rep6["resume"]["statut"] == "À vérifier" and rep6["resume"]["niveau"] == "v", rep6["resume"])
pdf6 = NT.generer_note(e6, e6["cas"][0])
t6 = re.sub(r"\s+", " ", texte_pdf(pdf6))
chk("C4 · la note : pastille « À VÉRIFIER », conclusion « À vérifier : … secteur … ambiance … », portée dans les hypothèses, plus de cadre vert "
    "« à revoir » — avant : « CONFORME » et « L'espacement des tronçons dépasse la limite … : à revoir »",
    "À VÉRIFIER" in t6 and "À vérifier :" in t6 and "un seul secteur" in t6 and "Hors de ce calcul" in t6 and "à revoir" not in t6
    and not NT.derniers_avertissements, (NT.derniers_avertissements, [l for l in t6.splitlines() if "vérifier" in l.lower()][:4]))
# la borne de bonne pratique : jamais une gorge irréalisable proposée
e1 = S.nouvel_etat()
S.modifier(e1, ["config"], "C1")
S.modifier(e1, ["params", "tA"], "5")
S.modifier(e1, ["params", "tB"], "5")
info1 = S._info_role(e1["cas"][0], ET.verifier(e1["cas"][0]), "gorge-a")
vals1 = [c["valeur"] for c in S.candidats_gorge(e1["cas"][0], info1)]
sel1 = html.unescape(S.selecteur(e1, "gorge-a"))       # la ligne survolée : du HTML dans un attribut
chk("C4 · plats de 5 mm (C1) : le sélecteur ne propose AUCUNE gorge au-delà de 0,7·t_min = 3,5 mm (avant : jusqu'à 20 mm) ; la valeur saisie "
    "(5 mm) reste listée, dite « au-delà … borne de bonne pratique, pas une clause de l'EC3 »",
    S.gorge_max(e1["cas"][0], info1) == 3.5 and vals1 == [3.0, 5.0] and "borne de bonne pratique a ≤ 0,7·t_min, pas une clause de l'EC3" in sel1
    and "au-delà de 0,7·t<sub>min</sub>" in sel1, (vals1, S.gorge_max(e1["cas"][0], info1)))
e8 = S.nouvel_etat()
S.modifier(e8, ["config"], "C8")
info8 = S._info_role(e8["cas"][0], ET.verifier(e8["cas"][0]), "gorge-el0")
chk("C4 · cordons libres sans épaisseurs (C8) : pas de borne (« si les épaisseurs sont connues »), toutes les gorges proposées",
    S.gorge_max(e8["cas"][0], info8) is None and 20.0 in [c["valeur"] for c in S.candidats_gorge(e8["cas"][0], info8)])
chk("C4 · C5 (IPE 200 sur platine 15) : la borne suit LA paroi du cordon — semelle t_f 8,5 → 5,95 mm ; âme t_w 5,6 → 3,92 mm",
    pres(CT.epaisseur_jointe("C5", {"tp": 15.0}, {}, "semelle sup. ext.", {"tf": 8.5, "tw": 5.6}), 8.5)
    and pres(CT.epaisseur_jointe("C5", {"tp": 15.0}, {}, "âme gauche", {"tf": 8.5, "tw": 5.6}), 5.6) and pres(CT.gorge_max(5.6), 3.92))
# le garde-corps suit : les réserves de la soudure passent dans ses messages, une règle violée de la soudure le rend non conforme
sec_plat = {"nom": "Plat 50x10", "forme": "plein_rect", "h": 50.0, "b": 10.0, "t": 10.0, "standard": False, "famille": "plat"}
cas_gc = FX.cas_soudure(sec_plat, 0.5, 0.2, 0.0, 1000.0, {"jonction": "angle", "a": 4.0, "troncons": {"n": 1, "l": 40.0}}, 10.0,
                        {"mode": "eurocode"}, "S235")
s_gc = FX.verifier_soudure(cas_gc)
res_fx = {"soudure": s_gc, "platine": None, "messages": []}
GE._conclure_fixation(res_fx, [], [])
chk("C4 · garde-corps : la soudure d'un montant par UN tronçon par côté (§4.3.2.2(4) violé) — ses réserves passent dans les messages de la "
    "fixation (« Soudure : … »), et la fixation est « nok » même si le taux passe (avant : « ok » au seul taux)",
    s_gc["regle_violee"] and any(m.startswith("Soudure : ") and "un tronçon est exigé à chaque bout" in m for m in res_fx["messages"])
    and res_fx["statut"] == GE.NOK, (s_gc["taux"], s_gc["reserves"][:2], res_fx.get("statut")))

# ====================================================================== 5. signes, arrondis, seuils
print("\n=== 5. Une écriture du taux, des légendes signées, un seul jeu de seuils ===")
chk("C5 · taux_texte : 99,31 → « 99,3 % » ; 99,96 → « 99,96 % » ; 100,04 → « 100,04 % » ; 60,69 → « 60,7 % » ; 100,004 → « > 100,00 % » ; "
    "None → « — » ; 12 → « > 999 % »",
    [AF.taux_texte(x) for x in (0.9931, 0.9996, 1.0004, 0.6069, 1.00004, None, 12.0)]
    == ["99,3 %", "99,96 %", "100,04 %", "60,7 %", "> 100,00 %", "—", "> 999 %"])
v_sur, v_sous = SC.vues(r_sur), SC.vues(r_sous)
svg_sur = " ".join(SC.svg(d, "t") for _, _, d in v_sur)
svg_sous = " ".join(SC.svg(d, "t") for _, _, d in v_sous)
chk("C5 · le marqueur ◉ du CHS près de la limite : « ◉ 100,04 % » et « ◉ 99,96 % » — avant : « ◉ 100 % » sous NON CONFORME",
    "◉ 100,04 %" in svg_sur and "◉ 99,96 %" in svg_sous, re.findall(r"◉[^<]*", svg_sur)[:2])
e_sur = S.nouvel_etat()
e_sur["cas"][0] = chs_T(1.0004)
e_sur["cas"][0]["nom"] = "S1"
rep_sur = S.resultat(e_sur)
pdf_sur = texte_pdf(NT.generer_note(e_sur, e_sur["cas"][0]))
# (NA4 4/7, suit la note A3 : le bandeau « NON CONFORME η max 100,04 % », la dernière ligne du récapitulatif « Taux maximal
#  100,04 % », la conclusion « CORDONS NON CONFORMES » ; avant, la note « à la main » : la pastille « NON CONFORME 100,04 % »
#  et la conclusion « Non conforme · 100,04 % »)
p_sur = " ".join(pdf_sur.split())
chk("C5 · la MÊME écriture à l'écran (pastille, bloc, résumé 100,04) et dans la note (bandeau, récapitulatif « Taux maximal 100,04 % », "
    "conclusion « CORDONS NON CONFORMES ») — avant : écran « 101 % », note « 100 % NON CONFORME »",
    "100,04" in rep_sur["resultat"] and rep_sur["resume"]["taux"] == 100.04 and "NON CONFORME η max 100,04 %" in p_sur
    and "Taux maximal 100,04 %" in p_sur and "CORDONS NON CONFORMES" in p_sur and "100,0 %" not in p_sur and "100,1 %" not in p_sur,
    (rep_sur["resume"], [l for l in pdf_sur.splitlines() if "100,0" in l][:3]))
r_sig = ET.verifier(c8([segment("bas", -50, -100, 50, -100), segment("verticale", 50, -100, 50, 100), segment("haut", 50, 100, -50, 100)],
                       Vy=-50, Mz=5))
svg_sig = " ".join(SC.svg(d, "t") for _, _, d in SC.vues(r_sig))
r_sig2 = ET.verifier(c8([segment("v", 0, -100, 0, 100)], Vy=-50, Mz=-5))
svg_sig2 = " ".join(SC.svg(d, "t") for _, _, d in SC.vues(r_sig2))
# (lot DH, étape 5, le test SUIT : un effort saisi s'écrit comme son champ, « −50 », plus « −50,0 »)
chk("C5 · légendes SIGNÉES (signe « − ») : C8 V_y −50, M_z +5 → « V_y = −50 kN », « M_z = 5 kN·m » ; M_z −5 → « M_z = −5 kN·m » — "
    "avant : « V_y = 50,0 kN » et « M_z = 5,00 kN·m » (valeurs absolues)",
    "V_y = −50 kN" in svg_sig and "M_z = 5 kN·m" in svg_sig and "M_z = −5 kN·m" in svg_sig2 and "V_y = 50 kN" not in svg_sig,
    re.findall(r"[VM]_[xyz] = [^<·]*", svg_sig + svg_sig2)[:6])
svg_c3 = " ".join(SC.svg(d, "t") for _, _, d in SC.vues(ET.verifier(ET.nouveau_cas("C3"))))
chk("C5 · la console C3 (V saisi +60, vers le bas = −V_y du joint) : l'élévation écrit la valeur SAISIE, « V = 60 kN » (jamais « −60 »)",
    "V = 60 kN" in svg_c3 and "V = −60 kN" not in svg_c3, re.findall(r"V = [^<]*", svg_c3)[:3])


def kn_avant(v):
    """L'ANCIENNE légende (schemas._kn jusqu'au 03/12/2026) : la valeur absolue."""
    return FMT.F(abs(v) / 1e3, 2 if abs(v) < 10e3 else 1) + " kN"


svg_m = mutation(SC, "_kn", kn_avant, lambda: " ".join(SC.svg(d, "t") for _, _, d in SC.vues(r_sig)))
svg_m2 = mutation(SC, "taux_texte", lambda t, nbsp=False: f"{t * 100:.0f} %", lambda: " ".join(SC.svg(d, "t") for _, _, d in SC.vues(r_sur)))
chk("C5 · MUTATIONS « valeur absolue » et « entier au pair » (les anciennes écritures) : « V_y = 50,0 kN » et « ◉ 100 % » reviennent — "
    "les contrôles des légendes et du marqueur rougissent", "V_y = 50,0 kN" in svg_m and "V_y = −50 kN" not in svg_m
    and "◉ 100 %" in svg_m2 and "◉ 100,04 %" not in svg_m2)
chk("C5 · UN jeu de seuils de couleur (celui du site, 0,95 / 1,0) : affichage.bande ≡ api_web.commun.niveau sur un balayage ; l'encart "
    "(dessin.couleur_taux) et la carte des taux le suivent — avant : 0,85 au moteur et au PDF, 0,95 à l'écran, 0,70 dans l'encart",
    all(AF.bande(t / 1000) == C.niveau(t / 1000) for t in range(0, 1300, 7)) and AF.bande(0.95) == "f" and AF.bande(1.0) == "f"
    and AF.bande(1.0001) == "r" and DS.couleur_taux(0.9) == DS.OK and DS.couleur_taux(0.97) == DS.VERT_FONCE
    and DS.couleur_taux(1.0) == DS.VERT_FONCE and DS.couleur_taux(1.01) == DS.NOK and AF.SEUIL_ATTENTION == 0.95)
chk("C5 · « ATTENTION » n'est plus un statut : ni dans le moteur (etat), ni dans la note (STATUTS) ; 90 % se dit « conforme »",
    not hasattr(ET, "ATTENTION") and not hasattr(ET, "SEUIL_ATTENTION") and all("ATTENTION" not in v[0] for v in NT.STATUTS.values())
    and set(NT.STATUTS) == set(CT.STATUTS) and ET.verifier(chs_T(0.90))["statut"] == ET.CONFORME)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
