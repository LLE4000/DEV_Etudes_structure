# -*- coding: utf-8 -*-
"""La vérification d'une barre comprimée au flambement par flexion (EN 1993-1-1 §6.3.1), au flambement par torsion d'un I
ou d'un H (§6.3.1.4) et la résistance de sa section (§6.2.4), et la liste des profilés candidats (le sélecteur, trié par
masse, le plus léger qui tient).

    N_cr = π²·E·I / L_cr²        λ̄ = √(A·f_y / N_cr)          (A_eff en classe 4)
    φ = 0,5·[1 + α·(λ̄ − 0,2) + λ̄²]     χ = 1 / (φ + √(φ² − λ̄²)) ≤ 1
    N_b,Rd = χ·A·f_y / γ_M1       N_c,Rd = A·f_y / γ_M0       η = N_Ed / N_Rd
    torsion : N_cr,T = (G·I_t + π²·E·I_w / L_T²) / i₀²,  i₀² = i_y² + i_z² ; courbe de l'axe z

La TORSION (24/12/2026) est le calcul du choix de profilé, APPELÉ (``acier/barre/ec3_flambement``), pas recopié : avec
l'aire et la f_y de ce module, L_T de ``entree.longueur_torsion``. Avant, un I ou un H tenu sur l'axe faible était dit
« Conforme » sans elle (IPE A 300 S235, 849 kN, 8 m, trois maintiens : 94 % au lieu de 150 %).

Unités du calcul : N, mm (comme ec3_buckling_chi) ; rendues en kN, m, cm, cm², cm⁴ pour l'écran. Le moteur CALCULE et
NOMME (la règle du Tableau 6.2 retenue, la classe, les parois réduites) ; l'écran compose et formate.
"""
from typing import Dict, List, Optional, Sequence

from acier import formats as AF
from acier import materiaux as MA
from acier.barre import ec3_flambement as BF
from acier.barre import parametres as PA
from acier.barre import section as SB
from acier.barre.resultat import Journal

from . import entree as EN
from . import normes as NO
from . import section as SE

OK, NOK, IMPOSSIBLE = "conforme", "non conforme", "impossible"
NOUVEAU = "Nouveau calcul EN 1993-1-1 §6.3.1, à valider par le bureau"
LIMITE_NEGLIGEABLE = 0.2       # §6.3.1.2(4) : λ̄ ≤ 0,2 — les effets du flambement peuvent être négligés


def _t_fy(p: Dict, pa: Dict) -> float:
    """L'épaisseur qui fixe la f_y d'une PAROI, donc son ε : la sienne (EN 1993-1-1 Tableau 5.2, ε = √(235/f_y) de la
    paroi ; brief § 7.1 : « ε se calcule plat par plat »). Jamais celle de la paroi la plus épaisse : sous le palier de
    16 mm, l'âme mince d'un HEB 300 (t_w = 11 mm) recevrait l'ε de sa semelle (t_f = 19 mm), trop favorable."""
    return pa["t"]


def _section(p: Dict, nuance: str) -> Dict:
    """Matériau, classe et aire efficace de la section en compression pure.

    f_y DE CALCUL : celle de la paroi la plus épaisse, la plus petite (convention du brief § 7.1 ; NBN EN 1993-1-1
    ANB:2018 3.2.1(1), option a : la table unique acier/materiaux.py, selon le produit — laminé, creux fini à chaud,
    creux formé à froid) ; elle sert à N_c,Rd, λ̄ et N_b,Rd. La classification et la largeur efficace prennent l'ε de
    CHAQUE paroi, avec la f_y de SON épaisseur (``_t_fy``). Cornière et tube : une seule épaisseur, les deux se
    confondent."""
    fab = SE.FABRICATION[p["famille"]]
    produit = SE.produit(p)
    t = SE.epaisseur(p)
    fy = NO.limite_elastique(nuance, t, produit=produit)
    eps = NO.epsilon(fy)
    parois = []
    for pa in SE.parois(p):
        d = dict(pa)
        t_p = _t_fy(p, pa)
        d["fy"] = NO.limite_elastique(nuance, t_p, produit=produit)
        d["epsilon"] = NO.epsilon(d["fy"])
        d["source_fy"] = MA.source(nuance, t_p, produit, "fy")
        if pa["type"] == "console" and fab == "L":
            d["classe"] = 0          # posée plus bas, pour la cornière entière
        else:
            d["classe"] = NO.classe_paroi(pa["type"], pa["c_t"], d["epsilon"])
        parois.append(d)
    if fab == "L":
        h_t = p["h"] / p["t"]
        bh_2t = (p["b"] + p["h"]) / (2.0 * p["t"])
        classe = NO.classe_corniere(h_t, bh_2t, eps)
        for d in parois:
            d["classe"] = classe
    else:
        h_t = bh_2t = None
        classe = max(d["classe"] for d in parois)
    A = p["A"] * 1e2                                       # mm²
    A_eff = A
    if classe == 4:
        if p["famille"].startswith("CHS"):
            raise NO.HorsDomaine(f"tube rond de classe 4 (d/t = {AF.F(p['cf_tf'], 1)} > 90·ε²) : EN 1993-1-6, hors du domaine de calcul")
        for d in parois:
            d["lambda_p"] = NO.elancement_paroi(d["type"], d["c_t"], d["epsilon"])
            d["rho"] = NO.rho(d["type"], d["lambda_p"])
            d["retrait"] = d["n"] * (1.0 - d["rho"]) * d["c"] * d["t"]      # mm²
        A_eff = A - sum(d["retrait"] for d in parois)
    return {"fabrication": fab, "produit": produit, "t": t, "fy": fy, "source_fy": MA.source(nuance, t, produit, "fy"),
            "epsilon": eps, "fy_par_paroi": len({d["fy"] for d in parois}) > 1, "parois": parois, "classe": classe, "A": A,
            "A_eff": A_eff, "h_t": h_t, "bh_2t": bh_2t}


def _axe(cle: str, ax_sec: Dict, ax_in: Dict, L: float, A_calc: float, fy: float, alpha: float, courbe: str, regle: str,
         N: float, gamma_M1: float) -> Dict:
    """Un axe : N_cr, λ̄, φ, χ, N_b,Rd, η."""
    Lcr = EN.longueur_flambement(ax_in, L)                # m
    I_mm4 = ax_sec["I"] * 1e4
    L_mm = Lcr * 1e3
    Ncr, lb = NO.euler(A_calc, I_mm4, L_mm, fy)
    phi, chi = NO.phi_chi(lb, alpha)
    NbRd = chi * A_calc * fy / gamma_M1                    # N
    taux = (N * 1e3) / NbRd
    return {"cle": cle, "nom": ax_sec["nom"], "appuis": ax_in["appuis"], "maintiens": ax_in["maintiens"],
            "k": EN.coefficient(ax_in, L), "Lcr": Lcr, "I": ax_sec["I"], "i": ax_sec["i"], "Ncr": Ncr / 1e3,
            "lambda": Lcr * 1e2 / ax_sec["i"], "lambda1": NO.lambda_1(fy), "lambdabar": lb, "courbe": courbe, "alpha": alpha,
            "regle": regle, "phi": phi, "chi": chi, "NbRd": NbRd / 1e3, "taux": taux, "negligeable": lb <= LIMITE_NEGLIGEABLE,
            "Ncr_N": Ncr, "NbRd_N": NbRd}


def _torsion(p: Dict, b: Dict, sec: Dict, axes: Dict) -> Dict:
    """Le flambement par TORSION d'un I ou d'un H à deux axes de symétrie (§6.3.1.4), sous la forme d'un axe (``_axe``) : le
    calcul du choix de profilé (``acier/barre/ec3_flambement.ajouter``), avec l'aire, la f_y et les longueurs de CE module ;
    ``Lcr`` est L_T. Il refait aussi les axes y et z : tests/test_flambement_moteur.py les lie, au bit près."""
    LT = EN.longueur_torsion(b)
    G, gM1 = PA.valeur("G"), b["gamma_M1"]
    s = SB.du_catalogue(p["nom"])
    J = Journal("ec3", "EN 1993-1-1")
    J.G.update({"couvert": True, "A_N": sec["A_eff"], "fy": sec["fy"]})
    longueurs = {a: {"L": axes[a]["Lcr"] * 1e3, "u": 1.0, "Lcr": axes[a]["Lcr"] * 1e3, "courbe": None} for a in ("y", "z")}
    BF.ajouter(J, {"section": s, "nuance": b["nuance"], "NEd": b["N"] * 1e3, "axes": longueurs, "torsion": {"Lcr": LT * 1e3},
                   "parametres": {"E": NO.E_ACIER, "G": G, "gamma_M1": gM1}})
    T = J.G["flambement"]["T"]
    return {"cle": "T", "nom": "torsion", "Lcr": LT, "G": G, "It": p["It"], "Iw": p["Iw"], "iy": p["iy"], "iz": p["iz"], "i0": T["i0"],
            "Ncr": T["N_cr"] / 1e3, "lambdabar": T["lambda_bar"], "courbe": T["courbe"], "alpha": NO.ALPHA[T["courbe"]], "phi": T["Phi"],
            "chi": T["chi"], "NbRd": T["N_b_Rd"] / 1e3, "taux": b["N"] * 1e3 / T["N_b_Rd"]}


def verifier(barre: Dict) -> Dict:
    """La barre vérifiée ; ``statut`` IMPOSSIBLE (et ``motif``) quand la norme ne couvre pas le profilé."""
    b = EN.normaliser(barre)
    p = SE.profil(b["profil"])
    out = {"nom": b["nom"], "profil": p["nom"], "famille": p["famille"], "nuance": b["nuance"], "N": b["N"], "L": b["L"],
           "gamma_M0": b["gamma_M0"], "gamma_M1": b["gamma_M1"], "E": NO.E_ACIER, "masse_lineique": p["masse"],
           "masse": p["masse"] * b["L"], "avertissements": [NOUVEAU]}
    try:
        sec = _section(p, b["nuance"])
        fab = sec["fabrication"]
        cy, cz, regle = NO.courbes(fab, b["nuance"], p.get("h"), p.get("b"), p.get("tf"))
    except NO.HorsDomaine as e:
        out.update({"statut": IMPOSSIBLE, "motif": str(e), "taux_max": None, "gouvernant": None, "verifications": []})
        return out
    A_calc = sec["A_eff"]
    axes_sec = SE.axes(p)
    axes = {}
    for cle, courbe in (("y", cy), ("z", cz)):
        axes[cle] = _axe(cle, axes_sec[cle], b["axes"][cle], b["L"], A_calc, sec["fy"], NO.ALPHA[courbe], courbe, regle,
                         b["N"], b["gamma_M1"])
    NcRd = A_calc * sec["fy"] / b["gamma_M0"] / 1e3       # kN
    t_sec = b["N"] / NcRd
    verifs = [{"cle": "y", "nom": f"Flambement autour de {axes['y']['nom']}", "taux": axes["y"]["taux"], "valeur": b["N"], "limite": axes["y"]["NbRd"]},
              {"cle": "z", "nom": f"Flambement autour de {axes['z']['nom']}", "taux": axes["z"]["taux"], "valeur": b["N"], "limite": axes["z"]["NbRd"]},
              {"cle": "section", "nom": "Résistance de la section", "taux": t_sec, "valeur": b["N"], "limite": NcRd}]
    torsion = _torsion(p, b, sec, axes) if fab == "lamine_I" else None
    if torsion:
        verifs.insert(2, {"cle": "T", "nom": "Flambement par torsion", "taux": torsion["taux"], "valeur": b["N"], "limite": torsion["NbRd"]})
    # la gouvernante : la plus petite RÉSISTANCE (tous les taux valent N_Ed / limite, le même N_Ed), la section à égalité
    # (audit du 28/11/2026, FC-01). Avant : le plus grand taux, et à égalité la première de la liste — à N_Ed = 0, le
    # verdict nommait y-y et sa résistance (1 110,6 kN pour la HEA 200 de 4 m) quand la barre ne résiste qu'à 794,0 kN
    # autour de z-z ; une barre très courte (χ = 1) nommait y-y au lieu de la résistance de la section.
    gov = min(verifs, key=lambda v: (v["limite"], v["cle"] != "section"))
    taux_max = max(v["taux"] for v in verifs)
    sec.update({"NcRd": NcRd})
    out.update({"statut": OK if taux_max <= 1.0 else NOK, "motif": "", "section": sec, "axes": axes, "torsion": torsion, "verifications": verifs,
                "taux_max": taux_max, "gouvernant": gov["cle"], "courbes": {"y": cy, "z": cz, "regle": regle}})
    av = out["avertissements"]
    reduite = sec["classe"] == 4 and sec["A_eff"] < sec["A"]
    if reduite:
        av.append("Section de classe 4 en compression : l'aire efficace A_eff (EN 1993-1-5 §4.4) remplace A dans λ̄, N_b,Rd et N_c,Rd.")
    elif sec["classe"] == 4:
        av.append("Section de classe 4 au sens du Tableau 5.2, mais aucune paroi n'est réduite par l'EN 1993-1-5 §4.4 (ρ = 1) : A_eff = A.")
    if reduite:
        if not SE.symetrique(p):
            av.append("Classe 4 et section non bi-symétrique : le moment dû au décalage e_N du centre de gravité efficace "
                      "(§6.2.2.5(4)) n'est pas pris en compte.")
    if fab == "U":
        av.append("Section en U : le flambement par flexion-torsion (§6.3.1.4) n'est pas vérifié ici.")
    elif fab == "L":
        av.append("Cornière : flambement autour des axes principaux u-u et v-v ; le flambement par torsion et flexion-torsion "
                  "(§6.3.1.4) et l'excentricité des attaches (annexe BB.1.2) ne sont pas pris en compte.")
    return out


# ------------------------------------------------------------------ le sélecteur
def candidats(barre: Dict, familles: Sequence[str]) -> List[Dict]:
    """Chaque profilé des familles données, vérifié avec les autres données de la barre : {nom, famille, masse, taux,
    statut, motif}, TRIÉS PAR MASSE. Les profilés que la norme ne couvre pas restent (statut IMPOSSIBLE, taux None)."""
    b = EN.normaliser(barre)
    out = []
    for nom in SE.noms(list(familles)):
        b["profil"] = nom
        r = verifier(b)
        out.append({"nom": nom, "famille": r["famille"], "masse": r["masse_lineique"], "taux": r["taux_max"], "statut": r["statut"],
                    "motif": r.get("motif", ""), "courbes": r.get("courbes"), "gouvernant": r.get("gouvernant")})
    out.sort(key=lambda c: (c["masse"], c["nom"]))
    return out


def plus_leger(cands: Sequence[Dict]) -> Optional[Dict]:
    """Le plus léger qui tient (η ≤ 1) ; None si aucun."""
    tient = [c for c in cands if c["taux"] is not None and c["taux"] <= 1.0]
    return min(tient, key=lambda c: (c["masse"], c["nom"])) if tient else None
