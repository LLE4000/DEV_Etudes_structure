# -*- coding: utf-8 -*-
"""Chaque GRANDEUR d'une formule imprimée a sa ligne (une responsabilité : compléter les formules d'une vérification de BARRE par celles qui
calculent ce qu'elles reprennent) — que seule la note A3 lit.

Demande du propriétaire du 02/01/2027 : « il n'y a pas le détail de toutes les lignes de calcul ». Une vérification ne nomme que SES formules :
« σ = σP + σMy + σMz = 0 + 107,7 + 0 » reprenait un σMy qu'aucune ligne ne calculait. ``completer`` pose avant chaque formule celle de chacun
de ses termes :

1. le bloc du MOTEUR qui a ce symbole et cette valeur (``x["calcul"]``, la même méthode), et les siens avant lui ; écrit par un chapitre
   précédent, ce bloc seul, que la note reprend (« σMy = 107,7 N/mm² (§ 4) ») ;
2. à défaut une COPIE NOMMÉE (``_copies``) : la grandeur que le moteur calcule sans l'écrire (un minimum, un maximum, une résistance de
   référence, un moment statique), refaite depuis ses données ; elle n'est écrite que si elle redonne la valeur du moteur (``_juste``).

Une donnée, un effort (``developpement_efforts``) et une limite du chapitre des limites n'ont rien à compléter. ``classement`` : la classe de la
section, paroi par paroi."""
import math
from itertools import product
from typing import Callable, Dict, Iterator, List, Optional

from acier.note_a3 import developpement as D

from . import ec3_ame as EA
from . import ec3_classe as CL
from . import ec3_section as SEC
from . import ecriture as EC
from . import formules as FO
from . import moteur as MO
from . import parametres as PA
from . import prs as PR
from .resultat import Journal, terme as _t

# (le contrat de ``formules.GABARITS`` : ses identifiants dans l'ordre des termes, son expression, ses décimales)
GABARITS = {
    "n_egal": (("a",), "a", 3), "n_quotient": (("a", "b"), "a/b", 2), "n_somme": (("a", "b"), "a + b", 1), "n_moins": (("a", "b"), "a - b", 1),
    "n_produit": (("b", "t"), "b*t", 0),
    "n_moitie": (("A",), "A/2", 0), "n_min": (("a", "b"), "min(a, b)", 3), "n_min3": (("a", "b", "c"), "min(a, b, c)", 1),
    "n_max": (("a", "b"), "max(a, b)", 3), "n_ailes": (("b", "tf"), "2*b*tf", 0), "n_2_produits": (("b1", "t1", "b2", "t2"), "b1*t1 + b2*t2", 0),
    "n_sigma_P": (("P", "A"), "P*1e3/A", 1), "n_A_fy": (("A", "fy"), "A*fy/1e3", 0), "n_W_fy": (("W", "fy"), "W*fy/1e3", 1),
    "n_a": (("A", "b", "t"), "min((A - 2*b*t)/A, 0.5)", 3), "n_w": (("Wpl", "Wel"), "min(Wpl/Wel, 1.5)", 3),
    "n_CmLT": (("Cmy", "aLT", "rz", "rT"), "max(Cmy**2*aLT/sqrt((1 - rz)*(1 - rT)), 1)", 3),
    "n_M_cr0": (("Ncr", "Iw", "Iz", "G", "It"), "Ncr*sqrt(Iw/Iz*1e2 + G*It/Ncr*10)/1e3", 1),
    "n_k_F": (("ss", "c", "hw"), "min(2 + 6*(ss + c)/hw, 6)", 2), "n_chi_F": (("lb",), "min(0.5/lb, 1)", 3),
    "n_le": (("k", "E", "tw", "fy", "hw", "ss", "c"), "min(k*E*tw**2/(2*fy*hw), ss + c)", 1),
    "n_z": (("h", "tf"), "h/2 - tf", 1), "n_z_moins": (("h", "tf"), "tf - h/2", 1), "n_S": (("b", "tf", "h"), "b*tf*(h - tf)/2/1e3", 1),
    "n_lw": (("e", "tw"), "15*e*tw", 1), "n_ks_moins": (("psi",), "7.81 - 6.29*psi + 9.78*psi**2", 2), "n_ks_plus": (("psi",), "8.2/(1.05 + psi)", 2),
    "n_c_I": (("b", "tw", "r"), "(b - tw)/2 - r", 1), "n_c_I_ame": (("h", "tf", "r"), "h - 2*tf - 2*r", 1), "n_c_tube": (("b", "t"), "b - 3*t", 1),
    "n_c_prs": (("b", "tw", "a"), "(b - tw)/2 - sqrt(2)*a", 1), "n_c_prs_ame": (("hw", "a"), "hw - 2*sqrt(2)*a", 1),
    "n_A_semelle": (("b", "t", "a", "tw"), "b*t + sqrt(2)*a*tw", 0), "n_v_haut": (("h", "t", "a", "z"), "h - t - sqrt(2)*a - z", 1),
    "n_v_bas": (("z", "t", "a"), "z - t - sqrt(2)*a", 1),
    "n_alpha": (("N", "c", "t", "fy"), "min(0.5 + N*1e3/(2*c*t*fy), 1)", 3), "n_psi": (("N", "A", "fy"), "min(2*N*1e3/(A*fy) - 1, 1)", 3),
    "n_alpha_prs": (("N", "fy", "Afc", "Aft", "c", "t"), "min(0.5 + (N*1e3/fy - Afc + Aft)/(2*c*t), 1)", 3),
    "n_v": (("v", "tf"), "v - tf", 1), "n_v_moins": (("v", "tf"), "tf - v", 1), "n_S_v": (("b", "tf", "v"), "b*tf*(v - tf/2)/1e3", 1)}
# la contrainte de flexion de la méthode ELS, C·M/(φed·W·PE) : un facteur égal à 1 ne s'écrit pas (``_sigma_M``)
SIGMA_M = {}
for _c, _p, _e in product((False, True), repeat=3):
    SIGMA_M[_c, _p, _e] = f"n_sigma_M{'C' * _c}{'f' * _p}{'P' * _e}"
    _bas = "phi*" * _p + "W" + "*PE" * _e
    GABARITS[SIGMA_M[_c, _p, _e]] = (("C",) * _c + ("M",) + ("phi",) * _p + ("W",) + ("PE",) * _e,
                                     "C*" * _c + "M*1e3/" + (f"({_bas})" if _p or _e else _bas), 1)
TEXTE = "texte"                   # un « bloc » qui n'est qu'une phrase (``termes`` vide) : elle dit la valeur d'un terme
# un terme que la formule nomme autrement que la ligne qui le calcule : la formule prend ce nom-là
AUTRES_NOMS = {"a_615": {"σ_z": "σ_z,Ed", "τ": "τ_Ed"}, "e_N_cr_T": {"I_w": "I_ω"}}
# la même grandeur sous deux noms de la norme (6.2.9.1 reprend la résistance de 6.2.4, 6.2.5) : une ligne dit leur égalité
MEMES = {"N_pl,Rd": "N_c,Rd", "M_pl,y,Rd": "M_c,y,Rd", "M_pl,z,Rd": "M_c,z,Rd", "M_N,z,Rd": "M_c,z,Rd", "M_pl,Rd": "M_c,Rd", "φ_ed": "φ_d",
         "C_my": "C_my,0", "C_mz": "C_mz,0"}
# un terme que dit un MESSAGE de la vérification (son début) : il vient avant la formule, complété de sa valeur s'il ne l'écrit pas
DITS_PAR = {"χ_LT": "Déversement négligeable", "χ": "λ̄ ≤ 0,2", "k_F": "Type ("}
M2_NUL = "m₂ = 0"                 # (chaque lieu dit pourquoi le sien est nul : « λ̄_F ≤ 0,5 », ou la borne des deux branches)
CAS_LT = {"neglige": "négligeable", "empeche": "empêché", "sans_objet": "sans objet"}            # (``ec3_deversement`` : χ_LT = 1)
# les termes de l'annexe A que le flambement ne change pas, sans effort normal ou sans longueur de flambement
SANS_FLAMBEMENT = ("N_Ed/N_cr,y", "N_Ed/N_cr,z", "λ̄_max", "χ_y", "χ_z", "μ_y", "μ_z", "C_my", "C_mz")


def _f(symbole: str, gabarit: str, termes: List[Dict], resultat: float, unite: str = "") -> Dict:
    return {"cle": "note_" + symbole, "gabarit": gabarit, "symbole": symbole, "termes": termes, "resultat": resultat, "unite": unite}


def _phrase(symbole: str, valeur: float, texte: str, *dit: str) -> Dict:
    """Une phrase qui dit la valeur d'un terme ; ``dit`` : les autres termes qu'elle dit."""
    return dict(_f(symbole, TEXTE, [], valeur), texte=texte, dit=dit)


def _juste(f: Dict) -> bool:
    """La formule redonne-t-elle sa valeur ? (une phrase : toujours)"""
    if f["gabarit"] == TEXTE:
        return True
    noms, expression, _nd = GABARITS.get(f["gabarit"]) or FO.GABARITS[f["gabarit"]]
    return D.juste(D.Sub("", expression, {n: ("", t["valeur"]) for n, t in zip(noms, f["termes"])}, f["resultat"]))


def _sigma_M(a: str, s: Dict, M: float, val: float, C: float, phi: float, PE: float = 1.0) -> Dict:
    """σMy ou σMz (``a`` : l'axe), ``M`` en kN·m ; un facteur égal à 1 — C, φed, PE sans effort normal — ne s'écrit pas."""
    t = ([_t(f"C_{a}", C)] * (C != 1) + [_t(f"M_{a}", M, "kN·m")] + [_t("φ_ed", phi)] * (phi != 1)
         + [_t(f"W_{a}", (s.get(f"Wel_{a}") or 0.0) / 1e3, "cm³")] + [_t(f"PE_{a}", PE)] * (PE != 1))
    return _f(f"σ_M{a}", SIGMA_M[C != 1, phi != 1, PE != 1], t, val, "N/mm²")


def _lieu(R, c) -> Optional[Dict]:
    """Le lieu sous force concentrée que la vérification ``c`` juge ; None ailleurs."""
    return next((L for L in R.r["ame"].get("lieux") or () if c.key in L["verifications"]), None) if c.methode == "ame" else None


def _copies(R, x: Dict, c, f: Dict, sym: str, val: float, par: Callable[[str], Optional[Dict]]) -> Iterator[Dict]:
    """Les lignes possibles de la grandeur ``sym`` (valeur ``val``) que la formule ``f`` reprend et que le moteur n'écrit pas — la première
    qui redonne ``val`` est la bonne ; aucune : une donnée. ``par(symbole)`` : la ligne de ce symbole, dans la même méthode."""
    s, G = MO.section_de(R.el), x.get("grandeurs") or {}
    lus = {t["symbole"]: t["valeur"] for b in [*reversed(x.get("calcul") or ()), *c.blocs, f] for t in b["termes"]}
    fy, a, p = lus.get("f_y"), sym[-1], s.get("prs") if isinstance(s.get("prs"), dict) else {}

    def de(k, n, symbole, unite=""):                              # une propriété de la section, dans l'unité de la formule
        return _t(symbole, s[k] / 10 ** n if s.get(k) is not None else None, unite)

    def ligne(symbole, unite=""):                                 # le résultat d'une autre ligne
        return _t(symbole, par(symbole)["resultat"] if par(symbole) else None, unite)
    if par(MEMES.get(sym, "")):
        autre = par(MEMES[sym])
        yield _f(sym, "n_egal", [_t(autre["symbole"], autre["resultat"])], val, autre.get("unite") or "")
    m = next((m for m in c.v.get("messages") or () if sym in DITS_PAR and m.startswith(DITS_PAR[sym])), None)
    if m is not None and (f"{sym} = " in m if sym == "k_F" else val == 1):
        yield _phrase(sym, val, m if f"{sym} = " in m else f"{m.rstrip('.')} : {sym} = {EC.nombre(val)}.", *["m₂"] * (M2_NUL in m))
    cas = (G.get("deversement") or {}).get("cas")
    if sym == "χ_LT" and val == 1 and cas in CAS_LT:
        yield _phrase(sym, val, f"Déversement {CAS_LT[cas]} : χ_LT = 1.")
    # ---- la méthode ELS (les efforts du lieu de la vérification : ``section``, en N et N·mm ; les aires : ``historique.aires_cisaillement``)
    ici = c.v.get("section") or {}
    if sym == "σ_P":
        t = [_t("P", abs(ici.get("N") or 0.0) / 1e3 if val else 0.0, "kN"), _t("A", s["A"], "mm²")]
        yield _f(sym, "n_sigma_P", t, val, "N/mm²")
        yield _f(sym, "sigma_P", t + [_t("φ_min", G.get("phi_min"))], val, "N/mm²")
    elif sym in ("σ_My", "σ_Mz"):
        M = abs(ici.get("M" + a) or 0.0) / 1e6 if val else 0.0
        yield _sigma_M(a, s, M, val, G.get("C_" + a) or 1.0 if val else 1.0, (G.get("deversement") or {}).get("phi") or 1.0 if val and a == "y" else 1.0)
    elif sym == "φ_min":
        yield _f(sym, "n_min", [ligne("φ_y"), ligne("φ_z")], val)
    elif sym == "τ":
        yield _f(sym, "n_somme", [ligne("τ_z", "N/mm²"), ligne("τ_y", "N/mm²")], val, "N/mm²")
        yield _f(sym, "tau", [_t("V_z", 0.0, "kN"), _t("A_âme", G.get("A_ame"), "mm²")], val, "N/mm²")
    elif sym == "A_âme":
        yield _f(sym, "n_egal", [de("Avz", 0, "A_v,z", "mm²")], val, "mm²")
        yield _f(sym, "n_moitie", [_t("A", s["A"], "mm²")], val, "mm²")
        yield _f(sym, "n_produit", [_t("h_w", p.get("hw"), "mm"), _t("t_w", p.get("tw"), "mm")], val, "mm²")
    elif sym == "A_ailes":
        yield _f(sym, "n_ailes", [_t("b", s.get("b"), "mm"), _t("t_f", s.get("tf"), "mm")], val, "mm²")
        yield _f(sym, "n_moitie", [_t("A", s["A"], "mm²")], val, "mm²")
        yield _f(sym, "n_egal", [de("Avy", 0, "A_v,y", "mm²")], val, "mm²")
        yield _f(sym, "n_2_produits", [_t(n, p.get(n.replace("_", "")), "mm") for n in ("b_1", "t_1", "b_2", "t_2")], val, "mm²")
    elif sym == "λ_E":
        yield _f(sym, "lambda_E", [_t("E", 210000.0), _t("f_y", fy)], val)
    # ---- la section, le flambement et l'annexe A de l'Eurocode 3
    elif sym in ("a", "a_w", "a_f"):
        n, b, t = {"a": ("b", s.get("b"), "t_f"), "a_w": ("b", s.get("b"), "t"), "a_f": ("h", s.get("h"), "t")}[sym]
        yield _f(sym, "n_a", [_t("A", s["A"], "mm²"), _t(n, b, "mm"), _t(t, s.get(t.replace("_", "")), "mm")], val)
    elif sym == "A_w" and s.get("tw"):
        yield _f(sym, "n_produit", [_t("h_w", val / s["tw"], "mm"), _t("t_w", s["tw"], "mm")], val, "mm²")
    elif sym in ("A_c", "A_t") and p:
        for i in "12" if sym == "A_c" else "21":
            yield _f(sym, "n_produit", [_t("b_" + i, p["b" + i], "mm"), _t("t_" + i, p["t" + i], "mm")], val, "mm²")
    elif sym.startswith("ε"):
        for n in {"ε_w": ("f_y,w", "f_y"), "ε_p": ("f_y,p",)}.get(sym, ("f_y",)):
            yield _f(sym, "e_eps", [_t(n, lus.get(n), "N/mm²")], val)
        yield _f(sym, "e_eps", [_t("f_y,w", (G.get("fy_parois") or {}).get("ame"), "N/mm²")], val)
    elif sym == "N_cr,T":
        T = (G.get("flambement") or {}).get("T") or {}
        yield _f(sym, "e_N_cr_T", [_t("G", 81000.0, "N/mm²"), de("It", 4, "I_t", "cm⁴"), _t("E", lus.get("E"), "N/mm²"), de("Iw", 6, "I_w", "cm⁶"),
                                   _t("L_T", (T.get("Lcr") or 0.0) / 1e3, "m"), _t("i₀", T.get("i0"), "mm")], val, "kN")
    elif sym == "i₀":
        yield _f(sym, "e_i0", [de("iy", 0, "i_y", "mm"), de("iz", 0, "i_z", "mm")], val, "mm")
    elif sym == "N_Ed/N_cr,TF":
        if val == 0:
            yield _phrase(sym, val, "Sans flambement par torsion : N_Ed/N_cr,TF = 0.")
        T = par("N_Ed/N_cr,T")
        if T and T["resultat"] == val:                            # (la ligne de N_Ed/N_cr,T d'abord)
            yield dict(_phrase(sym, val, f"Deux axes de symétrie : N_Ed/N_cr,TF = N_Ed/N_cr,T = {D.fmt(val)}."), termes=[_t(T["symbole"], val)])
    elif sym == "k_c" and not ((R.el.get("ec3") or {}).get("deversement") or {}).get("kc"):
        yield _phrase(sym, val, f"k_c = {EC.nombre(val)} (EN 1993-1-1, tableau 6.6).")
    elif sym == "N_Rk":
        for n, A in (("A", s["A"]), ("A_eff", (G.get("efficace") or {}).get("A_eff"))):
            yield _f(sym, "n_A_fy", [_t(n, A, "mm²"), _t("f_y", fy)], val, "kN")
    elif sym in ("M_y,Rk", "M_z,Rk"):
        b = sym[2]
        for n, k, d in (("W_pl,", "Wpl_", s), ("W_el,", "Wel_", s), ("W_eff,", "Weff_", G.get("efficace") or {})):
            yield _f(sym, "n_W_fy", [_t(n + b, (d.get(k + b) or 0.0) / 1e3, "cm³"), _t("f_y", fy)], val, "kN·m")
    elif sym == "λ̄_max":
        yield _f(sym, "n_max", [ligne("λ̄_y"), ligne("λ̄_z")], val)
    elif sym in ("w_y", "w_z"):
        yield _f(sym, "n_w", [de("Wpl_" + a, 3, "W_pl," + a, "cm³"), de("Wel_" + a, 3, "W_el," + a, "cm³")], val)
    elif sym == "a_LT":
        yield _f(sym, "e_aLT", [de("It", 4, "I_t", "cm⁴"), de("Iy", 4, "I_y", "cm⁴")], val)
    elif sym in ("b_LT", "d_LT") and val == 0:
        yield _phrase(sym, val, "M_z,Ed = 0 : b_LT = d_LT = 0.", "b_LT", "d_LT")
    elif sym in SANS_FLAMBEMENT and val in (0, 1) and (max(G.get("NEd") or 0.0, 0.0) == 0 or any(
            not x_.get("N_cr") for x_ in (G.get("flambement") or {}).values() if isinstance(x_, dict) and "Lcr" in x_)):
        pris = {t["symbole"]: t["valeur"] for b in c.blocs for t in b["termes"] if t["symbole"] in SANS_FLAMBEMENT}
        egaux = [" = ".join([n for n in SANS_FLAMBEMENT if pris.get(n) == v] + [str(v)]) for v in (0, 1) if v in pris.values()]
        yield _phrase(sym, val, ("N_Ed = 0" if max(G["NEd"], 0.0) == 0 else "Longueur de flambement nulle") + " : " + ", ".join(egaux) + ".",
                      *(n for n, v in pris.items() if v in (0, 1)))
    elif sym == "C_mLT" and val == 1:
        A = G.get("annexe_A") or {}
        if A.get("susceptible"):
            yield _f(sym, "n_CmLT", [_t("C_my", A["C_my"]), _t("a_LT", A["a_LT"]), ligne("N_Ed/N_cr,z"), ligne("N_Ed/N_cr,T")], val)
        yield _phrase(sym, val, "Étape 2.a de l'annexe D ANB : C_mLT = 1.")
    elif sym == "z_j" and p:
        yield _phrase(sym, val, f"z_j = {EC.nombre(val)} mm : z_s − 0,5·∫z·(y² + z²)dA/I_y, du centre de gravité vers la semelle comprimée.")
    elif sym in ("M_cr,0", "M_cr,c"):
        if sym == "M_cr,0":
            yield _f(sym, "n_M_cr0", [ligne("N_cr,z", "kN"), de("Iw", 6, "I_ω", "cm⁶"), de("Iz", 4, "I_z", "cm⁴"), _t("G", 81000.0),
                                      de("It", 4, "I_t", "cm⁴")],
                     val, "kN·m")
        yield _phrase(sym, val, "M_cr,0 : moment constant ; M_cr,c : charges au centre de cisaillement (solveur de déversement).", "M_cr,0", "M_cr,c")
    # ---- une section de classe 4
    elif sym == "c/t":
        for q in CL.parois(s):
            yield _f(sym, "n_quotient", [_t("c", q["c"], "mm"), _t("t", q["t"], "mm")], val)
    elif sym == "k_σ":
        psi = {4.0: 1, 23.9: -1}.get(val)
        if psi is not None:
            yield _phrase(sym, val, f"ψ = {EC.nombre(psi)} : k_σ = {EC.nombre(val)} (EN 1993-1-5, tableau 4.1).", "ψ")
        if val == CL.K_SIGMA_CONSOLE:
            yield _phrase(sym, val, f"Semelle uniformément comprimée : k_σ = {EC.nombre(val)} (EN 1993-1-5, tableau 4.2).")
        for g in ("n_ks_moins", "n_ks_plus"):
            yield _f(sym, g, [_t("ψ", lus.get("ψ"))], val)
    elif sym.startswith("ρ_") and f["symbole"] == "A_eff":
        if val == 1:
            yield _phrase(sym, val, f"Paroi entièrement efficace : {sym} = 1.")
        yield _f(sym, "n_egal", [_t("ρ", val)], val)
    elif f["symbole"] == "A_eff" and sym[:2] in ("n_", "c_"):
        yield _phrase(sym, val, "n : le nombre de parois ; c : leur largeur droite (c/t de la classe).",
                      *(t["symbole"] for t in f["termes"] if t["symbole"][:2] in ("n_", "c_")))
    # ---- un raidisseur : l'âme participante de chaque côté
    elif sym in ("l_g", "l_d"):
        e = math.sqrt(235.0 / (lus.get("f_y,w") or lus.get("f_y,d") or math.inf))
        yield _f(sym, "n_lw", [_t("ε_w", e), _t("t_w", s.get("tw"), "mm")], val, "mm")
        if val == 0:
            yield _phrase(sym, val, f"{sym} = 0 : bout de la barre.")
    # ---- l'âme sous une force concentrée, et sa jonction avec la semelle (un PRS : v, du centre de gravité à la face de la semelle)
    L = _lieu(R, c)
    if L is None:
        return
    fcr = {t["symbole"]: t for t in (par("F_cr") or {"termes": ()})["termes"]}
    k = {t["symbole"]: t["valeur"] for t in (par("k_F") or {"termes": ()})["termes"]}
    ss = k.get("s_s", L.get("ss") or 0.0)                         # (k_F plafonné : le moteur ne l'écrit pas ; c, du bord de la charge au bout de la barre)
    ss_c = [_t("s_s", ss, "mm"), _t("c", k.get("c", max(min(L["x"], sum(R.el["travees"]) - L["x"]) * 1e3 - ss / 2.0, 0.0)), "mm")]
    if sym == "m₂" and val == 0:
        yield from (_phrase(sym, val, m) for m in c.v.get("messages") or () if M2_NUL in m)
    elif sym == "l_y":
        yield _f(sym, "n_min3", [ligne(f"l_y,{i}", "mm") for i in (1, 2, 3)], val, "mm")
    elif sym == "k_F" and L.get("type") == "c":
        yield _f(sym, "n_k_F", [*ss_c, _t("h_w", lus.get("h_w"), "mm")], val)
    elif sym == "l_e" and fcr:
        yield _f(sym, "n_le", [fcr["k_F"], fcr["E"], fcr["t_w"], _t("f_y", fy), fcr["h_w"], *ss_c], val, "mm")
    elif sym == "χ_F":
        yield _f(sym, "n_chi_F", [ligne("λ̄_F")], val)
    elif sym == "v":
        yield _f(sym, "n_egal", [de("z_g", 0, "z_g", "mm")], val, "mm")
        yield _f(sym, "n_moins", [_t("h", s["h"], "mm"), de("z_g", 0, "z_g", "mm")], val, "mm")
    elif sym in ("z", "S_f"):
        h, tf = _t("h", s.get("h"), "mm"), _t("t_f", s.get("tf"), "mm")
        yield (_f(sym, "n_S", [_t("b_f", s.get("b"), "mm"), tf, h], val, "cm³") if sym == "S_f"
               else _f(sym, "n_z" if val > 0 else "n_z_moins", [h, tf], val, "mm"))
        for cote in ("haut", "bas"):
            n = EA.niveaux_semelle(s, cote)
            v, tf = _t("v", abs(n["z_moyen"]) + n["tf"] / 2.0, "mm"), _t("t_f", n["tf"], "mm")
            yield (_f(sym, "n_S_v", [_t("b_f", n["bf"], "mm"), tf, v], val, "cm³") if sym == "S_f"
                   else _f(sym, "n_v" if val > 0 else "n_v_moins", [v, tf], val, "mm"))


# la largeur droite c d'une paroi, par son rôle : le gabarit et ses cotes (un profil reconstitué : a, la gorge des cordons)
LARGEURS = {"semelle": ("n_c_I", "b", "t_w", "r"), "ame": ("n_c_I_ame", "h", "t_f", "r"), "b": ("n_c_tube", "b", "t"), "h": ("n_c_tube", "h", "t"),
            "semelle_haut": ("n_c_prs", "b_1", "t_w", "a"), "semelle_bas": ("n_c_prs", "b_2", "t_w", "a"), "ame_prs": ("n_c_prs_ame", "h_w", "a")}


def _paroi(s: Dict, p: Dict, N: float, fy: float, lus: set) -> Iterator[Dict]:
    """Ce que le moteur n'écrit pas d'une paroi ``p`` : sa largeur droite c, depuis les cotes (le catalogue donne c/t) ; ce que lisent α et ψ
    d'un profil reconstitué (les aires des semelles, les bords de l'âme) ; α ou ψ plafonné à 1. ``lus`` : les termes de sa limite."""
    q, mono = s.get("prs") or {}, p.get("prs_mono")

    def cote(n):
        k = n.replace("_", "")
        return _t(n, s["s"] / math.sqrt(2.0) if q and n == "a" else q.get(k, s.get(k, s.get(n))), "mm")
    gabarit, *cotes = LARGEURS.get("ame_prs" if q and p["role"] == "ame" else p["role"], ("",))
    f = _f(f"c ({p['nom']})", gabarit, [cote(n) for n in cotes], p["c"], "mm")
    if cotes and None not in [t["valeur"] for t in f["termes"]]:
        noms, expression, _nd = GABARITS[gabarit]
        if math.isclose(D.evaluer(expression, {n: t["valeur"] for n, t in zip(noms, f["termes"])}), p["c"], rel_tol=1e-5):
            yield f
    rangs = "12" if mono and math.isclose(p["v_c"] + s["z_g"], p["z_haut"]) else "21"           # (la semelle comprimée, puis l'autre)
    for A, v, i in zip(("A_fc", "A_ft"), ("v_c", "v_t"), rangs if mono else ""):
        if "α" in lus:
            yield _f(A, "n_A_semelle", [cote("b_" + i), cote("t_" + i), cote("a"), cote("t_w")], p[A], "mm²")
        if "ψ" in lus:
            yield (_f(v, "n_v_haut", [cote("h"), cote("t_1"), cote("a"), cote("z_g")], p[v], "mm") if i == "1"
                   else _f(v, "n_v_bas", [cote("z_g"), cote("t_2"), cote("a")], p[v], "mm"))
    NEd, fyd, c = _t("N_Ed", N / 1e3, "kN"), _t("f_y", fy, "N/mm²"), _t("c", p["c"], "mm")
    t = _t("t_w" if p["n"] == 1 else "2·t", p["n"] * p["t"], "mm")
    if "α" in lus and p["alpha"] == 1:
        yield (_f("α", "n_alpha_prs", [NEd, fyd, _t("A_fc", p["A_fc"], "mm²"), _t("A_ft", p["A_ft"], "mm²"), c, t], 1.0) if mono
               else _f("α", "n_alpha", [NEd, c, t, fyd], 1.0))
    if "ψ" in lus and p["psi"] == 1 and not mono:
        yield _f("ψ", "n_psi", [NEd, _t("A", s["A"], "mm²"), fyd], 1.0)


def classement(R) -> List[tuple]:
    """La classe de la section, paroi par paroi — les blocs que le moteur écrit en classant (``ec3_section._classification``, rejouée sur les
    grandeurs qu'il rend ; il n'en garde que les noms) et ceux de ``_paroi`` : [(la paroi, son état, ses formules de c, ε, α et ψ, celle de
    c/t, celle de sa limite, sa classe)] ; une paroi tendue n'a pas de limite (None)."""
    G = (R.r["methodes"].get("ec3") or {}).get("grandeurs") or {}
    if not G.get("classification"):
        return []
    J, s = Journal("", ""), MO.section_de(R.el)
    cl = SEC._classification(J, {"section": s, "fy": G["fy"], "fy_parois": G.get("fy_parois"),
                                 "semelle_comprimee": PR.BAS if G["MyEd"] < 0 else PR.HAUT}, G["NEd"], G["My_calcul"], G["Mz_calcul"])
    blocs = {"eps": _f("ε", "e_eps", [_t("f_y", G["fy"], "N/mm²")], cl["epsilon"])} | {b["cle"]: b for b in J.calcul}
    out = []
    for p in cl["parois"]:
        lim = blocs.get((p.get("limite") or {}).get("formule"))
        if lim:                                                   # (« 9·ε », jamais « k·ε »)
            lim = dict(lim, termes=[dict(t, symbole=EC.nombre(t["valeur"])) if t["symbole"] == "k" else t for t in lim["termes"]],
                       tient=p["classe"] <= p["limite"]["classe"])
        lus = {t["symbole"] for t in lim["termes"]} if lim else set()
        avant = [*_paroi(s, p, G["NEd"], G["fy"], lus)]
        avant += [blocs[k] for k in ("eps", f"eps_{SEC.INDICE_EPS.get(p['role'])}", f"alpha_{p['role']}", f"psi_{p['role']}")
                  if k in blocs and blocs[k]["symbole"] in lus]
        out.append((p["nom"], p["etat"], avant, _f("c/t", "n_quotient", [_t("c", p["c"], "mm"), _t("t", p["t"], "mm")], p["c_t"]), lim, p["classe"]))
    return out


def elastique(R) -> Optional[tuple]:
    """Le contrôle élastique (6.1) que le moteur cite « pour information » quand il dépasse 1 (``ec3_section.controle_elastique``, rejoué sur
    les efforts que son message nomme) : (le point, ses formules) ; None sinon."""
    x = R.r["methodes"].get("ec3") or {}
    a = next((a for a in x.get("alertes") or () if a["code"] == "elastique"), None)
    if a is None:
        return None
    J = Journal("", "")
    SEC.controle_elastique(J, {"section": MO.section_de(R.el), "fy": x["grandeurs"]["fy"], "parametres": PA.jeu(R.el.get("parametres")),
                               **a["rapport"]["efforts"]})
    point = J.G["controle_elastique"]["point"]
    return point if any(f["symbole"] == "τ_Ed" for f in J.calcul) else f"{point} : τEd = 0", J.calcul


def _efficaces(R, c) -> List[Dict]:
    """Les lignes de la section de classe 4 que (7.2) reprend (A_eff, W_eff,y) : ``ame`` classe la section sous les efforts du lieu et n'en
    garde que les valeurs ; rejouées sous ces efforts."""
    lus = {t["symbole"]: t["valeur"] for b in c.blocs for t in b["termes"]}
    if c.methode != "ame" or not {"A_eff", "W_eff,y"} & set(lus):
        return []
    d = {"section": MO.section_de(R.el), "nuance": R.el["nuance"], "norme_produit": R.el.get("norme_produit"), "parametres": PA.jeu(R.el.get("parametres")),
         "NEd": (lus.get("N_Ed") or 0.0) * 1e3, "MyEd": (lus.get("M_Ed") or 0.0) * 1e6, "voilement": False}
    return [b for b in SEC.verifier(d)["calcul"] if b["symbole"] in ("λ̄_p", "ρ", "A_eff", "W_eff,y")]


def completer(R) -> None:
    """Complète les formules (``blocs``) de chaque vérification de ``R``, dans l'ordre d'impression."""
    ecrites = set()                                               # (ce que les chapitres précédents ont écrit : un symbole, sa valeur)
    for c in R.checks:
        x = R.r["ame"] if c.methode == "ame" else R.r["methodes"].get(c.methode) or {}
        L = _lieu(R, c)                                           # (un lieu ne lit que ses formules : la même valeur ailleurs en est une autre)
        calcul = [b for b in x.get("calcul") or () if L is None or b["cle"].split("/")[0] in L["verifications"]] + _efficaces(R, c)
        connus = {(b["symbole"], b["resultat"]): b for b in reversed(calcul)}
        propres = list(c.blocs)
        blocs: List[Dict] = []
        ici = set()                                               # (ce que ce chapitre a écrit ; un symbole seul : une phrase le dit)

        def par(symbole):
            """La ligne de ce symbole : celle que cette vérification écrit, sinon la première de la méthode."""
            return next((b for b in [*blocs, *propres, *calcul] if b["symbole"] == symbole and b["gabarit"] != TEXTE), None)

        def poser(f):
            if f["gabarit"] in ("sigma_My", "sigma_Mz"):
                v, a = {t["symbole"]: t["valeur"] for t in f["termes"]}, f["symbole"][-1]
                f = _sigma_M(a, MO.section_de(R.el), v[f"M_{a}"], f["resultat"], v[f"C_{a}"], v.get("φ_ed", 1.0), v[f"PE_{a}"])
            noms = dict(AUTRES_NOMS.get(f["gabarit"], {}))
            if par("W_pl,eff"):                                   # (le module de la classe 2 efficace : un seul nom)
                noms["W_pl,eff,y"] = "W_pl,eff"
            seules = [n for n in ("τ_z", "τ_y") if par(n)]
            if f["gabarit"] == "sigma_eq" and len(seules) == 1:   # (un seul effort tranchant : τ est le sien)
                noms["τ"] = seules[0]
            f = dict(f, termes=[dict(t, symbole=EC.nombre(t["valeur"]) if t["symbole"] == "k" else noms.get(t["symbole"], t["symbole"]))
                                for t in f["termes"]])
            for t in f["termes"]:
                cle = t["symbole"], t["valeur"]
                if cle in ici or t["symbole"] in ici or f["gabarit"] == "n_egal" and cle in ecrites:     # (l'égalité reprise la nomme)
                    continue
                g = connus.get(cle) or next((g for g in _copies(R, x, c, f, *cle, par) if _juste(g)), None)
                if g is None or (g["symbole"], g["resultat"]) == (f["symbole"], f["resultat"]):
                    continue
                ici.add(cle)
                if cle in ecrites and g["gabarit"] != TEXTE:
                    blocs.append(g)
                elif cle not in ecrites or t["symbole"] == "m₂":
                    poser(g)
            blocs.append(f)
            ici.add((f["symbole"], f["resultat"]))
            ici.update(f.get("dit") or ())

        for f in propres:
            if (f["symbole"], f["resultat"]) not in ici or f is propres[-1]:
                poser(f)
        c.blocs = blocs
        ecrites |= ici
