# -*- coding: utf-8 -*-
"""Résistances du plancher (§ 2 et § 3 de l'étude).

- Béton armé (dalle, prédalle) : les formules de ``modules/poutre.py`` et
  ``modules/dalle.py`` INVERSÉES — M_adm = min(αb·μ·b·d² ; As·fyd·0,9·d),
  V_adm = τadm,I·0,75·b·h — sur les classes de ``beton_classes.json``. Ces
  formules existent dans ``poutre.py`` à l'intérieur d'une fonction liée à
  l'état Streamlit : elles sont RECOPIÉES ici, nommées, et le test
  ``tests/test_charges_plancher_moteur.py`` les lie au texte de
  ``poutre.py`` (copie tenue = vue, R2).
- Hourdis : résistances de catalogue avec leur nature (P-1) : valeurs de
  CALCUL (M_Rd, V_Rd), comparées à des efforts ELU — γG sur les poids
  propres, γQ sur les charges de chantier (P-2, tranché le 02/11/2026) —
  ou valeurs ADMISSIBLES de service, comparées aux efforts de service
  (coefficients 1) ; valeurs « avec chape » seulement si la chape les
  autorise (P-17).
- Effets locaux : EN 1992-1-1 §6.7 (pression localisée) et §6.4
  (poinçonnement), en ELU avec γQ sur la charge (P-9).
"""
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

from acier.formats import nb
from beton.dalle import moteur as MD

from .modele import Hourdis, DalleBA, Chape, RD, SERVICE

_RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CHEMIN_BETON = os.path.join(_RACINE, "beton_classes.json")


def _charger_beton():
    with open(_CHEMIN_BETON, "r", encoding="utf-8") as fh:
        return json.load(fh)


BETON = _charger_beton()
"""Classes de béton de l'application : fck, fck_cube, tau_lim, alpha_b, mu_a500, mu_a400."""


# ---------------------------------------------------------------- classes de béton
def classe_pour_fck(fck_t: float) -> Optional[str]:
    """La classe dont fck est la plus grande ≤ fck_t (arrondi vers le bas) ;
    ``None`` sous la plus petite classe."""
    meilleure, fck_best = None, -1.0
    for nom, v in BETON.items():
        if v["fck"] <= fck_t + 1e-9 and v["fck"] > fck_best:
            meilleure, fck_best = nom, v["fck"]
    return meilleure


def fck_de_classe(classe: str) -> float:
    return float(BETON[classe]["fck"])


def Ecm(fck: float) -> float:
    """Module sécant du béton, EN 1992-1-1 Tableau 3.1 : Ecm = 22·((fck + 8)/10)^0,3 GPa → MPa."""
    return 22.0 * ((fck + 8.0) / 10.0) ** 0.3 * 1.0e3


# ---------------------------------------------------------------- formules BA de l'application (copie nommée)
def fyd(fyk: float, gamma_s: float) -> float:
    """fyd = fyk / γs — poutre.py : ``fyd = fyk / gamma_s``."""
    return fyk / gamma_s


def hu_min_cm(M_kNm: float, alpha_b: float, b_cm: float, mu: float) -> float:
    """poutre.py : ``math.sqrt((m * 1e6) / (alpha_b * b * 10 * mu_val)) / 10`` (cm)."""
    return math.sqrt((M_kNm * 1e6) / (alpha_b * b_cm * 10 * mu)) / 10 if M_kNm > 0 else 0.0


def as_req_mm2(M_kNm: float, fyd_: float, d_cm: float) -> float:
    """poutre.py : ``(M * 1e6) / (fyd * 0.9 * d * 10)`` (mm²)."""
    return (M_kNm * 1e6) / (fyd_ * 0.9 * d_cm * 10) if M_kNm > 0 else 0.0


def tau_N_mm2(V_kN: float, b_cm: float, h_cm: float) -> float:
    """poutre.py : ``V * 1e3 / (0.75 * b * h * 100)``."""
    return V_kN * 1e3 / (0.75 * b_cm * h_cm * 100)


def tau_adm_I(fck_cube: float) -> float:
    """poutre.py : ``tau_1 = 0.016 * fck_cube / 1.05`` — seuil « pas besoin d'étriers »."""
    return 0.016 * fck_cube / 1.05


def m_adm_beton_kNm(alpha_b: float, mu: float, b_cm: float, d_cm: float) -> float:
    """hᵤ,min résolue en M : M = αb·μ·(b·10)·(d·10)² / 1e6 (kN·m)."""
    return alpha_b * mu * (b_cm * 10) * (d_cm * 10) ** 2 / 1e6


def m_adm_acier_kNm(As_mm2: float, fyd_: float, d_cm: float) -> float:
    """As,req résolue en M : M = As·fyd·0,9·(d·10) / 1e6 (kN·m)."""
    return As_mm2 * fyd_ * 0.9 * (d_cm * 10) / 1e6


def v_adm_kN(tau: float, b_cm: float, h_cm: float) -> float:
    """τ résolue en V : V = τ·0,75·(b·h·100) / 1e3 (kN)."""
    return tau * 0.75 * b_cm * h_cm * 100 / 1e3


def resistance_dalle(dalle: DalleBA) -> Dict:
    """Résistances PAR MÈTRE de largeur d'une dalle ou d'une prédalle chapée :
    M_adm (kN·m/m), V_adm (kN/m), avec le détail (classe retenue, αb, μ)."""
    classe = dalle.classe_calcul()
    v = BETON[classe]
    mu_key = "mu_a500" if abs(dalle.fyk - 500) < 1e-9 else ("mu_a400" if abs(dalle.fyk - 400) < 1e-9 else "mu_a500")
    mu = v[mu_key]
    f = fyd(dalle.fyk, dalle.gamma_s)
    b_cm, d_cm, h_cm = 100.0, dalle.d * 100.0, dalle.h * 100.0
    m_b = m_adm_beton_kNm(v["alpha_b"], mu, b_cm, d_cm)
    m_s = m_adm_acier_kNm(dalle.As_inf, f, d_cm)
    tau1 = tau_adm_I(v["fck_cube"])
    return {
        "classe": classe, "alpha_b": v["alpha_b"], "mu": mu, "fyd": f, "fck": v["fck"], "fck_cube": v["fck_cube"],
        "M_adm_beton": m_b, "M_adm_acier": m_s, "M_adm": min(m_b, m_s),
        "gouverne_M": "béton" if m_b <= m_s else "acier",
        "tau_adm_I": tau1, "V_adm": v_adm_kN(tau1, b_cm, h_cm),
        "methode": "contraintes admissibles (α_b, μ, τ_adm,I), charges de service",
    }


def As_min(dalle: DalleBA) -> float:
    """L'armature minimale (mm²/m) d'une dalle dans le sens porteur, celle du module Dalles, ses coefficients lus chez lui : max(0,26·f_ctm/f_yk ;
    0,0013)·b·h (EN 1992-1-1 §9.3.1.1(1), §9.2.1.1(1) ; h et non d, la méthode du bureau), sur la classe saisie."""
    fctm = MD.K_FCTM * fck_de_classe(dalle.beton) ** (2.0 / 3.0)
    return max(MD.K_AS_MIN_EC * fctm / dalle.fyk, MD.K_AS_MIN_PLANCHER) * 1000.0 * dalle.h * 1e3


# ---------------------------------------------------------------- hourdis
def valeurs_avec_chape(h: Hourdis) -> Tuple[bool, bool]:
    """(M, V) : la résistance retenue est-elle celle « avec chape » (P-17) ? Chacune séparément : admise par la chape, et publiée."""
    admises = bool(h.chape and h.chape.valeurs_avec_chape_admises(h.e_chape))
    return admises and h.M_Rd_chape is not None, admises and h.V_Rd_chape is not None


def resistance_hourdis(h: Hourdis, gamma_G: float = 1.35, gamma_Q: float = 1.5) -> Dict:
    """Résistances PAR ÉLÉMENT et coefficients à appliquer aux efforts :
    - nature Rd : M_adm = M_Rd, V_adm = V_Rd, efforts à l'ELU — γG sur les
      poids propres, γQ sur les charges de chantier (P-2, 02/11/2026) ;
    - nature service : valeurs admissibles telles quelles, efforts de
      service (coefficients 1 et 1) ;
    - valeurs « avec chape » si la chape les autorise (P-17 : collaborante,
      classe exigée atteinte, épaisseur du fabricant ``e_chape`` si elle est
      donnée), sinon valeurs nues, la chape ne comptant que comme poids ;
      M et V sont jugés SÉPARÉMENT : une valeur « avec chape » que le
      fabricant ne publie pas (V_Rd,c chez Ergon) reste la valeur nue, la
      plus faible (prudent)."""
    admises = bool(h.chape and h.chape.valeurs_avec_chape_admises(h.e_chape))
    M_chape, V_chape = valeurs_avec_chape(h)
    avec_chape = M_chape or V_chape
    M_Rd = h.M_Rd_chape if M_chape else h.M_Rd
    V_Rd = h.V_Rd_chape if V_chape else h.V_Rd
    if h.nature == RD:
        gG, gQ = gamma_G, gamma_Q
        methode = (f"résistances de calcul du catalogue : M_Ed = γ_G·M_G + γ_Q·M_Q ≤ M_Rd, γ_G = {nb(gamma_G)} sur les poids "
                   f"propres, γ_Q = {nb(gamma_Q)} sur les charges de chantier (ELU)")
    elif h.nature == SERVICE:
        gG, gQ = 1.0, 1.0
        methode = "charges admissibles de service du catalogue : M_G + M_Q ≤ M_adm, coefficients 1"
    else:
        raise ValueError(f"Nature de catalogue non prise en charge en V1 : « {h.nature} » (Rd ou service)")
    note = ""
    if h.chape and not admises:
        note = (f"chape présente mais résistances « avec chape » non admises ({h.chape.motif_refus(h.e_chape)}) : "
                "valeurs nues, chape comptée en poids")
    elif h.chape and not avec_chape:
        note = "chape admise mais aucune valeur « avec chape » au catalogue : valeurs nues, chape comptée en poids"
    elif h.chape and not (M_chape and V_chape):
        nue = "V_Rd" if M_chape else "M_Rd"
        note = (f"{'M_Rd' if M_chape else 'V_Rd'} avec chape ; {nue} nu : la valeur avec chape n'est pas au catalogue, "
                "la valeur nue est la plus faible")
    return {"M_adm": M_Rd, "V_adm": V_Rd, "M_Rd": M_Rd, "V_Rd": V_Rd, "avec_chape": avec_chape,
            "M_avec_chape": M_chape, "V_avec_chape": V_chape,
            "nature": h.nature, "gamma_G": gG, "gamma_Q": gQ, "methode": methode, "note": note,
            "M_cr": h.M_cr, "p_loc_adm": h.p_loc_adm}


# Le domaine de la V_Rd,c d'un catalogue (EN 1992-1-1 §6.2.2, repris par l'EN 1168 §4.3.3.2.2) : la zone NON fissurée, expression
# (6.4). Là où une charge concentrée a fissuré l'élément en flexion vaut (6.2.a), qui demande la précontrainte — le fabricant ne la
# publie pas. Deux rapports disent où V_Rd suffit encore : les plus petits des 53 variantes Ergon 2018 (sections relevées sur leurs
# coupes, pertes de 25 %). Sous 0,54·M_Rd l'élément n'est pas fissuré ; sous 0,43·V_Rd l'expression (6.2.a) tient aussi.
PART_M_FISSURE, PART_V_FISSURE = 0.54, 0.43


def limites_fissuration(res_h: Dict) -> Tuple[float, float]:
    """(M, V) au-delà desquels, ENSEMBLE sous une charge concentrée, la V_Rd,c du catalogue ne vaut plus (second audit,
    24/12/2026, BOIS-03) : M_cr du fabricant s'il est saisi, 0,54·M_Rd sinon ; 0,43·V_Rd. ``res_h`` : ``resistance_hourdis``."""
    M_cr = res_h["M_cr"]
    return M_cr if M_cr is not None else PART_M_FISSURE * res_h["M_adm"], PART_V_FISSURE * res_h["V_adm"]


# ---------------------------------------------------------------- effets locaux EN 1992-1-1
def f_cd(fck: float, gamma_c: float = 1.5, alpha_cc: float = 1.0) -> float:
    return alpha_cc * fck / gamma_c


def enveloppe(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Les sommets, dans l'ordre, du plus petit polygone convexe qui contient des points (x, y)."""
    pts = sorted(set(points))

    def chaine(suite):
        out: List[Tuple[float, float]] = []
        for q in suite:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (q[1] - out[-2][1]) <= (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0])):
                out.pop()
            out.append(q)
        return out[:-1]
    return chaine(pts) + chaine(pts[::-1])


def tour(sommets: List[Tuple[float, float]]) -> float:
    """Le périmètre d'un polygone, par ses sommets dans l'ordre."""
    return sum(math.dist(a, b) for a, b in zip(sommets, sommets[1:] + sommets[:1]))


def aire_union(aires: Sequence[Tuple[float, float, float, float]]) -> float:
    """L'aire que couvrent ensemble des rectangles (x0, x1, y0, y1) : un recouvrement ne compte qu'une fois."""
    if not any(r[0] < s[1] and s[0] < r[1] and r[2] < s[3] and s[2] < r[3] for i, r in enumerate(aires) for s in aires[:i]):
        return sum((r[1] - r[0]) * (r[3] - r[2]) for r in aires)
    xs, ys = (sorted({v for r in aires for v in r[k:k + 2]}) for k in (0, 2))
    return sum((x1 - x0) * (y1 - y0) for x0, x1 in zip(xs, xs[1:]) for y0, y1 in zip(ys, ys[1:])
               if any(r[0] <= x0 and x1 <= r[1] and r[2] <= y0 and y1 <= r[3] for r in aires))


def contour_groupe(sommets: List[Tuple[float, float]], d_mm: float, B_mm: float) -> Tuple[float, str, float]:
    """(u1, genre, u0) de plusieurs aires chargées jugées ENSEMBLE, par les sommets de leur enveloppe (mm, ``enveloppe``) : u0 son
    tour, u1 ce tour à 2d, le plus court (EN 1992-1-1 §6.4.2(1)) ; près d'un bord libre (y = 0 ou y = ``B_mm``), le contour de bord
    et celui entre deux bords de ``contour_u1``, dont une seule aire rend les valeurs (second audit, 24/12/2026, BOIS-23)."""
    xs, ys = [x for x, _ in sommets], [y for _, y in sommets]
    u0, x0, x1 = tour(sommets), min(xs), max(xs)
    cands = [(u0 + 4.0 * math.pi * d_mm, "intérieur"), (2.0 * B_mm, "deux bords")]
    for y_bord, ecart in ((0.0, min(ys)), (B_mm, B_mm - max(ys))):
        if ecart < x1 - x0 + math.pi * d_mm:          # plus loin, le contour de bord est toujours le plus long
            cands.append((tour(enveloppe([*sommets, (x0, y_bord), (x1, y_bord)])) - (x1 - x0) + 2.0 * math.pi * d_mm, "bord"))
    return (*min(cands, key=lambda c: c[0]), u0)


def pression_localisee_Rd(a0_mm: float, b0_mm: float, h_mm: float, fck: float, gamma_c: float = 1.5, alpha_cc: float = 1.0,
                          bord_mm: Optional[float] = None, aire_mm2: Optional[float] = None) -> Dict:
    """EN 1992-1-1 §6.7, éq. (6.63) : F_Rdu = A_c0·f_cd·√(A_c1/A_c0) ≤ 3·f_cd·A_c0,
    l'aire de diffusion A_c1 ayant la forme de A_c0 avec b2 ≤ 3·b1 et
    h ≥ b2 − b1 (diffusion dans l'épaisseur disponible). Résultat en kN.
    ``bord_mm`` : distance du nu de l'aire chargée au bord libre le plus
    proche (côté b, en travers ; None = loin des bords) — A_c1 reste centrée
    sur la charge et DANS le béton : b1 ≤ b0 + 2·bord (§6.7(2) ; audit du
    28/11/2026, F6 : elle débordait de la dalle près d'une rive).
    ``aire_mm2`` : plusieurs charges ensemble — A_c0 est l'aire que couvrent
    leurs semelles, a0 × b0 leur enveloppe (les aires de diffusion ne se
    recouvrent pas, §6.7(2))."""
    fcd = f_cd(fck, gamma_c, alpha_cc)
    a1 = min(3.0 * a0_mm, a0_mm + h_mm)
    b1 = min(3.0 * b0_mm, b0_mm + h_mm)
    if bord_mm is not None:
        b1 = min(b1, b0_mm + 2.0 * max(bord_mm, 0.0))
    Ac0, Ac1 = a0_mm * b0_mm if aire_mm2 is None else aire_mm2, a1 * b1
    F = min(Ac0 * fcd * math.sqrt(Ac1 / Ac0), 3.0 * fcd * Ac0)
    return {"F_Rdu_kN": F / 1e3, "A_c0": Ac0, "A_c1": Ac1, "f_cd": fcd, "a1": a1, "b1": b1}


def contour_u1(a0_mm: float, b0_mm: float, d_mm: float, bords_mm: Optional[Tuple[float, float]] = None) -> Tuple[float, str]:
    """Contour de contrôle u1 à 2d (EN 1992-1-1 §6.4.2) et son genre. ``a0`` le long des bords libres (x), ``b0`` en
    travers ; ``bords_mm`` = (e1, e2), distances du nu de l'aire chargée aux deux bords libres y = 0 et y = B (None :
    contour intérieur seul). §6.4.2(4) et fig. 6.15 (de mémoire) : près d'un bord, le contour de bord — deux côtés
    perpendiculaires au bord, de longueur e + b0, deux quarts de cercle de rayon 2d et le côté parallèle a0, le bord
    libre non compté — est retenu quand il est PLUS COURT que le contour intérieur ; entre deux bords proches, deux
    traversées de la largeur, 2·(e1 + b0 + e2). Audit du 28/11/2026 (F6) : le contour intérieur était pris partout."""
    u_int = 2.0 * (a0_mm + b0_mm) + 2.0 * math.pi * 2.0 * d_mm
    cands = [(u_int, "intérieur")]
    if bords_mm is not None:
        e1, e2 = (max(e, 0.0) for e in bords_mm)
        cands += [(2.0 * (e1 + b0_mm) + a0_mm + 2.0 * math.pi * d_mm, "bord"),
                  (2.0 * (e2 + b0_mm) + a0_mm + 2.0 * math.pi * d_mm, "bord"),
                  (2.0 * (e1 + b0_mm + e2), "deux bords")]
    return min(cands, key=lambda c: c[0])


def poinconnement(V_Ed_kN: float, a0_mm: float, b0_mm: float, d_mm: float, fck: float, rho_l: float,
                  gamma_c: float = 1.5, alpha_cc: float = 1.0, beta: float = 1.0,
                  coef_vrd_max: Optional[float] = 0.4, bords_mm: Optional[Tuple[float, float]] = None,
                  contour: Optional[Tuple[float, str, float]] = None) -> Dict:
    """EN 1992-1-1 §6.4 pour une charge concentrée sur une dalle :
    v_Ed = β·V_Ed/(u1·d) sur le contour u1 à 2d de l'aire chargée (contour de
    bord si plus court, ``contour_u1``) ;
    v_Rd,c = C_Rd,c·k·(100·ρl·fck)^(1/3) ≥ v_min (éq. 6.47, 6.3N), avec
    C_Rd,c = 0,18/γc, k = 1 + √(200/d) ≤ 2, v_min = 0,035·k^(3/2)·fck^(1/2) ;
    au nu de l'aire chargée (u0), v_Ed ≤ coef·ν·f_cd avec ν = 0,6·(1 − fck/250)
    (§6.4.5(3), coefficient à confirmer sur l'ANB : ``None`` = non vérifié).
    ``contour`` : celui de plusieurs charges jugées ensemble (``contour_groupe``).
    Contraintes en MPa, V en kN, longueurs en mm."""
    d = d_mm
    u1, genre, u0 = contour or (*contour_u1(a0_mm, b0_mm, d, bords_mm), 2.0 * (a0_mm + b0_mm))
    v_Ed = beta * V_Ed_kN * 1e3 / (u1 * d)
    k = min(1.0 + math.sqrt(200.0 / d), 2.0)
    C = 0.18 / gamma_c
    rho = min(rho_l, 0.02)
    v_Rdc = max(C * k * (100.0 * rho * fck) ** (1.0 / 3.0), 0.035 * k ** 1.5 * math.sqrt(fck))
    out = {"u1_mm": u1, "u0_mm": u0, "v_Ed": v_Ed, "v_Rd_c": v_Rdc, "k": k, "rho_l": rho, "taux": v_Ed / v_Rdc, "contour": genre}
    if coef_vrd_max is not None:
        nu = 0.6 * (1.0 - fck / 250.0)
        v_Rdmax = coef_vrd_max * nu * f_cd(fck, gamma_c, alpha_cc)
        v_Ed0 = beta * V_Ed_kN * 1e3 / (u0 * d)
        out.update({"v_Ed0": v_Ed0, "v_Rd_max": v_Rdmax, "taux_u0": v_Ed0 / v_Rdmax})
    return out
