# -*- coding: utf-8 -*-
"""La mécanique des éléments d'un garde-corps, aux « vieilles formules » du bureau :

- une CONSOLE (montant encastré en pied, console de fixation au mur) chargée en tête par
  deux efforts transversaux perpendiculaires P₁ (sens de h, axe fort) et P₂ (sens de b) et
  un effort axial N, de longueur L : M₁ = P₁·L, M₂ = P₂·L, V = P, flèche P·L³/(3EI) ;
- une POUTRE SUR DEUX APPUIS (lisse haute, lisse intermédiaire, barreau) de portée L sous
  une charge répartie q et une charge ponctuelle Q à mi-portée : M = qL²/8 + QL/4 (ou le
  maximum des deux cas, s'ils ne se combinent pas), V = qL/2 + Q/2, flèche 5qL⁴/(384EI) +
  QL³/(48EI) ; deux plans de flexion (horizontal et vertical) ;
- la VÉRIFICATION d'une section : σ = M₁/W_el,y + M₂/W_el,z + N/A ≤ σ_lim, τ = V/A_v ≤ τ_lim,
  σ_eq = √(σ² + 3τ²) ≤ σ_lim (contrainte équivalente, composée au même point : du côté sûr),
  flèche ≤ L/x (ou une valeur en mm), chaque critère donnant un taux ; le plus grand gouverne.

Limites : vérification à l'ELS — contraintes admissibles sur efforts de service, DÉRIVÉES de la
nuance : σ_adm = f_y/γ_adm (γ_adm = 1,5 : 156,7 N/mm² pour le S235), τ_adm = σ_adm/√3 (90,5),
σ_eq ≤ σ_adm (règle du bureau, 05/11/2026 — les anciennes constantes 160 et 90 étaient
fausses) ; Eurocode — efforts de calcul (× γ_Q), σ ≤ f_y/γ_M0 (élastique, W_el : du côté sûr
pour les classes 1 et 2), τ ≤ f_y/(√3·γ_M0), σ_eq ≤ f_y/γ_M0 (EN 1993-1-1 §6.2.1(5)), flèche
sous efforts de service. Unités internes : N, mm, N·mm ; les sections viennent de
``bibliotheque`` (cm², cm⁴, cm³).
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

# M_cr de l'annexe E (acier.barre.mcr) et Φ, χ de la courbe (acier.flambement.normes.phi_chi : la même expression que le
# cas général du déversement, EN 1993-1-1 (6.56)) — deux modules purs : le moteur du garde-corps ne charge pas numpy
# (acier.barre.ec3_deversement le charge, par acier.barre.section)
from acier.barre import mcr as MC
from acier.flambement import normes as NO

E_ACIER = 210000.0        # N/mm²
GAMMA_ADM = 1.5           # σ_adm = f_y/γ_adm, τ_adm = σ_adm/√3 (vérification à l'ELS)
GAMMA_Q = 1.5
GAMMA_M0 = 1.0
SQRT3 = math.sqrt(3.0)
# Flèche admissible par défaut : L/100 — l'ancien module proposait L/200, que le montant courant
# (CHS 48,3 × 3,2 à 1,20 m, H = 1,10 m, 0,5 kN/m) ne tient pas ; H/100 est la pratique des
# garde-corps. C'est un choix du bureau, modifiable (L/x ou une valeur en mm).
FLECHE_X_DEFAUT = 100.0
# Les seuils du statut — et du CODE COULEUR des taux, tranché par le bureau le 06/11/2026 : rouge au-dessus de 100 %, vert foncé de
# 95 à 100 % (« conforme, attention » : 0,95 inclus), vert pâle en dessous. L'écran et la note n'ajoutent que les couleurs (source unique).
SEUIL_ATTENTION, SEUIL_NOK = 0.95, 1.0
OK, ATTENTION, NOK, REFUS = "ok", "attention", "nok", "refus"
ELS, EUROCODE = "els", "eurocode"


def statut(taux: Optional[float]) -> str:
    if taux is None:
        return REFUS
    return NOK if taux > SEUIL_NOK else ATTENTION if taux >= SEUIL_ATTENTION else OK


def methode_defaut() -> Dict:
    return {"mode": ELS, "gamma_adm": GAMMA_ADM, "fleche_mode": "L/x", "fleche_val": FLECHE_X_DEFAUT,
            "gamma_Q": GAMMA_Q, "gamma_M0": GAMMA_M0, "gamma_F": 1.5, "nuance": "S235", "E": E_ACIER,
            "k": 100.0, "g": 9.81, "gamma_M2": 1.25, "ec": "directionnelle", "comb": "somme"}


def gamma_adm(meth: Dict) -> float:
    return float(meth.get("gamma_adm") or GAMMA_ADM)


def limites(meth: Dict, fy: float) -> Dict:
    """σ_lim, τ_lim (N/mm²) et le coefficient de charge γ pour les résistances, selon la méthode —
    les deux dérivées de la nuance : f_y/γ_adm et f_y/(√3·γ_adm) à l'ELS, f_y/γ_M0 et f_y/(√3·γ_M0)
    en Eurocode ; la contrainte équivalente σ_eq a la limite de σ."""
    if meth.get("mode") == EUROCODE:
        gM0 = float(meth.get("gamma_M0") or GAMMA_M0)
        return {"sigma": fy / gM0, "tau": fy / (SQRT3 * gM0), "gamma": float(meth.get("gamma_Q") or GAMMA_Q), "coef": gM0,
                "texte_sigma": f"f_y/γ_M0 = {fy:g}/{gM0:g}", "texte_tau": "f_y/(√3·γ_M0)", "nature": "efforts de calcul (× γ_Q)"}
    ga = gamma_adm(meth)
    return {"sigma": fy / ga, "tau": fy / (SQRT3 * ga), "gamma": 1.0, "coef": ga,
            "texte_sigma": f"σ_adm = f_y/{ga:g}", "texte_tau": "τ_adm = σ_adm/√3", "nature": "efforts de service"}


def fleche_limite(meth: Dict, L: float) -> float:
    """La flèche admissible (mm) d'une longueur L (mm) : L/x ou une valeur en mm."""
    val = float(meth.get("fleche_val") or FLECHE_X_DEFAUT)
    if meth.get("fleche_mode") == "mm":
        return val                                    # (la valeur saisie, > 0 : etat.controle_saisie — jamais portée à 0,1 mm sans le dire)
    return L / max(val, 1.0)


# ------------------------------------------------------------------ mécanique
def console(P1: float, P2: float, N: float, L: float, E: float, Iy: float, Iz: float) -> Dict:
    """Console de longueur L (mm) chargée en tête : P₁, P₂ (N) transversaux, N axial (N, > 0
    compression) ; Iy, Iz en mm⁴. Moments en N·mm, flèches en mm (résultante des deux plans)."""
    M1, M2 = P1 * L, P2 * L
    f1 = P1 * L ** 3 / (3.0 * E * Iy) if Iy > 0 else float("inf")
    f2 = P2 * L ** 3 / (3.0 * E * Iz) if Iz > 0 else 0.0
    return {"M1": M1, "M2": M2, "V1": P1, "V2": P2, "N": N, "f1": f1, "f2": f2, "f": math.hypot(f1, f2),
            "formule_M": "M = P·H", "formule_V": "V = P", "formule_f": "f = P·H³/(3·E·I)"}


def console_etagee(forces1: Sequence[Tuple[float, float]], forces2: Sequence[Tuple[float, float]], N: float, L: float, E: float,
                   Iy: float, Iz: float) -> Dict:
    """Console de longueur L (mm) chargée par des efforts transversaux ÉTAGÉS (audit du 28/11/2026, GC-05 : les réactions
    du remplissage sur un montant — barreaux et panneau à la main courante et à la lisse basse, lisses intermédiaires à leur
    hauteur) : ``forces1`` [(P, y)] dans le sens de h (axe fort), ``forces2`` dans le sens de b, à la hauteur y (mm) au-dessus
    de l'encastrement (0 < y ≤ L) ; N axial. M = Σ P·y, V = Σ P, flèche en tête f = Σ P·y²·(3L − y)/(6EI) (pour y = L :
    P·L³/(3EI), la console chargée en tête)."""
    def plan(forces, I):
        M = sum(P * y for P, y in forces)
        V = sum(P for P, _ in forces)
        if I <= 0:
            return M, V, (float("inf") if V else 0.0)
        return M, V, sum(P * y * y * (3.0 * L - y) for P, y in forces) / (6.0 * E * I)
    M1, V1, f1 = plan(forces1, Iy)
    M2, V2, f2 = plan(forces2, Iz)
    return {"M1": M1, "M2": M2, "V1": V1, "V2": V2, "N": N, "f1": f1, "f2": f2, "f": math.hypot(f1, f2)}


def reactions_continue(travees: Sequence[float]) -> List[float]:
    """La plus grande réaction de chaque appui d'une poutre CONTINUE (appuis rigides de même niveau, EI constant) sous une
    charge répartie unité, en mm (×q : N/mm → N) — la charge posée sur les travées LES PLUS DÉFAVORABLES pour cet appui : une
    charge d'exploitation est une action variable LIBRE (EN 1991-1-1 §2.2(1), EN 1990 §1.5.3.9). Par linéarité, c'est la somme
    des réactions positives des travées chargées une à une (``_reactions_travee``). Travées égales : 1,25·L à l'appui central de
    deux travées, 1,20·L (trois), 1,223 / 1,143·L (quatre) ; au plus 0,45·L aux extrémités. Un montant sous une main courante
    continue reçoit cette réaction, pas la demi-somme des entraxes (audit du 28/11/2026, GC-06 — toutes les travées chargées à
    la fois donnaient encore 1,10 et 1,143·L : second audit du 23/12/2026)."""
    L = [float(x) for x in travees]
    n = len(L)
    if n <= 1:
        return [x / 2 for x in L] + ([L[0] / 2] if n else [])
    parts = [_reactions_travee(L, k) for k in range(n)]
    return [sum(max(p[j], 0.0) for p in parts) for j in range(n + 1)]


def _reactions_travee(L: List[float], k: int) -> List[float]:
    """Les réactions quand la SEULE travée k porte la charge unité, par l'équation des trois moments (Clapeyron) :
    M_{i−1}·L_i + 2·M_i·(L_i + L_{i+1}) + M_{i+1}·L_{i+1} = −(q_i·L_i³ + q_{i+1}·L_{i+1}³)/4, M_0 = M_n = 0. Python seul
    (bibliothèque standard), système tridiagonal."""
    n = len(L)
    q = [1.0 if i == k else 0.0 for i in range(n)]
    # les moments sur les n − 1 appuis intérieurs : a·M_{i−1} + b·M_i + c·M_{i+1} = d
    a = [L[i] for i in range(n - 1)]
    b = [2.0 * (L[i] + L[i + 1]) for i in range(n - 1)]
    c = [L[i + 1] for i in range(n - 1)]
    d = [-(q[i] * L[i] ** 3 + q[i + 1] * L[i + 1] ** 3) / 4.0 for i in range(n - 1)]
    for i in range(1, n - 1):                        # élimination (Thomas)
        w = a[i] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]
    Mi = [0.0] * (n - 1)
    for i in range(n - 2, -1, -1):
        Mi[i] = (d[i] - (c[i] * Mi[i + 1] if i + 1 < n - 1 else 0.0)) / b[i]
    M = [0.0] + Mi + [0.0]
    R = [0.0] * (n + 1)
    for j in range(n):                               # la travée j entre les appuis j et j + 1
        R[j] += q[j] * L[j] / 2 + (M[j + 1] - M[j]) / L[j]
        R[j + 1] += q[j] * L[j] / 2 - (M[j + 1] - M[j]) / L[j]
    return R


# Déversement d'un PLAT posé de champ (fléchi sur son axe fort) — audit du 28/11/2026, GC-13. EN 1993-1-1 §6.3.2.2, cas
# général : λ̄_LT = √(W_el,y·f_y/M_cr), courbe d (« autres sections », tableau 6.4 : α_LT = 0,76), χ_LT ; le déversement
# se néglige pour λ̄_LT ≤ 0,2 (§6.3.2.2(4)). M_cr d'un rectangle plein (I_w ≈ 0) sur appuis à FOURCHE, charge au centre de
# cisaillement : M_cr = C₁·π/L·√(E·I_z·G·I_t) (annexe E ANB, ``acier.barre.mcr.annexe_e``), C₁ = 1,35 sous une charge
# ponctuelle à mi-portée, 1,13 sous une charge répartie ; G = E/(2·(1 + ν)), ν = 0,3. Les hypothèses (fourches, charge au
# centre, W_el) sont écrites dans la documentation, avec les choix qui restent au bureau.
C1_PONCTUELLE, C1_REPARTIE = 1.35, 1.13
COURBE_PLAT = "d"
NU_ACIER = 0.3


def deversement_plat(sec: Dict, L: float, C1: float, E: float, fy: float) -> Dict:
    """M_cr (N·mm), λ̄_LT, Φ_LT et χ_LT d'un plat fléchi sur son axe fort, de portée L (mm) entre fourches."""
    G = E / (2.0 * (1.0 + NU_ACIER))
    Iz, It, Wy = sec["Iz"] * 1e4, float(sec.get("It") or 0.0) * 1e4, sec["Wel_y"] * 1e3
    alpha = NO.ALPHA[COURBE_PLAT]
    if L <= 0 or Iz <= 0 or It <= 0:
        return {"Mcr": float("inf"), "lambda_LT": 0.0, "Phi_LT": 0.0, "chi_LT": 1.0, "C1": C1, "G": G, "alpha_LT": alpha, "L": L}
    Mcr = MC.annexe_e(L, E * Iz, 0.0, G * It, C1, 0.0, 0.0, 0.0, 0.0)
    lam = math.sqrt(Wy * fy / Mcr) if Mcr > 0 else float("inf")
    Phi, chi = NO.phi_chi(lam, alpha) if math.isfinite(lam) else (float("inf"), 0.0)
    return {"Mcr": Mcr, "lambda_LT": lam, "Phi_LT": Phi, "chi_LT": chi, "C1": C1, "G": G, "alpha_LT": alpha, "L": L}


# Poutre CONTINUE à travées égales (EI constant, appuis rigides), la charge répartie sur les travées LES PLUS DÉFAVORABLES
# (action variable libre — second audit du 23/12/2026 ; avant, toutes les travées chargées à la fois : 0,100 et 0,107·qL²,
# flèches 0,0054 à 0,0069) : (moment maximal / qL², effort tranchant maximal / qL, flèche maximale × EI / qL⁴), arrondis
# au-dessus. Exact : 1/8, 7/60 et 27/224·qL² sur le premier appui intérieur, ses deux travées chargées puis une sur deux ;
# V = qL/2 + M/L ; flèche de la travée de rive, chargée avec une sur deux. Quatre travées et plus : le plus grand, k_M et k_V
# de quatre travées, k_f de cinq.
COEF_CONTINUE = {2: (0.125, 0.625, 0.00916), 3: (0.1167, 0.6167, 0.00992), 4: (0.1206, 0.6206, 0.00976)}
APPUIS = {"deux": "sur deux appuis (une travée)", "continue": "continue sur plusieurs appuis"}


def coef_continue(n: int):
    return COEF_CONTINUE[2 if n <= 2 else (3 if n == 3 else 4)]


def poutre_continue(q: float, Q: float, L: float, n: int, E: float, I: float, souples: bool = False, comb: str = "somme") -> Dict:
    """Poutre continue sur n travées égales de portée L (mm) sous q (N/mm) posée sur les travées les plus défavorables :
    M, V et f par ``coef_continue`` ; une charge ponctuelle Q à mi-portée garde ses valeurs sur deux
    appuis (QL/4, QL³/48EI), du côté sûr. ``souples`` : des MONTANTS la portent — des appuis souples (k = 3·E·I/H³) ;
    l'équilibre des appuis rigides suffit aux contraintes, pas à la flèche, prise alors comme sur deux appuis (5qL⁴/384EI :
    aucun état accepté n'y dépasse sa limite, docs/acier/GARDE_CORPS.md § 10.2, point 9 ; ``kf`` : None). ``comb`` : comme
    ``poutre`` (second audit, 23/12/2026 : « max » y restait sans effet, Q en cas séparé s'ajoutait à q)."""
    if n <= 1:
        return poutre(q, Q, L, E, I, comb)
    kM, kV, kf = coef_continue(n)
    Mq, MQ = kM * q * L ** 2, Q * L / 4.0
    Vq, VQ = kV * q * L, Q / 2.0
    fq = (5.0 / 384.0 if souples else kf) * q * L ** 4 / (E * I) if I > 0 else float("inf")
    fQ = Q * L ** 3 / (48.0 * E * I) if I > 0 else (float("inf") if Q else 0.0)
    ensemble = max if comb == "max" else (lambda a, b: a + b)
    return {"M": ensemble(Mq, MQ), "V": ensemble(Vq, VQ), "f": ensemble(fq, fQ), "Mq": Mq, "MQ": MQ, "fq": fq, "fQ": fQ,
            "comb": "max" if comb == "max" else "somme", "n": n, "kM": kM, "kV": kV, "kf": None if souples else kf, "continue": True}


def poutre(q: float, Q: float, L: float, E: float, I: float, comb: str = "somme") -> Dict:
    """Poutre sur deux appuis (L en mm) sous q (N/mm) répartie et Q (N) à mi-portée ; ``comb``
    « somme » (les deux agissent ensemble) ou « max » (deux cas séparés)."""
    Mq, MQ = q * L ** 2 / 8.0, Q * L / 4.0
    Vq, VQ = q * L / 2.0, Q / 2.0
    fq = 5.0 * q * L ** 4 / (384.0 * E * I) if I > 0 else float("inf")
    fQ = Q * L ** 3 / (48.0 * E * I) if I > 0 else (float("inf") if Q else 0.0)
    if comb == "max":
        return {"M": max(Mq, MQ), "V": max(Vq, VQ), "f": max(fq, fQ), "Mq": Mq, "MQ": MQ, "fq": fq, "fQ": fQ, "comb": "max"}
    return {"M": Mq + MQ, "V": Vq + VQ, "f": fq + fQ, "Mq": Mq, "MQ": MQ, "fq": fq, "fQ": fQ, "comb": "somme"}


# ------------------------------------------------------------------ vérification
def verifier_section(sec: Dict, M1: float, M2: float, N: float, V1: float, V2: float, f: float, L: float, meth: Dict,
                     fy: float, gamma: Optional[float] = None) -> Dict:
    """Contraintes et taux d'une section sous M₁ (axe fort, N·mm), M₂ (axe faible), N (N,
    compression > 0), V₁ (cisaillement dans le sens de h, N), V₂ (sens de b), flèche f (mm,
    efforts de service) sur la longueur L. ``gamma`` multiplie M, N, V pour les résistances
    (γ_Q en Eurocode, 1 en ELS) — la flèche reste de service."""
    lim = limites(meth, fy)
    g = lim["gamma"] if gamma is None else gamma
    Wy, Wz, A = sec["Wel_y"] * 1e3, sec["Wel_z"] * 1e3, sec["A"] * 1e2
    Avz, Avy = sec["Avz"] * 1e2, sec["Avy"] * 1e2
    s_M1 = g * abs(M1) / Wy if Wy > 0 else float("inf")
    s_M2 = g * abs(M2) / Wz if Wz > 0 else 0.0
    s_N = g * abs(N) / A if A > 0 else 0.0
    sigma = s_M1 + s_M2 + s_N
    t1 = g * abs(V1) / Avz if Avz > 0 else 0.0
    t2 = g * abs(V2) / Avy if Avy > 0 else 0.0
    tau = max(t1, t2)
    sigma_eq = math.sqrt(sigma ** 2 + 3.0 * tau ** 2) if math.isfinite(sigma) else float("inf")
    f_lim = fleche_limite(meth, L)
    taux = {"sigma": sigma / lim["sigma"], "tau": tau / lim["tau"], "sigma_eq": sigma_eq / lim["sigma"],
            "fleche": f / f_lim if f_lim > 0 else float("inf")}
    # le critère qui gouverne : σ_eq ≥ σ toujours — quand les contraintes gouvernent, c'est la
    # contrainte équivalente qui est nommée (σ seule n'est jamais la pire)
    pire = max(taux, key=taux.get)
    return {"M1": M1, "M2": M2, "N": N, "V1": V1, "V2": V2, "gamma": g,
            "sigma_M1": s_M1, "sigma_M2": s_M2, "sigma_N": s_N, "sigma": sigma, "tau": tau, "sigma_eq": sigma_eq, "fleche": f, "fleche_lim": f_lim,
            "fy": fy, "lim_sigma": lim["sigma"], "lim_tau": lim["tau"], "coef_lim": lim["coef"], "taux": taux, "taux_max": taux[pire], "critere": pire,
            "statut": statut(taux[pire]), "Wy": Wy, "Wz": Wz, "A": A, "Av": Avz if t1 >= t2 else Avy, "L": L}


def critere_texte(cle: str) -> str:
    return {"sigma": "contrainte σ", "tau": "cisaillement τ", "sigma_eq": "σ équivalente", "fleche": "flèche", "deversement": "déversement"}.get(cle, cle)
