# -*- coding: utf-8 -*-
"""Un répartiteur en BOIS : ce que sa flexion ne dit pas (24/12/2026 ; docs/plancher/CHARGES_PLANCHER.md § 14, BOIS-06).

- l'ÉCRASEMENT sous la semelle, une compression perpendiculaire au fil (EN 1995-1-1 §6.1.5) : σ_c,90,d = F_d/(b·l_ef) ≤
  k_c,90·f_c,90,d. La longueur de contact le long du fil est augmentée de 30 mm de chaque côté, sans dépasser le débord libre, la
  longueur elle-même ni la moitié de l'espace jusqu'à la charge voisine. k_c,90 est celui d'une pièce posée sur un appui CONTINU
  (§6.1.5(3) : le plancher est sous toute la pièce, la charge n'est jamais entre deux appuis), à condition que deux charges voisines
  soient à 2·h l'une de l'autre ; sinon 1. Sous une filière, le contact est symétrique autour de l'axe de la charge ;
- le CISAILLEMENT d'une filière (§6.1.7) : τ_d = 1,5·V_d/(k_cr·b·h) ≤ f_v,d. V est lu à la distance h du bord de la semelle
  (§6.1.7(3) : ce qui agit plus près que h du bord d'un appui ne compte pas), la réaction de chaque élément étalée sur la largeur où
  la filière le croise — la même qu'en donne la pression sous la filière ; dans le sens porteur, sur a + 2c, ce que la filière étale.

Les résistances : f_v,k et f_c,90,k de la classe du bois (``bois/poutre/donnees.py`` : EN 338), réduites comme la résistance f de
la fiche l'est de f_m,k, au plus k_mod/γ_M = 0,90/1,30 d'une charge de court terme (f peut compter un effet de hauteur k_h que ces deux
résistances n'ont pas).

Un matériau sans classe connue du module (OSB, « Autre »), ou une fiche en bois à qui l'on a donné un profilé du catalogue : la filière dit
que ces deux vérifications manquent, et le cas n'est pas conforme tout court. Un profilé d'acier n'est pas concerné.

Unités : mm, N, N/mm² (l'effort tranchant en kN). Bibliothèque standard seule.
"""
from typing import Dict, List, Optional, Sequence, Tuple

from acier.formats import nb
from bois.poutre import donnees as BD

from . import ecriture as EC
from .bibliotheque import CLASSES_BOIS
from .modele import CONTACT_MIN, DANS_LE_SENS, Empreinte, Filiere, Plateau

SANS_CLASSE = ("OSB", "Autre")            # les matériaux du menu dont le module ne connaît ni f_v ni f_c,90
ECRASEMENT, CISAILLEMENT = "écrasement", "cisaillement"
DECALEE = "semelle décalée : ne compte que la partie du bois symétrique autour de l'axe de la charge"


def resistances(materiau: str, f: float) -> Optional[Dict]:
    """f_v et f_c,90 de calcul (N/mm²) du bois ``materiau`` dont la fiche donne f (f_m,d) ; None s'il n'est pas une classe connue."""
    classe = CLASSES_BOIS.get(materiau)
    if classe is None:
        return None
    m = BD.CLASSES[classe]
    k_max = BD.KMOD[1]["court"] / BD.GAMMA_M[m["type"]]
    k = min(f / m["fm_k"], k_max)
    return {"classe": classe, "f": f, "fm_k": m["fm_k"], "k_max": k_max, "k": k, "fv_k": m["fv_k"], "fc90_k": m["fc90_k"],
            "fv_d": k * m["fv_k"], "fc90_d": k * m["fc90_k"], "kc90": BD.K_C90_CONTINU[m["type"]]}


def _non_verifiees(motif: str, quoi: str = "écrasement et cisaillement non vérifiés") -> Dict:
    """La ligne d'un répartiteur à qui ces vérifications manquent : elle empêche de conclure."""
    return dict(E=None, R=None, a_verifier=True, methode=f"{quoi}, {motif}")


def longueur_efficace(l: float, gauche: float, droite: float) -> float:
    """l_ef d'un contact de longueur ``l`` le long du fil (§6.1.5(1)) ; ``gauche``, ``droite`` : ce que la pièce a de libre de chaque
    côté (le débord, ou la moitié de l'espace jusqu'à la charge voisine)."""
    return l + sum(max(0.0, min(BD.MAJORATION_APPUI, l, libre)) for libre in (gauche, droite))


def _ecrasement(bois: Dict, P: float, gamma_Q: float, b: float, l: float, l_ef: float, kc90: float, **de_plus) -> Dict:
    """La ligne « écrasement » : γ_Q·P (kN) sur b × l_ef (mm)."""
    return dict(E=gamma_Q * P * 1e3 / (b * l_ef), R=kc90 * bois["fc90_d"], critere=ECRASEMENT, bois=bois, P=P, b=b, l=l, l_ef=l_ef, kc90=kc90,
                methode=f"écrasement du bois sous la semelle (EN 1995-1-1 §6.1.5) : γ_Q·P/(b·l_ef) ≤ k_c,90·f_c,90,d, l_ef = a + "
                        f"{EC.dimension((2, BD.MAJORATION_APPUI), 'mm')} au plus, γ_Q = {nb(gamma_Q)} sur la charge", **de_plus)


def ecrasement_plateau(pl: Plateau, a: float, b: float, P: float, gamma_Q: float) -> List[Dict]:
    """L'écrasement d'un plateau en bois sous une semelle a × b (mm) chargée de P (kN). Le sens du fil n'est pas dit : le
    contact s'allonge dans un seul sens, celui qui donne le moins d'aire. Un matériau sans classe connue (OSB, « Autre ») : non vérifié, comme sous
    une filière (relecture du 24/12/2026 : le plateau, lui, passait sans un mot) — ni son écrasement, ni son étalement en travers du fil,
    que la bande c prend égal à celui du fil."""
    if pl.materiau in SANS_CLASSE:
        return [dict(_non_verifiees("matériau sans classe de résistance connue", "écrasement et étalement en travers du fil non vérifiés"), critere=ECRASEMENT)]
    bois = resistances(pl.materiau, pl.f or 0.0)
    if bois is None:
        return []
    contacts = [(b, a, longueur_efficace(a, *[(pl.A - a) / 2 + s * pl.dx * 1e3 for s in (1, -1)])),
                (a, b, longueur_efficace(b, *[(pl.Bp - b) / 2 + s * pl.dy * 1e3 for s in (1, -1)]))]
    larg, l, l_ef = min(contacts, key=lambda c: c[0] * c[2])
    return [_ecrasement(bois, P, gamma_Q, larg, l, l_ef, bois["kc90"])]


def _semelles(fil: Filiere, portees: Sequence[Empreinte]) -> List[Tuple[float, float, float, float, str]]:
    """Les contacts des charges sur la filière, d'un bout à l'autre : (début, fin le long du fil, largeur) en mm, P en kN, repère. Un contact est
    SYMÉTRIQUE autour de l'axe de la charge (``Filiere.autour``, la règle d'un plateau décalé) : une semelle au bord ou au bout du bois n'appuie
    que sur ce qui reste autour d'elle (24/12/2026 ; tout le recouvrement comptait, comme si la pression restait uniforme)."""
    s0 = fil.axe()[0]
    out = []
    for e in portees:
        s, w = (e.x, e.b) if fil.orientation == DANS_LE_SENS else (e.y, e.a)
        demi_l, demi_t = (max(d, CONTACT_MIN / 2) * 1e3 for d in fil.autour(e))
        out.append(((s - s0) * 1e3 - demi_l, (s - s0) * 1e3 + demi_l, min(w * 1e3, 2 * demi_t), e.P_dyn, e.ref))
    return sorted(out)


def _decalee(fil: Filiere, e: Empreinte) -> bool:
    """La semelle de ``e`` a-t-elle moins de contact sur la filière qu'au milieu d'elle ?"""
    l, w = (e.a, e.b) if fil.orientation == DANS_LE_SENS else (e.b, e.a)
    demi_l, demi_t = fil.autour(e)
    return demi_l < min(l, fil.longueur) / 2 - 1e-9 or demi_t < min(w, fil.b_semelle) / 2 - 1e-9


def _part(t: float, c0: float, c1: float) -> float:
    """La part d'une charge étalée de ``c0`` à ``c1`` qui se trouve avant ``t``."""
    return min(max((t - c0) / (c1 - c0), 0.0), 1.0)


def tranchant_reduit(reactions: Sequence[Tuple[float, float, float]], semelles: Sequence[Tuple], h: float) -> Tuple[float, str]:
    """(V, repère) : le plus grand effort tranchant d'une filière, lu à ``h`` du bord de chaque semelle (§6.1.7(3)). ``reactions`` :
    (début, fin, R) étalées, ``semelles`` : (début, fin, …, P, repère). L'équilibre de la partie de gauche et celui de la partie de droite
    donnent le même V ; un élément soulevé, qui n'a pas de réaction ici, les sépare : le plus grand des deux."""
    pire = (0.0, "")
    for c0, c1, _, _, ref in semelles:
        for bord, coupe, signe in ((c0, c0 - h, 1.0), (c1, c1 + h, -1.0)):
            gauche = sum(R * _part(coupe, a, b) for a, b, R in reactions) - sum(P * _part(bord, a, b) for a, b, _, P, _ in semelles)
            droite = sum(P * (1 - _part(bord, a, b)) for a, b, _, P, _ in semelles) - sum(R * (1 - _part(coupe, a, b)) for a, b, R in reactions)
            pire = max(pire, (max(signe * gauche, signe * droite), ref), key=lambda v: v[0])
    return pire


def filiere(fil: Filiere, portees: Sequence[Empreinte], morceaux: Sequence[Dict], gamma_Q: float) -> List[Dict]:
    """Une filière RECTANGULAIRE en bois : l'écrasement sous la semelle la plus défavorable, puis le cisaillement. ``morceaux`` : les
    charges que la filière donne au plancher (les réactions), étalées sur leur emprise. [] pour un acier ; un bois n'est jamais jugé sur sa
    flexion seule, même une fiche qui se contredit (« Bois C24 » et un profilé du catalogue)."""
    if fil.hauteur is None:
        return [_non_verifiees("un profilé du catalogue n'est pas une pièce de bois")] if fil.materiau in (*CLASSES_BOIS, "OSB") else []
    if fil.materiau in SANS_CLASSE:
        return [_non_verifiees("matériau sans classe de résistance connue")]
    bois = resistances(fil.materiau, fil.fy / fil.gamma_M0)
    if bois is None:
        return []
    b, h, L = fil.b_semelle * 1e3, fil.hauteur * 1e3, fil.longueur * 1e3
    semelles = _semelles(fil, portees)
    lignes = []
    for i, (c0, c1, larg, P, ref) in enumerate(semelles):
        avant = c0 - semelles[i - 1][1] if i else None
        apres = semelles[i + 1][0] - c1 if i + 1 < len(semelles) else None
        # (l'espace se lit au micromètre : à 2·h exactement, l'arrondi de la machine donnait 1 ou 1,25 selon la place des charges)
        kc90 = bois["kc90"] if all(e is None or e >= BD.L1_SUR_H_MIN * h - 1e-3 for e in (avant, apres)) else BD.K_C90_DEFAUT
        l_ef = longueur_efficace(c1 - c0, c0 if avant is None else min(c0, avant / 2), L - c1 if apres is None else min(L - c1, apres / 2))
        lignes.append(_ecrasement(bois, P, gamma_Q, larg, c1 - c0, l_ef, kc90, sous=ref))
    s0 = fil.axe()[0]
    x, a = ("x", "a") if fil.orientation == DANS_LE_SENS else ("y", "b")
    V, ref = tranchant_reduit([((m[x] - m[a] / 2 - s0) * 1e3, (m[x] + m[a] / 2 - s0) * 1e3, m["P"]) for m in morceaux], semelles, h)
    tau = BD.COEF_TAU_RECTANGLE * gamma_Q * V * 1e3 / (BD.K_CR * b * h)
    pire = max(lignes, key=lambda li: li["E"] / li["R"])
    if any(e.ref == pire["sous"] and _decalee(fil, e) for e in portees):
        pire.update(decalee=True, methode=f"{pire['methode']} ; {DECALEE}")
    return [pire,
            dict(E=tau, R=bois["fv_d"], critere=CISAILLEMENT, bois=bois, V=V, b=b, h=h, sous=ref, k_cr=BD.K_CR,
                 methode=f"cisaillement du bois (EN 1995-1-1 §6.1.7) : {nb(BD.COEF_TAU_RECTANGLE)}·γ_Q·V/(k_cr·b·h) ≤ f_v,d, k_cr = {nb(BD.K_CR)}, "
                         f"V à la distance h du bord de la semelle, réactions étalées sur chaque élément, γ_Q = {nb(gamma_Q)} sur les charges")]
