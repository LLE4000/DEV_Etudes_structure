# -*- coding: utf-8 -*-
"""Le TROU des boulons des six attaches articulées (platines d'about, plats d'âme, doubles cornières ; sur poutre et
sur poteau) : ce que le diamètre d0 change aux résistances, et le d0 IMPOSÉ qui suit le boulon — une seule source pour
les six moteurs, leur prédimensionnement et l'écran (24/12/2026 ; docs/assemblages/ECARTS_ET_CORRECTIONS.md §10).

C'est le JEU d0 − d qui décide, jamais le mot choisi dans « Type de trou » : le même trou donne les mêmes résistances,
qu'il soit dit « Normal » ou « Surdimensionné ». Les trous normaux sont ceux de la bibliothèque des boulons (``d0`` :
1 mm de jeu pour le M12, 2 mm du M16 au M24, 3 mm au-delà — EN 1090-2).

- ``PETIT``  d0 ≤ d : le boulon n'entre pas dans son trou — refusé (alerte bloquante) ;
- ``NORMAL`` d < d0 ≤ trou normal : les valeurs du Tableau 3.4 de l'EN 1993-1-8 ;
- ``M12``    M12 (et M14) à 2 mm de jeu, EN 1993-1-8 §3.6.1(5) : Fv,Rd × 0,85 pour les classes 4.8, 5.8, 6.8, 8.8 et
  10.9, à condition que la résistance du groupe en pression diamétrale atteigne sa résistance en cisaillement
  (``condition_m12`` : sinon un avis, et l'attache reste à vérifier) ;
- ``GRAND``  au-delà : trou surdimensionné — Fb,Rd × 0,8 (Tableau 3.4, note 1) ; Fv,Rd du Tableau 3.4 ne vaut que pour
  un trou normal (§3.6.1(4)) : en catégories A et B, qui la vérifient, un avis, et l'attache reste à vérifier ; un M12
  y garde ses 0,85 (un jeu plus grand ne rend pas de cisaillement) ; en catégories B et C, ks ne dépasse pas 0,85
  (Tableau 3.6) : même traitement d'une saisie plus grande. Plus grand encore que le trou SURDIMENSIONNÉ de l'EN 1090-2
  (``jeu_surdimensionne``), rien ne le couvre, ni 0,8 ni ks = 0,85 : l'attache reste à vérifier en catégorie C aussi.

Les doubles cornières poutre–poutre rejouées sur le corrigé de référence (``tests/parite_double_corniere.materiau_du_corrige``) gardent la
règle du corrigé, sur le mot ; ailleurs elles suivent ce fichier, comme les cinq autres.

Pur : bibliothèque standard seulement."""
from acier.assemblages import ed_saisi as ES
from acier.formats import f0, f_ecart
from acier.js import INF, N, dv
from acier.resultats import Alerte

PETIT, NORMAL, M12, GRAND = "petit", "normal", "m12", "grand"
TROU_NORMAL = "Normal"           # la valeur de la saisie « Type de trou » (l'autre : « Surdimensionné »)
D_M12 = 14.0                     # §3.6.1(5) : boulons M12 et M14…
JEU_M12 = 2.0                    # … dans un trou de 2 mm de jeu…
K_M12 = 0.85                     # … Fv,Rd × 0,85…
CLASSES_M12 = frozenset({"4.8", "5.8", "6.8", "8.8", "10.9"})     # … pour ces classes (ni 4.6 ni 5.6)
K_GRAND = 0.8                    # Tableau 3.4, note 1 : Fb,Rd × 0,8
KS_GRAND = 0.85                  # Tableau 3.6 : ks d'un trou surdimensionné
# le jeu du trou surdimensionné rond, EN 1090-2 Tableau 11 : jusqu'au M14, au M22, au M24, au-delà (mm)
JEUX_SURDIMENSIONNES = ((14.0, 3.0), (22.0, 4.0), (24.0, 6.0), (INF, 8.0))
_TOL = 1e-9


# ---- le jeu, et le trou qui suit le boulon ----------------------------------------------------------------------------
def cas(d, d0, d0_normal):
    """Le cas du trou, par son jeu : ``PETIT``, ``NORMAL``, ``M12`` ou ``GRAND``."""
    if d0 <= d + _TOL:
        return PETIT
    if d0 <= d0_normal + _TOL:
        return NORMAL
    if d <= D_M12 + _TOL and d0 <= d + JEU_M12 + _TOL:
        return M12
    return GRAND


def jeu_surdimensionne(d):
    """Le jeu, en mm, du trou surdimensionné du boulon ``d`` (EN 1090-2)."""
    return next(jeu for jusqu_a, jeu in JEUX_SURDIMENSIONNES if d <= jusqu_a + _TOL)


def suivi(d0, ancien, nouveau):
    """Le trou IMPOSÉ ``d0`` du boulon ``ancien`` reporté sur le boulon ``nouveau`` (deux boulons de la bibliothèque) :
    il garde son écart au trou normal (M16/18 → M27/30 ; M20/24 → M24/28). Un trou où l'ancien boulon n'entrait pas,
    l'exception du M12 à 2 mm de jeu, et un report où le nouveau n'entrerait pas, rendent son trou normal."""
    if ancien["n"] == nouveau["n"]:
        return d0
    if cas(ancien["d"], d0, ancien["d0"]) in (PETIT, M12):
        return nouveau["d0"]
    x = round(nouveau["d0"] + (d0 - ancien["d0"]), 6)
    return x if x > nouveau["d"] + _TOL else nouveau["d0"]


def diametre(u, bo, boulons):
    """Le trou du boulon ``bo`` pour les saisies ``u`` : son trou normal, ou le trou imposé — celui du boulon SAISI,
    reporté sur ``bo`` (``suivi``) quand c'en est un autre (une ligne du prédimensionnement, une ligne de la liste)."""
    d0 = N(u.get("d0_u"))
    if not d0 > 0:
        return bo["d0"]
    saisi = next((b for b in boulons if b["n"] == u.get("boulon_u")), bo)
    return suivi(d0, saisi, bo)


# ---- les résistances --------------------------------------------------------------------------------------------------
def facteurs(u, bo, d0):
    """``(cas, k_v, k_b)`` du boulon ``bo`` dans un trou ``d0`` : les facteurs de Fv,Rd et de Fb,Rd. Un trou dit
    « Surdimensionné » sans son diamètre est refusé par ailleurs (alerte « d0_manq ») : il garde 0,8 sur Fb,Rd."""
    c = cas(bo["d"], d0, bo["d0"])
    k_v = K_M12 if (c in (M12, GRAND) and bo["d"] <= D_M12 + _TOL and str(u.get("classe")) in CLASSES_M12) else 1
    a_saisir = u.get("trou") != TROU_NORMAL and not N(u.get("d0_u")) > 0
    k_b = K_GRAND if (c == GRAND or a_saisir) else 1
    return c, k_v, k_b


def poser(R, u, bo, boulons, boulonne=True):
    """Pose sur ``R`` le trou du boulon retenu ``bo`` : ``d_0``, ``cas_trou``, ``k_jeu`` (sur Fv,Rd) et ``k_trou`` (sur
    Fb,Rd). ``boulonne`` faux (des cornières toutes soudées) : aucun trou, aucun cas."""
    R.d_0 = diametre(u, bo, boulons)
    R.cas_trou, R.k_jeu, R.k_trou = facteurs(u, bo, R.d_0) if boulonne else (NORMAL, 1, 1)
    R.m12_ko = False


def ligne(u, b, boulons):
    """``(d0, k_v, k_b)`` d'une ligne du prédimensionnement (le boulon ``b``) : le trou que la solution écrira."""
    d0 = diametre(u, b, boulons)
    return (d0,) + facteurs(u, b, d0)[1:]


def reporter(u, r):
    """Une solution du prédimensionnement recopiée dans les saisies ``u`` : le trou imposé prend le diamètre de la ligne
    ``r`` ; un trou normal (vide) le reste."""
    if N(u.get("d0_u")) > 0:
        u["d0_u"] = r.d0


def fv(x, k_v):
    """Fv,Rd × ``k_v`` — le nombre du Tableau 3.4 tel quel quand rien ne le réduit."""
    return x if k_v == 1 else x * k_v


def portance(effort, taux, repos):
    """La résistance d'UN boulon en pression diamétrale dans la direction de son effort : ``effort``/``taux`` (le taux
    d'interaction des deux directions) ; ``repos`` quand le boulon n'est pas chargé."""
    return dv(effort, taux) if taux > 0 else repos


# ---- ce que l'écran et la note en disent ------------------------------------------------------------------------------
# l'aide du champ « Type de trou » (les six ``entrees.py``)
AIDE = "Surdimensionné : d0 à saisir ; le jeu d0 − d fixe les réductions (EN 1993-1-8 §3.6.1 et Tableau 3.4)."
# la règle dans l'onglet Méthode des six attaches (« {TROU} » dans leurs ``methode.py``)
METHODE = """- **Trou des boulons** : le jeu `d0 − d` décide, jamais le mot choisi. `d0 ≤ d`
  est refusé. Au-delà du trou normal (EN 1090-2), `Fb,Rd` × 0,8 (Tab. 3.4,
  note 1) ; `Fv,Rd` ne vaut que pour un trou normal (§3.6.1(4)) : en catégories
  A et B, statut « À VÉRIFIER », et en C au-delà du trou surdimensionné de
  l'EN 1090-2 ; en catégories B et C, `ks ≤ 0,85` (Tab. 3.6). M12 à 2 mm de jeu : `Fv,Rd` × 0,85 (§3.6.1(5)), si la portance du
  groupe atteint son cisaillement. Un trou imposé suit le boulon choisi."""
# les raisons « à vérifier » du statut ; l'avis de même objet a les mêmes mots, et ne se lit que quand le statut ne porte
# pas la raison (``sci.une_fois`` : une attache non vérifiée)
RAISON_CIS = "trou surdimensionné : Fv,Rd du Tableau 3.4 non applicable (§3.6.1(4))"
RAISON_KS = "trou surdimensionné : ks ≤ 0,85 (Tab. 3.6)"
RAISON_M12 = "M12 à 2 mm de jeu : portance du groupe inférieure à son cisaillement (§3.6.1(5))"
TITRES = {
    "d0_petit": "Impossible — trou plus petit que le boulon",
    "trou_cis": "T" + RAISON_CIS[1:],
    "trou_ks": "T" + RAISON_KS[1:],
    "trou_m12": RAISON_M12,
}
AVIS = frozenset({"trou_cis", "trou_ks", "trou_m12"})


def mention(R, sur):
    """Le facteur du trou écrit parmi les valeurs d'une vérification (« ; réduction de Fb,Rd = 0,8 (trou de 24 mm,
    Tab. 3.4) »), ou rien : ``sur`` « v » (Fv,Rd) ou « b » (Fb,Rd). Rien sur le corrigé de référence rejoué
    (``cas_trou`` absent)."""
    k = 1 if "cas_trou" not in R else (R.k_jeu if sur == "v" else R.k_trou)
    if k == 1:
        return ""
    clause = "§3.6.1(5)" if sur == "v" else "Tab. 3.4"
    return " ; réduction de F" + sur + ",Rd = " + ES.saisie(k) + " (trou de " + ES.saisie(R.d_0) + " mm, " + clause + ")"


def terme(R, sur):
    """Le facteur du trou dans une substitution (``Sub`` : l'écran et la note écrivent la formule du moteur) : (suite du
    gabarit, valeurs) — « ·0,85 (jeu 2 mm) » sur Fv,Rd (``sur`` « v » ; le jeu de CE trou, d0 − d), « ·0,8 (trou) » sur
    Fb,Rd (« b ») —, ou rien."""
    k = R.get("k_jeu", 1) if sur == "v" else R.k_trou
    if k == 1:
        return "", {}
    if sur == "v":
        return "*kj", {"kj": ("0,85 (jeu " + ES.saisie(round(R.d_0 - R.d_b, 6)) + " mm)", k)}
    return "*kt", {"kt": ("0,8 (trou)", k)}


def _hors_cis(R):
    """Fv,Rd sort-elle du Tableau 3.4 ? Un trou plus grand que le trou normal en catégories A et B, qui la vérifient (Tableau
    3.2) ; plus grand que le trou surdimensionné de l'EN 1090-2, en catégorie C aussi."""
    return R.cas_trou == GRAND and (R.u.cat != "C" or R.d_0 - R.d_b > jeu_surdimensionne(R.d_b) + _TOL)


def _hors_ks(R):
    """Le ks saisi dépasse-t-il celui d'un trou surdimensionné ? (catégories B et C)"""
    return R.cas_trou == GRAND and R.u.cat != "A" and R.u.k_s > KS_GRAND + _TOL


def alertes(R, bo, elems=("bolts",)):
    """Les alertes du trou, au format des moteurs (``elems`` : les boulons du dessin de l'attache)."""
    e = list(elems)
    trou = "d0 = " + ES.saisie(R.d_0) + " mm"
    normal = "trou normal du " + bo["n"] + " : " + ES.saisie(bo["d0"]) + " mm"
    return [
        dict(id="d0_petit", c=R.cas_trou == PETIT, b=1,
             m="Configuration impossible : trou plus petit que le boulon.",
             f=["d0_u", "boulon_u"], d=[], e=e, w=trou + " pour un " + bo["n"] + " (" + normal + ")."),
        dict(id="trou_cis", c=_hors_cis(R), b=0,
             m="Trou plus grand que le trou normal : Fb,Rd × 0,8 (EN 1993-1-8 Tableau 3.4, note 1) ; Fv,Rd du Tableau 3.4 "
               "ne vaut que pour un trou normal (§3.6.1(4)).",
             f=["d0_u", "trou", "cat"], d=[], e=e, w=trou + " (" + normal + ")."),
        dict(id="trou_ks", c=_hors_ks(R), b=0,
             m="Trou plus grand que le trou normal : ks ≤ 0,85 (EN 1993-1-8 Tableau 3.6).",
             f=["k_s", "d0_u"], d=[], e=[],
             w="ks = " + ES.saisie(R.u.k_s) + ", " + trou + " (" + normal + ")."),
    ]


def condition_m12(R, paires, elems=("bolts",)):
    """§3.6.1(5) — un M12 à 2 mm de jeu n'est admis que si la résistance du groupe en pression diamétrale atteint sa
    résistance en cisaillement. ``paires`` : (pression diamétrale, cisaillement) du boulon le plus sollicité de chaque
    groupe. Pose ``R.m12_ko`` et, si la condition manque, l'avis qui la nomme."""
    if R.cas_trou != M12 or not paires:
        return
    r, p, v = min((dv(p, v) if v > 0 else INF, p, v) for p, v in paires)
    if r >= 1 - _TOL:
        return
    R.m12_ko = True
    R.alerts.append(Alerte(
        id="trou_m12", block=False, fields=["d0_u", "boulon_u"], dims=[], elems=list(elems), covers=[],
        msg="M12 dans un trou de 2 mm de jeu : la résistance du groupe en pression diamétrale doit atteindre sa résistance "
            "en cisaillement (EN 1993-1-8 §3.6.1(5)).",
        why="Par boulon : Fb,Rd = " + f_ecart(p, v) + " kN < Fv,Rd = " + f0(v) + " kN."))


def raisons(R, donnee):
    """Les raisons « à vérifier » du trou, pour ``sci.poser_statut`` (``donnee`` : ``sci.donnee`` — le trou et la
    catégorie sont des données que le prédimensionnement garde ; la condition du M12, elle, tient au détail)."""
    return [donnee(_hors_cis(R) and RAISON_CIS), donnee(_hors_ks(R) and RAISON_KS), R.m12_ko and RAISON_M12]
