# -*- coding: utf-8 -*-
"""Le PRÉDIMENSIONNEMENT du joint par éclisses : des dispositions CHERCHÉES, chacune JUGÉE par le calcul complet.

Ce fichier n'écrit aucune formule de résistance et n'en remplace aucune : il pose une disposition de départ par
diamètre de boulon, la fait calculer par ``moteur.compute``, lit ce que le calcul lui reproche (la vérification la
plus chargée, sa pièce) et retouche CE qui la soulage — puis recommence. Une solution proposée est donc, par
construction, un joint que le moteur déclare vérifié.

Ce qu'une solution CHANGE : le diamètre des boulons, les files et les rangées de chaque groupe, leurs pinces et
entraxes, l'épaisseur et la largeur des couvre-joints et des éclisses. Ce qu'elle GARDE : le profilé, les aciers, le
jeu, les efforts, la classe et la catégorie des boulons, la disposition choisie des couvre-joints (extérieur,
intérieur, les deux), les coefficients et les options.

La disposition de départ (``depart``), pour un boulon de trou d0 :

- pinces et entraxes « de détail » des règles de l'écran : e = k_e1·d0, p = k_p1·d0, e2 = k_e2·d0, au multiple de
  5 mm supérieur ;
- semelles : deux files, à w = b/2 arrondi — au moins t_w + 2·r + d_w (la rondelle ne porte pas sur le congé) et, avec
  des demi-plats intérieurs, assez pour 1,2·d0 à leur bord intérieur ; au plus ce que la pince de rive et l'entraxe
  maximal 14·t permettent ; DEUX rangées par côté (jamais une seule) ; un couvre-joint extérieur de la largeur de la
  semelle ; des demi-plats intérieurs aussi larges que la demi-semelle le permet ; ensemble, des plats d'une section au
  moins égale à celle de la semelle (SCI P398 §4.1 : des plats « semblables »), assez épais pour leurs entraxes
  (p ≤ 14·t) ;
- âme : deux éclisses de la hauteur droite de l'âme, d'une épaisseur au moins égale à la sienne ; deux rangées
  écartées au mieux (l'inertie polaire du groupe), une colonne.

Ces cotes sont des multiples de 5 mm. Un petit profilé peut n'avoir de place pour un boulon qu'au millimètre : ces
boulons-là ne sont essayés que si aucun autre ne donne de joint vérifié (``PAS``).

Une disposition de départ dont un ENTRAXE dépasse son maximum (un plat mince, une semelle large) est reprise avant
d'être jugée (``_ajuster``) : la file ramenée sous 14·t, ou le plat épaissi — c'est le tableau des distances du moteur
qui dit laquelle, pas une règle recopiée ici.

Les retouches (``_retoucher``), d'après la pièce de la vérification la plus chargée :

- boulons de semelle → une rangée de plus ; les huit rangées atteintes, quatre files ; une pression diamétrale dans
  un plat → ce plat épaissi d'abord ;
- couvre-joints → le plat en cause épaissi (la série des tôles courantes) ;
- semelle de la poutre : rupture de bloc → une rangée de plus (des plans de cisaillement plus longs) ; section nette
  → rien à retoucher : c'est le PROFILÉ qui ne suffit pas ;
- boulons d'âme → une rangée de plus tant que la hauteur des éclisses le permet, puis une colonne ; pression
  diamétrale dans les éclisses → éclisses épaissies d'abord ;
- éclisses → épaissies ; âme de la poutre → une colonne de plus pour sa rupture de bloc, sinon le profilé.

Chaque rangée d'âme perce l'âme de la poutre d'un trou de plus : quand la recherche « les rangées d'abord » n'atteint
pas le taux cible, elle est refaite « les colonnes d'abord » (deux rangées gardées), et la meilleure des deux reste.

Une solution qui tient le taux cible mais reste sous la résistance minimale conseillée (l'avis « res_min » du
moteur : 25 % de la résistance de la poutre) reçoit jusqu'à trois rangées de semelle de plus pour le lever.

Sans aucune solution, ``blocage`` rend le meilleur candidat et la vérification qui y reste au-delà de 100 % ; quand
aucun candidat n'a une géométrie valide, ``geometrie`` rend celui qui a le moins d'alertes bloquantes.

Référence : aucune règle de calcul ici — les minima du Tableau 3.3 de l'EN 1993-1-8 (e ≥ 1,2·d0, p1 ≥ 2,2·d0,
p2 ≥ 2,4·d0, p ≤ min(14t ; 200 mm)) servent de planchers à la disposition de départ ; le moteur les vérifie.
"""
import math

from acier.bibliotheques import DB
from acier.js import AttrDict, N, ceil5
from . import moteur as M
from .entrees import EXT, INT, DEUX, RANGEES_MAXI, COLONNES_MAXI
from .verifs import G_BS, G_CJ, G_SE, G_BA, G_EC, G_AM, G_ELS

# la série des tôles courantes (mm) : l'épaisseur d'un couvre-joint ou d'une éclisse avance sur elle
EPAISSEURS = (6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0)
EPAISSEUR_MINI = 8.0           # un plat boulonné : jamais plus mince (usage)
BUDGET = 600                   # calculs complets d'une recherche, au plus (au-delà : ``complet`` faux) ; au pire vu : 378
RETOUCHES = 48                 # retouches d'un diamètre, au plus
AJUSTEMENTS = 10               # reprises de la géométrie de départ, au plus
RANGEES_MINI = 2               # rangées d'un groupe de semelle, de chaque côté du joint : jamais une seule
RANGEES_RESISTANCE = 3         # rangées de plus essayées pour lever l'avis de résistance minimale
PLAGE = ("M16", "M20", "M22", "M24")        # les diamètres courants : conseillés d'abord, à taux cible égal
MARGE_PALIER = 0.05            # au-dessus du taux cible : les solutions à moins de 5 points de lui d'abord
K_E_MINI, K_P1_MINI, K_P2_MINI = 1.2, 2.2, 2.4      # EN 1993-1-8 Tableau 3.3 : les planchers
AVIS_RESISTANCE = "res_min"
FILES = (2, 4)
PAS = (5.0, 1.0)               # le pas (mm) des cotes posées sur le profilé : au millimètre seulement à défaut


def _bas(x, pas=5.0):
    """Le multiple de ``pas`` inférieur ou égal."""
    return math.floor(x / pas + 1e-9) * pas


def _haut(x, pas=5.0):
    """Le multiple de ``pas`` supérieur ou égal."""
    return math.ceil(x / pas - 1e-9) * pas


_floor5 = _bas


def _premiere(x):
    """La première tôle de la série d'épaisseur ≥ ``x`` (la plus épaisse à défaut)."""
    return next((t for t in EPAISSEURS if t >= x - 1e-9), EPAISSEURS[-1])


def _suivante(x):
    """La tôle juste au-dessus de ``x`` ; None au bout de la série."""
    return next((t for t in EPAISSEURS if t > x + 1e-9), None)


def boulons(v):
    """Le nombre de boulons de la disposition ``v`` (ses saisies) : les deux semelles et l'âme, des deux côtés du joint."""
    n_s = int(N(v.get("nf_s"))) * int(N(v.get("nr_s")))
    n_i = n_s if str(v.get("sym")) == "Oui" else int(N(v.get("nf_i"))) * int(N(v.get("nr_i")))
    return 2 * (n_s + n_i) + 2 * int(N(v.get("nr_w"))) * int(N(v.get("nc_w")))


def _suffixes(u):
    return ("s",) if str(u.get("sym")) == "Oui" else ("s", "i")


# ------------------------------------------------------------------ la disposition de départ
def _semelle(u, P, b, X, files):
    """Les saisies du groupe de semelle ``X`` pour le boulon ``b`` sur ``files`` files (2 ou 4), deux rangées par côté, les
    cotes au pas ``P.pas`` ; None quand ces files ne logent pas. La file voisine de l'âme va de la rondelle hors du congé —
    avec des demi-plats intérieurs, de 1,2·d0 à leur bord intérieur s'il faut plus — à 1,2·d0 des rives (semelle et plats)."""
    d0, dis = b["d0"], u.get("dis_" + X)
    e, p, e2 = ceil5(N(u.get("k_e1")) * d0), ceil5(N(u.get("k_p1")) * d0), ceil5(N(u.get("k_e2")) * d0)
    p2 = ceil5(max(K_P2_MINI, N(u.get("k_p1"))) * d0) if files == 4 else 0.0
    be, bi = _bas(P.b, P.pas), _bas((P.b - P.tw) / 2 - P.r, P.pas)
    w_min = P.tw + 2 * P.r + b["dw"]
    if dis in (INT, DEUX):
        w_min = max(w_min, P.b - 2 * bi + 2 * K_E_MINI * d0)
    w_min, rive = _haut(w_min, P.pas), be if dis in (EXT, DEUX) else P.b
    w_max = _bas(rive - 2 * (p2 + e2), P.pas)
    if w_max < w_min:                              # la pince de rive resserrée au plancher du Tableau 3.3
        w_max = _bas(rive - 2 * (p2 + K_E_MINI * d0), P.pas)
    if w_max < w_min:
        return None
    w = min(_haut(w_min if files == 4 else max(w_min, 10.0 * round(P.b / 20))), w_max)
    v = {"nf_" + X: str(files), "nr_" + X: RANGEES_MINI, "e1_" + X: e, "e1b_" + X: e, "p1_" + X: p, "w_" + X: w}
    if files == 4:
        v["p2_" + X] = p2
    if dis in (INT, DEUX):
        v["bpi_" + X] = bi
    if dis in (EXT, DEUX):
        v["bpe_" + X] = be
    # des plats d'une section au moins égale à celle de la semelle (les mêmes épaisseurs dehors et dedans)
    largeur = (be if dis in (EXT, DEUX) else 0.0) + (2 * bi if dis in (INT, DEUX) else 0.0)
    t = _premiere(max(EPAISSEUR_MINI, P.b * P.tf / largeur if largeur > 0 else P.tf))
    if dis in (EXT, DEUX):
        v["tpe_" + X] = t
    if dis in (INT, DEUX):
        v["tpi_" + X] = t
    return v


def _pas_ame(hp, tp, tw, d0, nr):
    """L'entraxe vertical de ``nr`` rangées dans des éclisses de hauteur ``hp`` : le plus grand qui laisse 1,2·d0 en
    haut et en bas, sous l'entraxe maximal du Tableau 3.3 ; None si les rangées ne logent pas (p1 < 2,2·d0)."""
    if nr <= 1:
        return 0.0
    p = min(_floor5((hp - 2 * K_E_MINI * d0) / (nr - 1)), _floor5(min(14 * min(tp, tw), 200.0)))
    return p if p >= K_P1_MINI * d0 - 1e-9 else None


def _ame(u, P, b):
    """Les saisies du groupe d'âme pour le boulon ``b`` : deux rangées, une colonne ; None si rien ne loge."""
    d0 = b["d0"]
    hp = math.floor((P.h - 2 * (P.tf + P.r)) / 10 + 1e-9) * 10.0
    tp = _premiere(max(EPAISSEUR_MINI, P.tw))
    e = ceil5(N(u.get("k_e1")) * d0)
    p2 = ceil5(max(K_P2_MINI, N(u.get("k_p1"))) * d0)
    nr = 2 if _pas_ame(hp, tp, P.tw, d0, 2) is not None else 1
    if hp < 2 * K_E_MINI * d0:
        return None
    v = {"hp_w": hp, "tp_w": tp, "nr_w": nr, "nc_w": 1 if nr > 1 else 2, "p2_w": p2, "e2b_w": e, "e2_w": e}
    if nr > 1:
        v["p1_w"] = _pas_ame(hp, tp, P.tw, d0, nr)
    return v


def depart(u, P, b, files=2):
    """La disposition de départ pour le boulon ``b`` : les saisies ``u`` avec ses boulons, ses semelles et son âme ;
    None quand le boulon ne loge pas dans ce profilé."""
    v = dict(u, boulon_u=b["n"])
    for X in _suffixes(u):
        s = _semelle(u, P, b, X, files)
        if s is None:
            return None
        v.update(s)
    a = _ame(u, P, b)
    if a is None:
        return None
    v.update(a)
    return v


def _ajuster(u, P, b, v, R):
    """Reprend la disposition de départ ``v`` d'après le PREMIER entraxe que le tableau des distances de ``R`` trouve
    au-delà de son maximum (p ≤ min(14·t ; 200 mm)) : la file de semelle ramenée sous ce maximum (couvre-joint
    extérieur seul), sinon le plat le plus mince du groupe épaissi. Faux quand rien n'y fait (une distance sous son
    minimum : le boulon ne loge pas)."""
    for x in R.dist:
        if x.ok:
            continue
        if x.max is None or x.val <= x.max:
            return False                           # sous le minimum : rien à reprendre ici
        k = x.id.rsplit("_", 1)[-1]                # « s », « i » : une semelle ; « w » : l'âme
        if k == "w":
            return _epaissir(v, "tp_w")
        cles = sorted((c for c in ("tpe_" + k, "tpi_" + k) if c in v), key=lambda c: N(v.get(c)))
        # la file ramenée sous le maximum — sauf avec des demi-plats intérieurs, dont elle quitterait le bord (leur
        # pince intérieure tomberait sous 1,2·d0) : là, le plat le plus mince est épaissi
        if x.id.startswith("w_") and "tpi_" + k not in v:
            w_min = ceil5(P.tw + 2 * P.r + b["dw"])
            w = _floor5(x.max)
            if w >= w_min and w < N(v.get("w_" + k)):
                v["w_" + k] = w
                return True
        return any(_epaissir(v, c) for c in cles)
    return False


# ------------------------------------------------------------------ les retouches
def _groupe_de(u, c):
    """Le suffixe du groupe de semelle que la vérification ``c`` désigne (« s », « i ») ; « s » pour deux semelles
    identiques (une seule saisie)."""
    fin = c.key.rsplit("_", 1)[-1]
    return "i" if (fin == "i" and str(u.get("sym")) != "Oui") else "s"


def _epaissir(v, cle):
    t = _suivante(N(v.get(cle)))
    if t is None:
        return False
    v[cle] = t
    return True


def _rangee_semelle(u, P, b, v, X):
    """Une rangée de plus sur la semelle ``X`` ; les huit rangées atteintes, le passage à quatre files (une rangée
    de moins que la moitié des boulons ne le demande : le calcul dira s'il en faut d'autres)."""
    n = int(N(v.get("nr_" + X)))
    if n < RANGEES_MAXI:
        v["nr_" + X] = n + 1
        return True
    if str(v.get("nf_" + X)) == "2":
        s = _semelle(u, P, b, X, 4)
        if s is None:
            return False
        garde = {k: v[k] for k in ("tpe_" + X, "tpi_" + X) if k in v}       # (les épaisseurs déjà retouchées restent)
        v.update(s)
        v.update(garde)
        v["nr_" + X] = max(RANGEES_MINI, math.ceil(n / 2))
        return True
    return False


def _rangee_ame(P, b, v, colonnes=False):
    """Un boulon d'âme de plus par file : une rangée si la hauteur des éclisses le permet, sinon une colonne ;
    ``colonnes`` : une colonne d'abord (chaque rangée perce l'âme de la poutre d'un trou de plus)."""
    nr, nc = int(N(v.get("nr_w"))), int(N(v.get("nc_w")))
    if colonnes and nc < COLONNES_MAXI:
        v["nc_w"] = nc + 1
        return True
    p = _pas_ame(N(v.get("hp_w")), N(v.get("tp_w")), P.tw, b["d0"], nr + 1) if nr < RANGEES_MAXI else None
    if p is not None:
        v["nr_w"], v["p1_w"] = nr + 1, p
        return True
    if nc < COLONNES_MAXI:
        v["nc_w"] = nc + 1
        return True
    return False


def _colonne_ame(v):
    nc = int(N(v.get("nc_w")))
    if nc >= COLONNES_MAXI:
        return False
    v["nc_w"] = nc + 1
    return True


def _retoucher(u, P, b, v, c, colonnes=False):
    """Retouche la disposition ``v`` d'après la vérification ``c`` que le calcul lui reproche ; faux quand rien de ce
    qu'une solution règle ne la soulage (c'est alors le profilé, ou les efforts). ``colonnes`` : les boulons d'âme
    s'ajoutent par colonnes d'abord."""
    k, tete = c.key, c.key.split("_", 1)[0]
    if c.grp in (G_BS, G_CJ, G_SE) or k.startswith(("els_cj", "els_se")):
        X = _groupe_de(u, c)
        if c.grp == G_BS:
            # une pression diamétrale dans un plat (« pde », « pdi ») : ce plat épaissi d'abord, tant qu'il reste mince
            if tete in ("pde", "pdi") and N(v.get("tp" + tete[2] + "_" + X)) < max(15.0, 1.5 * P.tf):
                return _epaissir(v, "tp" + tete[2] + "_" + X)
            return _rangee_semelle(u, P, b, v, X)
        if c.grp == G_CJ:
            return _epaissir(v, "tp" + tete[2] + "_" + X)      # « cte », « cce », « cbe » : l'extérieur ; « cti »… : les intérieurs
        if k.startswith("els_cj"):
            # le contrôle de service ne nomme pas son plat : celui qui existe, l'extérieur d'abord
            return any(_epaissir(v, cle) for cle in ("tpe_" + X, "tpi_" + X) if cle in v)
        if tete == "sbl":
            return _rangee_semelle(u, P, b, v, X)
        return False                               # section nette de la semelle : le profilé
    if c.grp == G_BA:
        if k == "pd_e" and N(v.get("tp_w")) < max(15.0, 1.5 * P.tw):
            return _epaissir(v, "tp_w")
        return _rangee_ame(P, b, v, colonnes)
    if c.grp == G_EC or k == "els_ec":
        return _epaissir(v, "tp_w")
    if c.grp == G_AM and k == "abl":
        return _colonne_ame(v)
    return False


def _pire(R):
    """La vérification la plus chargée du calcul ``R`` (None s'il n'en a aucune d'active)."""
    on = [c for c in R.checks if c.active]
    return max(on, key=lambda c: c.eta) if on else None


def _profil(R, pas=5.0):
    """Les cotes du profilé, et le pas (mm) des cotes que la recherche pose dessus."""
    return AttrDict(h=R.h_P, b=R.b_P, tw=R.tw_P, tf=R.tf_P, r=R.r_P, pas=pas)


def _reserves(R, changees):
    """Les avis NON bloquants qui portent sur ce que la solution règle, et l'avis de résistance minimale."""
    return [a for a in R.alerts if not a.block and (a.id == AVIS_RESISTANCE or set(a.fields) & changees)]


def _a_avis(R, ident):
    return any(a.id == ident for a in R.alerts)


# ------------------------------------------------------------------ la recherche
def chercher(u0, nb_max=None, budget=BUDGET, calculer=None):
    """Les solutions VÉRIFIÉES pour les saisies ``u0`` : une par diamètre de boulon qui convient, la plus simple
    d'abord. Même forme que ``acier/assemblages/propositions.chercher`` (la carte du site lit les deux) :

    ``solutions`` : [{u (saisies complètes), R (son calcul), boulon, i (rang du diamètre), n (rangées de semelle),
    boulons (nombre), eta, cible (taux cible tenu), plage (diamètre courant), deux_files (quatre files sur une semelle),
    reserves (avis non bloquants), retouches (nombre), a_verifier}] ; ``blocage`` (sans solution : le meilleur candidat
    {u, R, gov}) ; ``geometrie`` (sans solution ni blocage : le calcul du candidat qui a le moins d'alertes
    bloquantes) ; ``graines`` (diamètres essayés), ``essais`` (calculs complets), ``complet``, ``cible``, ``hav``."""
    calculer = calculer or M.compute
    essais = [0]

    def calc(v):
        essais[0] += 1
        try:
            return calculer(v)
        except Exception:  # noqa: BLE001 — une disposition que le moteur ne calcule pas n'est pas une solution
            return None

    R0 = calc(u0)
    cible = N(u0.get("eta_c")) or 0.9
    if R0 is None:
        return AttrDict(solutions=[], blocage=None, geometrie=None, graines=0, essais=essais[0], complet=True, cible=cible, hav=None)
    P = _profil(R0)
    base = dict(R0.u)
    etat = AttrDict(refus=None, invalide=None)

    def dimensionner(b, colonnes):
        """Le meilleur calcul VÉRIFIÉ du boulon ``b`` : (saisies, calcul, retouches) ou None ; note au passage le
        meilleur candidat refusé et le moins mauvais candidat à la géométrie non valide."""
        v = depart(base, P, b)
        if v is None:
            return None
        garde, ajustements = None, 0
        for k in range(RETOUCHES + 1):
            if essais[0] >= budget:
                break
            R = calc(v)
            if R is None:
                break
            if not (R.geo_ok and R.dist_ok):
                # seules des DISTANCES sont refusées (leur alerte « dist_… ») : la disposition de départ est reprise
                distances = all(a.id.startswith("dist_") for a in R.alerts if a.block)
                if distances and ajustements < AJUSTEMENTS and _ajuster(base, P, b, v, R):
                    ajustements += 1
                    continue
                n_bloc = sum(1 for a in R.alerts if a.block) + sum(1 for x in R.dist if not x.ok)
                if etat.invalide is None or n_bloc < etat.invalide[0]:
                    etat.invalide = (n_bloc, R)
                break
            if R.verified and (garde is None or R.eta_max < garde[1].eta_max):
                garde = (dict(v), R, k)
            if R.verified and R.eta_max <= cible + 1e-9:
                break
            c = _pire(R)
            if c is None or k == RETOUCHES or not _retoucher(base, P, b, v, c, colonnes):
                # un CUL-DE-SAC : plus rien de ce qu'une solution règle ne soulage la vérification la plus chargée — elle
                # est ce qui bloque (le moins chargé des culs-de-sac sera dit, avec elle)
                if not R.verified and math.isfinite(R.eta_max) and (etat.refus is None or R.eta_max < etat.refus.R.eta_max):
                    etat.refus = AttrDict(u=dict(v), R=R, gov=c)
                break
        return garde

    def au_taux(g):
        return g is not None and g[1].eta_max <= cible + 1e-9

    def proposer(i, b):
        """La solution du boulon ``b``, le ``i``-ième du catalogue ; None sans joint vérifié."""
        garde = dimensionner(b, False)
        if not au_taux(garde):                     # les colonnes d'abord : moins de trous dans l'âme de la poutre
            autre = dimensionner(b, True)
            if autre is not None and (garde is None or au_taux(autre) or autre[1].eta_max < garde[1].eta_max):
                garde = autre
        if garde is None:
            return None
        v, R, k = garde
        # l'avis de résistance minimale : jusqu'à trois rangées de semelle de plus pour le lever (le calcul juge)
        if R.eta_max <= cible + 1e-9 and _a_avis(R, AVIS_RESISTANCE):
            w = dict(v)
            for _ in range(RANGEES_RESISTANCE):
                if essais[0] >= budget or not all([_rangee_semelle(base, P, b, w, X) for X in _suffixes(base)]):
                    break
                R2 = calc(w)
                if R2 is None or not (R2.verified and R2.eta_max <= cible + 1e-9):
                    break
                if not _a_avis(R2, AVIS_RESISTANCE):
                    v, R = dict(w), R2
                    break
        changees = {x for x in v if v.get(x) != base.get(x)}
        quatre = any(str(v.get("nf_" + X)) == "4" for X in _suffixes(base))
        return AttrDict(u=v, R=R, boulon=b["n"], i=i, n=int(N(v.get("nr_s"))), boulons=boulons(v), eta=R.eta_max,
                        cible=bool(R.eta_max <= cible + 1e-9), plage=b["n"] in PLAGE, deux_files=quatre, taux_cible=cible,
                        reserves=_reserves(R, changees), retouches=k, a_verifier=str(R.get("a_verifier") or ""))

    sols, essayes = [], set()
    for pas in PAS:                                # au millimètre : ce qui ne logeait pas, et seulement si rien n'a convenu
        P.pas = pas
        logent = [(i, b) for i, b in enumerate(DB["boulons"]) if i not in essayes and depart(base, P, b) is not None]
        essayes |= {i for i, _b in logent}
        sols = sorted((s for s in (proposer(i, b) for i, b in logent) if s is not None), key=rang)
        if sols:
            break
    if nb_max:
        sols = sols[:nb_max]
    refus, invalide = etat.refus, etat.invalide
    return AttrDict(solutions=sols, blocage=None if sols else refus,
                    geometrie=invalide[1] if (not sols and refus is None and invalide is not None) else None,
                    graines=len(essayes), essais=essais[0], complet=bool(essais[0] < budget), cible=cible, hav=None)


def rang(x):
    """L'ordre des solutions, la CONSEILLÉE d'abord : un diamètre courant au taux cible ; puis un diamètre courant
    vérifié au-dessus du taux cible (souvent l'âme ou la semelle de la poutre, qu'aucune disposition ne soulage) ; puis
    les autres diamètres. À rang égal : sans réserve, sur deux files, à ``MARGE_PALIER`` du taux cible d'abord, le
    moins de boulons. Cent boulons M12 « au taux cible » ne passent pas devant trente-six M20 vérifiés à 93 %."""
    groupe = (0 if x.cible else 1) if x.plage else (2 if x.cible else 3)
    palier = 0 if (x.cible or x.eta <= x.taux_cible + MARGE_PALIER + 1e-9) else 1
    return (bool(x.a_verifier), groupe, len(x.reserves), x.deux_files, palier, x.boulons, x.i)


def apply_solution(u, s):
    """Les saisies ``u`` avec la solution ``s`` recopiée (ses saisies sont complètes : ce sont elles)."""
    return dict(s.u)
