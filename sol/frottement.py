# -*- coding: utf-8 -*-
"""Un essai AVEC frottement (cône électrique, cône mécanique à manchon) : le découpage de l'écran, VÉRIFIÉ pour la fondation.

Ce fichier n'est PAS une copie de l'écran Streamlit (sol/base.py, sol/theorie.py, sol/imports.py et sol/rigidite.py le
sont, et ne se modifient pas) : il porte ce que le SITE ajoute pour ces essais, après la demande du propriétaire du
03/12/2026 — « parfois on a qc avec frottement : il ne faut pas se dire qu'on a toujours sans frottement »
(docs/sol/RIGIDITE_SOL_MOTEUR.md § 10).

L'écran découpe un essai à frottement sur la STABILITÉ de l'indice Ic de Robertson (sol/theorie.profil_depuis_cpt) : une
couche par NATURE de sol, à son module harmonique. Il lui manquait ce qui manquait à l'essai sans frottement
(sol/qc_seul.py) :

  - une couche à cheval sur l'ASSISE mêle des mesures d'au-dessus de la fondation, qui ne tassent pas, à celles d'en
    dessous ;
  - une même nature de sol peut changer de raideur sur sa hauteur : une argile dont la pointe croît avec la profondeur
    reste UNE couche de treize mètres, à son module moyen ;
  - le tableau arrondissait le module bas au dixième de MPa (5 % sur un module de 1 MPa) ;
  - la profondeur SANS MESURE en tête (un préforage) recevait le module de la première couche.

Mesuré sur les essais de tests/test_sol_frottement.py (cinq essais de synthèse × 64 fondations × 2 positions × 2 bornes du
module) : k sur le tableau de l'écran s'écarte du calcul mesure par mesure de moins de 3 % en médiane sur un profil franc,
mais de plus de 25 % au-dessus d'une tourbe, et il sort plus que DOUBLÉ au-dessus d'une veine molle plus mince que
l'épaisseur minimale (elle fond dans sa voisine) ou quand la pointe croît avec la profondeur — les plus grands écarts sont
tous du côté NON CONSERVATIF (k trop grand). Avec la coupe à l'assise et l'affinage : 2 % au plus. La suite rejoue ces
mesures et en écrit les chiffres.

  1. ``mesures`` : la passe 1 de profil_depuis_cpt, mesure par mesure (σv0, σ'v0, Ic, M bas, M haut). Une COPIE NOMMÉE :
     le test la lie à l'original (les mesures d'une couche de l'écran redonnent son nombre de mesures, son Ic moyen et
     ses deux modules). Chaque mesure tient la tranche qui finit sur elle, comme dans l'écran ; la PREMIÈRE ne remonte
     pas au-delà d'un pas de l'essai : au-dessus, il n'y a pas de mesure.
  2. ``decouper`` : les couches NATURELLES de l'écran (ses réglages : finesse, épaisseur minimale), puis une limite
     IMPOSÉE à l'assise, puis l'AFFINAGE pour la fondation (sol/qc_seul.affiner), mené sur les DEUX bornes du module,
     jusqu'à ce que k tienne à ``qc_seul.TOLERANCE`` du calcul mesure par mesure à chacune. Le module d'une couche est
     la moyenne harmonique de ses mesures PAR ÉPAISSEUR (ce sont les compressibilités qui s'ajoutent) : à pas constant,
     c'est celle de l'écran, qui donne une voix par mesure.
  3. ``lignes_tableau`` : les lignes du tableau des couches d'un sondage (h, qc, Rf, M, M haut, γ, Ic, classe de
     Robertson), arrondies comme le site les écrit — les modules au millième.
  4. ``ecart_k`` : ce que des lignes gardent d'écart, sur k, avec le calcul mesure par mesure ; ``cellules_tableau`` et
     ``ecart_limites`` : le même pour les simples LIMITES d'un tableau déjà rempli (ses modules ont pu être retouchés) —
     pour dire si un découpage tient ENCORE quand la fondation a changé.

Bibliothèque standard seule.
"""
import bisect

from . import qc_seul as Q
from . import theorie as ST

GAMMA_MESURE = 19.0        # kN/m³ : le poids de la passe 1 de l'écran (gamma_defaut de profil_depuis_cpt), pour σv0 et σ'v0
BORNES = ("M_bas", "M_haut")           # les bornes du module sur lesquelles le découpage est affiné
IC_ORGANIQUE = ST.SBT_ZONES[-2][0]     # 3,60 : au-delà, « Sol organique, tourbe » (zone 2 de Robertson)
TETE_MINI = 0.005          # m : une profondeur sans mesure plus mince que l'arrondi du tableau n'est pas une couche
_INDICE = {"M_bas": 2, "M_haut": 3}    # la place de chaque borne dans une cellule du profil (haut, bas, M bas, M haut)


# ------------------------------------------------------------------ 1. les mesures
def pas_median(points) -> float:
    """Le pas de l'essai : l'écart médian entre deux mesures successives (0 pour une mesure seule)."""
    ecarts = sorted(b[0] - a[0] for a, b in zip(points, points[1:]) if b[0] > a[0])
    return ecarts[len(ecarts) // 2] if ecarts else 0.0


def mesures(points, nappe_m=None, nu: float = 0.30) -> list:
    """Une ligne par mesure, dans l'ordre : ``z0`` et ``z`` (sa tranche : de la mesure précédente à elle), ``qc`` (MPa),
    ``fs`` (kPa ou None), ``Ic`` (None sans frottement, ou si la classification n'aboutit pas), ``M_bas`` et ``M_haut``
    (MPa, ou None). Les contraintes en place sont celles de l'écran (19 kN/m³ depuis le terrain naturel). La tranche de
    la PREMIÈRE mesure ne fait pas plus d'un pas de l'essai : la profondeur au-dessus (un préforage) n'a pas de mesure."""
    pts = [tuple(p) for p in points]
    pas = pas_median(pts)
    out, sv, zp = [], 0.0, 0.0
    for i, (z, qc, fs) in enumerate(pts):
        sv += GAMMA_MESURE * max(z - zp, 0.0)
        u = max(0.0, z - nappe_m) * ST.GAMMA_W if nappe_m is not None else 0.0
        svp = max(sv - u, 1.0)
        Ic = Qtn = None
        if fs is not None and fs > 0:
            Ic, Qtn, _fr, _n, _ = ST.ic_robertson(qc * 1000.0, fs, sv, svp)
        mb, mh = ST.modules_depuis_cpt(Ic, qc * 1000.0, sv, svp, qc, nu, Qtn=Qtn) if Ic is not None else (None, None)
        haut = zp if i else (z - pas if pas > 0 and z - pas > TETE_MINI else 0.0)
        out.append({"z0": haut, "z": z, "qc": qc, "fs": fs, "Ic": Ic, "M_bas": mb, "M_haut": mh})
        zp = z
    return out


def _harmonique(ms: list, cle: str, a: int, b: int):
    """Le module harmonique, pondéré par l'épaisseur, des mesures a à b − 1 qui en portent un ; None si aucune."""
    w = s = 0.0
    for m in ms[a:b]:
        e = m["z"] - m["z0"]
        if m[cle] and m[cle] > 0 and e > 0:
            w += e
            s += e / m[cle]
    return w / s if s > 0 else None


def _moyenne(ms: list, cle: str, a: int, b: int):
    """La moyenne (une voix par mesure, comme l'écran) des mesures a à b − 1 qui portent ``cle`` ; None si aucune."""
    vals = [m[cle] for m in ms[a:b] if m.get(cle) is not None]
    return sum(vals) / len(vals) if vals else None


# ------------------------------------------------------------------ 2. le découpage vérifié
def _rangs(ms: list, fins: list) -> list:
    """[(a, b)] : les mesures de chaque couche, d'après les profondeurs de FIN des couches ; la dernière prend le reste."""
    fins_m = [m["z"] for m in ms]
    out, a = [], 0
    for z1 in fins:
        b = min(len(ms), bisect.bisect_right(fins_m, z1 + 1e-9))
        if b > a:
            out.append((a, b))
            a = b
    if a < len(ms):
        if out:
            out[-1] = (out[-1][0], len(ms))
        else:
            out.append((0, len(ms)))
    return out


def _cellules(ms: list, rangs: list, fin: bool) -> list:
    """[(haut, bas, i0, i1)] : une cellule par mesure ; pour un essai plus FIN que le moteur (pas sous 5 cm : le cône
    électrique), des groupes d'au moins 10 cm formés DANS chaque couche — jamais à cheval sur une de leurs limites. Le
    moteur lit le sol au milieu de tranches de 5 cm : il ne verrait qu'une mesure sur deux ou trois. Une mesure sans
    épaisseur (deux lignes à la même profondeur) rejoint sa voisine."""
    mini = 2.0 * Q.PAS_MOTEUR if fin else 0.0
    out = []
    for a, b in rangs:
        groupes, g0 = [], a
        for i in range(a, b):
            e = ms[i]["z"] - ms[g0]["z0"]
            if e > 1e-9 and e >= mini - 1e-9:
                groupes.append((g0, i + 1))
                g0 = i + 1
        if g0 < b:
            if groupes:
                groupes[-1] = (groupes[-1][0], b)
            else:
                groupes.append((g0, b))
        out += [(ms[i0]["z0"], ms[i1 - 1]["z"], i0, i1) for i0, i1 in groupes if ms[i1 - 1]["z"] - ms[i0]["z0"] > 1e-9]
    return out


def _paires(debuts, n: int) -> list:
    bornes = sorted(d for d in set(debuts) if 0 <= d < n) + [n]
    return [(x, y) for x, y in zip(bornes, bornes[1:]) if y > x]


def _profil(ms: list, cel: list, couches: list) -> list:
    """Le profil MESURE PAR MESURE : [(haut, bas, M bas, M haut)] par cellule, au module harmonique de ses mesures. Une
    cellule dont aucune mesure n'a de module prend celui de sa couche (``couches`` : [(début, fin)] en cellules) — l'écran
    écarte ces mesures de sa moyenne ; None si la couche entière n'en a pas."""
    out = [None] * len(cel)
    for x, y in couches:
        vals = [[_harmonique(ms, cle, cel[k][2], cel[k][3]) for cle in ("M_bas", "M_haut")] for k in range(x, y)]
        defaut = []
        for j in (0, 1):
            w = s = 0.0
            for k, v in zip(range(x, y), vals):
                if v[j]:
                    w += cel[k][1] - cel[k][0]
                    s += (cel[k][1] - cel[k][0]) / v[j]
            defaut.append(w / s if s > 0 else None)
        for k, v in zip(range(x, y), vals):
            out[k] = (cel[k][0], cel[k][1], v[0] or defaut[0], v[1] or defaut[1])
    return out


def _module(profil: list, x: int, y: int, j: int):
    """Le module (indice ``j`` du profil) de la couche des cellules x à y − 1 : leur moyenne harmonique par épaisseur."""
    w = s = 0.0
    for p in profil[x:y]:
        if p[j]:
            w += p[1] - p[0]
            s += (p[1] - p[0]) / p[j]
    return w / s if s > 0 else None


def _couche(ms: list, cel: list, profil: list, x: int, y: int) -> dict:
    """La couche des cellules x à y − 1, aux clés de profil_depuis_cpt : Ic, qc et fs moyens (une voix par mesure, comme
    l'écran), modules harmoniques par épaisseur, classe et poids d'après Ic."""
    i0, i1 = cel[x][2], cel[y - 1][3]
    z0, z1 = cel[x][0], cel[y - 1][1]
    Ic = _moyenne(ms, "Ic", i0, i1)
    zone, libelle = ST.sbt_from_ic(Ic)
    qc = _moyenne(ms, "qc", i0, i1)
    return {"z0": z0, "z1": z1, "h": max(z1 - z0, 1e-6), "Ic": Ic, "zone": zone, "sbt": libelle, "qc": qc,
            "fs": _moyenne(ms, "fs", i0, i1), "M_bas": _module(profil, x, y, 2), "M_haut": _module(profil, x, y, 3),
            "gamma": ST.gamma_depuis_ic(Ic, qc), "refus": False, "n_points": i1 - i0, "mesure": True}


def _tete(z: float) -> dict:
    """La profondeur SANS MESURE en tête d'essai : une couche sans pointe ni module (le moteur refuse de calculer si
    l'assise est au-dessus de son pied, comme pour un essai sans frottement)."""
    return {"z0": 0.0, "z1": z, "h": z, "Ic": None, "zone": None, "sbt": None, "qc": None, "fs": None, "M_bas": None,
            "M_haut": None, "gamma": GAMMA_MESURE, "refus": False, "n_points": 0, "mesure": False}


def decouper(points, naturelles: list, nappe_m=None, nu: float = 0.30, coupes=(), poids=(), tolerance=None) -> dict:
    """Les couches VÉRIFIÉES d'un essai à frottement.

    ``naturelles`` : les couches de l'écran (profil_depuis_cpt, par sol/rigidite.decouper — ses réglages). ``coupes`` :
    des profondeurs où une limite est IMPOSÉE (l'assise). ``poids`` : par position de calcul, les tranches du moteur
    (profondeur sous le terrain naturel, Δσ·dz) — la diffusion des contraintes sous la fondation (sol/qc_seul.affiner).

    Rend ``couches`` (aux clés de l'écran, plus ``mesure`` : False pour la profondeur sans mesure en tête), ``complet``
    (False si une couche naturelle entière n'a pas de module — un frottement nul sur toute son épaisseur : son module
    reste à saisir) et ``cellules`` [(haut, bas, M bas, M haut)] — le profil mesure par mesure, la référence des
    écarts."""
    ms = mesures(points, nappe_m, nu)
    vide = {"couches": [], "complet": False, "cellules": []}
    if not ms or not naturelles:
        return vide
    rangs = _rangs(ms, [c["z1"] for c in naturelles])
    cel = _cellules(ms, rangs, pas_median([tuple(p) for p in points]) < Q.PAS_MOTEUR - 1e-9)
    if not cel:
        return vide
    fins_nat = [ms[b - 1]["z"] for _a, b in rangs]
    # ---- la limite imposée (sol/qc_seul.imposer : une cellule scindée EN PLACE, ou sa limite amenée sur la coupe)
    forces = set(Q.imposer(cel, coupes))
    # ---- les couches de l'écran, retrouvées parmi les fins de cellules (à une demi-tranche près : la coupe a pu en
    #      déplacer une)
    fins_c = [c[1] for c in cel]
    debuts = {0}
    for z in fins_nat[:-1]:
        debuts.add(min(range(len(fins_c)), key=lambda j: abs(fins_c[j] - z)) + 1)
    profil = _profil(ms, cel, _paires(debuts, len(cel)))
    limites = _paires(debuts | forces, len(cel))
    # ---- l'affinage, sur chaque borne du module, jusqu'à ce qu'aucune ne demande plus de coupe. Une couche naturelle
    #      SANS module y porte un module de convention : uniforme, elle n'est jamais recoupée — et si la fondation la
    #      charge, le moteur refuse de toute façon de calculer (l'écart, lui, ne se mesure alors pas)
    if poids:
        tol = float(Q.TOLERANCE if tolerance is None else tolerance)
        while True:
            avant = list(limites)
            for cle in BORNES:
                limites = Q.affiner([(p[0], p[1], p[_INDICE[cle]] or 1.0) for p in profil], limites, poids, tol)
            if limites == avant:
                break
    couches = [_tete(cel[0][0])] if cel[0][0] > 1e-9 else []
    couches += [_couche(ms, cel, profil, x, y) for x, y in limites]
    return {"couches": couches, "complet": all(p[2] and p[3] for p in profil), "cellules": profil}


# ------------------------------------------------------------------ 3. les lignes du tableau
def lignes_tableau(couches: list) -> list:
    """Les couches, en lignes du tableau d'un sondage : Rf = fs / qc, les modules au MILLIÈME (l'écran arrondissait le
    module bas au dixième : 5 % sur 1 MPa), le poids, Ic et la classe de Robertson ; les épaisseurs prises entre des
    profondeurs ARRONDIES (leur somme est la profondeur de l'essai). Une couche sans module, ou la profondeur sans mesure
    (``mesure`` False) : M nul. ``organique`` : Ic d'un sol organique (zone 2).

    Le TYPE de la base des sols reste à choisir (« — ») : la couche se nomme par sa classe de Robertson. L'écran le
    tirait des MOTS de cette classe (sol/base.match_soil_type) : « Sable propre à sable limoneux » y devenait « Limon
    (loess) » — le mot « limon » est cherché avant « sable » — et toute argile, même très molle, « Argile ferme / raide ».
    Un essai dit un COMPORTEMENT, pas une géologie : le type se choisit en connaissant le terrain."""
    out = []
    for c in couches:
        h = round(round(c["z1"], 2) - round(c["z0"], 2), 2)
        if h <= 0:
            continue
        if not c.get("mesure", True):
            out.append({"h": h, "type": "—", "qc": 0.0, "rf": 0.0, "M": 0.0, "M_haut": None, "gamma": GAMMA_MESURE, "Ic": None,
                        "sbt": None, "organique": False, "mesure": False})
            continue
        qc = c.get("qc") or 0.0
        rf = c["fs"] / (qc * 1000.0) * 100.0 if c.get("fs") and qc > 0 else 0.0
        mb, mh = c.get("M_bas"), c.get("M_haut")
        out.append({"h": h, "type": "—", "qc": round(max(qc, 0.0), 3), "rf": round(max(rf, 0.0), 2),
                    "M": round(mb, 3) if mb else 0.0, "M_haut": round(mh, 3) if mh and mb and mh > mb else None,
                    "gamma": round(c.get("gamma", GAMMA_MESURE), 1), "Ic": c.get("Ic"), "sbt": c.get("sbt"),
                    "organique": bool(c.get("Ic") is not None and c["Ic"] >= IC_ORGANIQUE), "mesure": True})
    return out


# ------------------------------------------------------------------ 4. l'écart avec le calcul mesure par mesure
def _ecart(cellules: list, fins: list, valeurs: list, indice: int, poids):
    """k des couches (``fins`` : leurs profondeurs de fin ; ``valeurs`` : leur module) rapporté à k des cellules (leur
    module d'indice ``indice``), moins un, à la position où il s'en écarte le plus. Les tranches au-dessus de la première
    mesure ne se comparent pas. None si cela ne se mesure pas (un module manque sous la fondation)."""
    fins_c = [c[1] for c in cellules]
    pire = None
    for tranches in poids:
        wf = wt = 0.0
        for z, s in tranches:
            if z < cellules[0][0] - 1e-12:
                continue
            mc = cellules[min(bisect.bisect_left(fins_c, z - 1e-12), len(cellules) - 1)][indice]
            mt = valeurs[min(bisect.bisect_left(fins, z - 1e-12), len(valeurs) - 1)]
            if not mc or not mt or mt <= 0:
                return None
            wf += s / mc
            wt += s / float(mt)
        if wf > 0 and wt > 0 and (pire is None or abs(wf / wt - 1.0) > abs(pire)):
            pire = wf / wt - 1.0
    return pire


def _pire(ecarts):
    vus = [e for e in ecarts if e is not None]
    return max(vus, key=abs) if len(vus) == len(ecarts) and vus else None


def _fins(epaisseurs) -> list:
    fins, z = [], 0.0
    for h in epaisseurs:
        z += float(h)
        fins.append(z)
    return fins


def ecart_k(cellules: list, lignes: list, poids):
    """k des ``lignes`` du tableau (leurs épaisseurs, leurs modules bas et haut tels qu'ils sont écrits) rapporté à k du
    profil mesure par mesure (``cellules`` de ``decouper``), moins un — à la borne et à la position où il s'en écarte le
    plus (positif : les lignes rendent un k trop GRAND). None si l'écart ne se mesure pas : la fondation charge une
    profondeur sans module."""
    if not cellules or not lignes:
        return None
    fins = _fins(x["h"] for x in lignes)
    return _pire([_ecart(cellules, fins, [x["M"] for x in lignes], 2, poids),
                  _ecart(cellules, fins, [x["M_haut"] or x["M"] for x in lignes], 3, poids)])


def cellules_tableau(points, epaisseurs, nappe_m=None, nu: float = 0.30) -> list:
    """Le profil mesure par mesure d'un essai DÉJÀ versé au tableau, dont on ne connaît plus que les limites de couches
    (``epaisseurs`` depuis le terrain naturel) : les cellules sont scindées sur ces limites, et une cellule sans module
    prend celui de sa couche du tableau. [] sans mesure."""
    ms = mesures(points, nappe_m, nu)
    if not ms:
        return []
    cel = _cellules(ms, [(0, len(ms))], pas_median([tuple(p) for p in points]) < Q.PAS_MOTEUR - 1e-9)
    if not cel:
        return []
    forces = set(Q.imposer(cel, _fins(epaisseurs)[:-1]))
    return _profil(ms, cel, _paires({0} | forces, len(cel)))


def ecart_limites(cellules: list, epaisseurs: list, poids):
    """Le même écart pour de simples LIMITES de couches (``epaisseurs`` depuis le terrain naturel), chaque couche prise à
    son module harmonique des mesures qu'elle couvre : ce que la GÉOMÉTRIE d'un tableau garde d'écart, quels que soient
    les modules qu'on y a écrits depuis. None si cela ne se mesure pas (une couche sans module sous la fondation)."""
    if not cellules or not epaisseurs:
        return None
    fins = _fins(epaisseurs)
    ecarts = []
    for indice in (2, 3):
        valeurs, z0 = [], 0.0
        for z1 in fins:
            w = s = 0.0
            for c in cellules:
                e = min(c[1], z1) - max(c[0], z0)
                if e > 1e-12 and c[indice]:
                    w += e
                    s += e / c[indice]
            valeurs.append(w / s if s > 0 else None)
            z0 = z1
        # (la dernière couche du tableau tient aussi les mesures plus profondes qu'elle : le moteur la prolonge)
        ecarts.append(_ecart(cellules, fins, valeurs, indice, poids))
    return _pire(ecarts)
