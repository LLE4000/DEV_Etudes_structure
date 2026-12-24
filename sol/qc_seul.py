# -*- coding: utf-8 -*-
"""Un essai SANS frottement : le cône mécanique belge (CPT-M) ne mesure que la résistance de pointe qc.

Ce fichier n'est PAS une copie de l'écran Streamlit (sol/base.py, sol/theorie.py et sol/imports.py le sont, et ne se
modifient pas) : il porte ce que le SITE ajoute pour ces essais, après le premier cas réel du 02/12/2026
(docs/sol/RIGIDITE_SOL_MOTEUR.md § 9). Sans frottement, la classification de Robertson n'a pas d'indice Ic : le découpage
de l'écran rendait UNE couche de tout le sondage, au qc MOYEN, sans module — 18 m à 11 MPa là où les cinq premiers mètres
sous la dalle tenaient entre 0,4 et 2 MPa ; un type de sol choisi ensuite donnait un k de 12 à 60 fois trop grand.

  1. ``preparer_colle`` : le tableau du laboratoire (profondeur, COTE, qc, effort total) collé tel quel. Lu dans l'ordre
     « profondeur, qc, fs », il donnait la COTE pour qc. La colonne de cotes se reconnaît à son CONTENU (profondeur + cote
     = constante) ; elle sort du tableau et rend la cote de la surface du sondage.
  2. ``decouper`` : les couches, sur qc seul, en trois temps. Les couches NATURELLES — une segmentation binaire sur
     ln(qc) : une couche est coupée là où la coupe sépare le mieux ses mesures, tant que les deux parties diffèrent d'un
     facteur ``CONTRASTE`` et font chacune ``h_min``. Puis une limite IMPOSÉE à l'assise de la fondation. Enfin
     l'AFFINAGE pour la fondation : la diffusion des contraintes sous elle (les tranches du moteur, qui ne dépendent pas
     des modules) dit ce que chaque profondeur pèse dans le tassement ; les couches sont recoupées là où elles comptent,
     jusqu'à ce que k tienne à ``TOLERANCE`` du calcul mesure par mesure — celui des rapports de sondage, qui tassent
     chaque mesure. Le qc d'une couche est la moyenne HARMONIQUE de ses mesures (ce sont les compressibilités qui
     s'ajoutent).
  3. ``ecart_k`` : ce qu'un tableau de couches garde d'écart, sur k, avec le calcul mesure par mesure — pour dire si un
     découpage tient ENCORE quand la fondation a changé.
  4. ``modules`` : M = a · qc. ``A_BAS`` = 1,5 est la valeur des rapports de sondage belges (formule de Terzaghi,
     C = a · qc / p_b ; Buisman, De Beer) : « a = 1,5 pour les couches de sable peu compact et les couches faibles ; 2,0
     pour les sables compacts et les couches consolidées de cohésion normale ; 2,5 pour les couches rigides et
     surconsolidées ; 0,5 à 0,7 pour l'argile organique et la tourbe ». ``A_HAUT`` = 2,25 = 1,5 / (2/3) : « le tassement
     effectif équivaut à environ 2/3 du tassement calculé ». Deux bornes, jamais une valeur seule.
  5. ``parts_tassement`` : la part de chaque couche dans le tassement calculé (ce que le résultat dit en une phrase).
  6. ``module_prudent`` : la valeur prudente de M pour un qc saisi à la main.

Mesuré (03/12/2026) par le MOTEUR, aux quatre positions, sur les lignes du tableau arrondies comme le site les écrit :
quatre sondages réels (hors dépôt) × 120 fondations (l'assise balayée tous les 10 cm de 1,5 à 4 m sous quatre tailles,
plus seize géométries de 0,5 à 30 m) — sans affinage, écart médian de k 2,3 %, maximum 13 % ; avec, médian 0,8 %,
maximum 2,0 %, pour 11 à 17 lignes par sondage (13,6 en moyenne, 12,7 sans). Sur des essais de test : une veine molle
d'une mesure juste sous une semelle de 1 m faussait k de +290 % sans affinage (elle fond dans sa couche) — 2 % avec, en
3 à 7 lignes. Une première version redécoupait le sol de part et d'autre de l'assise : un copeau de sol mou sous la
coupe, plus mince que ``h_min``, fondait alors dans sa voisine raide, et k sortait jusqu'à 88 % trop grand — d'où la
scission des couches naturelles, sans les redécouper. tests/test_sol_qc_seul.py rejoue ces contrôles sur ses essais.

Bibliothèque standard seule.
"""
import bisect
import math
import re

A_BAS = 1.5            # M bas = 1,5 · qc : rapports de sondage belges (voir l'en-tête)
A_HAUT = 2.25          # M haut = 2,25 · qc : le tassement effectif ≈ 2/3 du tassement calculé avec 1,5
A_MIN, A_MAX = 0.3, 10.0   # les bornes d'un rapport M / qc saisi
A_ORGANIQUE = (0.5, 0.7)   # argile organique, tourbe : à saisir à la main sur la couche (qc seul ne le dit pas)
H_MIN = 0.40           # épaisseur minimale d'une couche découpée (m) : deux mesures au pas de 20 cm
CONTRASTE = 1.5        # deux couches voisines diffèrent au moins de ce facteur (moyennes géométriques de qc)
QC_NUL = 0.05          # MPa : en tête d'essai, une pointe plus faible est le fond du préforage, pas une mesure
QC_TRES_MOU = 0.5      # MPa : en dessous, la couche peut être organique (tourbe) — le rapport prend alors a = 0,5 à 0,7
TOLERANCE_COTE = 0.03  # m : profondeur + cote = constante, à l'arrondi du centimètre près
GAMMA_DEFAUT = 19.0    # kN/m³ : celui d'une couche neuve de l'écran (sans frottement, rien ne le précise)
TOLERANCE = 0.02       # l'affinage s'arrête quand k sur les couches tient à 2 % de k mesure par mesure
H_AFFINAGE = 0.10      # m : épaisseur minimale d'une couche née de l'affinage (deux tranches du moteur)
PAS_MOTEUR = 0.05      # m : sol/theorie.tassement intègre par tranches de 5 cm, le sol lu au MILIEU de chacune


# ------------------------------------------------------------------ 1. le tableau collé
def _nombre(cellule: str):
    """Le nombre d'une case, ou None. Un espace n'y sépare que des milliers (« 2 020,5 ») : « 2 2 », deux colonnes d'un tableau copié
    d'un PDF, n'est pas 22 (l'analyseur de l'écran ne le lit pas non plus)."""
    t = re.sub(r"(?<=\d)[ \xa0\u202f](?=\d{3}(?!\d))", "", re.sub(r"^([-+]) +", r"\1", str(cellule).strip()))
    if not t:
        return None
    t = t.replace(",", ".")
    if not re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", t):
        return None
    return float(t)


def _lignes_numeriques(texte: str):
    """(séparateur, lignes de cellules) pour le séparateur qui donne le plus de lignes d'au moins trois nombres ; None si
    aucun n'en donne cinq. La virgule n'est jamais un séparateur ici (c'est la décimale d'un tableau belge)."""
    lignes = [l for l in str(texte).splitlines() if l.strip()]
    meilleur = None
    for sep in ("\t", ";", "|"):
        rangs = []
        for l in lignes:
            vals = [_nombre(c) for c in l.split(sep)]
            if sum(v is not None for v in vals) >= 3:
                rangs.append(vals)
        if len(rangs) >= 5 and (meilleur is None or len(rangs) > len(meilleur[1])):
            meilleur = (sep, rangs)
    return meilleur


def preparer_colle(texte: str) -> dict:
    """Le tableau collé AVANT sa lecture par l'analyseur de l'écran. Si une colonne est une COTE (profondeur + cote =
    constante sur toutes les lignes, la profondeur croissante en première colonne), elle est retirée : ``texte`` devient
    « profondeur ; qc », ``surface`` la cote du terrain au droit du sondage, ``reconnu`` True ; ``cote`` et ``qc`` : les
    rangs de ces deux colonnes, que sol/lecture.py confronte aux titres et aux unités. Sinon le texte est rendu tel quel
    (``reconnu`` False) : rien ne change pour les tableaux que l'écran lisait déjà."""
    intact = {"texte": texte, "reconnu": False, "surface": None, "n": 0}
    trouve = _lignes_numeriques(texte)
    if trouve is None:
        return intact
    _, rangs = trouve
    largeur = min(len(r) for r in rangs)
    if largeur < 3 or any(r[0] is None for r in rangs):
        return intact
    z = [abs(r[0]) for r in rangs]
    if any(b <= a for a, b in zip(z, z[1:])):
        return intact
    cote = None
    for j in range(1, largeur):
        col = [r[j] for r in rangs]
        if any(v is None for v in col):
            continue
        sommes = sorted(a + b for a, b in zip(z, col))
        if sommes[-1] - sommes[0] <= 2 * TOLERANCE_COTE:
            cote = (j, sommes[len(sommes) // 2])
            break
    if cote is None:
        return intact
    j_cote, surface = cote
    j_qc = next((j for j in range(1, largeur) if j != j_cote and all(r[j] is not None for r in rangs)), None)
    if j_qc is None:
        return intact
    propre = "\n".join(f"{a:.3f};{r[j_qc]:.4f}" for a, r in zip(z, rangs))
    return {"texte": propre, "reconnu": True, "surface": round(surface, 2), "n": len(rangs), "cote": j_cote, "qc": j_qc}


# ------------------------------------------------------------------ 2. le découpage sur qc seul
def cellules(points) -> list:
    """[(haut, bas, qc)] : une cellule par mesure, bornée aux mi-distances de ses voisines. Les mesures de TÊTE sous
    ``QC_NUL`` sont le fond du préforage : la profondeur au-dessus de la première vraie mesure reste SANS mesure, donc
    sans module — le moteur refuse alors de calculer si l'assise est au-dessus. Une mesure nulle ou négative AILLEURS est
    écartée (une pointe ne lit pas zéro dans un sol) : ses deux voisines couvrent sa profondeur.
    Un essai plus FIN que le moteur (un pas sous 5 cm : un cône électrique) est d'abord ramené à des cellules de 10 cm,
    à leur pointe harmonique : le moteur lit le sol au milieu de tranches de 5 cm, il n'en verrait qu'une mesure sur
    deux ou trois, au hasard de leur alignement."""
    pts = sorted((float(p[0]), float(p[1])) for p in points)
    while pts and pts[0][1] < QC_NUL:
        pts.pop(0)
    pts = [(z, q) for z, q in pts if q > 0]
    if len(pts) < 2:
        return []
    out = []
    for i, (z, q) in enumerate(pts):
        haut = (pts[i - 1][0] + z) / 2.0 if i else max(0.0, z - (pts[1][0] - z) / 2.0)
        bas = (z + pts[i + 1][0]) / 2.0 if i < len(pts) - 1 else z + (z - pts[i - 1][0]) / 2.0
        if bas > haut:
            out.append((haut, bas, q))
    if len(out) >= 2 and sorted(b - h for h, b, _ in out)[len(out) // 2] < PAS_MOTEUR - 1e-9:
        groupes, g = [], []
        for c in out:
            g.append(c)
            if g[-1][1] - g[0][0] >= 2.0 * PAS_MOTEUR - 1e-9:
                groupes.append(g)
                g = []
        if g and groupes:
            groupes[-1] += g
        elif g:
            groupes.append(g)
        out = [(g[0][0], g[-1][1], (g[-1][1] - g[0][0]) / sum((b - h) / q for h, b, q in g)) for g in groupes]
    return out


def _cumuls(cs):
    """Les sommes cumulées (épaisseur, épaisseur·ln qc, épaisseur·ln² qc) : la variance d'un tronçon en une soustraction —
    un essai au pas de 2 cm porte un millier de mesures, et le calcul tourne aussi dans le navigateur d'un téléphone."""
    W, S1, S2 = [0.0], [0.0], [0.0]
    for h, b, q in cs:
        w, y = b - h, math.log(q)
        W.append(W[-1] + w)
        S1.append(S1[-1] + w * y)
        S2.append(S2[-1] + w * y * y)
    return W, S1, S2


def _couper(i0, i1, cum, h_min, contraste):
    """Les limites [(début, fin)] des couches du tronçon de cellules [i0, i1[ : la coupe qui réduit le plus la variance de
    ln qc est gardée si ses deux parties font au moins ``h_min`` et diffèrent d'un facteur ``contraste`` ; puis chaque
    partie est recoupée de même."""
    W, S1, S2 = cum

    def stats(a, b):
        w = W[b] - W[a]
        mu = (S1[b] - S1[a]) / w
        return w, mu, (S2[b] - S2[a]) - w * mu * mu

    if i1 - i0 < 2:
        return [(i0, i1)]
    sse0 = stats(i0, i1)[2]
    seuil = math.log(contraste)
    meilleur = None
    for i in range(i0 + 1, i1):
        wa, ma, sa = stats(i0, i)
        wb, mb, sb = stats(i, i1)
        if wa < h_min - 1e-9 or wb < h_min - 1e-9 or abs(ma - mb) < seuil - 1e-12:
            continue
        gain = sse0 - sa - sb
        if meilleur is None or gain > meilleur[0] + 1e-12:
            meilleur = (gain, i)
    if meilleur is None:
        return [(i0, i1)]
    i = meilleur[1]
    return _couper(i0, i, cum, h_min, contraste) + _couper(i, i1, cum, h_min, contraste)


def imposer(cs: list, coupes) -> list:
    """Les indices des cellules où une couche DOIT commencer, pour les profondeurs imposées ``coupes``. La cellule qui
    contient une de ces profondeurs est scindée EN PLACE (ses deux parts gardent ce qu'elle porte après ses deux
    profondeurs : son qc ici, les indices de ses mesures pour un essai à frottement — sol/frottement.py) ; à moins d'une demi-tranche du
    moteur (2,5 cm) d'une limite de cellule, c'est cette limite qui VIENT sur la profondeur imposée — le moteur lit le sol
    au milieu de tranches de 5 cm : il ne voit pas un copeau plus mince, mais une moyenne par épaisseur, elle, le compte.
    Une profondeur hors des mesures n'impose rien."""
    forces, demi = [], PAS_MOTEUR / 2.0
    for zc in sorted({float(z) for z in coupes}):
        if not cs[0][0] + 1e-9 < zc < cs[-1][1] - 1e-9:
            continue
        i = next(i for i, c in enumerate(cs) if c[0] <= zc < c[1])
        h, b, *q = cs[i]
        if zc - h < demi:                      # contre le haut de la cellule : sa limite haute vient sur la coupe
            cs[i] = (zc, b, *q)
            if i:
                cs[i - 1] = (cs[i - 1][0], zc, *cs[i - 1][2:])
                forces.append(i)
        elif b - zc < demi:                    # contre son bas : la limite basse vient sur la coupe
            if i + 1 < len(cs):
                cs[i] = (h, zc, *q)
                cs[i + 1] = (zc, cs[i + 1][1], *cs[i + 1][2:])
                forces.append(i + 1)
        else:
            cs[i:i + 1] = [(h, zc, *q), (zc, b, *q)]
            forces.append(i + 1)
    return forces


def _poids_cellules(cs: list, tranches) -> list:
    """Ce que chaque cellule PÈSE dans le tassement : la somme des Δσ·dz des tranches du moteur dont le milieu y tombe
    (la règle de sol/theorie.tassement : la première couche dont la fin est à cette profondeur ou plus bas ; au-delà du
    profil, la dernière). Une tranche au-dessus de la première mesure ne pèse rien : elle n'a pas de module."""
    fins = [b for _, b, _ in cs]
    W = [0.0] * len(cs)
    for z, s in tranches:
        if z >= cs[0][0] - 1e-12:
            W[min(bisect.bisect_left(fins, z - 1e-12), len(cs) - 1)] += s
    return W


def affiner(cs: list, limites: list, poids, tolerance: float) -> list:
    """Les limites des couches, AFFINÉES pour une fondation : ``poids`` porte, par position de calcul, les tranches du
    moteur (profondeur sous le terrain naturel, Δσ·dz) — la diffusion des contraintes sous CETTE fondation, qui ne dépend
    pas des modules. Avec elles, le tassement des couches et celui du profil mesure par mesure se comparent ici, sans
    relancer le moteur : l'écart d'une couche est la covariance, sur son épaisseur, de la contrainte et de la
    compressibilité (nul si l'une des deux est uniforme). Tant que k s'écarte de plus de ``tolerance`` à une position,
    ou qu'une couche seule pèse plus que ``tolerance`` dans l'écart, la couche qui pèse le plus est recoupée là où la
    coupe sépare le mieux ses mesures. Une couche d'une seule mesure est exacte : au pire, l'affinage rend le profil
    mesure par mesure."""
    n = len(cs)
    ep = [b - h for h, b, _ in cs]
    inv = [1.0 / q for *_, q in cs]
    Pe, Pc = [0.0], [0.0]
    for e, x in zip(ep, inv):
        Pe.append(Pe[-1] + e)
        Pc.append(Pc[-1] + e * x)
    PW, PWc = [], []
    for tranches in poids:
        a, b = [0.0], [0.0]
        for w, x in zip(_poids_cellules(cs, tranches), inv):
            a.append(a[-1] + w)
            b.append(b[-1] + w * x)
        if b[-1] > 0:
            PW.append(a)
            PWc.append(b)
    if not PW:
        return limites
    P = range(len(PW))
    cum = _cumuls(cs)
    W, S1, S2 = cum

    def ecart(a, b, p):
        """Le tassement de la couche [a, b[ à sa pointe harmonique, moins celui de ses mesures, sur le tassement total."""
        return ((PW[p][b] - PW[p][a]) * (Pc[b] - Pc[a]) / (Pe[b] - Pe[a]) - (PWc[p][b] - PWc[p][a])) / PWc[p][n]

    def coupe(a, b):
        """La coupe admise de plus grand gain (variance de ln qc), ou None : chaque part fait ``H_AFFINAGE``, ou est une
        seule mesure (pas un copeau de moins d'une demi-tranche)."""
        def admis(i, j):
            return Pe[j] - Pe[i] >= H_AFFINAGE - 1e-9 or (j - i == 1 and Pe[j] - Pe[i] >= PAS_MOTEUR / 2.0 - 1e-9)

        def sse(i, j):
            w = W[j] - W[i]
            return (S2[j] - S2[i]) - (S1[j] - S1[i]) ** 2 / w

        meilleur = None
        for i in range(a + 1, b):
            if admis(a, i) and admis(i, b):
                g = -sse(a, i) - sse(i, b)
                if meilleur is None or g > meilleur[0] + 1e-12:
                    meilleur = (g, i)
        return None if meilleur is None else meilleur[1]

    limites = list(limites)
    while True:
        total = max(abs(1.0 / (1.0 + sum(ecart(a, b, p) for a, b in limites)) - 1.0) for p in P)
        pire = None
        for j, (a, b) in enumerate(limites):
            e = max(abs(ecart(a, b, p)) for p in P)
            if b - a >= 2 and e > 1e-9 and (pire is None or e > pire[0]):
                i = coupe(a, b)
                if i is not None:
                    pire = (e, j, i)
        if pire is None or (total <= tolerance and pire[0] <= tolerance):
            return limites
        _, j, i = pire
        a, b = limites[j]
        limites[j:j + 1] = [(a, i), (i, b)]


def decouper(points, h_min: float = H_MIN, contraste: float = CONTRASTE, coupes=(), poids=(), tolerance=None) -> list:
    """Les couches d'un essai sans frottement, depuis le terrain naturel, aux clés du découpage de l'écran (z0, z1, h, qc,
    M_bas, M_haut, gamma, n_points, Ic, sbt…) : ``qc`` est la moyenne HARMONIQUE des mesures de la couche, ``qc_min`` la
    plus faible. La profondeur sans mesure en tête (préforage) est une couche ``mesure`` False, sans qc ni module.

    Trois temps. Les couches NATURELLES (``h_min``, ``contraste``) : ce que l'essai montre. Puis ``coupes`` : des
    profondeurs où une limite est IMPOSÉE — l'ASSISE de la fondation ; la couche qui la contient est scindée, chaque part
    gardant la moyenne de SES mesures (une couche à cheval mêle des mesures d'au-dessus de l'assise, qui ne tassent pas,
    à celles d'en dessous). Enfin ``poids`` (voir ``affiner``) : la diffusion des contraintes sous la fondation ; les
    couches sont recoupées là où elles comptent, jusqu'à ce que k tienne à ``tolerance`` du calcul mesure par mesure.
    Sans ``poids``, pas d'affinage : mesuré sans lui, k s'écartait jusqu'à 13 % sur quatre sondages réels, et de bien
    plus au-dessus d'une veine molle mince. Les modules sont à poser par ``modules``."""
    cs = cellules(points)
    if not cs:
        return []
    out = []
    if cs[0][0] > 1e-9:
        out.append({"z0": 0.0, "z1": cs[0][0], "h": cs[0][0], "qc": None, "qc_min": None, "qc_max": None, "n_points": 0, "mesure": False})
    forces = imposer(cs, coupes)
    if out:
        out[0]["z1"] = out[0]["h"] = cs[0][0]
    limites = _couper(0, len(cs), _cumuls(cs), max(float(h_min), 0.0), max(float(contraste), 1.0))
    for f in forces:
        j = next((j for j, (a, b) in enumerate(limites) if a < f < b), None)
        if j is not None:
            limites[j:j + 1] = [(limites[j][0], f), (f, limites[j][1])]
    if poids:
        limites = affiner(cs, limites, poids, float(TOLERANCE if tolerance is None else tolerance))
    for a, b_ in limites:
        g = cs[a:b_]
        w = sum(b - h for h, b, _ in g)
        out.append({"z0": g[0][0], "z1": g[-1][1], "h": w, "qc": w / sum((b - h) / q for h, b, q in g),
                    "qc_min": min(q for *_, q in g), "qc_max": max(q for *_, q in g), "n_points": len(g), "mesure": True})
    for c in out:
        c.update({"Ic": None, "zone": None, "sbt": None, "fs": None, "M_bas": None, "M_haut": None, "gamma": GAMMA_DEFAUT, "refus": False})
    return out


def ecart_k(points, couches, poids):
    """k des ``couches`` [(épaisseur, qc), …] (depuis le terrain naturel) rapporté à k du profil mesure par mesure, moins
    un — à la position de calcul où il s'en écarte le plus (positif : les couches rendent un k trop GRAND). Les deux
    tassements se font sur les tranches du moteur de ``poids``, lues comme lui. None si l'écart ne se mesure pas : pas
    de mesure, pas de tranche, ou une couche sans pointe sous la fondation."""
    cs = cellules(points)
    if not cs or not couches:
        return None
    fins_c = [b for _, b, _ in cs]
    fins_t, z = [], 0.0
    for h, _ in couches:
        z += float(h)
        fins_t.append(z)
    pire = None
    for tranches in poids:
        wf = wt = 0.0
        for z, s in tranches:
            if z < cs[0][0] - 1e-12:
                continue
            qt = couches[min(bisect.bisect_left(fins_t, z - 1e-12), len(couches) - 1)][1]
            if not qt or qt <= 0:
                return None
            wf += s / cs[min(bisect.bisect_left(fins_c, z - 1e-12), len(cs) - 1)][2]
            wt += s / float(qt)
        if wf > 0 and wt > 0 and (pire is None or abs(wf / wt - 1.0) > abs(pire)):
            pire = wf / wt - 1.0
    return pire


# ------------------------------------------------------------------ 3. les modules
def lire_a(valeur, nom: str) -> float:
    if isinstance(valeur, bool) or not isinstance(valeur, (int, float)) or not math.isfinite(float(valeur)):
        raise ValueError(f"{nom} : nombre attendu, pas « {valeur} »")
    v = float(valeur)
    if not A_MIN <= v <= A_MAX:
        raise ValueError(f"{nom} : entre {A_MIN:g} et {A_MAX:g} (saisi : {v:g})".replace(".", ","))
    return v


def modules(couches: list, a_bas: float = A_BAS, a_haut: float = A_HAUT) -> list:
    """Les mêmes couches, avec M_bas = min(a)·qc et M_haut = max(a)·qc (None pour une couche sans mesure)."""
    lo, hi = sorted((float(a_bas), float(a_haut)))
    out = []
    for c in couches:
        d = dict(c)
        if c.get("qc"):
            d["M_bas"], d["M_haut"] = lo * c["qc"], hi * c["qc"]
        out.append(d)
    return out


def module_prudent(qc_MPa) -> float:
    """M = 1,5 · qc, ou None sans qc : la valeur prudente d'une couche dont on connaît la pointe."""
    try:
        q = float(qc_MPa)
    except (TypeError, ValueError):
        return None
    return A_BAS * q if q > 0 else None


def au_cm(z: float) -> float:
    """Une limite de couche au centimètre, le demi vers le BAS du terrain (3,125 → 3,13) : la tranche de 5 cm du moteur dont le milieu
    tombe sur la limite reste alors dans la couche de la mesure que l'essai y lit. ``round`` rendait 3,12 : la tranche passait dans la
    couche du dessous, et k sortait jusqu'à 17 % à côté sous une petite semelle."""
    return math.floor(z * 100.0 + 0.5 + 1e-9) / 100.0


def lignes_tableau(couches: list) -> list:
    """Les couches découpées, en lignes du tableau des couches d'un sondage : (h, qc, M bas, M haut), au millième, les
    épaisseurs prises entre des profondeurs ARRONDIES (leur somme est la profondeur de l'essai). Une couche sans mesure :
    qc et M nuls (« ignorée » : son module reste à saisir si l'assise est au-dessus)."""
    out = []
    for c in couches:
        h = round(au_cm(c["z1"]) - au_cm(c["z0"]), 2)
        if h <= 0:
            continue
        if c.get("qc") and c.get("M_bas"):
            out.append({"h": h, "qc": round(c["qc"], 3), "M": round(c["M_bas"], 3),
                        "M_haut": round(c["M_haut"], 3) if c.get("M_haut") and c["M_haut"] > c["M_bas"] else None})
        else:
            out.append({"h": h, "qc": 0.0, "M": 0.0, "M_haut": None})
    return out


# ------------------------------------------------------------------ 4. la part de chaque couche dans le tassement
def parts_tassement(tranches: list, epaisseurs: list) -> list:
    """[{"couche" (indice), "z0", "z1", "part"}] par part décroissante : ce que chaque couche du sondage (épaisseurs depuis le
    terrain naturel) pèse dans le tassement calculé — la somme des tassements des tranches du moteur qui y tombent. [] si
    le tassement est nul."""
    total = sum(t["dw_mm"] for t in tranches)
    if total <= 0:
        return []
    bornes, z = [], 0.0
    for j, h in enumerate(epaisseurs):
        bornes.append((j, z, z + h))
        z += h
    out = []
    for j, z0, z1 in bornes:
        dernier = j == len(bornes) - 1
        part = sum(t["dw_mm"] for t in tranches if z0 < t["z_sous_tn"] <= z1 or (dernier and t["z_sous_tn"] > z1)) / total
        if part > 0:
            out.append({"couche": j, "z0": z0, "z1": z1, "part": part})
    return sorted(out, key=lambda x: -x["part"])
