# -*- coding: utf-8 -*-
"""Fondations de grues — les DESSINS, construits sur la seule sortie de ``moteur.verifier`` : rien n'est calculé ici.

Chaque dessin est une SCÈNE : une liste de primitives (traits, polygones, cercles, textes) dans un cadre, que ``svg``
écrit pour l'écran et que la note peindra telle quelle. Deux sortes de scènes :

    plan(res)                 la VUE EN PLAN, en mm et à l'échelle : pieux, semelles, poutres, axes, pieds de la grue et
                              châssis, cotes, réactions maximales — redessinée à chaque saisie ;
    diagrammes(res, cle)      pour UNE poutre ou UNE semelle : son schéma (la poutre sur deux appuis et ses positions de
                              tolérance), puis M et V — une courbe fine par position, l'enveloppe en trait fort, les
                              extremums cotés. Hors échelle.

    vues(res)  ->  [(clé, titre, titre court, à l'échelle, scène, légende)]          (la note)
    liste(res) ->  [(clé, titre, titre court, à l'échelle, légende)] ; ``plan(res, k)`` et ``diagrammes(res, clé, feuille)``
                   redessinent chaque scène à la taille d'une feuille (l'écran : ``FEUILLE_LARGE``, ``FEUILLE_ETROITE``)
    svg(scene, ident, titre) -> str

Conventions des diagrammes : M positif (fibre inférieure tendue) dessiné VERS LE BAS, du côté de la fibre tendue ;
V positif vers le haut. Bibliothèque standard seulement.
"""
import sys
import html
import math

from acier import ecriture as EC
from rdm import placement as PL

from . import ecarts as X
from . import entree as E
from . import geometrie as G
from . import nombres as N

ENCRE, GRIS, GRIS_CLAIR, BETON, PIEU = "#0D1525", "#8B95A7", "#CBD5E1", "#EEF1F5", "#D7DEE8"
ROUGE, BLEU = "#B91C1C", "#2563EB"
COULEURS = {"A": "#2563EB", "B": "#D97706", "A.a": "#2563EB", "A.b": "#0891B2", "B.a": "#D97706", "B.b": "#9333EA"}
MOINS = "−"


def _fr(x: float, nd: int = 1) -> str:
    """Un nombre du dessin : virgule décimale, les milliers à l'espace fine (« 1 057,8 kN », comme les tableaux — lot DH,
    étape 4, reliquat 16), vrai signe moins, jamais « −0 » (l'écrivain du moteur, ``acier.ecriture.saisie``)."""
    return EC.saisie(x, nd, nd)


class Scene:
    """Une scène : un cadre (x, y, largeur, hauteur) et des primitives, dans l'ordre où elles se peignent."""

    def __init__(self, halo: bool = False):
        self.items = []
        self.cadre = (0.0, 0.0, 100.0, 100.0)
        self.halo = halo                                        # (l'écran : un texte détouré de blanc, lisible sur un trait)

    def ligne(self, x1, y1, x2, y2, trait=ENCRE, ep=1.0, tirets=None):
        self.items.append(("ligne", x1, y1, x2, y2, trait, ep, tirets))

    def poly(self, pts, trait=ENCRE, ep=1.0, rempli=None, ferme=True, tirets=None, opacite=None):
        self.items.append(("poly", [tuple(p) for p in pts], trait, ep, rempli, ferme, tirets, opacite))

    def cercle(self, x, y, r, trait=ENCRE, ep=1.0, rempli=None):
        self.items.append(("cercle", x, y, r, trait, ep, rempli))

    def texte(self, x, y, s, taille, ancre="middle", couleur=ENCRE, gras=False, angle=0.0):
        self.items.append(("texte", x, y, str(s), taille, ancre, couleur, gras, angle))


def svg(scene: Scene, ident: str, titre: str) -> str:
    """La scène en SVG autonome (aucune feuille de style, aucune ressource) ; tout texte est échappé."""
    x, y, w, h = scene.cadre
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x:.1f} {y:.1f} {w:.1f} {h:.1f}" role="img" '
           f'aria-label="{html.escape(titre, quote=True)}" id="{html.escape(ident, quote=True)}" '
           f'font-family="Inter,system-ui,sans-serif">']
    for it in scene.items:
        k = it[0]
        if k == "ligne":
            _, x1, y1, x2, y2, trait, ep, tirets = it
            d = f' stroke-dasharray="{tirets}"' if tirets else ""
            out.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{trait}" stroke-width="{ep:.2f}"{d}/>')
        elif k == "poly":
            _, pts, trait, ep, rempli, ferme, tirets, opacite = it
            d = f' stroke-dasharray="{tirets}"' if tirets else ""
            o = f' fill-opacity="{opacite}"' if opacite is not None else ""
            p = " ".join(f"{a:.2f},{b:.2f}" for a, b in pts)
            out.append(f'<{"polygon" if ferme else "polyline"} points="{p}" fill="{rempli or "none"}"{o} stroke="{trait or "none"}" '
                       f'stroke-width="{ep:.2f}" stroke-linejoin="round"{d}/>')
        elif k == "cercle":
            _, cx, cy, r, trait, ep, rempli = it
            out.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{rempli or "none"}" stroke="{trait}" stroke-width="{ep:.2f}"/>')
        else:
            _, tx, ty, s, taille, ancre, couleur, gras, angle = it
            r = f' transform="rotate({angle:.1f} {tx:.2f} {ty:.2f})"' if angle else ""
            g = ' font-weight="650"' if gras else ""
            g += f' stroke="#FFFFFF" stroke-width="{taille * 0.28:.2f}" stroke-linejoin="round" paint-order="stroke"' if scene.halo else ""
            out.append(f'<text x="{tx:.2f}" y="{ty:.2f}" font-size="{taille:.2f}" text-anchor="{ancre}" fill="{couleur}"{g}{r}>'
                       f'{html.escape(s)}</text>')
    out.append("</svg>")
    return "".join(out)


# ================================================================== la vue en plan (mm, à l'échelle)
def _cote(sc: Scene, a, b, texte, fs, ep):
    """Une cote : le trait, ses deux arrêts à 45°, le texte au-dessus du milieu (ou à gauche d'une cote verticale)."""
    (x1, y1), (x2, y2) = a, b
    sc.ligne(x1, y1, x2, y2, GRIS, ep)
    t = fs * 0.35
    for (x, y) in (a, b):
        sc.ligne(x - t, y + t, x + t, y - t, ENCRE, ep * 1.4)
    if abs(y2 - y1) < 1e-6 * (abs(x2 - x1) + 1):
        sc.texte((x1 + x2) / 2, y1 - fs * 0.45, texte, fs, "middle", ENCRE)
    elif abs(x2 - x1) < 1e-6 * (abs(y2 - y1) + 1):
        sc.texte(x1 - fs * 0.45, (y1 + y2) / 2, texte, fs, "middle", ENCRE, angle=-90.0)
    else:                                                       # une cote oblique : le texte le long du trait
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if ang > 90 or ang < -90:
            ang += 180
        sc.texte((x1 + x2) / 2 + fs * 0.45 * math.sin(math.radians(ang)), (y1 + y2) / 2 - fs * 0.45 * math.cos(math.radians(ang)),
                 texte, fs, "middle", ENCRE, angle=ang)


def plan(res: dict, k: float = 1.0, ecran: bool = False) -> Scene:
    """La vue en plan : la géométrie de ``geometrie.plan`` (cm) dessinée en mm, y vers le haut ; ``k`` : l'agrandissement des
    textes ; ``ecran`` : la feuille de l'écran — les textes détourés, le nom d'une semelle dit dans les lignes du bas quand
    ses pieux et ses bords lui prendraient sa place (deux semelles l'une contre l'autre)."""
    f, v = res["fondation"], res["valeurs"]
    g = G.plan(f)
    K = 10.0                                                    # cm → mm

    def P(x, y):
        return (x * K, -y * K)

    x0, y0, x1, y1 = g["etendue"]
    larg = max(x1 - x0, y1 - y0) * K
    fs, ep = k * larg / 52, larg / 900
    sc = Scene(halo=ecran)
    for p in g["pieces"]:                                       # les semelles sous les poutres : dessinées d'abord
        if p["cle"] in ("semelle", "primaire"):
            sc.poly([P(*q) for q in p["contour"]], ENCRE, ep * 1.6, BETON)
    for p in g["pieces"]:
        if p["cle"] not in ("semelle", "primaire"):
            sc.poly([P(*q) for q in p["contour"]], ENCRE, ep * 1.6, "#F7F8FA")
    for p in g["pieces"]:
        (ax, ay), (bx, by) = p["axe"]
        sc.ligne(*P(ax, ay), *P(bx, by), GRIS, ep, f"{fs * 1.2:.0f} {fs * 0.4:.0f} {fs * 0.2:.0f} {fs * 0.4:.0f}")
    if g["paroi"]:
        w = g["paroi"]
        y, pas = w["y0"], 0.8 * w["D"]
        while y <= w["y1"] + 1e-9:
            sc.cercle(*P(w["x"], y), w["D"] / 2 * K, ENCRE, ep, PIEU)
            y += pas
        # (le long de la paroi, à sa droite, dans la marge du cadre : écrite à l'horizontale, elle en sortait et se lisait coupée)
        sc.texte(P(w["x"], 0)[0] + w["D"] / 2 * K + fs * 1.2, P(0, 0)[1], "paroi de pieux sécants", fs, "middle", ENCRE, angle=-90.0)
    for p in g["pieux"]:
        cx, cy = P(p["x"], p["y"])
        r = p["D"] / 2 * K
        sc.cercle(cx, cy, r, ENCRE, ep * 1.4, PIEU)
        sc.ligne(cx - r * 1.25, cy, cx + r * 1.25, cy, GRIS, ep)
        sc.ligne(cx, cy - r * 1.25, cx, cy + r * 1.25, GRIS, ep)
    h = g["chassis"] / 2
    sc.poly([P(-h, -h), P(h, -h), P(h, h), P(-h, h)], BLEU, ep * 1.2, None, True, f"{fs * 0.6:.0f} {fs * 0.4:.0f}")
    sc.texte(0, 0, "châssis de la grue", fs, "middle", BLEU)
    c = g["cote_pied"] / 2
    for p in g["pieds"]:
        sc.poly([P(p["x"] - c, p["y"] - c), P(p["x"] + c, p["y"] - c), P(p["x"] + c, p["y"] + c), P(p["x"] - c, p["y"] + c)],
                ROUGE, ep * 1.8, "#FEE2E2")
        cx, cy = P(p["x"], p["y"])
        sc.texte(cx, cy + fs * 0.36, p["nom"], fs, "middle", ROUGE, True)
    for k in g["cotes"]:
        _cote(sc, P(*k["a"]), P(*k["b"]), k["texte"], fs, ep)
    # les noms des pièces et les réactions maximales
    lignes = []
    if f["type"] == E.SEMELLES8:
        su, sm = f["support"], f["semelle"]
        xa = -h - f["dist_a"]
        sc.texte(0, P(0, h)[1] - su["b"] / 2 * K - fs * 0.5, f"poutre support {EC.saisie(su['b'])} × {EC.saisie(su['h'])}", fs, "middle", ENCRE, True)
        nom_semelle = f"semelle {EC.saisie(sm['L'])} × {EC.saisie(sm['b'])} × {EC.saisie(sm['h'])}"
        entre = (2 * h - sm["L"]) * K                           # (le vide entre les deux semelles d'un côté)
        en_bas = ecran and entre < len(nom_semelle) * fs * 0.58
        if not en_bas:
            sc.texte(P(xa, 0)[0], P(0, 0)[1], nom_semelle, fs, "middle", ENCRE, True, angle=-90.0)
        lignes = [f"{X.RA_MAX} = {_fr(v['support.dim.RA_max'], 0)} kN sur une semelle · {X.RB_MAX} = {_fr(v['support.dim.RB_max'], 0)} kN du côté b",
                  f"pieu Ø{EC.saisie(f['pieux']['D'])} : {_fr(v['pieux.sollicitation_T'])} T pour {EC.saisie(f['pieux']['capacite'])} T · "
                  f"tolérances e = {EC.saisie(f['e_support'])} cm (poutre), {EC.saisie(f['e_semelle'])} cm (semelle)"]
        lignes = ([nom_semelle] if en_bas else []) + lignes
    elif f["type"] == E.CADRE4:
        po = f["poutre"]
        sc.texte(0, P(0, h)[1] - po["b"] / 2 * K - fs * 0.5, f"poutre {EC.saisie(po['b'])} × {EC.saisie(po['h'])}", fs, "middle", ENCRE, True)
        lignes = [f"charge sur un pieu Ø{EC.saisie(f['pieux']['D'])} : {_fr(v['pieux.charge'], 0)} kN pour {EC.saisie(f['pieux']['capacite'])} kN · "
                  f"tolérance e = {EC.saisie(f['e'])} cm"]
    else:
        se, pr = f["secondaire"], f["primaire"]
        sc.texte(0, P(0, h)[1] + se["b"] / 2 * K + fs * 1.2, f"poutre secondaire {EC.saisie(se['b'])} × {EC.saisie(se['h'])}", fs, "middle", ENCRE, True)
        sc.texte(0, P(0, -h)[1] - se["b"] / 2 * K - fs * 0.5, f"poutres primaires {EC.saisie(pr['b'])} × {EC.saisie(pr['h'])}, L = {EC.saisie(pr['L'])}, à 45°",
                 fs, "middle", ENCRE, True)
        lignes = [f"réaction maximale d'un pieu Ø{EC.saisie(f['pieux']['D'])} : {_fr(v['primaire.dim.R_max'], 0)} kN · "
                  f"tolérances e = {EC.saisie(f['e_secondaire'])} cm (secondaire), {EC.saisie(f['e_primaire'])} cm (primaire)"]
    marge = fs * 2.2
    bas = -y0 * K + marge
    par_ligne = int((x1 - x0) * K / (fs * 0.9 * 0.5))           # caractères qui tiennent dans la largeur du plan
    textes = []
    for i, s in enumerate(lignes):
        mots, courant = s.split(" "), ""
        for mot in mots:
            if courant and len(courant) + 1 + len(mot) > par_ligne:
                textes.append((courant, i < len(lignes)))
                courant = mot
            else:
                courant = (courant + " " + mot).strip()
        textes.append((courant, i < len(lignes)))
    for i, (s, fort) in enumerate(textes):
        sc.texte(x0 * K, bas + i * fs * 1.5, s, fs * 0.9, "start", ENCRE if fort else GRIS)
    n = len(textes)
    sc.cadre = (x0 * K - marge, -y1 * K - marge, (x1 - x0) * K + 2 * marge, (y1 - y0) * K + 2 * marge + n * fs * 1.5)
    return sc


# ================================================================== les diagrammes d'un élément (hors échelle)
LARGEUR, MG, MD = 660.0, 62.0, 26.0
RANGEE, H_M, H_V, ECART = 27.0, 160.0, 124.0, 42.0
FS = 13.0


class Feuille:
    """La feuille des diagrammes : sa largeur, le corps du texte, et la hauteur qu'elle vise (None : celle qu'il faut) — les
    deux diagrammes se tassent alors, le schéma et la légende gardent la leur. ``FEUILLE_NOTE`` : celle de la note, les
    constantes ci-dessus ; les trois autres : celles de l'écran (étape 5, E2b : le plus petit texte, FS − 1,5, y fait 9 px)."""

    def __init__(self, largeur: float, fs: float, hauteur: float = None):
        self.largeur, self.fs, self.hauteur = largeur, fs, hauteur


FEUILLE_NOTE = Feuille(LARGEUR, FS)
FEUILLE_LARGE = Feuille(LARGEUR, 13.5)
FEUILLE_DEBOUT = Feuille(LARGEUR, 14.0, 546.0)                   # (la tablette tenue debout : large et basse)
FEUILLE_ETROITE = Feuille(440.0, 13.0)


def _releve_repli(lignes: list, n: int) -> None:
    """Le relevé des gardes des notes (``ndc_pdf.releve_textes``, éteint hors des gardes) : la légende repliée. Le
    module n'est pas importé d'ici (le moteur ne charge pas le paquet de la note) : s'il n'est pas chargé, rien n'est
    allumé."""
    rt = sys.modules.get("ndc_pdf.releve_textes")
    if rt is not None and rt.ACTIF is not None and len(lignes) > 1:
        rt.ACTIF.repli("legende", lignes, None, None, n)


def _couper(texte: str, n: int) -> list:
    """Le texte coupé aux espaces en lignes de ``n`` caractères au plus."""
    lignes, courant = [], ""
    for mot in texte.split(" "):
        if courant and len(courant) + 1 + len(mot) > n:
            lignes.append(courant)
            courant = mot
        else:
            courant = (courant + " " + mot).strip()
    return lignes + [courant] if courant else lignes


def _series(p: dict):
    """Les séries à tracer pour une position : l'enveloppe de ses colonnes (poutre support), sinon sa courbe."""
    if "enveloppe" in p:
        en = p["enveloppe"]
        return en["x"], [en["M_max"]], [en["V_max"], en["V_min"]]
    c = p["courbe"]
    return c["x"], [c["M"]], [c["V"]]


def _pas_abscisses(etendue: float) -> float:
    """Le pas des graduations de l'axe des abscisses (m) : 0,5 m, 1 m ou 2 m selon la longueur."""
    return 0.5 if etendue <= 3.2 else 1.0 if etendue <= 9.0 else 2.0


def diagrammes(res: dict, cle: str, feuille: Feuille = FEUILLE_NOTE) -> Scene:
    """Le schéma et les diagrammes M et V d'un élément de ``res["elements"]``.

    Le schéma : UNE RANGÉE PAR POSITION de tolérance — la poutre, ses deux appuis là où cette position les met, ses
    charges ; un trait fin vertical marque la position NOMINALE des appuis, pour que le décalage se voie. Les
    diagrammes : une courbe fine par position, l'ENVELOPPE en trait fort (le plus grand moment positif et le plus grand
    moment négatif à chaque abscisse), ses extremums cotés ; un tireté repère les valeurs que le classeur retient. ``feuille`` :
    celle de la note par défaut ; l'écran passe les siennes."""
    LARGEUR, FS = feuille.largeur, feuille.fs
    el = next(e for e in res["elements"] if e["cle"] == cle)
    # (le tireté repère ce que le CLASSEUR retient, au pas de ses tableaux — « classeur » ; le module publie le maximum
    #  exact de la poutre support, décision du bureau du 16/12/2026 : c'est l'extremum coté de l'enveloppe)
    pos, env, dim = el["positions"], el["enveloppe"], el.get("classeur") or el.get("dimensionnant", {})
    xmin, xmax = min(p["x0"] for p in pos), max(p["x1"] for p in pos)
    kx = (LARGEUR - MG - MD) / (xmax - xmin)
    par_ligne = int((LARGEUR - MG - 40) / ((FS - 1.5) * 0.5))
    legendes = []                                               # la légende : une entrée par position, puis l'enveloppe
    for p in pos:
        lignes = _couper(f"{p['titre']} — {p['texte']}", par_ligne)
        if p.get("colonne"):                                    # la colonne du classeur qui gouverne : si elle tient sur la ligne
            suite = "gouverne : " + p["colonne"].strip("()")
            if len(lignes[-1]) + 3 + len(suite) <= par_ligne:
                lignes[-1] += " · " + suite
        legendes.append(lignes)
    pas_l = 1.35 * (FS - 1.5) if feuille.hauteur else 15.5
    h_m, h_v = H_M, H_V
    if feuille.hauteur:                                         # ce que le schéma, l'axe et la légende laissent aux deux diagrammes
        reste = (feuille.hauteur - (40.0 + (len(pos) - 1) * RANGEE + 25 + 32) - ECART - 10 - 40
                 - sum(len(li) * pas_l + 2.5 for li in legendes) - 12)
        h_m = min(H_M, max(96.0, reste * H_M / (H_M + H_V)))
        h_v = min(H_V, max(76.0, reste * H_V / (H_M + H_V)))

    def X(x):
        return MG + (x - xmin) * kx

    sc = Scene()
    # --- le schéma : une rangée par position (le nom de la pièce et sa tolérance sont dans l'en-tête de la vue)
    y1 = 40.0
    y_fin = y1 + (len(pos) - 1) * RANGEE
    na, nb = el["repere"]["appuis_nominaux"]
    for xn in (na, nb):                                         # la position nominale des appuis
        sc.ligne(X(xn), y1 - 8, X(xn), y_fin + 15, GRIS, 0.8, "3 3")
    noms = [ch["nom"] for ch in pos[0]["charges"]]
    nominaux = el["repere"].get("pieds_nominaux") or [ch["x"] for ch in pos[0]["charges"]]
    for k, xn in enumerate(nominaux):
        sc.texte(X(xn), y1 - 26, noms[k] if k < len(noms) else "", FS - 1.5, "middle", ENCRE)
    for i, p in enumerate(pos):
        coul, y = COULEURS.get(p["cle"], ENCRE), y1 + i * RANGEE
        sc.texte(MG - 12, y + 4, p["titre"].replace("CAS ", ""), FS - 1, "end", coul, True)
        sc.ligne(X(p["x0"]), y, X(p["x1"]), y, ENCRE, 2.4)
        for xa in p["appuis"]:
            sc.poly([(X(xa), y + 1.6), (X(xa) - 5.5, y + 11), (X(xa) + 5.5, y + 11)], coul, 1.0, coul, True, None, 0.85)
        for ch in p["charges"]:
            x = X(ch["x"])
            if ch.get("c"):                                     # la charge arrive par une platine de largeur c
                d = ch["c"] * kx / 2
                sc.poly([(x - d, y - 5), (x + d, y - 5), (x + d, y - 1.4), (x - d, y - 1.4)], coul, 0.8, coul, True, None, 0.35)
            sc.ligne(x, y - 19, x, y - 3, coul, 1.6)
            sc.poly([(x, y - 1.6), (x - 3.4, y - 9), (x + 3.4, y - 9)], coul, 0.5, coul)
    y_app = y_fin + 25
    sc.texte(X(na), y_app, "appui A", FS - 1.5, "middle", GRIS)
    sc.texte(X(nb), y_app, "appui B", FS - 1.5, "middle", GRIS)

    pas = _pas_abscisses(xmax - xmin)
    graduations = [k * pas for k in range(math.ceil(xmin / pas - 1e-9), math.floor(xmax / pas + 1e-9) + 1)]

    def diagramme(y_haut, hauteur, titre, unite, series_par_pos, env_haut, env_bas, positif_bas, reperes):
        haut = [max(v, 0.0) for v in env_haut]                  # l'enveloppe se lit par rapport à l'axe
        bas = [min(v, 0.0) for v in env_bas]
        vmax, vmin = max(haut), min(bas)
        etendue = (vmax - vmin) or 1.0
        if vmin > -0.005 * etendue:
            bas = None
        ky = (hauteur - 34) / etendue
        y_zero = y_haut + 17 + ((vmax if not positif_bas else -vmin) * ky)

        def Y(v):
            return y_zero + (v * ky if positif_bas else -v * ky)

        sc.texte(4, y_haut - 7, titre, FS, "start", ENCRE, True)
        for g in graduations:                                   # le quadrillage des abscisses, très léger
            sc.ligne(X(g), y_haut + 6, X(g), y_haut + hauteur - 6, GRIS_CLAIR, 0.6)
        enveloppes = [haut] + ([bas] if bas is not None else [])
        for serie in enveloppes:                                # une aire légère entre l'enveloppe et l'axe
            pts = [(X(env["x"][0]), y_zero)] + [(X(x), Y(v)) for x, v in zip(env["x"], serie)] + [(X(env["x"][-1]), y_zero)]
            sc.poly(pts, None, 0.0, ENCRE, True, None, 0.06)
        sc.ligne(X(xmin), y_zero, X(xmax), y_zero, ENCRE, 1.0)
        for p, (xs, series) in zip(pos, series_par_pos):
            for serie in series:
                sc.poly([(X(x), Y(v)) for x, v in zip(xs, serie)], COULEURS.get(p["cle"], GRIS), 1.3, None, False)
        for serie in enveloppes:
            sc.poly([(X(x), Y(v)) for x, v in zip(env["x"], serie)], ENCRE, 2.4, None, False)
        extremes, pris = [], []
        for serie, plus_grand in zip(enveloppes, (True, False)):
            i = (max if plus_grand else min)(range(len(serie)), key=lambda k: serie[k])
            if abs(serie[i]) >= 0.02 * etendue:                 # un extremum négligeable ne se cote pas (il reste tracé)
                extremes.append((serie[i], env["x"][i]))
        for val, x in extremes:
            sc.cercle(X(x), Y(val), 3.2, ENCRE, 1.0, "#FFFFFF")
            dessous = (val > 0) == positif_bas
            ancre = "start" if X(x) < LARGEUR * 0.5 else "end"
            texte = f"{_fr(val)} {unite} à x = {N.metres(x)} m"         # l'abscisse par la règle des mètres (K4.3)
            larg, xt, yt = len(texte) * FS * 0.56, X(x) + (7 if ancre == "start" else -7), Y(val) + (FS + 4 if dessous else -7)
            pris.append((xt if ancre == "start" else xt - larg, xt + larg if ancre == "start" else xt, yt))
            sc.texte(xt, yt, texte, FS, ancre, ENCRE, True)
        place = None
        if feuille is not FEUILLE_NOTE:                         # l'écran : la règle de place libre — ni le titre, ni un extremum coté, ni l'enveloppe
            place = PL.Placeur(lambda t, taille, gras: len(t) * taille * (0.6 if gras else 0.57))
            place.placer(titre, FS, [(4, y_haut - 7, "start")], gras=True)
            for a, b, y in pris:
                place.occuper(PL.Boite(a, y - 0.85 * FS, b, y + 0.25 * FS), FS)
            for serie in enveloppes:
                pts = [(X(x), Y(v)) for x, v in zip(env["x"], serie)]
                for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
                    place.occuper(PL.Boite(min(xa, xb), min(ya, yb) - 1.2, max(xa, xb), max(ya, yb) + 1.2))
        for nom, val, ecrit in reperes:                         # ce que le classeur retient : un tireté, du côté libre
            if val is None or abs(val) < 0.02 * etendue or not vmin - 0.15 * etendue <= val <= vmax + 0.15 * etendue:
                continue
            texte = f"classeur : {nom} = {_fr(ecrit)}"
            larg, yt = len(texte) * (FS - 1.5) * 0.56, Y(val) + (FS + 1 if (val > 0) == positif_bas else -5)

            def libre(x0, x1):
                return all(x1 < a - 6 or x0 > b + 6 or abs(yt - y) > FS + 1 for a, b, y in pris)

            a_droite = libre(X(xmax) - 4 - larg, X(xmax) - 4) or not libre(X(xmin) + 4, X(xmin) + 4 + larg)
            sc.ligne(X(xmin), Y(val), X(xmax), Y(val), GRIS, 0.9, "5 4")
            if place:                                           # (l'extremum tient la ligne au téléphone : l'autre côté du tireté, ou une ligne plus loin)
                sens = 1 if yt > Y(val) else -1
                lignes = (yt, Y(val) + (FS + 1 if sens < 0 else -5), yt + sens * (FS + 3), yt + sens * 1.4 * (FS + 3))
                q = place.placer(texte, FS - 1.5, [(X(xmax) - 4, y, "end") if d else (X(xmin) + 4, y, "start") for y in lignes for d in (a_droite, not a_droite)])
                x_, y_, ancre = (q.x, q.y, q.ancre) if q else (X(xmax) - 4, lignes[-1], "end")
                sc.texte(x_, y_, texte, FS - 1.5, ancre, GRIS)
                continue
            sc.texte(X(xmax) - 4 if a_droite else X(xmin) + 4, yt, texte, FS - 1.5, "end" if a_droite else "start", GRIS)

    ym = y_app + 32
    donnees = [_series(p) for p in pos]
    diagramme(ym, h_m, "M (kN·m) — tracé du côté de la fibre tendue", "kN·m", [(xs, m) for xs, m, _ in donnees],
              env["M_max"], env["M_min"], True,
              [("M max", dim.get("M_max"), dim.get("M_max")), ("M min", dim.get("M_min"), dim.get("M_min"))])
    yv = ym + h_m + ECART
    # le classeur donne V max en GRANDEUR : le tireté va du côté où l'enveloppe est la plus forte (en haut quand les
    # deux côtés se valent — une poutre symétrique), et son étiquette porte la valeur du classeur, sans signe
    v_dim = v_trace = dim.get("V_max")
    if v_dim is not None and -min(env["V_min"]) > max(env["V_max"]) * (1 + 1e-9):
        v_trace = -v_dim
    diagramme(yv, h_v, "V (kN)", "kN", [(xs, v) for xs, _, v in donnees], env["V_max"], env["V_min"], False,
              [("V max", v_trace, v_dim)])
    # --- l'axe des abscisses
    ya = yv + h_v + 10
    sc.ligne(X(xmin), ya, X(xmax), ya, GRIS, 0.8)
    titre_axe = "x (m)"
    bord_titre = LARGEUR - 2 - len(titre_axe) * (FS - 1.5) * 0.56
    for g in graduations:
        sc.ligne(X(g), ya, X(g), ya + 4, GRIS, 0.8)
        nombre = _fr(g, 1 if pas < 1 else 0)
        if X(g) + len(nombre) * (FS - 1.5) * 0.28 + 5 < bord_titre:   # sinon l'étiquette toucherait le titre de l'axe
            sc.texte(X(g), ya + 4 + FS - 1.5, nombre, FS - 1.5, "middle", GRIS)
    sc.texte(LARGEUR - 2, ya + 4 + FS - 1.5, titre_axe, FS - 1.5, "end", GRIS)
    # --- la légende
    y = ya + 40
    for p, lignes in zip(pos, legendes):
        sc.ligne(MG - 30, y - 4, MG - 6, y - 4, COULEURS.get(p["cle"], GRIS), 2.0)
        _releve_repli(lignes, par_ligne)
        for ligne in lignes:
            sc.texte(MG, y, ligne, FS - 1.5, "start", ENCRE)
            y += pas_l
        y += 2.5
    sc.ligne(MG - 30, y - 4, MG - 6, y - 4, ENCRE, 2.6)
    sc.texte(MG, y, "enveloppe de toutes les positions" + (" et de tous les cas de la grue" if "enveloppe" in pos[0] else ""),
             FS - 1.5, "start", ENCRE, True)
    sc.cadre = (0.0, 0.0, LARGEUR, y + 12)
    return sc


LEGENDE_MV = ("Une rangée et une courbe par position de tolérance ; l'enveloppe en trait fort ; en tireté, les valeurs que le classeur "
              "retient. M est tracé du côté de la fibre tendue (positif vers le bas)")


def origine_abscisses(el: dict) -> str:
    """D'où les abscisses d'un élément sont comptées : de l'appui A à sa place prévue (x = 0) ; du milieu de la pièce
    quand ses deux pieux sont en ± s/2 (la semelle sur pieux, la poutre primaire)."""
    return "depuis l'appui A à sa place prévue" if abs(el["repere"]["appuis_nominaux"][0]) < 1e-9 else "depuis le milieu de la pièce"


def legende_mv(elements: list) -> str:
    """La légende des diagrammes d'un ou de plusieurs éléments (une page de la note en porte deux) : l'origine des
    abscisses est dite une fois quand elle est la même, pièce par pièce sinon."""
    origines = [origine_abscisses(el) for el in elements]
    if len(set(origines)) == 1:
        return f"{LEGENDE_MV}, abscisses en m {origines[0]}."
    return f"{LEGENDE_MV}. Abscisses en m : " + " ; ".join(f"{el['nom'].lower()}, {o}" for el, o in zip(elements, origines)) + "."


def liste(res: dict) -> list:
    """Les vues d'une fondation, sans leur scène : (clé, titre, titre court, à l'échelle, légende) — le plan, puis les diagrammes
    de chaque poutre ou semelle (« mv_<clé> »)."""
    conventions = G.plan(res["fondation"])["conventions"]
    out = [("plan", "Vue en plan", "Plan", True,
            "Plan de principe, cotes en cm : ni plan de coffrage, ni plan d'armatures. " + " ; ".join(c[:1].upper() + c[1:] for c in conventions) + ".")]
    for el in res["elements"]:
        out.append((f"mv_{el['cle']}", f"{el['nom']} · M et V", el["nom"].replace("Poutre ", "P. ").replace(" sur pieux", ""), False, legende_mv([el])))
    return out


def scene(res: dict, cle: str, feuille: Feuille = FEUILLE_NOTE) -> Scene:
    """La scène d'une vue (``liste``) ; ``feuille`` : pour ses diagrammes."""
    return plan(res) if cle == "plan" else diagrammes(res, cle[len("mv_"):], feuille)


def vues(res: dict) -> list:
    """Les vues d'une fondation, leur scène (la note) : (clé, titre, titre court, à l'échelle, scène, légende)."""
    return [(cle, titre, court, echelle, scene(res, cle), legende) for cle, titre, court, echelle, legende in liste(res)]
