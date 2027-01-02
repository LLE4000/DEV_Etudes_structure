# -*- coding: utf-8 -*-
"""La note de calcul A3 du choix de profilé — les VUES de la colonne grise (une responsabilité : ce que la note dessine
d'une barre, et comment le kit le lit).

Décisions du propriétaire du 12/12/2026 (pour toutes les notes du module acier) : à gauche, la colonne grise du DESSIN,
les vues aussi grandes que la colonne le permet, cotées, leur texte imprimé à 7 pt (jamais sous 6). Les vues sont
celles de l'écran, peintes telles quelles :

- la barre chargée (``dessin_barre.barre`` : ses cas de charge, ses appuis, ses maintiens, la portée, les enveloppes
  de M et de V) ;
- la section du profilé, cotée (``profil.vue_section`` ; un PRS : son croquis coté, ``dessin_profil.section_prs``).

En efforts imposés, la section seule (l'écran n'a pas de schéma statique). Une vue est un SVG ; le kit la refait à la
taille de texte qu'il demande (``Vue.fabrique(fs)``) : chaque taille de police du dessin de l'écran est multipliée
par le même facteur, la géométrie ne bouge pas (``DessinSVG``).

(13/12/2026) Le dessin des CONTRAINTES dans la section, sous les formules des chapitres qui les calculent
(``figure_contraintes`` : une ``page.Figure`` du kit, à la largeur de la colonne, son texte à 7 pt).

(Lot DH, K1.1 ; décision du 17/12/2026) La barre et le dessin des contraintes reçoivent leur ÉCRITURE AVANT de poser leurs
textes — la taille finale de chacun, l'écriture des nombres de la note, la mesure de la police de la note (Carlito,
``largeur_note``) — et les posent sur une place libre (``rdm/placement.py``) : plus aucune taille ni aucun texte ne change
après le placement (la note grossissait les textes de la barre et « harmonisait » ceux des contraintes APRÈS coup :
« comprimée » touchait « 27,71 », « L1 = 6,00 m » touchait « L2 = 6,00 m », un nom de cas passait sous les charges). La
section et la barre en efforts imposés, sans texte à placer, gardent ``dessin`` (leurs polices multipliées par un facteur)."""
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from acier.barre import ec3_deversement as DVR
from acier.barre import moteur as MO
from acier.note_a3.dessins import T_MIN, Dessinateur
from acier.note_a3.developpement import unites
from acier.note_a3.page import Figure, Vue
from acier.substitution import fmt
from ndc_pdf import fonts as FT
from ndc_pdf.svg import largeur_texte, peindre_svg

from . import dessin_barre as DB
from . import dessin_profil as DP
from . import profil as P
from . import profil_mots as M

LARGEUR_BARRE = 400.0            # la scène de la barre (celle de la note A4 : ses textes y font 9 à 11,5 unités)
MARGE = 2.0                      # la marge du peintre autour d'un dessin (pt)
TITRE_BARRE, TITRE_SECTION = "Barre", "Section"
_TAILLE = re.compile(r'font-size="([0-9.]+)"')


@dataclass
class DessinSVG:
    """Un dessin de l'écran : son SVG, sa boîte (``viewBox`` : largeur, hauteur), la taille de son plus petit texte et
    le facteur appliqué aux tailles de police de l'écran (``k`` : 1, le dessin de l'écran)."""
    svg: str
    largeur: float
    hauteur: float
    plus_petit: float
    k: float = 1.0

    @property
    def fs(self):
        return self.plus_petit


def _boite(svg: str):
    vb = [float(t) for t in ET.fromstring(svg).get("viewBox").split()]
    return vb[2], vb[3]


def dessin(svg: str, fs: float = 0.0) -> DessinSVG:
    """Le dessin ``svg`` de l'écran, son plus petit texte porté à ``fs`` (unités du dessin ; 0 : tel quel) — toutes ses
    tailles de police multipliées par le même facteur — et ses textes écrits avec les unités de l'A3 (la règle du kit,
    ``developpement.unites`` : « kNm » ; un SVG est peint sur la toile brute, hors de ``feuille.Ecriture``)."""
    svg = unites(svg)
    tailles = [float(t) for t in _TAILLE.findall(svg)]
    p = min(tailles) if tailles else 10.0
    k = fs / p if fs else 1.0
    if k != 1.0:
        svg = _TAILLE.sub(lambda m: f'font-size="{round(float(m.group(1)) * k, 3)}"', svg)
    w, h = _boite(svg)
    return DessinSVG(svg, w, h, p * k, k)


class DessinateurSVG(Dessinateur):
    """Le dessinateur des vues de la note (le contrat de ``acier/note_a3/dessins.Dessinateur``) : un SVG, peint tel quel
    (``ndc_pdf.svg.peindre_svg``)."""
    marge = MARGE

    def boite(self, d):
        return d.largeur, d.hauteur

    def fs(self, d):
        return d.fs

    def plus_petit_texte(self, d):
        return d.plus_petit

    def peindre(self, d, dz, x, y, w, h):
        peindre_svg(d.c, dz.svg, x, y, w, h, marge=self.marge, riche=True)


def largeur_note(texte: str, taille: float, gras: bool = False) -> float:
    """La largeur d'un texte d'un dessin de la note, dans SA police (Carlito, ``ndc_pdf.svg.largeur_texte`` ; la police de
    secours d'un glyphe absent comprise) : la mesure que la note donne à la règle de place libre. Un indice (« σ_adm,d »)
    est compté à la taille du texte — au plus large."""
    FT.register_all()
    return largeur_texte(str(texte).replace("_", "").replace("\u200b", ""), taille, gras)


def ecriture_barre(k: float, plus_petit: float) -> "DB.Ecriture":
    """L'écriture de la barre dans la note : chaque taille de l'écran multipliée par ``k`` AVANT le placement, la police de
    la note, ses unités (« kNm ») ; ``pt`` : la taille imprimée d'une unité du dessin, au moins ``T_MIN`` / le plus petit
    texte (``plus_petit`` × ``k`` : le kit ne l'imprime jamais sous ``T_MIN``)."""
    return DB.Ecriture(k=k, largeur=largeur_note, pt=T_MIN / (plus_petit * k), unites=unites)


def vue_barre(el, r) -> Vue:
    """La vue « Barre » : la scène de l'écran (``dessin_barre.barre``), refaite à chaque taille que le kit demande
    (``Vue.fabrique(fs)``) avec ses textes à leur taille FINALE avant d'être posés (``ecriture_barre``) — la marge des noms
    de cas comprise (décision du 17/12/2026 : calculée sur le plus large, à sa taille finale). Le plus petit texte de l'écran
    (la nature d'un cas, 9) donne le facteur : k = fs / 9."""
    p0 = min(float(t) for t in _TAILLE.findall(DB.barre("note_barre", el, r, largeur=LARGEUR_BARRE, legende=False)))

    def fabrique(fs: float) -> DessinSVG:
        k = fs / p0 if fs else 1.0
        svg = DB.barre("note_barre", el, r, largeur=LARGEUR_BARRE, legende=False, ecriture=ecriture_barre(k, p0), service=True)
        w, h = _boite(svg)
        return DessinSVG(svg, w, h, min(float(t) for t in _TAILLE.findall(svg)), k)
    return Vue(TITRE_BARRE, fabrique)


def _section(el) -> str:
    return P.vue_section(el, "note_section", fiche=False)


# (NA4 7/7) la barre en EFFORTS IMPOSÉS : la section seule laissait vide la moitié de la colonne grise
TITRE_EFFORTS = "Barre et efforts de calcul (ELU)"
W_EFF, H_EFF, FS_EFF = 300.0, 330.0, 11.0


def _ligne(x1, y1, x2, y2, couleur, lw=1.0, extra="") -> str:
    return (f'<line x1="{DP._f(x1)}" y1="{DP._f(y1)}" x2="{DP._f(x2)}" y2="{DP._f(y2)}" stroke="{couleur}" '
            f'stroke-width="{DP._f(lw)}"{extra}/>')


def svg_efforts(el) -> str:
    """La barre en efforts imposés, debout entre deux articulations : l'effort normal en tête (une flèche, vers la barre
    en compression), la forme du diagramme du moment autour de l'axe fort le long de la barre (constant, linéaire de
    rapport ψ ; une autre forme : son nom), et les efforts de CALCUL (ELU) saisis — ceux du chapitre « Efforts imposés »,
    les nuls tus. Un schéma : la barre n'est pas à l'échelle (ses longueurs de flambement sont au bandeau)."""
    e = (el.get("efforts") or {}).get("elu") or {}
    xb, yh, yb = 90.0, 70.0, 300.0
    out = [f'<rect x="{xb - 5}" y="{yh}" width="10" height="{yb - yh}" fill="{DP.ACIER}" stroke="{DP.ENCRE}" stroke-width="0.8"/>']
    for y in (yh, yb):
        out.append(f'<circle cx="{xb}" cy="{y}" r="4" fill="#FFFFFF" stroke="{DP.ENCRE}" stroke-width="1"/>')
    out.append(_ligne(xb - 14, yb + 12, xb + 14, yb + 12, DP.ENCRE, 1.2))
    out.append(_ligne(xb, yb + 4, xb, yb + 12, DP.ENCRE, 1.0))
    N = float(e.get("N") or 0.0)
    if abs(N) > 1e-9:
        y1, y2 = (yh - 50.0, yh - 6.0) if N > 0 else (yh - 6.0, yh - 50.0)
        out.append(DB._fleche(xb, y1, y2, DP.EFFORT, 1.4))
    # la forme du diagramme de My le long de la barre (à gauche) : M en tête, ψ·M en pied
    d = (el.get("diagramme") or {}).get("y") or {}
    forme, psi = d.get("forme"), float(d.get("psi", 1.0) if d.get("psi") is not None else 1.0)
    noms = dict(M.DIAGRAMMES)
    if abs(float(e.get("My") or 0.0)) > 1e-9 and forme in (DVR.CONSTANT, DVR.LINEAIRE):
        k = 30.0
        bas = k * (1.0 if forme == DVR.CONSTANT else psi)
        pts = f"{xb - 8},{yh} {xb - 8 - k},{yh} {xb - 8 - bas},{yb} {xb - 8},{yb}"
        out.append(f'<polygon points="{pts}" fill="{DP.ACCENT}" fill-opacity="0.12" stroke="{DP.ACCENT}" stroke-width="0.8"/>')
    # les efforts de calcul, à droite de la barre
    y = yh - 34.0
    for cle, sym, unite, _aide in M.EFFORTS:
        v = float(e.get(cle) or 0.0)
        if abs(v) <= 1e-9:
            continue
        couleur = DP.EFFORT if cle == "N" else DP.ENCRE
        # (lot DH, K5.2) l'effort SAISI tel que l'état le garde (420,125 s'écrivait « 420,1 ») ; une décimale au moins, comme avant
        out.append(DP._txt(xb + 22, y, f"{sym} = {M.saisie(v, 1)} {unite}", FS_EFF, ancre="start", couleur=couleur))
        y += 18.0
    if forme:
        texte = noms.get(forme, forme).lower().replace(" (ψ)", f", ψ = {M.saisie(psi, 2)}")
        out.append(DP._txt(xb + 22, max(y + 10.0, yh + 120.0), f"My : {texte}", FS_EFF, ancre="start", couleur=DP.ACCENT))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {DP._f(W_EFF)} {DP._f(H_EFF)}" width="100%" role="img" '
            f'aria-label="{TITRE_EFFORTS}">' + "".join(out) + "</svg>")


def vues(el, r):
    """Les vues de la colonne grise (``page.Vue``) : la barre chargée puis la section ; en efforts imposés, la barre et
    ses efforts de calcul (``svg_efforts``, NA4 7/7), puis la section."""
    out = []
    if el["mode"] == "chargee":
        out.append(vue_barre(el, r))
    else:
        svg_eff = svg_efforts(el)
        out.append(Vue(TITRE_EFFORTS, lambda fs, s=svg_eff: dessin(s, fs)))
    svg_section = _section(el)
    out.append(Vue(TITRE_SECTION, lambda fs, s=svg_section: dessin(s, fs)))
    return out


def dessinateur():
    return DessinateurSVG()


# ------------------------------------------------------------------ les contraintes dans la section (13/12/2026)
# Réponse du propriétaire (« Dessin des contraintes dans la section : l'ancienne note du choix de profilé le montrait, la
# nouvelle non. On le remet ? » — « oui ») : le dessin de l'écran (``dessin_profil.contraintes`` : la coupe peinte, le
# diagramme le long de la hauteur, sa plus grande valeur, sa limite) revient SOUS LES FORMULES du chapitre qu'il illustre,
# comme dans l'ancienne note A4 (``dessin_profil.volets_du_bloc`` : la flexion sous le déversement des classeurs ou la
# contrainte normale, le cisaillement et l'équivalente sous la contrainte équivalente, la flexion élastique de
# l'Eurocode 3) ; chaque volet lit les grandeurs que SA vérification rend de sa section (``v["section"]`` du moteur).
# Le dessin est refait à la LARGEUR que demande la taille de son texte : ses polices ne changent pas, tout le dessin
# grandit avec elles (ses étiquettes sont rangées pour ses polices — les multiplier, comme pour les vues de la colonne
# grise, les ferait se toucher).
# (NA5 4/4, relecture) Le dessin est écrit COMME LA NOTE, sa géométrie celle de l'écran : ses textes à la hiérarchie du kit
# — de 7 pt (l'indice, le plus petit) à 8 pt (la valeur), jamais plus grands qu'un titre de chapitre ; avant, l'indice de
# « σadm,d » imprimé à 7 pt portait la valeur à 12,6 pt et le titre à 11,6 pt — ; ses nombres écrits comme les lignes du
# chapitre (quatre chiffres significatifs, ``substitution.fmt`` : « 84,19 », « σadm,d = 95,26 », et non l'arrondi de l'écran,
# « 84,2 », « 95,3 ») ; la valeur de l'autre fibre, que l'écran calcule et qu'aucune ligne de la note n'écrit (une valeur
# nue), n'est pas reprise. (Lot DH, K1.1) Tout cela est DONNÉ au dessin avant qu'il pose ses textes (``ecriture_contraintes``,
# ``dessin_profil.Ecriture``) : il les pose à leur taille finale, sur une place libre, et rien n'y touche après — la note
# les « harmonisait » après coup, et « comprimée » touchait « 27,71 » (tirage 41 des notes de substitution, page 2).
LARGEUR_CONTRAINTES = 300.0      # la largeur de référence du dessin (unités du dessin)
HS_PAR_LARGEUR = 0.14            # la hauteur de la coupe peinte, rapportée à la largeur du dessin
H_MAX_CONTRAINTES = 220.0        # la hauteur imprimée du dessin, au plus (pt)
TITRE_CONTRAINTES = "Contraintes dans la section"
# les tailles de texte du dessin (unités du dessin) : la plus petite de l'écran (l'indice de « σadm,d », 4,46) portée à
# PLUS_PETIT_TEXTE, la plus grande (la valeur, en gras) à ETENDUE_TEXTE fois celle-ci, les autres entre les deux dans
# l'ordre de l'écran — le kit imprime la plus petite à 7 pt : la valeur à 8 pt, et le dessin, rapporté à son texte, plus
# petit d'un quart qu'à l'écran (son texte n'y grandit que de 4 % au plus, l'indice et « comprimée » mis à part)
PLUS_PETIT_TEXTE = 6.0
ETENDUE_TEXTE = 8.0 / 7.0


def ecriture_contraintes(volets, largeur: float) -> "DP.Ecriture":
    """L'écriture de la note pour le dessin des contraintes de ``volets`` à ``largeur`` : la table de ses tailles (la
    plus petite de l'écran, ``dessin_profil.etendue_tailles``, à ``PLUS_PETIT_TEXTE`` ; la plus grande à ``ETENDUE_TEXTE``
    fois celle-ci ; les autres entre les deux, dans l'ordre de l'écran), l'écriture de ses nombres (``substitution.fmt``),
    la police de la note, sans la valeur de l'autre fibre ; ``pt`` : au moins ``T_MIN`` / ``PLUS_PETIT_TEXTE`` (le kit
    n'imprime jamais le plus petit texte sous ``T_MIN``)."""
    a, b = DP.etendue_tailles(volets, largeur)

    def taille(f: float) -> float:
        return PLUS_PETIT_TEXTE * (1.0 + (ETENDUE_TEXTE - 1.0) * (f - a) / (b - a)) if b > a else f
    return DP.Ecriture(taille=taille, nombre=fmt, largeur=largeur_note, pt=T_MIN / PLUS_PETIT_TEXTE, autre_fibre=False)


@dataclass
class DessinLargeur:
    """Un dessin refait à une largeur (``largeur`` : sa boîte), ses polices fixes : ``plus_petit``, son plus petit
    texte ; ``fs``, la taille qu'aurait ce texte à la largeur de référence (le contrat ``Vue.fabrique(fs)``)."""
    svg: str
    largeur: float
    hauteur: float
    plus_petit: float
    fs: float


def dessin_a_largeur(faire, fs: float = 0.0) -> DessinLargeur:
    """Le dessin ``faire(largeur)`` dont le plus petit texte vaut ``fs`` rapporté à ``LARGEUR_CONTRAINTES`` (0 : à cette
    largeur), tel que ``faire`` le rend : ses textes sont déjà ceux de la note (aucune unité à y convertir — des nombres
    nus et des symboles ; ``tests/test_note_profil.py`` § 8 le vérifie)."""
    p = min(float(t) for t in _TAILLE.findall(faire(LARGEUR_CONTRAINTES)))
    largeur = LARGEUR_CONTRAINTES * p / fs if fs else LARGEUR_CONTRAINTES
    svg = faire(largeur)
    w, h = _boite(svg)
    return DessinLargeur(svg, w, h, p, p * LARGEUR_CONTRAINTES / largeur)


def avec_valeurs(v, volets):
    """Les ``volets`` du chapitre de la vérification ``v``, chacun avec la valeur que la note écrit (``"valeur"``) : σ et τ
    de sa section, σeq de la vérification — les grandeurs du moteur, que l'écran redessine et que la note écrit."""
    return [dict(vo, valeur=v["valeur"] if vo["genre"] == "eq" else abs(vo["sigma"] if vo["genre"] == "sigma" else vo["tau"]))
            for vo in volets]


def figure_contraintes(rv, k: str, v) -> "Figure | None":
    """Le dessin des contraintes du chapitre de la vérification ``v`` (méthode ``k`` ; ``rv`` : le résultat imprimé),
    une ``page.Figure`` du kit ; None quand ce chapitre n'en a pas (``dessin_profil.volets_du_bloc``)."""
    x = (rv.get("methodes") or {}).get(k)
    if not x or not rv.get("barre"):
        return None
    s = MO.section_de(rv["barre"])
    volets = DP.volets_du_bloc(k, v, DP.volets(k, x, s))
    if not volets:
        return None
    volets = avec_valeurs(v, volets)

    def faire(largeur):
        return DP.contraintes(f"note_{k}_{v['id']}", s, volets, largeur, hs=HS_PAR_LARGEUR * largeur,
                              ecriture=ecriture_contraintes(volets, largeur))
    # (NA5 4/4, relecture : un chapitre qui ne tenait plus avec son dessin partait entier à la colonne suivante, et
    #  laissait jusqu'à 240 pt de blanc) le dessin suit son chapitre quand celui-ci tient sans lui (``Figure.flottante``)
    return Figure(Vue(TITRE_CONTRAINTES, lambda fs: dessin_a_largeur(faire, fs)), DessinateurSVG(), H_MAX_CONTRAINTES,
                  flottante=True)
