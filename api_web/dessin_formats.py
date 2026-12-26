# -*- coding: utf-8 -*-
"""LES COMPOSITIONS D'UN DESSIN de l'écran (lot DH, étape 5, E2b) : la LARGE (le PC, la tablette) et l'ÉTROITE (le téléphone),
dans UN même ``<svg class="dx">`` — la feuille montre celle qui lui va ; une troisième au besoin, la MOYENNE, pour la
tablette tenue debout (718 × 420 px : large et basse, quand la toile du PC est presque carrée).

POURQUOI. Un dessin remplit la feuille : ses textes grandissent et rétrécissent avec elle. Composé une seule fois, pour la
toile d'un PC, il s'écrivait en 4 à 8 px au téléphone (mesuré le 23/12/2026 sur les 20 modules : docs/site/DESSINS_ECRAN.md).
Au téléphone la largeur manque, la hauteur non (la page défile) ; à la tablette tenue debout c'est l'inverse. Un dessin se
compose donc deux fois, aux mêmes valeurs et avec les mêmes pièces : ``deux`` les réunit. Un dessin HAUT (deux coupes d'une
dalle, un profil de sol) y ajoute sa moyenne : sans elle, la tablette imposerait au PC un dessin tassé, ou de gros textes.

LA RÈGLE. Aucun texte de dessin sous ``PETIT`` (9 px) à l'écran, au format où il se lit : ``taille`` la calcule sur les PLACES
que l'écran laisse au dessin (``LARGES`` : la toile du PC et de la tablette, ``ETROITES`` : celle du téléphone, mesurées
dans le navigateur) ; ``assez_grand`` agrandit les textes d'une composition jusqu'à ce qu'elle tienne la règle. Un indice suit
son texte. Le juge (site/web/outils/juge_dessins.js, filtre « dessins » du harnais) mesure le résultat au pixel.

La mécanique vient du taux d'armature (dessin_taux, 07/11/2026), qui la portait seul avec sa feuille de style ; elle est ici une
fois, sa feuille de style avec elle (``STYLE`` : un dessin se pose aussi dans une vignette, une bibliothèque, un aperçu).

Bibliothèque standard seule ; rien n'est calculé ici."""
import re
from html import escape
from typing import Callable, Sequence, Tuple

from rdm import placement as PL

PETIT = 9.0              # px à l'écran (copie NOMMÉE : site/web/outils/juge_dessins.js, PETIT ; tests/test_dessins_ecran.py les lie)
# la place (largeur, hauteur en px) que l'écran laisse au dessin — mesurée au navigateur le 23/12/2026, l'établi compact, ses deux
# cadres ouverts : le PC (1 440 × 900), la tablette debout (820 × 1 180), la tablette couchée (1 180 × 820)
LARGES = ((648.0, 675.0), (718.0, 420.0), (696.0, 563.0))
# quand le dessin a une composition MOYENNE : la large n'a plus que le PC et la tablette couchée, la moyenne la tablette debout
PC, DEBOUT = (LARGES[0], LARGES[2]), (LARGES[1],)
# la même tablette quand l'en-tête de la feuille prend deux lignes (une barre à cinq travées) : 370 px, mesurés le 24/12/2026
DEBOUT_BASSE = ((718.0, 368.0),)
# le téléphone : 390 × 844 (358 px de dessin) ; sa hauteur est libre
ETROITES = ((358.0, 1e9),)
# une fenêtre de calcul (les diagrammes du Générateur SAF) : 640 px au plus (css/modules/saf.css), 326 px au téléphone
FENETRE, FENETRE_ETROITE = ((640.0, 1e9),), ((326.0, 1e9),)
SEUIL = 480              # (px) une feuille plus étroite montre la composition étroite (un téléphone tenu debout : 340 à 420 px)
# un petit portable (1 280 × 800), une petite tablette couchée (1 024 × 768) : la toile y est serrée des deux côtés, et ne défile pas
SERREES = ((488.0, 549.0), (540.0, 494.0))
SERREE = 565             # (px) une feuille plus étroite, ailleurs qu'au téléphone, est serrée

_TAILLES = re.compile(r'<text\b[^>]*?\sfont-size="([\d.]+)"')
_CADRE = re.compile(r'<svg\b[^>]*?\sviewBox="([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+)"')
_OUVRE = re.compile(r"^\s*<svg\b[^>]*>", re.S)
_CLASSE, _DONNEES = re.compile(r'\sclass="([^"]+)"'), re.compile(r'\s(data-[\w-]+)="([^"]*)"')

# la feuille de style du dessin, écrite avec lui (la mise en page : css/site.css, .bench ; la feuille est le conteneur « feuille ») :
# - la composition large par défaut ; la moyenne, s'il y en a une, à la tablette tenue debout ;
# - au téléphone, l'étroite dès que la feuille est plus étroite que ``SEUIL``, à la hauteur que demande sa largeur (la page défile) —
#   sauf en plein écran, où le dessin tient dans l'écran ;
# - ailleurs, une feuille SERRÉE montre l'étroite, entière, si ses textes y sont plus grands (``dxp``, posé par ``deux``)
STYLE = (".dx{display:block;aspect-ratio:var(--dx-l)}.dx>svg{width:100%;height:100%}.dx>.dx-e,.dx>.dx-m{display:none}"
         "@media screen and (min-width:701px) and (max-width:1199px) and (orientation:portrait)"
         "{.dx3{aspect-ratio:var(--dx-m)}.dx3>.dx-l{display:none}.dx3>.dx-m{display:inline}}"
         f"@media screen and (max-width:700px){{@container feuille (max-width:{SEUIL}px)"
         "{.dx{aspect-ratio:var(--dx-e)}.dx>.dx-l,.dx>.dx-m{display:none}.dx>.dx-e{display:inline}"
         ".sheet .draw>svg.dx{height:auto!important;max-height:none}.bench.plein .sheet .draw>svg.dx{height:100%!important;max-height:100%}}}"
         f"@media screen and (min-width:701px){{@container feuille (max-width:{SERREE}px)"
         "{.dxp{aspect-ratio:var(--dx-e)}.dxp>.dx-l,.dxp>.dx-m{display:none}.dxp>.dx-e{display:inline}}}")


def cadre(svg: str) -> Tuple[float, float]:
    """(largeur, hauteur) du ``viewBox`` d'un dessin."""
    m = _CADRE.search(svg)
    if not m:
        raise ValueError("dessin sans viewBox")
    return float(m.group(3)), float(m.group(4))


def plus_petit(svg: str) -> float:
    """La taille du plus petit TEXTE d'un dessin, dans ses unités (le corps : un indice, un ``tspan``, suit son texte)."""
    tailles = [float(t) for t in _TAILLES.findall(svg)]
    return min(tailles) if tailles else float("inf")


def taille(svg: str, places: Sequence[Tuple[float, float]]) -> float:
    """La taille À L'ÉCRAN (px) du plus petit texte d'un dessin sur la plus serrée des ``places`` : le dessin entier tient
    dans sa place, à ses proportions."""
    l, h = cadre(svg)
    return plus_petit(svg) * min(min(pl / l, ph / h) for pl, ph in places)


def assez_grand(dessiner: Callable[[float], str], places: Sequence[Tuple[float, float]], k: float = 1.0, k_max: float = 2.0) -> str:
    """Le dessin ``dessiner(k)`` (``k`` multiplie la taille de ses textes), au plus petit ``k`` — depuis celui qu'on donne —
    où son plus petit texte fait ``PETIT`` px sur chaque place ; ``k_max`` borne la recherche : le dessin d'un cas extrême
    (dix cas de charge) garde alors ses textes plus petits à la tablette, où il s'agrandit."""
    svg, avant, vise = dessiner(k), None, 1.01 * PETIT
    for _ in range(10):
        t = taille(svg, places)
        if t >= PETIT or k >= k_max:
            break
        suivant = k * vise / t
        if avant is not None and t > avant[1]:
            # un texte plus gros élargit aussi le dessin (à peu près a + b·k) : la taille à l'écran est k / (a + b·k), son inverse une
            # droite en 1/k — les deux derniers essais la donnent
            pente = (1 / avant[1] - 1 / t) / (1 / avant[0] - 1 / k)
            reste = 1 / vise - (1 / t - pente / k)
            suivant = pente / reste if reste > 0 else k_max
        avant = (k, t)
        k = min(k_max, max(1.03 * k, suivant))
        svg = dessiner(k)
    return svg


def _dedans(svg: str, classe: str) -> Tuple[str, float]:
    """(le dessin en ``<svg class=…>`` intérieur, ses proportions) : son ``viewBox``, ses classes et ses ``data-…`` (le plan qui se
    manipule y lit son échelle : js/plan.js), sans son nom ni son identifiant."""
    m, o = _CADRE.search(svg), _OUVRE.match(svg)
    if not m or not o:
        raise ValueError("composition sans <svg viewBox>")
    vb, tete = " ".join(m.groups()), o.group(0)
    siennes = _CLASSE.search(tete)
    garde = "".join(f' {nom}="{v}"' for nom, v in _DONNEES.findall(tete))
    return (f'<svg class="{" ".join([classe] + ([siennes.group(1)] if siennes else []))}" viewBox="{vb}" preserveAspectRatio="xMidYMid meet"{garde}>{svg[o.end():]}',
            float(m.group(3)) / max(float(m.group(4)), 1e-9))


def deux(ident: str, titre: str, large: str, etroit: str, classe: str = "", attributs: str = "", moyen: str = "", role: str = "img") -> str:
    """Le dessin et ses compositions, chacune un ``<svg viewBox=…>`` complet : ``large`` (``.dx-l``), ``etroit`` (``.dx-e``), et
    au besoin ``moyen`` (``.dx-m`` : la tablette debout). Elles ont leurs PROPRES identifiants (motifs, dégradés) : une page
    les porte toutes. ``classe`` et ``attributs`` : ce que la page attend du dessin lui-même (une classe, un ``data-…``) ; ``role`` :
    « group » pour un dessin dont les cotes et les pièces sont des boutons (une image les cacherait à un lecteur d'écran)."""
    (l, rl), (e, re_) = _dedans(large, "dx-l"), _dedans(etroit, "dx-e")
    m, rm = _dedans(moyen, "dx-m") if moyen else ("", 0.0)
    serree = taille(large, SERREES) < min(PETIT, taille(etroit, SERREES))
    classe = " ".join(x for x in ("dx", "dx3" if m else "", "dxp" if serree else "", classe) if x)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" id="{escape(ident)}" class="{classe}" width="100%" role="{role}" '
            f'aria-label="{escape(titre)}" style="--dx-l:{rl:.4f}{f";--dx-m:{rm:.4f}" if m else ""};--dx-e:{re_:.4f}"{attributs}><style>{STYLE}</style>{l}{m}{e}</svg>')


FEUILLES = (PC, DEBOUT, ETROITES)                                 # les places des trois compositions, dans l'ordre de ``composer``


def composer(ident: str, titre: str, dessiner: Callable[[str, float], str], feuilles=FEUILLES, k_max: float = 5.0,
             departs: Sequence[float] = (1.0, 1.0, 1.0), **mots) -> str:
    """Les trois compositions (PC, tablette debout, téléphone) d'un même dessin dont seuls les textes grossissent :
    ``dessiner(identifiant, k)``. Un dessin où tout se lit déjà partout reste seul. ``departs`` : le premier ``k`` essayé pour chacune
    (un dessin long à peindre — la carte du Générateur SAF — part près du but)."""
    large, debout, etroit = (assez_grand(lambda k, n=n: dessiner(f"{ident}{n}", k), places, k0, k_max) for n, places, k0 in zip("lme", feuilles, departs))
    return deux(ident, titre, large, etroit, moyen="" if debout.replace(f"{ident}m", "") == large.replace(f"{ident}l", "") else debout, **mots)


def barrer(placeur: PL.Placeur, points: Sequence[Tuple[float, float]], ep: float = 1.5, pas: float = 3.0) -> None:
    """Un TRAIT du dessin (une courbe, une cote, le bord d'une pièce) déclaré à la règle de place libre (``rdm.placement``) :
    aucun texte ne se pose dessus. Un trait oblique s'y déclare par petits rectangles, le long de lui (``pas`` : leur plus petit côté)."""
    for (xa, ya), (xb, yb) in zip(points, points[1:]):
        n = max(1, int(min(abs(xb - xa), abs(yb - ya)) / pas) + 1)
        for i in range(n):
            x0, x1 = sorted((xa + (xb - xa) * i / n, xa + (xb - xa) * (i + 1) / n))
            y0, y1 = sorted((ya + (yb - ya) * i / n, ya + (yb - ya) * (i + 1) / n))
            placeur.occuper(PL.Boite(x0 - ep / 2, y0 - ep / 2, x1 + ep / 2, y1 + ep / 2))
