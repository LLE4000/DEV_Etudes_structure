# -*- coding: utf-8 -*-
"""Le DÉTAIL D'ENROBAGE de la Bibliothèque Béton armé (rubrique « Enrobages », onglet « Calcul ») dessiné à l'échelle
(mm) à partir du résultat de ``beton/bibliotheque/enrobage.calculer`` — rien n'est recalculé ici : chaque cote est une
grandeur que le moteur nomme (c_nom, c_min, Δc_dev, a_réel, a et a_sd exigés).

- poutre, poteau : un DÉTAIL D'ANGLE de la coupe (deux parements, l'étrier qui contourne la barre d'angle) ; pour une
  poutre à un seul lit, la distance a_sd exigée des barres d'angle est repérée sur la face latérale ;
- dalle, voile : une COUPE de la face exposée, les barres principales en rangée derrière la nappe extérieure s'il y en
  a une (Ø_ext, 0 par défaut : aucun étrier n'est retiré de a) ; a_réel va à l'axe que le moteur compare à la distance
  exigée : celui de la barre principale, ou celui de la nappe extérieure quand elle est le lit inférieur d'une dalle dont
  les deux nappes portent (``lit_inferieur``).

La bande bleue va de c_min à c_nom,dur = c_min + Δc_dev (la tolérance d'exécution) ; quand le feu ou le coulage contre
le sol gouverne, c_nom dépasse c_nom,dur et le béton au-delà de la bande est l'enrobage supplémentaire. Les exigences
du feu sont en rouge. L'espacement des barres dessinées est une convention de dessin (pas une donnée du calcul) et n'est
pas coté. Les deux dessins sont ceux de ``api_web/dessin_enrobage.py`` (le module) : ici, seulement ce qu'ils montrent.
"""
from functools import partial

from beton.bibliotheque import enrobage as EN

from . import dessin_enrobage as DE
from . import dessin_formats as DF

PLACES = ((330.0, 220.0),)                       # px : la place du croquis dans la feuille de calcul (css/bibliotheque.css, .bib-calc-s svg)
TITRES = {"poutre": "Détail d'angle de la poutre", "poteau": "Détail d'angle du poteau", "dalle": "Coupe de la dalle",
          "voile": "Coupe horizontale du voile"}


def detail(ident: str, res: dict) -> str:
    """Le dessin de l'enrobage d'un élément (le résultat de ``beton/bibliotheque/enrobage.calculer``) : le détail
    d'angle d'une poutre ou d'un poteau, la coupe de la face exposée d'une dalle ou d'un voile."""
    p, dur, f = res["entree"], res["durabilite"], res["feu"]
    e, c, c_min, dd = float(res["phi_ext"]), float(res["c_nom"]), float(dur["c_min"]), float(dur["delta_dev"])
    d, en_angle, au_lit = float(p["phi"]), p["element"] in ("poutre", "poteau"), res["lit_inferieur"]
    a_feu = a_sd = None
    if f is not None and f.get("a") is not None:
        a_feu = float(f["a"])
        a_sd = float(f["a_sd"]) if (f.get("a_sd") is not None and f.get("angle")) else None

    def lignes_a(u: float):
        # (sur deux lignes, la formule puis ses nombres : d'un tenant, elle élargissait le dessin et rapetissait tous ses textes)
        axe = "/2" if e <= 0 else DE._indice("", "ext", "/2" if au_lit else " + Ø/2", u)
        chiffres = " + ".join([DE._mm(c)] + [v for _, v in EN.jusqu_a_l_axe(res)]) + f" = {DE._mm(float(res['a_reel']))}"
        return DE._indice("a", "réel", " = c", u) + DE._indice("", "nom", " + Ø", u) + axe, f"= {chiffres}"
    v = DE.Vue(d, e, c, dd, c_min, c_min + dd, float(res["a_reel"]), a_feu, f["duree"] if a_feu is not None else "", TITRES[p["element"]],
               partial(DE._indice, "a", "réel"), lambda suite, _u: "a" + suite, feu=a_feu is not None, a_sd=a_sd, lit_exterieur=au_lit,
               nom_e="nappe extérieure", lignes_a=lignes_a)
    return DF.assez_grand(lambda k: (DE.angle if en_angle else DE.face)(ident, v, k), PLACES, k_max=4.0)
