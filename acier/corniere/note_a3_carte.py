# -*- coding: utf-8 -*-
"""La note de calcul A3 des cornières d'appui — la CARTE DE VON MISES (une responsabilité : poser sur la vue
« contraintes » de l'écran les nombres des tableaux de la note).

Demande du propriétaire du 13/12/2026 (NA5) : la carte de l'écran entre dans la note, « de manière harmonieuse », ses
nombres ceux des tableaux des sections (même source, même arrondi : ``note_a3_sections.EtiquettesCarte``). La vue est
CELLE DE L'ÉCRAN, inchangée : ``schemas.contraintes(res, fs, False)`` (mêmes mailles, même échelle de couleurs, même
déformée, même barre) ; la note en reprend le dessin et n'en change que des TEXTES (NA5 4/4 : ``schemas.py`` reste
identique à l'octet à celui de l'écran en ligne, et l'empreinte de calcul du module avec lui) :

- le maximum ◉ de chaque aile : « σéq · s = … » (la case du tableau) au lieu du taux du maillage, l'étiquette gardant
  son bord du côté de son renvoi ;
- σéq à côté de la pastille de chaque section (1 et 2 de part et d'autre de l'aile horizontale, 3 et 4 à gauche de
  l'aile verticale) ;
- le haut de la barre de couleur : le σéq et le taux du plus grand maximum des tableaux (la barre, elle, reste celle de
  l'écran : elle s'arrête au maximum du maillage, que le maximum du moteur dépasse de moins de 0,1 % — invisible) ;
  sans les taux, la barre n'est graduée qu'en N/mm² ;
- sous le dessin, la seule ligne de la déformée (la note écrit le reste dans sa ligne de vérité, sous la carte).

La reprise lit la STRUCTURE du dessin de l'écran (les deux étiquettes « fzl » des maxima, les pastilles « scg », la
barre « mz » et ses graduations, les deux légendes puis les trois lignes du bas) ; une vue de l'écran qui changerait
de structure est refusée (``ValueError``), jamais étiquetée de travers — ``tests/test_note_corniere.py`` § 5 bis lit la
carte posée contre la vue de l'écran."""
from acier.assemblages.poutre_poutre.doubles_cornieres.schemas import _text
from acier.note_a3.page import Vue
from acier.soudures.schemas import _extent, _tw
from . import schemas as SC
from .note_a3_plan import _vue
from .statique import HORIZONTALE, VERTICALE

TITRE_CARTE = "Contraintes de von Mises"


def _texte(g):
    """Le texte d'un groupe étiquette (``_label``, ``_pastille`` : [cadre ou cercle, texte])."""
    return next(x for x in g["enfants"] if x.get("t") == "text")


def _maxima(corps, etiquettes, fs):
    """Les étiquettes « fzl » des maxima (l'aile horizontale, puis la verticale, dans l'ordre de l'écran) : le texte de
    la note ; l'étiquette garde le bord de son renvoi (à gauche pour l'aile horizontale, à droite pour la verticale)."""
    groupes = [p for p in corps if p.get("t") == "g" and p.get("cls") == ["fzl"]]
    if len(groupes) != 2:
        raise ValueError(f"carte de l'écran : {len(groupes)} étiquettes de maximum au lieu de 2")
    for g, aile in zip(groupes, (HORIZONTALE, VERTICALE)):
        t = _texte(g)
        w0, w1 = _tw(t["txt"], fs), _tw(etiquettes.maximum(aile), fs)
        g["x"] += (w1 - w0) / 2 if aile == HORIZONTALE else (w0 - w1) / 2
        t["txt"] = etiquettes.maximum(aile)
        cadre = next(x for x in g["enfants"] if x.get("t") == "rect")
        cadre["x"], cadre["w"] = -w1 / 2 - 0.3 * fs, w1 + 0.6 * fs


def _sections(corps, etiquettes, fs):
    """σéq de chaque section à côté de sa pastille, du côté libre : la section 1 à droite, la 2 à gauche (sous l'aile
    horizontale, ou au-dessus en B), les 3 et 4 à gauche de l'aile verticale, alignées sur la plus éloignée des deux
    pastilles ; deux étiquettes trop proches s'écartent l'une de l'autre. Posées juste après les pastilles."""
    i_p = [i for i, p in enumerate(corps) if p.get("t") == "g" and p.get("cls") == ["scg"]]
    places = {int(_texte(corps[i])["txt"]): (corps[i]["x"], corps[i]["y"] - 0.34 * fs) for i in i_p}
    if sorted(places) != [1, 2, 3, 4]:
        raise ValueError(f"carte de l'écran : pastilles {sorted(places)}")
    textes, boites = [], []
    x34 = min(places[3][0], places[4][0]) - 1.0 * fs
    for num in (1, 2, 3, 4):
        txt = etiquettes.section(num)
        if not txt:
            continue
        x, y = places[num]
        w = _tw(txt, 0.9 * fs)
        if num == 1:
            x0, ancre = x + 1.0 * fs, "start"
        elif num == 2:
            x0, ancre = x - 1.0 * fs, "end"
        else:
            x0, ancre = x34, "end"
        gauche = x0 if ancre == "start" else x0 - w
        for (g2, y2, w2) in boites:
            if abs(y2 - y) < 1.0 * fs and gauche < g2 + w2 and g2 < gauche + w:
                y = y2 - 1.05 * fs if y <= y2 else y2 + 1.05 * fs
        boites.append((gauche, y, w))
        textes.append(_text(["tx"], x0, y + 0.32 * fs, txt, 0.9 * fs, ancre))
    corps[max(i_p) + 1:max(i_p) + 1] = textes


def _barre(corps, etiquettes, fs):
    """Le haut de la barre aux nombres des tableaux ; sans les taux, ni graduation ni légende en %. Rend l'indice des
    trois lignes du bas (après la barre)."""
    i_mz = [i for i, p in enumerate(corps) if p.get("t") == "rect" and p.get("cls") == ["mz"]]
    debut, bas = max(i_mz) + 2, len(corps) - 3            # (après le cadre « ctr » de la barre ; les 3 lignes du bas)
    legendes = corps[bas - 2:bas]
    grads = [corps[i:i + 3] for i in range(debut, bas - 2, 3)]
    if (not grads or any(len(g) != 3 or g[0].get("cls") != ["axe"] or [g[1].get("anchor"), g[2].get("anchor")] != ["end", "start"]
                         for g in grads) or any(x.get("t") != "text" for x in legendes + corps[bas:])):
        raise ValueError("carte de l'écran : barre de couleur d'une autre structure")
    haut = min(grads, key=lambda g: g[1]["y"])
    if etiquettes.haut is not None:
        haut[1]["txt"], haut[2]["txt"] = etiquettes.haut[1], etiquettes.haut[2]
    if etiquettes.pourcent:
        return bas
    retires = {id(g[2]) for g in grads} | {id(legendes[1])}
    for g in grads:                                       # (sans les taux : la graduation de gauche seule)
        g[0]["lignes"] = g[0]["lignes"][:1]
    legendes[0]["y"] = legendes[1]["y"]                   # « σéq N/mm² » à la place de « taux σéq / … »
    corps[:] = [p for p in corps if id(p) not in retires]
    return len(corps) - 3


def etiqueter(d, etiquettes):
    """La vue ``d`` de l'écran (``schemas.contraintes``) aux nombres de la note (``etiquettes`` : voir l'en-tête) ; la
    boîte de vue refaite comme l'écran la fait (``schemas._dessin``)."""
    fs = d.fs
    corps = [dict(p, enfants=[dict(x) for x in p["enfants"]]) if p.get("enfants") else dict(p) for p in d.corps]
    _maxima(corps, etiquettes, fs)
    _sections(corps, etiquettes, fs)
    bas = _barre(corps, etiquettes, fs)
    deformee = corps[bas + 2]
    del corps[bas:]
    x0, _y0, _x1, y_bas = _extent(corps, fs) or (0.0, 0.0, 1.0, 1.0)
    corps.append(dict(deformee, x=x0, y=y_bas + 1.9 * fs))
    return SC._dessin(corps, fs, d.aria)


def carte(res, etiquettes):
    """La carte de von Mises de la note, en ``page.Vue`` pour un dessin de colonne de calcul (``page.Figure``) ; None
    quand l'écran ne sait pas la dessiner (pas de maillage, proportions extrêmes) — le calcul, lui, est imprimé."""
    def fn(r, fs, interactif):
        return etiqueter(SC.contraintes(r, fs, interactif), etiquettes)
    try:
        defaut = SC.contraintes(res, None, False).fs
    except (ValueError, ArithmeticError):
        return None
    return Vue(TITRE_CARTE, lambda fs: _vue(fn, res, fs, defaut))
