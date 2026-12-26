# -*- coding: utf-8 -*-
"""Ce qui SÉPARE un dessin de l'écran de celui du moteur, feuille par feuille (outil des suites : les assemblages poutre-poutre, sur
poteau, en pied de poteau). À l'écran, un nom se peint APRÈS tous les traits (``dessin_kit.noms_dessus``) et un dessin trop petit pour
une feuille y est refait autour de textes de 9 px (``dessin_kit.composition``) ; le dessin du moteur reste, au caractère près, celui de
chaque feuille où il se lit — ailleurs, chaque texte et chaque tracé sont les siens (lot DH, étape 5)."""
import collections
import re

import compositions_dessin as CD
from api_web import dessin_formats as DF
from api_web import dessin_kit as DK


def _nu(svg):
    """Un dessin sans les attributs de ses groupes : ses formes et ses textes, ceux du moteur."""
    return re.sub(r"<g[^>]*>", "<g>", svg)


def _corps(svg, ident, n="l"):
    """Le dessin sans sa balise d'ouverture ni la marque de sa composition (« asm_plan_l ») : ce qui s'y peint, dans l'ordre."""
    return re.sub(r"^\s*<svg\b[^>]*>", "", _nu(svg), count=1).replace(f"{ident}_{n}", ident)


def _pieces(svg):
    """Les tracés (leur classe, leur chemin) et les textes d'un dessin, sans leur ordre ni leur taille."""
    traces = collections.Counter((m[1] if (m := re.search(r'class="([^"]*)"', avant + apres)) else "", d)
                                 for avant, d, apres in re.findall(r'<path\b([^>]*?)\sd="([^"]+)"([^>]*)>', svg))
    return traces, sorted(CD.textes(svg))


_SEGMENT = re.compile(r"M[-\d.]+ [-\d.]+[LVH][-\d. ]+")         # un tracé d'UN segment


def _renvoi(trace):
    """Le trait de renvoi d'une étiquette écartée de sa place (``acier/etiquettes`` : classe « ext », un seul segment)."""
    return trace[0] == "ext" and bool(_SEGMENT.fullmatch(trace[1]))


def ecarts_dessin(vue, moteur, ident):
    """Ce qui sépare un dessin de l'écran de celui du moteur, feuille par feuille (lot DH, étape 5) — rien : une liste vide.
    Une feuille où le dessin du moteur SE LIT (son plus petit texte y fait 9 px) le montre TEL QUEL, au caractère près, ses noms peints
    après ses traits (``dessin_kit.noms_dessus``). Une feuille où il ne se lit pas le montre REFAIT autour de textes plus grands
    (``dessin_kit.composition``) : les mêmes textes, les mêmes tracés — sauf les traits de renvoi des étiquettes que la passe commune
    écarte de leur place (``acier/etiquettes``) : autour d'un texte plus grand, elle en écarte d'autres, ou plus loin."""
    nus, compos, out = DK.noms_dessus(moteur), CD.compositions(vue), []
    traces, textes = _pieces(moteur)
    for n, places in zip("lme", DF.FEUILLES):
        c, marque = (compos[n], n) if n in compos else (compos["l"], "l")     # (la tablette debout sans composition à elle : celle du PC)
        if DF.taille(nus, places) >= DF.PETIT:
            if _corps(c, ident, marque) != _corps(nus, ident, marque):
                out.append((n, "tel quel"))
            continue
        tr, tx = _pieces(c)
        if tx != textes or not all(map(_renvoi, (traces - tr) + (tr - traces))):
            out.append((n, "refait"))
    return out
