# -*- coding: utf-8 -*-
"""REGARDER des entrées d'un registre (lot DH, G1) : tirer ``n`` entrées au hasard (graine fixe), recadrer sur la page
rendue la ligne ou le dessin fautif, et poser les recadrages sur des PLANCHES PNG — pour juger à l'œil chaque faute
(une fausse faute est un défaut du juge).

    python3.12 tests/outils_notes/regarder.py <garde> <n> <dossier de sortie> [graine] [expression]

Les planches : ``<garde>_<k>.png`` (dix recadrages par planche, chacun sous son identité : document, motif, texte)."""
import os
import random
import sys

import pymupdf

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ICI))

from outils_notes import corpus as CO  # noqa: E402
from outils_notes import gardes as G  # noqa: E402
from outils_notes import registre as RG  # noqa: E402


def _rect(nom, doc, motif, texte, page, ou):
    """Le rectangle à recadrer (coordonnées du PDF lu, y vers le bas)."""
    p = doc.lecture[page - 1]
    H = p["h"]
    if nom == "coupures_notes" and ou:
        x, y, t = ou
        return (x - 6, H - y - 1.6 * t, x + 430, H - y + 2.6 * t)
    if nom == "textes_dessins" and ou:
        xs, ys = ou[0::2], ou[1::2]
        return (min(xs) - 14, min(ys) - 10, max(xs) + 14, max(ys) + 10)
    for ln in p["lignes"]:
        if ln[4] == texte or RG.sans_chiffres(ln[4]) == RG.sans_chiffres(texte):
            bs = [p["etiquettes"][i]["boite"] for i in ln[5] if p["etiquettes"][i]["boite"]]
            if bs:                          # (l'encre de ses étiquettes : une ligne EN TRAVERS se recadre aussi)
                t = ln[3]
                return (min(b[0] for b in bs) - 6, min(b[1] for b in bs) - 0.6 * t, max(b[2] for b in bs) + 6,
                        max(b[3] for b in bs) + 0.6 * t)
            return (ln[0] - 6, ln[1] - 1.4 * ln[3], ln[2] + 6, ln[1] + 0.6 * ln[3])
    return (0, 0, p["w"], min(p["h"], 120))


def main():
    nom, n, sortie = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    graine = int(sys.argv[4]) if len(sys.argv) > 4 else 20261216
    choix = sys.argv[5] if len(sys.argv) > 5 else None          # (une expression : seules les entrées dont le motif ou le
    os.makedirs(sortie, exist_ok=True)                          #  texte la contiennent sont tirées)
    m = CO.assurer()
    reg = RG.charger(nom)
    if choix:
        import re
        reg = [e for e in reg if re.search(choix, e["motif"] + " ¦ " + e["texte"] + " ¦ " + e["document"])]
    tirees = random.Random(graine).sample(reg, min(n, len(reg)))
    docs = {d.id: d for d in CO.documents(m)}
    J = G.JUGES[nom]
    vues = []
    for e in tirees:
        d = docs[e["document"]]
        if nom == "sans_taux_valeurs":
            avec = next((x for x in docs.values() if x.meta.get("entree") == d.meta.get("entree") and x.meta.get("sans") is False), None)
            fs = J.fautes(d, avec if d.meta.get("sans") else None)
        else:
            fs = J.fautes(d)
        ou = next((f[3] for f in fs if f[0] == e["motif"] and RG.sans_chiffres(f[1]) == RG.sans_chiffres(e["texte"])), None)
        page = e["page"] or 1
        r = _rect(nom, d, e["motif"], e["texte"], page, ou)
        with pymupdf.open(stream=d.pdf(), filetype="pdf") as pdf:
            pg = pdf[page - 1]
            clip = pymupdf.Rect(*r) & pg.rect
            pix = pg.get_pixmap(matrix=pymupdf.Matrix(3, 3), clip=clip)
        vues.append((e, pix))
    for k in range(0, len(vues), 10):
        lot = vues[k:k + 10]
        W = max(900, max(min(p.width, 2400) for _e, p in lot) + 20)
        H = sum(min(p.height, 700) + 60 for _e, p in lot) + 20
        planche = pymupdf.open()
        pg = planche.new_page(width=W, height=H)
        y = 10
        for e, pix in lot:
            etiq = f"{e['document']} · p. {e['page']} · {e['motif']} · {e['correction']}"
            pg.insert_text((10, y + 14), etiq[:180], fontsize=11, color=(0.6, 0, 0))
            pg.insert_text((10, y + 30), e["texte"][:200], fontsize=10)
            w, h = min(pix.width, 2400), min(pix.height, 700)
            pg.insert_image(pymupdf.Rect(10, y + 38, 10 + w, y + 38 + h), pixmap=pix, keep_proportion=True)
            pg.draw_rect(pymupdf.Rect(10, y + 38, 10 + w, y + 38 + h), color=(0.8, 0.8, 0.8), width=0.5)
            y += h + 60
        planche[0].get_pixmap(matrix=pymupdf.Matrix(0.75, 0.75)).save(os.path.join(sortie, f"{nom}_{k // 10 + 1}.png"))
    with open(os.path.join(sortie, f"{nom}_tirage.txt"), "w", encoding="utf-8") as fh:
        for e, _p in vues:
            fh.write(f"{e['document']}\t{e['page']}\t{e['motif']}\t{e['correction']}\t{e['texte']}\n")
    print(f"{nom} : {len(vues)} entrées regardées → {sortie}")


if __name__ == "__main__":
    main()
