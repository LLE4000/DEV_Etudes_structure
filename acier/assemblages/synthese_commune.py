# -*- coding: utf-8 -*-
"""Ce que les fichiers de synthèse des assemblages ont en COMMUN.

Chaque ``synthese.py`` garde ses DONNÉES : ses ``TABLES`` (les vérifications de chaque pièce, leur libellé court) et
ses ``ELEMENTS`` (les pièces du résultat). La LOGIQUE qui les lit était recopiée à l'identique d'un fichier à
l'autre ; elle est ici, une fois (migration, étape 5, 29/12/2026). Rien n'est recalculé.
"""
from acier.formats import pct
from acier.assemblages.ed_saisi import ed_rd


def refs_fusionnees(refs):
    """Plusieurs références courtes en une, sans doublon (« Tab. 3.4 · MSB §4.2.1.1 »)."""
    vus = []
    for r in refs:
        for p in r.split(" · "):
            if p not in vus:
                vus.append(p)
    return " · ".join(vus)


def lectures(tables, elements, ref_courte, detail_seul=()):
    """Ce que tout assemblage tire de ses ``tables`` et de ses ``elements`` — dans l'ordre :

    - ``COURT`` : le libellé court de chaque vérification, par clé ;
    - ``court(c)`` : celui de la vérification ``c`` (son libellé long à défaut) ;
    - ``taux_par_element(R)`` : ``[(élément, η maximal, tout vérifié, la vérification la plus sollicitée), …]`` pour
      les pièces qui ont au moins une vérification active ; un minimum de détail satisfait (``detail_seul`` : la gorge
      ≥ 3 mm d'une platine d'about) ne fixe pas le taux de sa pièce ;
    - ``lignes(R, cle)`` : les lignes actives d'un tableau — ``dict(key, lab, Ed, Rd, unit, eta, pct, ok, ref, nat, c)`` ;
    - ``titre_table(cle)`` : le titre d'un tableau.
    """
    courts = {k: l for _, _, ls in tables for k, l in ls}

    def court(c):
        return courts.get(c.key, c.label)

    def taux_par_element(R):
        out = []
        for grp, nom in elements:
            on = [c for c in R.checks if c.grp == grp and c.active]
            if on:
                utiles = [c for c in on if not (c.key in detail_seul and c.ok)] or on
                pire = max(utiles, key=lambda c: c.eta)
                out.append((nom, pire.eta, all(c.ok for c in on), pire))
        return out

    def lignes(R, cle):
        out = []
        for _, _, ls in [t for t in tables if t[0] == cle]:
            for k, lab in ls:
                c = R.ck.get(k)
                if c is None or not c.active:
                    continue
                ed, rd, un = ed_rd(c)
                out.append(dict(key=k, lab=lab, Ed=ed, Rd=rd, unit=un, eta=c.eta, pct=pct(c.eta, 1),
                                ok=bool(c.ok), ref=ref_courte(c.ref), nat=c.nat, c=c))
        return out

    def titre_table(cle):
        return {t[0]: t[1] for t in tables}[cle]

    return courts, court, taux_par_element, lignes, titre_table


def matrice(table, ref_courte):
    """``matrice_cornieres(R)`` d'un assemblage par doubles cornières, depuis sa ``table`` (libellé, clé de l'aile A, clé
    de l'aile B) : les lignes actives — ``dict(lab, A, B, max)`` où A et B sont des cellules (ou None), et max la plus
    sollicitée."""

    def matrice_cornieres(R):
        out = []
        for lab, ka, kb in table:
            cells = {}
            for col, k in (("A", ka), ("B", kb)):
                c = R.ck.get(k) if k else None
                if c is not None and c.active:
                    ed, rd, un = ed_rd(c)
                    cells[col] = dict(key=k, Ed=ed, Rd=rd, unit=un, eta=c.eta, pct=pct(c.eta, 1), ok=bool(c.ok),
                                      ref=ref_courte(c.ref), nat=c.nat, c=c)
                else:
                    cells[col] = None
            if not cells["A"] and not cells["B"]:
                continue
            pire = max([x for x in cells.values() if x], key=lambda x: x["eta"])
            out.append(dict(lab=lab, A=cells["A"], B=cells["B"], max=pire))
        return out

    return matrice_cornieres
