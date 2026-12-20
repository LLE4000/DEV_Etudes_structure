# -*- coding: utf-8 -*-
"""Le relevé des textes est INERTE (lot DH, G1) : une note est identique À L'OCTET, relevé allumé ou éteint — et, sur une
racine d'avant les crochets (``--base``), crochets posés ou non.

    python3.12 tests/outils_notes/inerte.py <entrees.pkl> <n> <sortie.json> [--base <racine d'avant>] [--eteint]

Prend UNE entrée par GÉNÉRATEUR du corpus (constat de relecture du 16/12/2026 : les vingt premières par ordre
alphabétique laissaient six générateurs de côté, dont deux qui portent un crochet), puis, si ``n`` est plus grand, les
suivantes, tour à tour ; ``n`` = 0 : une par générateur exactement. Écrit {identifiant: empreinte SHA-1 du PDF} — rendu
relevé ALLUMÉ par défaut, ÉTEINT avec ``--eteint`` (les toiles enregistrées sont captées de la même façon :
``rendre.rendre(…, releve=False)``) ; ``--base`` rend sur une autre racine (le relevé n'y existe pas : rien n'est
allumé ; la racine d'avant doit porter une copie de ``tests/outils_notes``). Comparer deux sorties dit si les octets sont
les mêmes ; un rendu sans PDF s'écrit « refus : … » (il n'est jamais pris pour une égalité)."""
import hashlib
import json
import os
import pickle
import sys


def entree_de(ident):
    """L'entrée d'un document rendu : son identifiant sans la variante (« · avec taux », « · sans taux ») — un
    identifiant d'entrée peut lui-même porter « · » (« subst:profil:ELS seule · 0:historique »)."""
    for v in (" · avec taux", " · sans taux"):
        if ident.endswith(v):
            return ident[:-len(v)]
    return ident


def groupe(e):
    """Le générateur d'une entrée (et le module A3 qu'il sert)."""
    return e["cible"] + "|" + (e.get("module_appelant") or "")


def choisir(entrees, n=0, refusees=frozenset()):
    """Une entrée par générateur (la première de chacun qui rend un PDF au corpus : ``refusees``, les entrées dont le
    corpus n'a rendu aucune note — un refus attendu ne prouve rien), puis, tant que ``n`` n'est pas atteint, les
    suivantes. Un générateur dont toutes les entrées sont refusées garde la première : son refus se voit."""
    par = {}
    for k in sorted(entrees):
        par.setdefault(groupe(entrees[k]), []).append(k)
    for g, ks in par.items():
        bonnes = [k for k in ks if k not in refusees]
        par[g] = bonnes + [k for k in ks if k in refusees] if bonnes else ks
    out, tour = [], 0
    while any(len(v) > tour for v in par.values()) and (tour == 0 or len(out) < n):
        for g in sorted(par):
            if len(par[g]) > tour and (tour == 0 or len(out) < n):
                out.append(par[g][tour])
        tour += 1
    return out


def main():
    args = sys.argv[1:]
    base = None
    if "--base" in args:
        i = args.index("--base")
        base = os.path.abspath(args[i + 1])
        del args[i:i + 2]
    eteint = "--eteint" in args
    args = [a for a in args if a != "--eteint"]
    entrees_f, n, sortie = args[0], int(args[1]), args[2]
    ici = os.path.dirname(os.path.abspath(__file__))
    # le rendu de ``rendre.py`` (la date figée, reportlab invariant) — sur la racine voulue : ``rendre.py`` pose SA
    # racine en tête du chemin, c'est donc la copie de la racine d'avant qui est chargée (``<base>/tests/outils_notes``)
    sys.path.insert(0, os.path.join(base, "tests", "outils_notes") if base else ici)
    if base:
        os.chdir(base)
        import types
        from reportlab import rl_config
        rl_config.invariant = 1
        import contextlib
        sys.modules["ndc_pdf.releve_textes"] = types.SimpleNamespace(               # (absent d'une racine d'avant)
            ACTIF=None, zone=lambda *a, **k: contextlib.nullcontext(), allume=None, en_zone=lambda *a: (lambda f: f))
    import rendre as RE                                    # noqa: E402  (pose la date figée, les crochets de rendre)
    from outils_notes import sources as CO                 # noqa: E402
    if base:
        os.chdir(base)
    with open(entrees_f, "rb") as fh:
        entrees = pickle.load(fh)
    # les refus du corpus (son index, à côté de entrees.pkl) : une entrée dont aucune variante n'a rendu de note
    refusees = frozenset()
    p_index = os.path.join(os.path.dirname(os.path.abspath(entrees_f)), "docs", "index.json")
    if os.path.exists(p_index):
        with open(p_index, encoding="utf-8") as fh:
            index = json.load(fh)
        rendues = {m["entree"] for m in index.values() if not m.get("erreur")}
        refusees = frozenset(m["entree"] for m in index.values() if m["entree"] not in rendues)
    out = {}
    for k in choisir(entrees, n, refusees):
        e = entrees[k]
        for sans in CO.variantes(e):
            ident = k + ("" if sans is None else (" · sans taux" if sans else " · avec taux"))
            try:
                pdf, _r = RE.rendre(e, sans, releve=not (eteint or base))
                out[ident] = hashlib.sha1(pdf).hexdigest() if pdf else "refus : aucun PDF rendu"
            except Exception as err:  # noqa: BLE001
                out[ident] = f"refus : {type(err).__name__}"
    with open(sortie, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, sort_keys=True)
    os._exit(0)


if __name__ == "__main__":
    main()
