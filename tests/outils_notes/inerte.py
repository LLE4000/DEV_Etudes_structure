# -*- coding: utf-8 -*-
"""Le relevé des textes est INERTE (lot DH, G1) : une note est identique À L'OCTET, relevé allumé ou éteint — et, sur une
racine d'avant les crochets (``--base``), crochets posés ou non.

    python3.12 tests/outils_notes/inerte.py <entrees.pkl> <n> <sortie.json> [--base <racine d'avant>] [--eteint]

Prend ``n`` entrées du corpus, de genres et de générateurs différents (le choix est fixe : le premier identifiant de
chaque générateur, puis les suivants, tour à tour), et écrit {identifiant: empreinte SHA-1 du PDF} — rendu relevé
ALLUMÉ par défaut, ÉTEINT avec ``--eteint`` ; ``--base`` rend sur une autre racine (le relevé n'y existe pas : rien n'est
allumé ; la racine d'avant doit porter une copie de ``tests/outils_notes``). Comparer deux sorties dit si les octets sont
les mêmes."""
import hashlib
import json
import os
import pickle
import sys


def choisir(entrees, n):
    par = {}
    for k in sorted(entrees):
        par.setdefault(entrees[k]["cible"] + "|" + (entrees[k].get("module_appelant") or ""), []).append(k)
    out, tour = [], 0
    while len(out) < n and any(len(v) > tour for v in par.values()):
        for g in sorted(par):
            if len(par[g]) > tour and len(out) < n:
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
    if base:
        os.chdir(base)
    with open(entrees_f, "rb") as fh:
        entrees = pickle.load(fh)
    out = {}
    for k in choisir(entrees, n):
        e = entrees[k]
        for sans in ((False, True) if e["a3"] else (None,)):
            ident = k + ("" if sans is None else (" · sans taux" if sans else " · avec taux"))
            try:
                if eteint or base:
                    fn = RE._cible(e)
                    a, kw = pickle.loads(e["args"])
                    import inspect
                    ba = inspect.signature(fn).bind(*a, **kw)
                    for p in RE._PARAMS_CHEMIN:
                        if p in ba.arguments:
                            ba.arguments[p] = None
                    for k_, v in list(ba.arguments.items()):
                        ba.arguments[k_] = RE._fige(v)
                    if sans is not None and "infos" in inspect.signature(fn).parameters:
                        ba.arguments["infos"] = dict(ba.arguments.get("infos") or {}, sans_taux=sans)
                    pdf = RE._pdf_de(fn(*ba.args, **ba.kwargs))
                else:
                    pdf, _r = RE.rendre(e, sans)
                out[ident] = hashlib.sha1(pdf).hexdigest() if pdf else None
            except Exception as err:  # noqa: BLE001
                out[ident] = f"refus : {type(err).__name__}"
    with open(sortie, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, sort_keys=True)
    os._exit(0)


if __name__ == "__main__":
    main()
