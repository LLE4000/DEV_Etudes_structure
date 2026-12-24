# -*- coding: utf-8 -*-
"""Charges sur plancher — les états, les positions admissibles, les répartiteurs et les saisies : corrections du recalcul du
24/12/2026 (docs/plancher/CHARGES_PLANCHER.md § 13).

Une section par constat. Chaque contrôle écrit dans son intitulé l'ANCIEN et le NOUVEAU résultat, sur l'état du constat ; la
section balaie ensuite la RELATION générale sur plusieurs états, et chacune ROUGIT si l'on retire la correction (mutations jouées
sur une copie du dépôt, une correction retirée à la fois). Les nombres attendus sont refaits ici à la main, dans la docstring du
contrôle, sans lire le moteur.

Lancement : python3 tests/test_recalcul_plancher_ecran.py (depuis la racine).
"""
import contextlib
import copy
import html
import json
import math
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from plancher.charges import etat as ET  # noqa: E402
from plancher.charges import note as NT  # noqa: E402
from plancher.charges import operations as OP  # noqa: E402
from plancher.charges import verification as V  # noqa: E402
import api_web.plancher as W  # noqa: E402

OK, KO = [], []
E18 = " · Ergon 2018"


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + ("" if cond else f"   [{str(info)[:600]}]"))


def essai(nom, f):
    """Un contrôle dont le calcul peut lever : l'exception le fait rougir, sous son nom. ``f`` rend (condition, info)."""
    try:
        cond, info = f()
    except Exception as ex:  # noqa: BLE001
        cond, info = False, repr(ex)
    chk(nom, bool(cond), info)


@contextlib.contextmanager
def remplace(obj, nom, valeur):
    """``obj.nom`` remplacé le temps d'un contrôle, puis remis."""
    ancien = getattr(obj, nom)
    setattr(obj, nom, valeur)
    try:
        yield
    finally:
        setattr(obj, nom, ancien)


def pres(a, b, tol=1e-3):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def lu(h) -> str:
    """Ce que l'œil lit d'un fragment HTML : sans balises, les espaces réduits (insécables et fines comprises)."""
    t = re.sub(r"<style.*?</style>", " ", h, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)).replace("\u00a0", " ").replace("\u202f", " ")).strip()


def note(*saisies):
    """Une note neuve et les saisies de l'écran ; une saisie refusée fait lever (l'état d'essai est faux)."""
    return W._faire(W.nouvel_etat(), *saisies)


def cas(e):
    return ET.cas_actif(e)


def calc(e):
    return W._calculer(e, cas(e)).get("res") or {}


def etancon(P, x, y, sem="150", k=0):
    return [(["charges", "+"], "ponctuel"), (["charges", k, "P"], P), (["charges", k, "x"], x), (["charges", k, "y"], y),
            (["charges", k, "a"], sem), (["charges", k, "b"], sem)]


def hourdis(L, typ):
    return [(["plancher", "L"], L), (["plancher", "hourdis", "type_cat"], typ + E18)]


def tole(n, k=0):
    return (["appuis", k, "repartiteur"], f"plateau:Tôle acier S235 · {n}")


def pages(e) -> list:
    """Les pages de la note PDF (pymupdf), le texte de chacune d'un seul tenant."""
    import pymupdf  # noqa: E402 — la lecture du PDF par une suite
    pdf = NT.generer_note(e, cas(e), {"nom_projet": "Essai", "date": "24/12/2026", "indice": "A"})
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return [" ".join(pg.get_text().split()) for pg in doc]


# ------------------------------------------------------------------ « À vérifier » : une ligne non vérifiée qui empêche de conclure
print("\n=== À vérifier · une ligne non vérifiée qui empêche de conclure ===")
VRAI_HOURDIS = V._efforts_hourdis
MOTIF = "valeur du fournisseur à demander"


def avec_ligne(statut=V.NON_VERIFIE, **extra):
    """Le moteur, plus une ligne d'essai par élément H1 et H2 (sans taux)."""
    def f(h, patches, p, *a):
        els, vs, loc = VRAI_HOURDIS(h, patches, p, *a)
        return els, vs + [V._verif("tranchant", n, None, None, None, MOTIF, p, statut=statut, **extra) for n in ("H1", "H2")], loc
    return f


def a_verifier():
    """Note neuve (80 %, conforme) : deux lignes « non vérifiées » qui empêchent de conclure → le moteur les rend, l'écran dit
    « À vérifier » partout (verdict, bloc, pastille, résumé) et nomme le motif UNE fois ; la note ne dit pas « CONFORME »."""
    e = note()
    with remplace(V, "_efforts_hourdis", avec_ligne(a_verifier=True)):
        r, s = calc(e), W.resultat(e)
        n = NT.Calcul(e, cas(e))
        p1 = pages(e)[0]
    t = lu(s["resultat"])
    return (r["statut"] == "attention" and len(r["a_verifier"]) == 2 and s["resume"]["niveau"] == "v" and s["resume"]["statut"] == "À vérifier"
            and "À vérifier" in lu(s["statut_html"]) and "À vérifier · 80 %" in t and "Conforme" not in t and "Conforme" not in lu(s["statut_html"])
            and t.count(f"À vérifier — H1, H2 : {MOTIF}.") == 1
            and NT.libelle_statut(n.res)[0] == "À VÉRIFIER" and "À VÉRIFIER" in p1 and "CONFORME" not in p1
            and f"À vérifier avant de conclure — H1, H2 : {MOTIF}." in p1 and "Le plancher porte les charges" not in p1,
            (r.get("statut"), s["resume"], t[:300], p1[:300]))


def simple_non_verifie():
    """La même ligne SANS ``a_verifier`` (une valeur à transcrire, comme avant) : rien ne change, « Conforme · 80 % »."""
    e = note()
    with remplace(V, "_efforts_hourdis", avec_ligne()):
        r, s = calc(e), W.resultat(e)
    return r["statut"] == "ok" and r["a_verifier"] == [] and s["resume"]["statut"] == "Conforme", (r.get("statut"), s["resume"])


def ordre_du_resume():
    """Le résumé de la NOTE prend le cas le plus défavorable : non conforme, puis à vérifier, puis le plus chargé."""
    ok, av, nok = ({"statut": s, "taux_max": t, "a_verifier": a, "gouverne": {"famille": "flexion", "objet": "H1", "taux": t}}
                   for s, t, a in (("attention", 0.97, []), ("attention", 0.50, [1]), ("nok", 0.29, [])))
    e = {"cas": [{"nom": n} for n in ("A", "B", "C")]}
    vus = [W.resume_note(e, rs)["statut"] for rs in ([ok, av], [ok, av, nok], [ok, ok])]
    return vus == ["À vérifier", "Non conforme", "Conforme, attention"], vus


essai("une ligne « a_verifier » : le cas n'est jamais « Conforme » (écran, résumé, note), le motif est nommé une fois", a_verifier)
essai("une ligne simplement « non vérifiée » (valeur à transcrire) garde « Conforme » et sa ligne", simple_non_verifie)
essai("le résumé d'une note de plusieurs cas : non conforme, puis à vérifier, puis le plus chargé", ordre_du_resume)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
