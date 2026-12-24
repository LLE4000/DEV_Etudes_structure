# -*- coding: utf-8 -*-
"""Charges sur plancher — les corrections du second audit (23/12/2026) : résistances et partages de charge.

Une section par constat. Chaque contrôle porte l'état du constat, son recalcul À LA MAIN (la docstring : valeurs, formule,
résultat — rien n'y est pris du moteur), ses bornes, et une RELATION générale balayée sur plusieurs états. Chaque contrôle
rougit quand on retire sa correction (essai fait sur une copie détachée du dépôt : docs/plancher/CHARGES_PLANCHER.md § 13).
Un calcul qui lève fait rougir le contrôle qui l'appelle, nommé.

    /usr/bin/python3.12 tests/test_audit2_plancher_moteur.py
"""
import copy
import math
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from plancher.charges import bibliotheque as BIB  # noqa: E402
from plancher.charges import etat as ET  # noqa: E402
from plancher.charges import methode as ME  # noqa: E402
from plancher.charges import modele as M  # noqa: E402
from plancher.charges import note as NT  # noqa: E402
from plancher.charges import verification as V  # noqa: E402
from plancher.charges.parametres import Parametres  # noqa: E402
import api_web.plancher as W  # noqa: E402

OK, KO = [], []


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


def pres(a, b, tol=1e-3):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def lignes(res, fam, morceau=""):
    return [v for v in res.get("verifications", []) if v["famille"] == fam and morceau in v["objet"]]


def note(*saisies):
    """Une note du site, faite par les MÊMES saisies que l'écran."""
    return W._faire(W.nouvel_etat(), *saisies)


def calc(e):
    return W._calculer(e, W._cas(e)).get("res") or {}


def ecran(e):
    """(taux, statut) du résumé de la note, tels que l'écran les écrit."""
    s = W.resultat(e)["resume"]
    return s["taux"], s["statut"]


def nu(h) -> str:
    """Le texte d'un fragment, sans balises, à l'espace ordinaire."""
    return " ".join(re.sub(r"<[^>]+>", " ", h).replace("\u00a0", " ").replace("\u202f", " ").split())


def pages(e) -> list:
    """Le texte de chaque page de la note PDF du cas ouvert (pymupdf), à l'espace ordinaire."""
    import pymupdf  # noqa: E402 — la lecture du PDF par une suite
    pdf = NT.generer_note(e, W._cas(e), {"nom_projet": "Essai", "date": "24/12/2026", "indice": "A"})
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return [" ".join(pg.get_text().split()) for pg in doc]


def etancon(P, x, y, sem="150", k=0):
    return ((["charges", "+"], "ponctuel"), (["charges", k, "P"], P), (["charges", k, "x"], x), (["charges", k, "y"], y),
            (["charges", k, "a"], sem), (["charges", k, "b"], sem))


# ------------------------------------------------------------------ BOIS-01 · prédalle dont la chape n'est pas durcie
print("\n=== BOIS-01 · prédalle sans chape durcie : jamais un taux, quelles que soient les charges ===")
PREDALLE = ((["plancher", "type"], "predalle"), (["plancher", "L"], "4"), (["plancher", "predalle", "As_inf"], "785"))
FRAICHE = ((["plancher", "predalle", "chape_durcie"], False),)
ETAIS = ((["plancher", "predalle", "portee_etayee"], "1,5"),)


def stock(q, *plus):
    return ((["charges", "+"], "surfacique"), (["charges", 0, "q"], q)) + plus


def b01_etats():
    """À ce stade, seule la peau préfabriquée de 60 mm travaille (d ≈ 40 mm, As 785 mm²/m, C30/37 : αb = 12,96, μ = 0,1709) :
    par la méthode du module elle-même, min(12,96 × 0,1709 × 1000 × 40² / 10⁶ ; 785 × 500/1,15 × 0,9 × 40 / 10⁶) =
    min(3,54 ; 12,29) = 3,54 kN·m/m, pour 6 × 4²/8 = 12,0 kN·m/m sous le béton frais et 1 kN/m² — et non les
    52,2 kN·m/m de la dalle finie (785 × 434,8 × 0,9 × 170 / 10⁶). L'étude (§ 3.3) : pas de calcul."""
    vus = {}
    for q in (None, "0", "5", "20"):
        for etais in ((), ETAIS):
            dans_la_travee = ((["charges", 0, "x0"], "0"), (["charges", 0, "lx"], "1,4")) if q is not None and etais else ()
            e = note(*PREDALLE, *FRAICHE, *etais, *(stock(q, *dans_la_travee) if q is not None else ()))
            r, t = calc(e), ecran(e)
            vus[(q, bool(etais))] = (r.get("statut"), r.get("taux_max"), len(r.get("elements", [])), t)
    return all(s == "refus" and tm is None and n == 0 and t[0] is None and t[1] == "À compléter" for s, tm, n, t in vus.values()), vus


essai("BOIS-01 · chape non durcie, sans charge ou sous un stock de 0 à 20 kN/m², avec et sans étais : avant « Conforme · 23 % » "
      "à « · 42 % » (M_adm de la dalle finie, 52,2 kN·m/m) → après aucun taux, un refus", b01_etats)


def b01_message():
    e = note(*PREDALLE, *FRAICHE, *stock("5"))
    h = nu(W.resultat(e)["resultat"])
    p1, p2 = pages(e)
    return ("tables d'étaiement du fabricant" in h and "ne garder que des stocks" not in h and "HORS PÉRIMÈTRE" in p1 and "CONFORME" not in p1
            and "avant durcissement de la chape, pas de calcul" in p2 and "charges surfaciques de bétonnage" not in p2, (h[:400], p1[:200]))


essai("BOIS-01 · l'écran renvoie aux tables d'étaiement sans conseiller de ne garder que des stocks ; la note : avant « CONFORME · η max "
      "42 % » → après « HORS PÉRIMÈTRE », et la méthode dit « pas de calcul »", b01_message)


def b01_case():
    """La relation : cocher ou décocher « Chape durcie » ne peut jamais rendre le même résultat chiffré."""
    memes = []
    for plus in ((), stock("5"), stock("0"), etancon("20", "2", "4,8")):
        durcie, fraiche = calc(note(*PREDALLE, *plus)), calc(note(*PREDALLE, *FRAICHE, *plus))
        if durcie.get("taux_max") is None or durcie.get("taux_max") == fraiche.get("taux_max"):
            memes.append((len(plus), durcie.get("taux_max"), fraiche.get("taux_max")))
    return not memes, memes


essai("BOIS-01 · relation : la case « Chape durcie » change toujours le résultat (avant : les mêmes nombres, cochée ou non)", b01_case)


print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, str(info)[:300])
sys.exit(1 if KO else 0)
