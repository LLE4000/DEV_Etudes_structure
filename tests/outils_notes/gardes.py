# -*- coding: utf-8 -*-
"""Le TRONC COMMUN des quatre gardes de classe des notes (lot DH, G1) : le corpus, le juge de la garde, son registre —
le même chemin pour les suites et pour l'outil qui écrit les registres (``ecrire_registres.py``).

Chaque suite (``tests/test_<garde>.py``) :
1. assure le corpus (``corpus.assurer`` : généré une fois sous l'empreinte du code, puis lu) ;
2. juge chaque document (le juge de la garde, ``juge_*.py``) ;
3. compare ses fautes au registre : aucune faute nouvelle, aucune entrée qui ne se reproduit plus ;
4. dit les comptes, par motif et par correction du plan."""
import collections
import os
import sys
import time

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ICI))

from outils_notes import corpus as CO  # noqa: E402
from outils_notes import registre as RG  # noqa: E402
from outils_notes import juge_coupures, juge_dessins, juge_point, juge_sans_taux  # noqa: E402

JUGES = {"coupures_notes": juge_coupures, "textes_dessins": juge_dessins, "sans_taux_valeurs": juge_sans_taux,
         "point_decimal_notes": juge_point}


def fautes(nom, m):
    """Les fautes de la garde ``nom`` sur tout le corpus : [(document, motif, texte, page, correction)]."""
    J = JUGES[nom]
    out = []
    avec = {}
    docs = list(CO.documents(m))
    if nom == "sans_taux_valeurs":
        avec = {d.meta["entree"]: d for d in docs if d.meta.get("sans") is False}
    for d in docs:
        a = avec.get(d.meta["entree"]) if (nom == "sans_taux_valeurs" and d.meta.get("sans")) else None
        fs = J.fautes(d, a) if nom == "sans_taux_valeurs" else J.fautes(d)
        for motif, texte, page, _ou in fs:
            corr = J.correction(d, motif, texte) if nom == "point_decimal_notes" else J.correction(d, motif)
            out.append((d.id, motif, texte, page, corr))
        for x in (d, a):                                 # (la lecture d'un document n'est gardée que le temps de le juger)
            if x is not None:
                x._rel = x._lec = None
    return out, docs


def sources_vides(docs):
    """Les sources du corpus qui n'ont donné aucune note (une suite qui ne fait plus de note, une sonde cassée)."""
    vues = collections.Counter(d.meta.get("source") for d in docs)
    attendues = [s + ".py" for s in CO.SUITES_A3 + CO.SUITES_AUTRES] + ["cas.py"]
    return [s for s in attendues if not vues.get(s)]


def jouer(nom, chk, dire=print):
    """Le corps d'une garde : rend (fautes en entrées, registre, nouvelles, disparues, manifeste)."""
    t0 = time.time()
    m = CO.assurer(dire)
    t1 = time.time()
    dire(f"corpus {m['cle_rendus']}/{m['cle_lectures']} : {m['documents']} documents ({m['refus']} refus), "
         f"{'GÉNÉRÉ' if m['a_froid'] else 'lu dans le cache'} en {t1 - t0:.0f} s "
         f"(sonde {m['duree_sonde']:.0f} s, rendu {m['duree_rendu']:.0f} s, lecture {m['lecture']['duree_lecture']:.0f} s "
         "à la génération)")
    fs, docs = fautes(nom, m)
    t2 = time.time()
    dire(f"jugement : {len(docs)} documents en {t2 - t1:.0f} s")
    actuelles = RG.entrees(fs)
    registre = RG.charger(nom)
    if m.get("partiel"):
        presents = {d.id for d in docs}
        registre = [e for e in registre if e["document"] in presents]
        dire(f"CORPUS PARTIEL ({len(docs)} documents) : le registre n'est comparé que sur ces documents "
             f"({len(registre)} entrées)")
    else:
        vides = sources_vides(docs)
        chk(f"le corpus est fait par les suites : {len(docs)} documents, chaque source en donne "
            f"({len(CO.SUITES_A3)} suites A3, {len(CO.SUITES_AUTRES)} autres, les cas de référence de "
            f"{', '.join(CO.REFERENCES)})", not vides and len(docs) > 1000, vides)
    nouvelles, disparues = RG.comparer(actuelles, registre)
    return actuelles, registre, nouvelles, disparues, m


def bilan(nom, actuelles, registre, dire=print):
    dire(f"\n=== {nom} : {len(actuelles)} fautes ({len(registre)} au registre)")
    for k, v in sorted(RG.comptes(actuelles, "motif").items(), key=lambda x: -x[1]):
        dire(f"  {v:6d}  {k}")
    dire("  — par correction du plan :")
    for k, v in sorted(RG.comptes(actuelles, "correction").items(), key=lambda x: -x[1]):
        dire(f"  {v:6d}  {k}")
    docs = {e["document"] for e in actuelles}
    dire(f"  — {len(docs)} documents fautifs")
