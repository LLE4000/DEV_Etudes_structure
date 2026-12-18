# -*- coding: utf-8 -*-
"""Le TRONC COMMUN des quatre gardes de classe des notes (lot DH, G1) : le corpus, le juge de la garde, son registre —
le même chemin pour les suites et pour l'outil qui écrit les registres (``ecrire_registres.py``).

Chaque suite (``tests/test_<garde>.py``) :
1. assure le corpus (``corpus.assurer`` : généré une fois sous l'empreinte du code, puis lu) ;
2. juge chaque document (le juge de la garde, ``juge_*.py``) ;
3. compare ses fautes au registre : aucune faute nouvelle, aucune entrée qui ne se reproduit plus, un registre qui n'a
   pas grandi depuis le commit qui l'a créé (``registre.grandit``, lu par git) ;
4. garde le CORPUS lui-même (``tests/donnees/registres/corpus_notes.json``, constat de relecture du 16/12/2026) : chaque
   document attendu est là (un document PERDU — une suite qui plante à mi-chemin, un crochet qui fait refuser une note —
   rougit), chaque refus est un refus attendu, chaque suite source a fini avec le code 0 sous la sonde, aucune suite
   source n'a chargé un fichier hors de la clé du corpus ;
5. dit les comptes, par motif et par correction du plan."""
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


CORPUS = os.path.join(os.path.dirname(ICI), "donnees", "registres", "corpus_notes.json")


def fautes(nom, m, sortes=None):
    """Les fautes de la garde ``nom`` sur tout le corpus : [(document, motif, texte, page, correction, genre, origine
    [, lu])] — « lu » (le contexte tel quel, chiffres compris) pour les gardes qui identifient une faute par son contexte
    dans son texte entier (le point, les notes sans les taux : ``texte_entier``) ; ``sortes`` (un Counter) reçoit d'où
    vient chacun de ces textes entiers."""
    J = JUGES[nom]
    out = []
    avec = {}
    docs = list(CO.documents(m))
    if nom == "sans_taux_valeurs":
        avec = {d.meta["entree"]: d for d in docs if d.meta.get("sans") is False}
    for d in docs:
        a = avec.get(d.meta["entree"]) if (nom == "sans_taux_valeurs" and d.meta.get("sans")) else None
        fs = J.fautes(d, a) if nom == "sans_taux_valeurs" else J.fautes(d)
        for motif, texte, page, ou in fs:
            if nom == "point_decimal_notes":
                corr = J.correction(d, motif, texte, ou)
            else:
                corr = J.correction(d, motif)
            f = (d.id, motif, texte, page, corr, d.meta.get("genre"), d.meta.get("origine"))
            if isinstance(ou, dict) and "lu" in ou:
                f += (ou["lu"],)
                if sortes is not None:
                    sortes[ou.get("sorte")] += 1
            out.append(f)
        for x in (d, a):                                 # (la lecture d'un document n'est gardée que le temps de le juger)
            if x is not None:
                x._rel = x._lec = None
    return out, docs


def sources_vides(docs):
    """Les sources du corpus qui n'ont donné aucune note (une suite qui ne fait plus de note, une sonde cassée)."""
    vues = collections.Counter(d.meta.get("source") for d in docs)
    attendues = [s + ".py" for s in CO.SUITES_A3 + CO.SUITES_AUTRES] + ["cas.py"]
    return [s for s in attendues if not vues.get(s)]


def attendus():
    """La liste versée des documents attendus et des refus attendus ({"documents": […], "refus": {id: motif}}), ou None."""
    import json
    if not os.path.exists(CORPUS):
        return None
    with open(CORPUS, encoding="utf-8") as fh:
        return json.load(fh)


def etat_du_corpus(m):
    """(documents présents, refus {id: motif}) du corpus ``m``."""
    import json
    with open(os.path.join(m["dossier_rendus"], "docs", "index.json"), encoding="utf-8") as fh:
        index = json.load(fh)
    presents = sorted(k for k, v in index.items() if not v.get("erreur"))
    refus = {k: v["erreur"].split(":")[0] for k, v in index.items() if v.get("erreur")}
    return presents, refus


def controler_corpus(m, chk, dire=print):
    """Les contrôles du CORPUS (un corpus entier) : documents perdus, refus nouveaux, codes des suites, fichiers chargés."""
    presents, refus = etat_du_corpus(m)
    att = attendus()
    chk("la liste des documents attendus est versée (tests/donnees/registres/corpus_notes.json)", att is not None, CORPUS)
    if att is not None:
        perdus = sorted(set(att["documents"]) - set(presents))
        chk(f"aucun document attendu n'est PERDU ({len(att['documents'])} attendus, {len(presents)} rendus)", not perdus,
            perdus[:20])
        nouveaux_refus = sorted(k for k, v in refus.items() if att["refus"].get(k) != v)
        chk(f"aucun refus nouveau ({len(refus)} refus, {len(att['refus'])} attendus)", not nouveaux_refus,
            [(k, refus[k]) for k in nouveaux_refus[:20]])
        neufs = sorted(set(presents) - set(att["documents"]))
        if neufs:
            dire(f"     ({len(neufs)} document(s) neuf(s), pas encore dans la liste : "
                 "tests/outils_notes/ecrire_registres.py --documents les y verse — " + ", ".join(neufs[:5]) + ")")
    codes = m.get("codes_suites") or {}
    mauvais = {k: v for k, v in codes.items() if v != 0}
    chk(f"chaque suite source a fini avec le code 0 sous la sonde ({len(codes)} sources) — une suite rouge ou "
        "interrompue perd ses notes (reconstruire les paquets si elle les lit)", codes and not mauvais, mauvais)
    hors = sorted(f for f in (m.get("fichiers_charges") or []) if CO.hors_cle(f) and not f.startswith("tests/outils_notes/"))
    chk("aucune suite source ne charge un fichier hors de la clé du corpus (une garde, un registre, l'oracle)", not hors,
        hors[:20])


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
        dire(f"CORPUS PARTIEL ({len(docs)} documents) : le registre n'est comparé que sur ces documents "
             f"({sum(1 for e in registre if e['document'] in presents)} entrées)")
    else:
        vides = sources_vides(docs)
        chk(f"le corpus est fait par les suites : {len(docs)} documents, chaque source en donne "
            f"({len(CO.SUITES_A3)} suites A3, {len(CO.SUITES_AUTRES)} autres, les cas de référence de "
            f"{', '.join(CO.REFERENCES)})", not vides and len(docs) > 1000, vides)
        controler_corpus(m, chk, dire)
    # le registre ENTIER contre celui du commit qui l'a créé — sur un corpus partiel aussi : une entrée ajoutée à la main
    # se voit quel que soit le corpus jugé
    g = RG.grandit(nom, registre)
    if g is None:
        dire(f"     (registre {nom}.json pas encore versé : le contrôle « il ne grandit pas » attend son commit)")
    else:
        chk(f"{nom} : le registre n'a pas grandi depuis sa création (git) — {len(g)} faute(s) en trop", not g,
            [f"{k} ×{n} (création : {o})" for k, n, o in g[:15]])
    if m.get("partiel"):
        registre = [e for e in registre if e["document"] in presents]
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


# ------------------------------------------------------------------ l'essai « texte en travers » (constat du 16/12/2026)
def page_essai():
    """Un PDF d'une page fait ici (reportlab) : des textes COUCHÉS et EN TRAVERS (tournés de 90° et de −90°), tels que
    ``lecture_pdf`` les lit — la mutation « texte en travers » de la relecture, gardée dans la suite : une cote, une
    étiquette tournée se lisent comme le reste. Rend la lecture de la page."""
    import io
    from reportlab.pdfgen import canvas
    from outils_notes import lecture_pdf as LP
    b = io.BytesIO()
    c = canvas.Canvas(b, pagesize=(400, 300), invariant=1)
    c.setFont("Helvetica", 9)
    c.drawString(20, 270, "témoin couché : marge 85 % et f = 2.5 m")
    for ang, x, y, t in ((90, 120, 40, "taux 85 % et e = 1.5 m"), (-90, 260, 260, "cote 569.6 mm")):
        c.saveState()
        c.translate(x, y)
        c.rotate(ang)
        c.drawString(0, 0, t)
        c.restoreState()
    c.showPage()
    c.save()
    vide = {"zones": [], "textes": [], "lignes": [], "replis": [], "tronques": []}
    return LP.lire(b.getvalue(), vide)


class _DocEssai:
    """Un document du corpus fait de la page d'essai (pour les juges)."""

    def __init__(self, lecture, sans=None):
        self.lecture, self.id = lecture, "essai:en travers"
        self.meta = {"genre": "essai", "sans": sans, "entree": "essai"}
        self.releve = {"zones": [], "textes": [], "lignes": [], "replis": [], "tronques": []}
