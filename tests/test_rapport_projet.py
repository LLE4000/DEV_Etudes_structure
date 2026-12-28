# -*- coding: utf-8 -*-
"""Le DOCUMENT d'une note d'assemblages : page(s) de garde et sommaire + récapitulatif + notes assemblées + signets.

(27/12/2026, migration vers le seul site, étape 3.) Cette suite contrôlait le RAPPORT de la page projet de Streamlit
(``rapport_projet.generer_rapport``), retiré avec l'application. Le site compose le même document
(``api_web/note_assemblages.document``, par le routeur comme le navigateur) avec les MÊMES fonctions de
acier/rapport_projet.py — ``lignes_sommaire``, ``pages_recap``, ``ligne_recap_sommaire``, ``garde``, ``_recap``,
``infos_note``, ``etat_de`` : la suite contrôle désormais ce document-là, sur les mêmes assemblages et avec les mêmes
attentes. Deux points sont partis avec ce que seul Streamlit offrait : la page d'erreur d'un assemblage dont le calcul
échoue (le site REFUSE une telle note : tests/test_note_assemblages.py § 5) et le bouton 📄 de la page projet
(docs/site/mesures/2026-12-27_retrait_streamlit.md en tient le compte). Les numéros sont ceux d'avant le retrait.

Chaque garantie rougit si on la retire :
  1. DOCUMENT : trois assemblages (un par type) → 1 garde, 1 page de
     récapitulatif, puis la note de chacun (pages comptées sur les PDF
     produits) ; sommaire avec repères et numéros de page exacts ;
     récapitulatif (repère, type, profilés, taux, dimensionnante, état) ; un
     signet par partie ; le cartouche de chaque note porte le repère.
  2. DÉBORDEMENT : quatorze assemblages → le sommaire continue sur une
     deuxième page de garde, les numéros de page en tiennent compte.
  5. NOTE MIXTE (lot 5) : les SEPT types du registre dans un même document —
     8 signets aux bonnes pages, le cas d'appui dans la ligne de chaque attache
     poutre–poteau, et un récapitulatif à DEUX lignes par assemblage où ni le
     type, ni les profilés, ni la dimensionnante ne sortent coupés.
  La garde Poutre/Dalle reste identique : tests/test_export_pdf_ndc.py.

  (12/12/2026, lot NA3, le harnais SUIT) Les huit types sont en A3 : TOUT document
  est ENTIER en A3 paysage (garde, récapitulatif, notes) ; la note d'un
  assemblage a ses pages de calcul puis son plan de principe ; le sommaire de
  la garde ne donne que le titre et la page (la description, le taux et l'état
  sont au récapitulatif, le taux à une décimale) — acier/assemblages/note_a3.py,
  tests/test_note_a3.py.

Lancement : python3 tests/test_rapport_projet.py (depuis la racine).
"""
import base64
import copy
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier import rapport_projet as rp  # noqa: E402
from acier import registre  # noqa: E402
from api_web import registre as registre_site  # noqa: E402
from api_web import routeur as RT  # noqa: E402

registre_site.module("assemblages")
from api_web import assemblages as A  # noqa: E402
from api_web import note_assemblages as NA  # noqa: E402

OK, KO = [], []


def compact(s):
    """Le texte des titres est dessiné avec un espacement de lettres : pymupdf le
    relit « S O M M A I R E » ; on compare sans blancs."""
    return re.sub(r"\s+", "", s)


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


def asm(cle, rep, **saisies):
    """Un assemblage de la configuration ``cle``, au repère ``rep``, saisi comme à l'écran du site (``modifier``)."""
    e = {"version": 1, "assemblages": [A.nouvel_assemblage(cle, rep)], "actif": 0}
    for k, v in saisies.items():
        msg = A.modifier(e, ["v", k], v)
        assert msg is None, (cle, k, v, msg)
    return e["assemblages"][0]


def note_de(els):
    """La note du site qui porte ces assemblages."""
    return {"version": 1, "assemblages": [copy.deepcopy(e) for e in els], "actif": 0}


def document(els, infos=None):
    """Le PDF de la note, par le routeur (comme le navigateur)."""
    r = json.loads(RT.traiter(json.dumps({"module": "assemblages", "action": "telecharger", "etat": note_de(els),
                                          "quoi": "note_pdf", "infos": infos if infos is not None else INFOS_SITE})))
    assert r.get("ok"), r.get("erreur")
    return base64.b64decode(r["fichier"]["base64"])


# les informations de la note telles que le site les porte, et telles que le document les lit (``infos_projet``)
INFOS_SITE = {"nom": "Hall", "chantier": "Reamenagement", "date": "30/10/2026", "indice": "B"}
INFOS = NA.infos_projet(INFOS_SITE)
chk("les informations de la note du site donnent celles du document (projet, partie, date, indice)",
    INFOS == {"nom_projet": "Reamenagement", "partie": "Hall", "date": "30/10/2026", "indice": "B"}, str(INFOS))


def a3_paysage(doc):
    """Toutes les pages en A3 paysage."""
    return all(abs(pg.rect.width - 1190.55) < 1 and abs(pg.rect.height - 841.89) < 1 for pg in doc)


def debuts(pages, premiere=3):
    """Les premières pages des notes, quand la première commence à ``premiere``."""
    out = []
    for n in pages:
        out.append(premiere)
        premiere += n
    return out


# ================================================================
print("=== 1. Rapport : garde + récapitulatif + notes + signets ===")
els = [asm("platine_about", "A1", V_Ed=180), asm("plat_ame", "A2"), asm("doubles_cornieres", "A3", V_Ed=400)]
elems = NA.elements(note_de(els), INFOS)
pages = [n for (_e, _info, _pdf, n) in elems]
infos_ = [info for (_e, info, _pdf, _n) in elems]
chk("trois notes produites, trois pages chacune aujourd'hui (deux de calcul, le plan de principe), états ok / ok / ko, "
    "taux et dimensionnante", pages == [3, 3, 3] and infos_[2]["etat"] == "ko" and infos_[0]["etat"] in ("ok", "att")
    and infos_[1]["etat"] in ("ok", "att") and infos_[2]["eta"] > 1 and infos_[2]["gov"], f"{pages} {infos_}")
pdf = document(els)
doc = pymupdf.open(stream=pdf, filetype="pdf")
chk("pages = 1 garde + 1 récapitulatif + Σ notes", doc.page_count == 2 + sum(pages), str(doc.page_count))
chk("toutes les pages en A3 paysage : garde, récapitulatif, notes", a3_paysage(doc))
garde = doc[0].get_text()
chk("garde : bureau, titre, cartouche du projet", "Bureaud'ÉtudesValens" in compact(garde)
    and "Assemblagesmétalliques" in compact(garde) and "Reamenagement" in garde and "Hall" in garde and "30/10/2026" in garde)
D1 = debuts(pages)
chk("sommaire : récapitulatif en tête (sans numéro), repères et types — la description au récapitulatif",
    all(s in garde for s in ("Récapitulatif des assemblages", "A1 — Platine d'about (hauteur partielle)",
                             "A2 — Plat d'âme soudé (fin plate)", "A3 — Doubles cornières d'âme"))
    and "04\n" not in garde and "V = 180 kN" not in garde)
chk(f"sommaire : numéros de page exacts (2, {', '.join(map(str, D1))})", all(f"page {n}" in garde for n in [2] + D1)
    and all(f"page {n}" not in garde for n in range(3, D1[-1]) if n not in D1))
recap = doc[1].get_text()
chk("récapitulatif : titre, une ligne par assemblage avec taux, dimensionnante et état",
    "Récapitulatifdesassemblages" in compact(recap) and all(s in recap for s in ("A1", "A2", "A3", "Doubles cornières d'âme"))
    and infos_[2]["taux"] in recap and "NON VÉRIFIÉ" in recap and "V = 180 kN" in recap
    and (infos_[2]["gov"][:20] in recap or "…" in recap), recap[:300])
toc = doc.get_toc()
chk("un signet par partie, sur la première page de chacune",
    toc == [[1, "Récapitulatif", 2], [1, "A1 — Platine d'about (hauteur partielle)", D1[0]],
            [1, "A2 — Plat d'âme soudé (fin plate)", D1[1]], [1, "A3 — Doubles cornières d'âme", D1[2]]], str(toc))
chk("chaque note porte son repère dans son en-tête (partie · repère)",
    all(f"Hall · A{i + 1}" in doc[d - 1].get_text() for i, d in enumerate(D1)), doc[2].get_text()[:200])
chk("métadonnées du PDF", doc.metadata.get("title") == "Note de calcul — Assemblages métalliques")
chk("infos de la note sans partie projet : le repère seul", rp.infos_note({"nom_projet": "X"}, elems[0][0])["partie"] == "A1")

# ================================================================
print("\n=== 2. Débordement du sommaire ===")
pdf2 = document([asm("plat_ame", f"A{i + 1}") for i in range(14)])
doc2 = pymupdf.open(stream=pdf2, filetype="pdf")
g1, g2 = doc2[0].get_text(), doc2[1].get_text()
# (10/12/2026, le harnais SUIT) quatorze plats d'âme, un type converti : le rapport est ENTIER en A3 paysage
# (acier/assemblages/note_a3.py) — la garde et sa suite aussi ; les onze lignes du sommaire par page tiennent à la
# HAUTEUR de la page, celle de l'A4 portrait ; la note A3 du plat d'âme par défaut a trois pages (calcul, suite, plan)
toc2 = doc2.get_toc()
n_pa = toc2[2][2] - toc2[1][2]
chk("deux pages de garde (A3 paysage : le rapport n'a que des plats d'âme), « SOMMAIRE (suite) » sur la seconde",
    all(abs(doc2[i].rect.width - 1190.55) < 1 and abs(doc2[i].rect.height - 841.89) < 1 for i in range(doc2.page_count))
    and "SOMMAIRE(suite)" in compact(g2) and "SOMMAIRE(suite)" not in compact(g1))
chk("récapitulatif + 10 entrées sur la première page, 4 sur la suite", "10\n" in g1 and "11\n" in g2
    and "11\n" not in g1 and "A11" in g2 and "A14" in g2)
chk("récapitulatif page 3, première note page 4, numéros et signets cohérents (3 pages par note A3)", "page 3" in g1
    and "page 4" in g1 and n_pa == 3 and f"page {4 + 13 * n_pa}" in g2 and doc2.page_count == 3 + 14 * n_pa
    and toc2[0] == [1, "Récapitulatif", 3] and toc2[1][2] == 4 and toc2[-1][2] == 4 + 13 * n_pa
    and all(toc2[i + 1][2] - toc2[i][2] == n_pa for i in range(1, 14)), (n_pa, toc2[-1], doc2.page_count))
chk("le récapitulatif est bien page 3", "Récapitulatifdesassemblages" in compact(doc2[2].get_text()))

# ================================================================
print("\n=== 5. Projet MIXTE : les SEPT types assemblés (lot 5) ===")
# Le harnais SUIT : il n'assemblait que trois types sur quatre. Un rapport
# réel mélange les sept — deux familles de poutre et le pied de poteau.
TYPES = [a.id for f in registre.FAMILLES for a in f.assemblages]
els_m = [asm(t, f"A{i + 1}") for i, t in enumerate(TYPES)]
INFOS_M_SITE = {"nom": "Ossature niveau 1", "chantier": "Halle logistique Valens", "date": "02/11/2026", "indice": "A"}
INFOS_M = NA.infos_projet(INFOS_M_SITE)
elems_m = NA.elements(note_de(els_m), INFOS_M)
pages_m = [n for (_e, _i, _p, n) in elems_m]
chk("sept notes produites — leurs pages de calcul puis le plan de principe : trois pages, deux pour la platine sur "
    "poteau et le pied de poteau (une page de calcul) —, aucun calcul impossible",
    len(elems_m) == 7 and pages_m == [3, 3, 3, 3, 3, 2, 2]
    and all(i["etat"] in ("ok", "att") for (_e, i, _p, _n) in elems_m), str(pages_m))
pdfm = document(els_m, INFOS_M_SITE)
docm = pymupdf.open(stream=pdfm, filetype="pdf")
chk(f"{2 + sum(pages_m)} pages : 1 garde + 1 récapitulatif + les sept notes, toutes en A3 paysage",
    docm.page_count == 2 + sum(pages_m) and a3_paysage(docm), str(docm.page_count))
tocm = docm.get_toc()
DM = debuts(pages_m)
chk(f"huit signets : le récapitulatif puis A1 à A7, aux pages 2, {', '.join(map(str, DM))}",
    [t[2] for t in tocm] == [2] + DM and tocm[0][1] == "Récapitulatif"
    and [t[1].split(" — ")[0] for t in tocm[1:]] == [f"A{i}" for i in range(1, 8)], str(tocm))
gardem = docm[0].get_text()
chk("sommaire : les sept titres de type, dans l'ordre du registre",
    all(f"A{i + 1} — " + registre.trouver(t)[1].titre in gardem for i, t in enumerate(TYPES)),
    str([t for i, t in enumerate(TYPES) if f"A{i + 1} — " + registre.trouver(t)[1].titre not in gardem]))
chk("sommaire : le titre et la page seulement — le CAS D'APPUI et l'effort sont au récapitulatif (ci-dessous)",
    "IPE 400 sur HEB 300 (sur l'aile) · V = 200 kN" not in gardem and "HEA 300 sur HEA 400 · V = 125 kN" not in gardem)
recapm = docm[1].get_text()
chk("récapitulatif : une seule page, les sept repères et les sept taux",
    "Récapitulatifdesassemblages" in compact(recapm)
    and all(f"A{i}" in recapm for i in range(1, 8))
    and recapm.count("%") >= 7, recapm[:200])
chk("récapitulatif : chaque assemblage tient sur DEUX lignes — profilés, efforts ET "
    "dimensionnante, sans « … » sur les six attaches de poutre",
    # (NA4 7/7, suit le kit : un seul dessin du récapitulatif, « dimensionnant : » — acier/note_a3/recapitulatif)
    recapm.count("dimensionnant :") == 7
    and recapm.count("IPE 400 sur HEB 300 (sur l'aile) · V = 200 kN · dimensionnant :") == 3
    and recapm.count("HEA 300 sur HEA 400 · V = 125 kN · dimensionnant :") == 3,
    recapm[:400])
chk("récapitulatif : le titre long du type n'est plus coupé",
    "Platine d'about (hauteur partielle) sur poteau" in recapm
    and "Doubles cornières d'âme sur poteau" in recapm, recapm[:400])
chk("chaque note porte son repère dans son en-tête",
    all(f"Ossature niveau 1 · A{i + 1}" in docm[d - 1].get_text() for i, d in enumerate(DM)),
    str([i + 1 for i, d in enumerate(DM) if f"Ossature niveau 1 · A{i + 1}" not in docm[d - 1].get_text()]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
