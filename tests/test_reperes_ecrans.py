# -*- coding: utf-8 -*-
"""La garde des REPÈRES INTERNES À L'ÉCRAN (lot DH, étape 4, P11, K2.6 — décision du bureau du 19/12/2026, C16, D10 a).

Une décision, un chemin de fichier, le nom d'un module du site, « l'outil », « l'application », « Streamlit » s'écrivent
dans la DOC d'un module, jamais là où l'utilisateur lit. La garde des notes (tests/test_sans_taux_valeurs.py) ne lit que
les notes PDF ; celle-ci lit ce que l'œil lit à l'ÉCRAN — le texte visible, les infobulles, les messages, les options des
menus — par le routeur, comme l'écran :
  1. chaque cas de référence (tests/reference_refonte/cas.py) des modules de la part : bois, sol, âge du béton,
     flambement, Prix des grues, catalogue, choix de profilé ;
  2. chaque rubrique de chaque bibliothèque (``api_web/routeur.BIBLIOTHEQUES``), telle qu'elle s'ouvre.
Les motifs sont ceux du juge commun des notes (``tests/outils_notes/juge_sans_taux._REPERES``, importés : une source) ;
le texte est normalisé comme il le normalise. Deux motifs PROPRES à l'écran s'y ajoutent, nommés (``MOTIFS_ECRAN``) : le
juge ne voit qu'un chemin « x/y.py », et le regard sur les captures (22/12/2026) a trouvé « acier/donnees/profiles.json »
au pied d'une fenêtre du catalogue, « — bibliotheques.json », « acier/resistances.Fv_Rd » dans les bibliothèques,
« rdm/section_controle » au titre d'une annexe de note : un chemin du DÉPÔT de toute extension, un chemin d'un module du
dépôt sans extension. Des repères CONNUS qui ne sont pas à la part se nomment à part (``A_TRANCHER``), avec qui les
tranche : ils restent au relevé, et une entrée qui ne sert plus rougit. Ce qui n'est PAS un repère se nomme ici, PAR NATURE, avec sa raison
(``EXCLUSIONS``) ; une exclusion qui ne sert plus rougit (elle sort). Une rubrique hors du périmètre de la part se nomme
à part (``HORS_PERIMETRE``), avec la part qui la porte.

Avant (mesuré à cd0250f) : sol 273 lectures (« Reprise de Streamlit », « l'écran Streamlit »), Prix des grues 24
(« Présentation de l'outil »), catalogue 55 (« le module Barres (Eurocode 3) », « comme les modules Flambement et
Barres », « écran de référence : Streamlit », « (décision du bureau) »), bibliothèques 66 (chemins « acier/x.py »,
« modules Garde-corps et Cornière », « modules Poutre, Dalle, Prédalle »). Après : 0.

    python3.12 tests/test_reperes_ecrans.py
"""
import copy
import html
import importlib
import json
import os
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))
os.chdir(RACINE)

from api_web import routeur as RO  # noqa: E402
from outils_gardes import rejeu as RJ  # noqa: E402
from outils_notes import juge_sans_taux as JS  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:600]}"))


MODULES = ("bois", "sol", "age", "flambement", "prix_grues", "catalogue", "profil")
# ce qui n'est PAS un repère, PAR NATURE : (nom, motif sur le voisinage, raison)
EXCLUSIONS = (
    ("module de déformation", re.compile(r"\bmodule OEDOMÉTRIQUE\b"),
     "M, le module OEDOMÉTRIQUE (de déformation) d'une couche de sol : une grandeur mécanique, pas un module du site"),
    ("une couche sans module", re.compile(r"\bsans module\b"),
     "« 0,20 m sans module » : une épaisseur de sol SANS module de déformation (le titre qui suit commence par une capitale)"),
    ("lien vers un module", re.compile(r"\bOuvrir le module\b"),
     "le texte d'un LIEN qui ouvre un module : son nom est ce sur quoi l'on clique"),
)
# (lot DH, étape 4, P11) les motifs PROPRES à l'écran, en plus de ceux du juge commun (qui ne voit qu'un chemin « x/y.py ») :
# un chemin du DÉPÔT de toute extension, un chemin d'un MODULE du dépôt (« acier/resistances.Fv_Rd ») — jamais dans une
# adresse (« https://… ») : le motif ne commence pas après « / », « : », « . », « @ »
DOSSIERS_DU_DEPOT = ("acier", "api_web", "beton", "bois", "docs", "grues", "modules", "ndc_pdf", "outils", "plancher", "rdm",
                     "site", "sol", "tests", "tools", "wasm")
MOTIFS_ECRAN = (
    ("repère interne : chemin d'un fichier du dépôt (toute extension)",
     re.compile(r"(?<![\w/:.@-])[\w-]+(?:/[\w.-]+)+\.(?:py|json|js|mjs|md|csv|txt|pkl)\b")),
    ("repère interne : chemin d'un module du dépôt",
     re.compile(r"(?<![\w/:.@-])(?:" + "|".join(DOSSIERS_DU_DEPOT) + r")/[\w/.-]*\w")),
)
# des repères CONNUS, qui ne sont pas à la part : (nom, motif, raison et qui le tranche) — au relevé, hors de l'échec
A_TRANCHER = (
    ("la provenance du catalogue livré (sa méta « calcul » et « controle »)",
     re.compile(r"acier/profiles/familles\.calculer|docs/validation/profiles_(?:transcription|ipe750)_[\d-]+\.md"),
     "« Méthode et sources » du catalogue et les sources de la fiche d'un profilé citent la méta de acier/donnees/"
     "profiles.json, écrite par son générateur (tools/transcrire_profiles.py) et lue par tests/test_profiles_ipe750.py "
     "(la mesure d'une correction est dans « controle ») : en changer la forme est une décision de format — chef de lot"),
)
# une rubrique d'une AUTRE part : (bibliothèque, rubrique, raison) — elle entre à la garde à la fusion
HORS_PERIMETRE = (
    ("beton", "hourdis", "la bibliothèque Béton · hourdis est à P10 (décisions de l'étape 4 : « la bibliothèque Béton (hourdis) "
                         "est à P10 ») ; ses textes changent dans sa part"),
)
OPT = re.compile(r"<option\b[^>]*>(.*?)</option>", re.S)


def _textes(r, prefixe=""):
    """Ce que l'œil lit d'une réponse : écran, infobulles, messages, et le texte des options des menus."""
    its = [(s, t) for _ch, s, t in RJ.lus(r, prefixe) if s in ("écran", "infobulle", "message")]
    txt = json.dumps(r, ensure_ascii=False)
    its += [("option", html.unescape(re.sub(r"<[^>]+>", "", o))) for o in OPT.findall(txt)]
    return its


def _exclusion(voisinage):
    return next((nom for nom, rx, _r in EXCLUSIONS if rx.search(voisinage)), None)


def lire(textes, ou, fautes, servies):
    for surface, t in textes:
        t = JS.normaliser(t or "")
        vus = []                                   # (un même chemin vu par deux motifs ne compte qu'une fois)
        for motif, rx in tuple(JS._REPERES) + MOTIFS_ECRAN:
            for m in rx.finditer(t):
                if any(a < m.end() and m.start() < b for a, b in vus):
                    continue
                vus.append((m.start(), m.end()))
                vois = t[max(0, m.start() - 40):m.end() + 40]
                ex = _exclusion(vois)
                if ex:
                    servies[ex] = servies.get(ex, 0) + 1
                    continue
                connu = next((nom for nom, rx_, _r in A_TRANCHER if rx_.search(m.group(0))), None)
                if connu:
                    servies[connu] = servies.get(connu, 0) + 1
                    continue
                fautes.append((ou, surface, motif, m.group(0), vois.strip()))


def balayer(modules=MODULES, bibliotheques=True):
    """(fautes, exclusions servies, lectures) : chaque cas de référence des modules, chaque rubrique des bibliothèques."""
    fautes, servies, n = [], {}, 0
    M = RJ.cas_reference()
    for mod in modules:
        for cas in M.CAS.get(mod, []):
            etat, rep, _ = RJ.rejouer(mod, cas["pas"])
            if rep is None or not rep.get("ok") or etat is None:
                continue
            r = RJ.req(mod, {"action": "calculer", "etat": copy.deepcopy(etat)})
            tx = _textes(r)
            n += len(tx)
            lire(tx, f"{mod} · {cas['nom'][:50]}", fautes, servies)
    if bibliotheques:
        for bib, mm in RO.BIBLIOTHEQUES.items():
            for rub in importlib.import_module(mm).CLES:
                if any(b == bib and r_ == rub for b, r_, _x in HORS_PERIMETRE):
                    continue
                r = RJ.req(None, {"action": "consulter", "bibliotheque": bib, "rubrique": rub})
                tx = _textes(r, rub)
                n += len(tx)
                lire(tx, f"{bib}/{rub}", fautes, servies)
    return fautes, servies, n


if __name__ == "__main__":
    t0 = time.time()
    FAUTES, SERVIES, N = balayer()
    print(f"   {N} textes lus (écran, infobulles, messages, options) : {len(MODULES)} modules, toutes les rubriques des bibliothèques"
          f" (hors périmètre : {', '.join(b + '/' + r for b, r, _x in HORS_PERIMETRE)})")
    chk("aucun REPÈRE INTERNE là où l'utilisateur lit (une décision, un chemin de fichier, un module nommé, « l'outil », "
        "« l'application », « Streamlit ») — dans les cas de référence des modules et les rubriques des bibliothèques",
        N > 1000 and not FAUTES, FAUTES[:12])
    chk("chaque exclusion NOMMÉE sert encore (une exclusion qui ne sert plus sort)",
        all(SERVIES.get(nom) for nom, _rx, _r in EXCLUSIONS), {nom: SERVIES.get(nom, 0) for nom, _rx, _r in EXCLUSIONS})
    print("   à trancher, hors de la part : " + " ; ".join(f"{nom} ×{SERVIES.get(nom, 0)}" for nom, _rx, _r in A_TRANCHER))
    chk("chaque repère CONNU « à trancher » est encore là (corrigé, il sort de la liste)",
        all(SERVIES.get(nom) for nom, _rx, _r in A_TRANCHER), {nom: SERVIES.get(nom, 0) for nom, _rx, _r in A_TRANCHER})
    chk("les motifs sont ceux du juge commun des notes (importés, une source)", len(JS._REPERES) >= 8
        and any("Streamlit" in m for m, _rx in JS._REPERES))
    # témoins de mutation : un repère rendu à l'écran, la garde le voit
    from api_web import prix_grues_commun as PGC  # noqa: E402
    from api_web import catalogue as CAT  # noqa: E402
    from acier import boulonnerie as BOU  # noqa: E402
    for nom, mod_, attr, faux in (("« Pages de l'outil » dans le menu des pages du Prix des grues", PGC, "onglets",
                                   lambda vrai: (lambda *a, **k: vrai(*a, **k).replace('aria-label="Pages"', 'aria-label="Pages de l\'outil"'))),
                                  ("« (décision du bureau) » rendu à la fiche d'un profilé du catalogue", CAT, "AVY_BARRES",
                                   lambda vrai: vrai + " (décision du bureau)"),
                                  ("« acier/donnees/bibliotheques.json » rendu à la source des cotes d'un boulon (motif propre à "
                                   "l'écran)", BOU, "SOURCE_SITE", lambda vrai: "acier/donnees/bibliotheques.json — " + vrai)):
        vrai = getattr(mod_, attr)
        setattr(mod_, attr, faux(vrai))
        try:
            f_, _s, _n = balayer(("prix_grues",) if mod_ is PGC else (("catalogue",) if mod_ is CAT else ()),
                                 bibliotheques=mod_ is not PGC)
        finally:
            setattr(mod_, attr, vrai)
        chk(f"témoin de mutation — {nom} : la garde le voit", bool(f_), "aucune faute vue")
    print(f"\nDurée : {time.time() - t0:.1f} s")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info)[:300])
    sys.exit(1 if KO else 0)
