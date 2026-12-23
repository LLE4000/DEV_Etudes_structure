# -*- coding: utf-8 -*-
"""La garde des REPÈRES INTERNES À L'ÉCRAN (lot DH, étape 4, P11, K2.6 — décision du bureau du 19/12/2026, C16, D10 a ;
étendue à l'étape 5, décision du 23/12/2026, reliquats 58 et 59).

Une décision, un chemin de fichier, le nom d'un module du site, « l'outil », « ce module », « l'application »,
« Streamlit », « l'écran » pris pour l'ancien outil, une cellule de classeur au milieu d'une formule s'écrivent dans la DOC
d'un module, jamais là où l'utilisateur lit. La garde des notes (tests/test_sans_taux_valeurs.py) ne lit que les notes PDF ;
celle-ci lit ce que l'œil lit à l'ÉCRAN — le texte visible, les infobulles, les messages, les options des menus — par le
routeur, comme l'écran :
  1. la réponse de CHAQUE PAS de chaque cas de référence (tests/reference_refonte/cas.py) des vingt modules : un avis dit
     une fois à l'ouverture d'une ancienne note, un refus, une fenêtre d'un pas intermédiaire se lisent aussi ;
  2. chaque rubrique de chaque bibliothèque (``api_web/routeur.BIBLIOTHEQUES``), telle qu'elle s'ouvre.
Les motifs sont ceux du juge commun des notes (``tests/outils_notes/juge_sans_taux.REPERES_NOTES``, importés : une source) ;
le texte est normalisé comme il le normalise. Trois motifs PROPRES à l'écran s'y ajoutent, nommés : les deux chemins du dépôt
(tests/motifs_chemins.MOTIFS_ECRAN — le juge ne voyait qu'un « x/y.py », le regard sur les captures avait trouvé
« acier/donnees/profiles.json », « acier/resistances.Fv_Rd ») et « l'écran » pris pour l'ancien outil (« comme l'écran »,
« convention de l'écran » : ``ECRAN_ANCIEN``). Ce qui n'est PAS un repère se nomme ici, PAR NATURE, avec sa raison et le ou
les modules où il se lit (``EXCLUSIONS``) ; une exclusion qui ne sert plus rougit (elle sort). Rien n'est plus « à
trancher », aucune rubrique n'est hors du périmètre.

Avant (mesuré à cd0250f, sept modules) : sol 273 lectures, Prix des grues 24, catalogue 55, bibliothèques 66. Avant l'étape 5
(mesuré à db5bd3f, vingt modules, chaque pas, 273 246 textes) : bois 1 010 (« Non couvert par ce module »), âge 207, dalle
244 (« (moteur beton/dalle) »), enrobage 120 et données béton 96 (« comme l'écran Streamlit », « modules Poutre, Dalle et
Prédalle », « beton_classes.json »), profil 111, catalogue 99, plancher 46, soudures 26, armatures 22, taux 3,
bibliothèques 20, cornière 3 486 (« M1 (C35) = … » : la cellule du classeur se lit maintenant en tête de son groupe).
Après : 0.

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


MODULES = tuple(sorted(RJ.cas_reference().CAS))            # les vingt modules (un module neuf y entre avec ses cas)
# ce qui n'est PAS un repère, PAR NATURE : (nom, motif sur le voisinage, où il se lit — des modules ou des bibliothèques —,
# raison). Le motif dit la phrase entière de la grandeur ou de la colonne, jamais « module » tout court
_SOL = ("sol",)
_GRUE = ("fondation_grue",)
EXCLUSIONS = (
    ("le module de déformation d'une couche de sol", re.compile(
        r"\bmodule OEDOMÉTRIQUE\b|\bbornes? (?:basse|haute) des modules\b|\ble module M\b|\bles modules ont été saisis directement\b"
        r"|\bUn module issu d'un CPT\b|\ble module est tiré de la pointe\b|\bun module saisi au tableau\b|\ble module de ces couches\b"),
     _SOL, "M, le module de déformation d'une couche de sol : une grandeur mécanique, pas un module du site"),
    ("une couche sans module", re.compile(r"\bsans module\b"), _SOL,
     "« 0,20 m sans module » : une épaisseur de sol SANS module de déformation (le titre qui suit commence par une capitale)"),
    ("le module de torsion", re.compile(r"\ble module de torsion\b"), ("bibliothèques",),
     "W_t, le module de torsion d'un profil creux : une grandeur mécanique"),
    ("lien vers un module", re.compile(r"\bOuvrir le module\b"), ("bibliothèques",),
     "le texte d'un LIEN qui ouvre un module : son nom est ce sur quoi l'on clique"),
    ("la colonne de l'origine d'une donnée exportée", re.compile(r"\bcalcul · classeur [A-Z]{1,3}\d{1,4}(?::[A-Z]{1,3}\d{1,4})?\b"),
     _GRUE, "« Contrôle avant export » : la colonne qui dit d'où part chaque donnée (« calcul · classeur G136:G139 »), pour la "
     "comparer au classeur du bureau — une colonne dédiée, pas une cellule dans la prose"),
    ("le code d'un écart relevé dans le classeur", re.compile(r"\bclasseur E\d{1,2} [—·]"), _GRUE,
     "« Écarts relevés dans le classeur · E3 — Pieu vérifié sur… » : le code de l'écart, qui ouvre sa ligne"),
    ("le nom d'un des classeurs", re.compile(r"\bclasseur VAR\d\b"), _GRUE,
     "« classeur VAR4 » : le nom d'un des quatre classeurs du bureau que l'on reprend (BASE, GWW, VAR4, VAR8)"),
)
# « l'écran » pris pour l'ANCIEN OUTIL dont le site a repris la méthode (« comme l'écran », « convention de l'écran », « tableau
# de l'écran ») ; l'écran que l'on regarde (« il reste à l'écran », « l'écran garde tout le calcul ») n'en est pas
ECRAN_ANCIEN = ("repère interne « l'écran » (l'ancien outil)", re.compile(
    r"\b(?:comme|dans|de|par|que)\s+l['’](?:ancien\s+)?écran\b|\bl['’]écran\s+(?:Enrobage|Poutre|Dalle|Prédalle|des poutres)\b"
    r"|\b[ÉE]cran\s*:\s", re.I))
# le nom d'une classe d'erreur de Python devant une phrase (« ValueError : note abîmée… ») : le détail d'une erreur va à la
# console du navigateur, l'écran dit la phrase (``api_web/routeur._dire``)
CLASSE_PYTHON = ("repère interne : nom d'une classe Python", re.compile(r"\b(?:[A-Z][A-Za-z]*(?:Error|Exception)|Erreur[A-Z][a-z]+|Hors[A-Z][a-z]+) ?:"))
# (lot DH, étape 4, P11) les motifs PROPRES à l'écran, en plus de ceux du juge commun (qui ne voit qu'un chemin « x/y.py ») :
# un chemin du DÉPÔT de toute extension, un chemin d'un MODULE du dépôt (« acier/resistances.Fv_Rd ») — jamais dans une
# adresse (« https://… ») : le motif ne commence pas après « / », « : », « . », « @ ». Ils vivent dans
# tests/motifs_chemins.py (Traitement de l'étape 4) : la suite de la note de la Section quelconque les lit aussi, sans
# charger cette garde ni tests/outils_gardes/ (une suite source du corpus des notes ne charge rien hors de sa clé).
from motifs_chemins import DOSSIERS_DU_DEPOT, MOTIFS_ECRAN  # noqa: E402,F401
OPT = re.compile(r"<option\b[^>]*>(.*?)</option>", re.S)


def _textes(r, prefixe=""):
    """Ce que l'œil lit d'une réponse : écran, infobulles, messages, et le texte des options des menus."""
    its = [(s, t) for _ch, s, t in RJ.lus(r, prefixe) if s in ("écran", "infobulle", "message")]
    txt = json.dumps(r, ensure_ascii=False)
    its += [("option", html.unescape(re.sub(r"<[^>]+>", "", o))) for o in OPT.findall(txt)]
    return its


def _exclusion(voisinage, lieu):
    return next((nom for nom, rx, ou, _r in EXCLUSIONS if lieu in ou and rx.search(voisinage)), None)


MOTIFS = tuple(JS.REPERES_NOTES) + tuple(MOTIFS_ECRAN) + (ECRAN_ANCIEN, CLASSE_PYTHON)


def lire(textes, lieu, ou, fautes, servies):
    """Les repères d'une réponse : ``lieu`` (le module, ou « bibliothèques ») choisit les exclusions par nature."""
    for surface, t in textes:
        t = JS.normaliser(t or "")
        vus = []                                   # (un même chemin vu par deux motifs ne compte qu'une fois)
        for motif, rx in MOTIFS:
            for m in rx.finditer(t):
                if any(a < m.end() and m.start() < b for a, b in vus):
                    continue
                vus.append((m.start(), m.end()))
                vois = t[max(0, m.start() - 40):m.end() + 40]
                ex = _exclusion(vois, lieu)
                if ex:
                    servies[ex] = servies.get(ex, 0) + 1
                    continue
                fautes.append((ou, surface, motif, m.group(0), vois.strip()))


def balayer(modules=MODULES, bibliotheques=True):
    """(fautes, exclusions servies, lectures, réponses) : chaque pas de chaque cas de référence des modules, chaque rubrique
    des bibliothèques. Une réponse refusée se lit aussi (son message)."""
    fautes, servies, n, nr = [], {}, 0, 0
    M = RJ.cas_reference()
    for mod in modules:
        deja = set()                                # (un texte déjà lu dans le module ne se relit pas)
        for cas in M.CAS.get(mod, []):
            _etat, _rep, reps = RJ.rejouer(mod, cas["pas"])
            for k, r in enumerate(reps):
                nr += 1
                tx = [x for x in _textes(r) if x not in deja]
                deja.update(tx)
                n += len(tx)
                lire(tx, mod, f"{mod} · {cas['nom'][:50]} · pas {k + 1}", fautes, servies)
    if bibliotheques:
        for bib, mm in RO.BIBLIOTHEQUES.items():
            for rub in importlib.import_module(mm).CLES:
                nr += 1
                tx = _textes(RJ.req(None, {"action": "consulter", "bibliotheque": bib, "rubrique": rub}), rub)
                n += len(tx)
                lire(tx, "bibliothèques", f"{bib}/{rub}", fautes, servies)
    return fautes, servies, n, nr


if __name__ == "__main__":
    t0 = time.time()
    FAUTES, SERVIES, N, NR = balayer()
    print(f"   {N} textes lus (écran, infobulles, messages, options) dans {NR} réponses : {len(MODULES)} modules, chaque pas de "
          "chaque cas de référence, toutes les rubriques des bibliothèques")
    chk("aucun REPÈRE INTERNE là où l'utilisateur lit (une décision, un chemin de fichier, un module nommé, « ce module », "
        "« l'outil », « l'application », « Streamlit », « comme l'écran », une cellule de classeur dans une formule) — vingt "
        "modules, chaque pas de chaque cas de référence, chaque rubrique des bibliothèques",
        N > 10000 and NR > 1000 and len(MODULES) >= 20 and not FAUTES, FAUTES[:12])
    chk("chaque exclusion NOMMÉE sert encore (une exclusion qui ne sert plus sort)",
        all(SERVIES.get(nom) for nom, _rx, _o, _r in EXCLUSIONS), {nom: SERVIES.get(nom, 0) for nom, _rx, _o, _r in EXCLUSIONS})
    chk("les motifs sont ceux du juge commun des notes (importés, une source), « module » au sens de l'outil et la cellule de "
        "classeur compris", len(JS.REPERES_NOTES) >= 10 and any("Streamlit" in m for m, _rx in JS.REPERES_NOTES)
        and any("au sens de l'outil" in m for m, _rx in JS.REPERES_NOTES) and any("dans la prose" in m for m, _rx in JS.REPERES_NOTES))
    vus_, attendus_ = [bool(ECRAN_ANCIEN[1].search(t)) for t in (
        "valeurs de l'écran", "comme l'écran Streamlit", "Écran : c_nom = max", "tableau de l’écran", "l'écran Enrobage en tire",
        "il reste à l’écran.", "l'écran garde tout le calcul", "l'écran ne propose que 9,81 ou 10")], [True] * 5 + [False] * 3
    chk("« l'écran » : l'ancien outil est vu, l'écran que l'on regarde ne l'est pas", vus_ == attendus_, vus_)
    # témoins de mutation : un repère rendu à l'écran, la garde le voit
    from api_web import prix_grues_commun as PGC  # noqa: E402
    from api_web import catalogue as CAT  # noqa: E402
    from acier import boulonnerie as BOU  # noqa: E402
    from api_web import bois as BOIS  # noqa: E402
    from beton.enrobage import moteur as ENR  # noqa: E402
    LIEUX = {PGC: ("prix_grues",), CAT: ("catalogue",), BOU: (), BOIS: ("bois",), ENR: ("enrobage",)}
    for nom, mod_, attr, faux in (("l'avis d'ouverture d'une ancienne note du bois, dit à UN pas : « le module « Poutres bois » a été "
                                   "refait »", BOIS, "AVIS_V1", lambda vrai: vrai.replace("le calcul des poutres bois", "le module « Poutres bois »")),
                                  ("« Convention de l'écran » rendu à une règle de l'enrobage", ENR, "REGLES",
                                   lambda vrai: {k: v.replace("Convention :", "Convention de l'écran :") for k, v in vrai.items()}),
                                  ("« Pages de l'outil » dans le menu des pages du Prix des grues", PGC, "onglets",
                                   lambda vrai: (lambda *a, **k: vrai(*a, **k).replace('aria-label="Pages"', 'aria-label="Pages de l\'outil"'))),
                                  ("« (décision du bureau) » rendu à la fiche d'un profilé du catalogue", CAT, "AVY_BARRES",
                                   lambda vrai: vrai + " (décision du bureau)"),
                                  ("« acier/donnees/bibliotheques.json » rendu à la source des cotes d'un boulon (motif propre à "
                                   "l'écran)", BOU, "SOURCE_SITE", lambda vrai: "acier/donnees/bibliotheques.json — " + vrai)):
        vrai = getattr(mod_, attr)
        setattr(mod_, attr, faux(vrai))
        try:
            f_ = balayer(LIEUX[mod_], bibliotheques=mod_ is BOU)[0]
        finally:
            setattr(mod_, attr, vrai)
        chk(f"témoin de mutation — {nom} : la garde le voit", bool(f_), "aucune faute vue")
    print(f"\nDurée : {time.time() - t0:.1f} s")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info)[:300])
    sys.exit(1 if KO else 0)
