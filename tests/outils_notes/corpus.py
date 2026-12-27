# -*- coding: utf-8 -*-
"""Le CORPUS des notes, partagé par les quatre gardes de classe des notes (lot DH, correction G1 du 16/12/2026).

D'OÙ VIENNENT LES NOTES : des suites du dépôt, pas d'un relevé gardé ailleurs.
- Les SUITES SOURCES (``SUITES_A3``, ``SUITES_AUTRES``) sont jouées sous la SONDE (``sonde.py``) : chaque appel d'un
  GÉNÉRATEUR de note (``ENTREES`` : la liste nommée une fois) est relevé avec ses entrées, copiées au moment de
  l'appel. Les entrées sont ensuite RENDUES proprement (``rendre.py``), dans un processus neuf, relevé des textes
  allumé : une mutation qu'une suite pose sur le code d'un générateur ne passe pas dans le corpus.
- Une note A3 (choix de profilé, cornières, soudures, assemblages) est rendue AVEC et SANS les taux.
- Les tirages de ``tests/test_note_a3_substitutions.py`` (ses cas ``TOUS``, ``CAS_CO``, ``CAS_PR``, ``CAS_SO``) sont
  convertis en entrées de générateur une fois la suite jouée.
- Les CAS DE RÉFÉRENCE (``tests/reference_refonte/cas.py``) de TOUS les modules (``REFERENCES``) sont joués par le routeur
  (``tests/carnets_essai.traiter`` : un module à carnet le reçoit, comme à l'écran), puis leur note est demandée
  (« note_pdf », et « rapport_projet » quand le module le fait).
- Une note qu'une source a faite et qu'AUCUNE entrée ne porte est PERDUE : le manifeste la nomme (``notes_perdues``), la
  garde du corpus rougit (``gardes.controler_corpus``) — un contrôle qui ne voit pas une note ne peut pas la dire juste.

UNE GÉNÉRATION, UN CACHE : le corpus est gardé dans ``.cache_notes/`` (jamais versionné), sous deux clés :
- ``rendus/<clé 1>`` : les notes (PDF) et leurs relevés ; la clé est l'empreinte de TOUT ce qui peut changer une note —
  chaque fichier de code et de données du dépôt (Python, JSON, polices, carnets…), hors docs/, site/, des GARDES DE CLASSE
  elles-mêmes (``HORS_CLE`` : leurs suites, leurs outils, leurs registres, l'oracle et son JSON — aucune suite source ne
  les charge : le manifeste le vérifie, ``fichiers_charges``) et de la lecture ; plus ce qui FAIT le corpus (la sonde, le
  rendu, les sources, la date figée, ce module) et les versions de reportlab et de PyMuPDF ; un octet changé refait le
  corpus (un cache périmé ferait mentir les gardes) ;
- ``lectures/<clé 2>`` : la lecture de chaque PDF (``lecture_pdf.py``) ; clé 2 = clé 1 + le code de la lecture + les
  versions de PyMuPDF et de fontTools.
Deux suites qui le demandent en même temps s'attendent (un verrou) : la seconde lit ce que la première a fait.

    from outils_notes import corpus
    m = corpus.assurer()            # génère si besoin, rend le manifeste (comptes, durées)
    for doc in corpus.documents():  # chaque document : meta, relevé, lecture
        ...

Variables : ``NOTES_J`` (processus de génération, 1 par défaut — le lanceur occupe déjà les cœurs), ``NOTES_CACHE``
(un autre dossier de cache)."""
import fcntl
import hashlib
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
import zlib

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ICI = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("NOTES_CACHE") or os.path.join(RACINE, ".cache_notes")
PY = sys.executable or "/usr/bin/python3.12"
# un corpus PARTIEL, pour jouer une garde vite (une mutation, un essai) : les entrées déjà relevées d'un autre corpus
# (``NOTES_ENTREES`` : son entrees.pkl — la sonde ne rejoue pas les suites) et/ou un filtre sur leurs identifiants
# (``NOTES_FILTRE`` : une expression régulière). Une garde jouée sur un corpus partiel ne compare au registre que les
# documents présents, et le dit.
ENTREES_DONNEES = os.environ.get("NOTES_ENTREES") or None
FILTRE = os.environ.get("NOTES_FILTRE") or None

# ------------------------------------------------------------------ les sources (sources.py, dans la clé)
from outils_notes.sources import (DATE_FIXE, ENTREES, REFERENCES, SUITES_A3, SUITES_AUTRES,  # noqa: E402,F401
                                  nom_fichier)

# les GARDES DE CLASSE (leurs suites, leurs outils, leurs registres, l'oracle des extrêmes et son JSON) : hors de la clé
# des rendus — aucune suite source ne les charge (``fichiers_charges`` du manifeste : la garde du corpus le vérifie)
GARDES = ("test_coupures_notes.py", "test_textes_dessins.py", "test_sans_taux_valeurs.py", "test_point_decimal_notes.py",
          "test_formats_lus.py", "test_grilles.py", "test_barre_extremes.py", "test_notation_fleche.py",
          "test_point_decimal.py", "test_saisies_relues.py", "test_sonde_notes.py")
# (27/12/2026, étape 2 de la migration) le TÉMOIN D'IDENTITÉ — sa suite, celle de chaque module (tests/test_identite_<clé>.py),
# ses outils et ses témoins posés (tests/identite/) — rejoue le site : il ne fait aucune note du corpus
IDENTITE = "tests/test_identite"
HORS_CLE = ("tests/outils_gardes/", "tests/donnees/registres/", "tests/identite/", "tests/donnees/barre_extremes_exacts.json",
            "tests/donnees/inertie_notes.json", "outils/registres_gardes.py", "outils/oracle_extremes_exacts.py")
LECTURE = ("lecture_pdf.py", "occultation.py")
# des outils des gardes, seuls ceux qui FONT le corpus sont dans la clé des rendus (les juges, les registres,
# l'orchestration, la lecture n'y sont pas : les retoucher ne refait pas le corpus)
DANS_LA_CLE = ("sonde.py", "rendre.py", "sources.py", "date_figee.py", "corpus.py", "__init__.py")
_DOSSIERS_HORS = {".git", "__pycache__", ".temoin_tests", ".cache_notes", ".ruff_cache", "docs", "site", "node_modules",
                  ".wrangler"}
_EXTENSIONS = {".py", ".json", ".ttf", ".otf", ".stab", ".xlsx", ".csv", ".txt", ".svg", ".png", ".jpg", ".jpeg", ".xml"}


# ------------------------------------------------------------------ les clés
def _fichiers_cle():
    """Les fichiers qui font une note : chaque fichier de code et de données du dépôt, hors des dossiers qui n'en font
    pas (docs/, site/…), des gardes, de leurs juges, de leurs registres et de la lecture."""
    out = []
    for d, ds, fs in os.walk(RACINE):
        ds[:] = sorted(x for x in ds if x not in _DOSSIERS_HORS and not x.startswith(".cache"))
        rel = os.path.relpath(d, RACINE)
        for f in sorted(fs):
            if os.path.splitext(f)[1].lower() not in _EXTENSIONS:
                continue
            r = os.path.normpath(os.path.join(rel, f)).replace(os.sep, "/")
            if hors_cle(r):
                continue
            out.append(r)
    return out


def hors_cle(r):
    """Un fichier du dépôt (chemin relatif) hors de la clé des rendus : une garde de classe, ses outils, ses registres,
    la lecture et les juges (``tests/outils_notes/`` hors ``DANS_LA_CLE``)."""
    if r.startswith("tests/") and r.count("/") == 1 and (os.path.basename(r) in GARDES or r.startswith(IDENTITE)):
        return True
    if any(r == h or (h.endswith("/") and r.startswith(h)) for h in HORS_CLE):
        return True
    return r.startswith("tests/outils_notes/") and os.path.basename(r) not in DANS_LA_CLE


def _versions(*modules):
    out = []
    for m in modules:
        try:
            mod = __import__(m)
            out.append(f"{m}={getattr(mod, '__version__', getattr(mod, 'version', '?'))}")
        except ImportError:
            out.append(f"{m}=absent")
    return "|".join(out).encode()


def _hacher(chemins, h=None):
    h = h or hashlib.sha256()
    for r in chemins:
        h.update(r.encode() + b"\0")
        with open(os.path.join(RACINE, r), "rb") as fh:
            h.update(hashlib.sha256(fh.read()).digest())
    return h


def cle_rendus():
    """L'empreinte de tout ce qui fait une note (16 chiffres hexadécimaux) — et, pour un corpus PARTIEL (``NOTES_ENTREES``,
    ``NOTES_FILTRE``), ses entrées et son filtre."""
    h = hashlib.sha256(b"rendus v2\0" + PY.encode() + b"\0" + sys.version.encode() + b"\0"
                       + _versions("reportlab", "pymupdf"))
    h = _hacher(_fichiers_cle(), h)
    if ENTREES_DONNEES:
        with open(ENTREES_DONNEES, "rb") as fh:
            h.update(b"entrees\0" + hashlib.sha256(fh.read()).digest())
    if FILTRE:
        h.update(b"filtre\0" + FILTRE.encode())
    return h.hexdigest()[:16]


def cle_lectures(k1):
    h = hashlib.sha256(b"lectures v2\0" + k1.encode() + b"\0" + _versions("pymupdf", "fontTools"))
    return _hacher(["tests/outils_notes/" + f for f in LECTURE], h).hexdigest()[:16]


# ------------------------------------------------------------------ le verrou
class _Verrou:
    def __init__(self):
        os.makedirs(CACHE, exist_ok=True)
        self.fh = open(os.path.join(CACHE, "verrou"), "a+")

    def __enter__(self):
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


# ------------------------------------------------------------------ la génération
def _jouer(commandes, j, journal):
    """Joue des commandes ``(nom, [arguments])`` à ``j`` à la fois ; rend {nom: (code, durée)}."""
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0")
    for v in ("STAB_SUIVI", "STAB_SUIVI_RACINE"):       # (le suivi du lanceur : la génération n'est pas une suite)
        env.pop(v, None)
    attente, en_cours, fini = list(commandes), {}, {}
    while attente or en_cours:
        while attente and len(en_cours) < max(1, j):
            nom, args = attente.pop(0)
            log = open(os.path.join(journal, nom.replace("/", "_") + ".log"), "w")
            p = subprocess.Popen([PY] + args, cwd=RACINE, stdout=log, stderr=subprocess.STDOUT, env=env)
            en_cours[nom] = (p, time.time(), log)
        time.sleep(0.2)
        for nom, (p, t0, log) in list(en_cours.items()):
            if p.poll() is not None:
                log.close()
                fini[nom] = (p.returncode, round(time.time() - t0, 1))
                del en_cours[nom]
    return fini


def _generer_rendus(dossier, j, dire):
    tmp = dossier + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "journal"))
    os.makedirs(os.path.join(tmp, "entrees"))
    t0 = time.time()
    cmds = [(s, [os.path.join(ICI, "sonde.py"), "--suite", f"tests/{s}.py", os.path.join(tmp, "entrees", s + ".pkl")])
            for s in SUITES_A3 + SUITES_AUTRES]
    cmds += [("references_" + m, [os.path.join(ICI, "sonde.py"), "--references", m,
                                  os.path.join(tmp, "entrees", "references_" + m + ".pkl")]) for m in REFERENCES]
    codes, charges, perdues, modules = {}, [], [], []
    if ENTREES_DONNEES:
        with open(ENTREES_DONNEES, "rb") as fh:
            entrees, erreurs, sources = pickle.load(fh), {}, {}
        dire(f"corpus PARTIEL : les entrées de {ENTREES_DONNEES} (la sonde ne joue pas)")
    else:
        dire(f"corpus : la sonde joue {len(cmds)} sources ({j} à la fois)…")
        sources = _jouer(cmds, j, os.path.join(tmp, "journal"))
        entrees, erreurs, codes, charges, perdues, modules = fusionner(os.path.join(tmp, "entrees"), [c[0] for c in cmds])
    if FILTRE:
        rx = re.compile(FILTRE)
        entrees = {k: v for k, v in entrees.items() if rx.search(k)}
        dire(f"corpus PARTIEL : filtre « {FILTRE} » → {len(entrees)} entrées")
    t1 = time.time()
    with open(os.path.join(tmp, "entrees.pkl"), "wb") as fh:
        pickle.dump(entrees, fh, protocol=4)
    dire(f"corpus : {len(entrees)} entrées relevées en {t1 - t0:.0f} s ; rendu…")
    os.makedirs(os.path.join(tmp, "docs"))
    parts = [(f"rendre_{k}", [os.path.join(ICI, "rendre.py"), os.path.join(tmp, "entrees.pkl"), str(k), str(j),
                              os.path.join(tmp, "docs")]) for k in range(j)]
    rendus = _jouer(parts, j, os.path.join(tmp, "journal"))
    t2 = time.time()
    index = {}
    for f in sorted(os.listdir(os.path.join(tmp, "docs"))):
        if f.startswith("index_"):
            with open(os.path.join(tmp, "docs", f), encoding="utf-8") as fh:
                index.update(json.load(fh))
    manifeste = dict(cle=os.path.basename(dossier), partiel=bool(ENTREES_DONNEES or FILTRE),
                     sources={k: list(v) for k, v in sources.items()}, codes_suites=codes, fichiers_charges=charges,
                     rendus={k: list(v) for k, v in rendus.items()}, entrees=len(entrees), erreurs_releve=erreurs,
                     notes_perdues=perdues, modules_reference=modules,
                     documents=len(index), refus=sum(1 for r in index.values() if r.get("erreur")),
                     duree_sonde=round(t1 - t0, 1), duree_rendu=round(t2 - t1, 1))
    with open(os.path.join(tmp, "docs", "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=0, sort_keys=True)
    with open(os.path.join(tmp, "manifeste.json"), "w", encoding="utf-8") as fh:
        json.dump(manifeste, fh, ensure_ascii=False, indent=1, sort_keys=True)
    shutil.rmtree(dossier, ignore_errors=True)
    os.rename(tmp, dossier)
    return manifeste


def _generer_lectures(rendus, dossier, j, dire):
    tmp = dossier + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "journal"))
    t0 = time.time()
    parts = [(f"lire_{k}", [os.path.join(ICI, "lecture_pdf.py"), os.path.join(rendus, "docs"), str(k), str(j), tmp])
             for k in range(j)]
    dire(f"corpus : lecture des PDF ({j} à la fois)…")
    res = _jouer(parts, j, os.path.join(tmp, "journal"))
    manifeste = dict(cle=os.path.basename(dossier), parts={k: list(v) for k, v in res.items()},
                     duree_lecture=round(time.time() - t0, 1))
    with open(os.path.join(tmp, "manifeste.json"), "w", encoding="utf-8") as fh:
        json.dump(manifeste, fh, ensure_ascii=False, indent=1, sort_keys=True)
    shutil.rmtree(dossier, ignore_errors=True)
    os.rename(tmp, dossier)
    return manifeste


def fusionner(dossier, noms):
    """Les entrées de toutes les sources, dans l'ordre des sources : ({identifiant: entrée}, erreurs, {source: code de fin
    de la suite sous la sonde — « sans relevé » si elle n'a pas fini}, fichiers du dépôt chargés par les sources, notes
    PERDUES — qu'une source a faites et qu'aucune entrée ne porte —, modules des cas de référence) ; une même entrée (mêmes
    octets) relevée deux fois garde son premier identifiant."""
    vues, entrees, erreurs, codes, charges, perdues, modules = set(), {}, {}, {}, set(), [], set()
    for nom in noms:
        f = os.path.join(dossier, nom + ".pkl")
        if not os.path.exists(f):
            erreurs[nom] = "source sans relevé (elle n'a pas fini)"
            codes[nom] = "sans relevé (la sonde n'a pas fini)"
            continue
        with open(f, "rb") as fh:
            x = pickle.load(fh)
        codes[nom] = x.get("code", "?")
        charges |= set(x.get("fichiers") or ())
        perdues += [[nom] + [str(v) for v in p] for p in x.get("perdues") or ()]
        modules |= set(x.get("modules") or ())
        if x.get("erreurs"):
            erreurs[nom] = x["erreurs"][:20]
        for e in x["entrees"]:
            if e["empreinte"] in vues:
                continue
            vues.add(e["empreinte"])
            entrees[e["id"]] = e
    return entrees, erreurs, codes, sorted(charges), perdues, sorted(modules)


def _purger(racine, garder):
    if not os.path.isdir(racine):
        return
    for f in os.listdir(racine):
        if f != garder and not f.endswith(".tmp"):
            shutil.rmtree(os.path.join(racine, f), ignore_errors=True)


def assurer(dire=None):
    """Le corpus de l'état du code : généré s'il n'existe pas sous sa clé, puis lu. Rend le manifeste (clés, comptes,
    durées, et ``a_froid`` : vrai si cet appel a généré)."""
    dire = dire or (lambda s: print(s, flush=True))
    j = max(1, int(os.environ.get("NOTES_J", "1")))
    t0 = time.time()
    with _Verrou():
        k1 = cle_rendus()
        k2 = cle_lectures(k1)
        d1, d2 = os.path.join(CACHE, "rendus", k1), os.path.join(CACHE, "lectures", k2)
        froid = False
        if not os.path.exists(os.path.join(d1, "manifeste.json")):
            froid = True
            _purger(os.path.join(CACHE, "rendus"), k1)
            _generer_rendus(d1, j, dire)
        if not os.path.exists(os.path.join(d2, "manifeste.json")):
            froid = True
            _purger(os.path.join(CACHE, "lectures"), k2)
            _generer_lectures(d1, d2, j, dire)
    with open(os.path.join(d1, "manifeste.json"), encoding="utf-8") as fh:
        m = json.load(fh)
    with open(os.path.join(d2, "manifeste.json"), encoding="utf-8") as fh:
        m["lecture"] = json.load(fh)
    m.update(cle_rendus=k1, cle_lectures=k2, dossier_rendus=d1, dossier_lectures=d2, a_froid=froid,
             duree_assurer=round(time.time() - t0, 1))
    return m


# ------------------------------------------------------------------ la lecture du corpus
class Document:
    """Un document du corpus : ``meta`` (id, genre, module, sans : None | False | True, origine, nom, pages),
    ``releve`` (zones, textes, replis, lignes, tronqués de la toile enregistrée) et ``lecture`` (pages lues)."""

    def __init__(self, meta, d1, d2):
        self.meta, self._d1, self._d2 = meta, d1, d2
        self.id = meta["id"]
        self._rel = self._lec = None

    @property
    def releve(self):
        if self._rel is None:
            with open(os.path.join(self._d1, "docs", nom_fichier(self.id) + ".rel"), "rb") as fh:
                self._rel = pickle.loads(zlib.decompress(fh.read()))
        return self._rel

    @property
    def lecture(self):
        if self._lec is None:
            with open(os.path.join(self._d2, nom_fichier(self.id) + ".lec"), "rb") as fh:
                self._lec = pickle.loads(zlib.decompress(fh.read()))
        return self._lec

    def pdf(self):
        with open(os.path.join(self._d1, "docs", nom_fichier(self.id) + ".pdf"), "rb") as fh:
            return fh.read()


def documents(m=None, avec_refus=False):
    """Les documents du corpus (``m`` : le manifeste d'``assurer``), dans l'ordre de leurs identifiants."""
    m = m or assurer()
    with open(os.path.join(m["dossier_rendus"], "docs", "index.json"), encoding="utf-8") as fh:
        index = json.load(fh)
    for ident in sorted(index):
        meta = index[ident]
        if meta.get("erreur") and not avec_refus:
            continue
        yield Document(meta, m["dossier_rendus"], m["dossier_lectures"])
