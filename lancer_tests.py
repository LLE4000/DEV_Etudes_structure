#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lance les suites de tests du dépôt (des scripts ``tests/test_*.py`` : chacune imprime son compte-rendu et rend un
code de sortie), EN PARALLÈLE, et ne rejoue que celles dont une DÉPENDANCE a changé depuis leur dernier vert.

    python3 lancer_tests.py                 # les suites à rejouer (dépendance changée, jamais vue, non suivie)
    python3 lancer_tests.py assemblages     # celles dont le nom contient « assemblages » (plusieurs filtres : l'un d'eux)
    python3 lancer_tests.py --module dalle  # les suites du module dalle et celles qui le touchent (et il dit lesquelles)
    python3 lancer_tests.py --module        # chaque module du registre et ses suites (rien n'est joué)
    python3 lancer_tests.py --tout          # toutes, sans regarder le témoin
    python3 lancer_tests.py -j 1            # une à la fois (défaut : un processus par cœur)
    python3 lancer_tests.py --pourquoi      # dit, pour chaque suite, pourquoi elle est rejouée ou non
    python3 lancer_tests.py --comparer <témoins d'avant>   # chaque NOM de contrôle disparu depuis (rien n'est joué)

Le TÉMOIN (dossier ``.temoin_tests/``, jamais versionné) garde, pour chaque suite VERTE, l'empreinte de ce qu'elle a
lu pendant qu'elle tournait : modules du dépôt importés, fichiers ouverts en lecture, dossiers listés, sous-processus
(le suivi est ``outils/suivi_tests/sitecustomize.py``, posé sur PYTHONPATH le temps de la suite). À la prochaine
demande, une suite dont AUCUNE de ces empreintes n'a bougé est dite INCHANGÉE et n'est pas rejouée : son vert
d'alors vaut toujours. Tout doute rejoue : une suite jamais vue, une suite rouge, un Python différent, un
sous-processus que le suivi n'a pas pu lire (« python -I », node…), une dépendance disparue. Un fils « pdftotext »,
« pdffonts » ou « pdfinfo » (la relecture d'une note PDF que la suite vient d'écrire) est SUIVI : il ne lit que son
entrée standard ou le fichier qu'on lui nomme — un fichier du dépôt ainsi nommé devient une dépendance — et sa version
est gardée au témoin (une autre version rejoue la suite). La version de chaque INTERPRÈTE Python qu'une suite lance
(« python3.13 », « python3 »…) est gardée de même : une mise à jour de cet interprète rejoue la suite (28/11/2026).
Le témoin garde aussi les NOMS des contrôles verts (mesures neutralisées, en multiensemble) : ``--comparer`` dit chaque
nom disparu entre deux passages — la preuve qu'un changement « sans effet » n'a pas perdu de contrôle.
La couverture ne baisse pas : ce qui a changé est rejoué, ce qui n'a pas changé a déjà été prouvé sur ces octets-là.

``--module <clé>`` choisit les suites d'UN module (docs/TESTS.md, « Travailler sur un module ») : les clés sont celles du
registre (api_web/registre.py), les modules absorbés (site/web/constantes_site.py, REDIRECTIONS : la prédalle) comptent
pour celui qui les sert ; l'appartenance d'une suite se DÉDUIT de son nom et des fichiers que son témoin a vu lire —
aucune liste n'est écrite à la main. C'est un SOUS-ENSEMBLE : le lanceur sans option reste la règle avant de livrer.

Chaque suite est jouée avec UN fil de calcul (``OPENBLAS_NUM_THREADS=1``, sauf valeur déjà posée par qui lance) : le
lanceur occupe déjà les cœurs, une suite par cœur (03/12/2026, docs/TESTS.md « Un fil de calcul par suite »).

Code de sortie : 0 si toutes les suites jouées sont vertes (et, avec ``--comparer``, si aucun nom n'a disparu), 1 sinon.
Une suite qui meurt (code de sortie non nul, sans « RÉSULTAT ») est ROUGE, quoi qu'elle ait imprimé avant.
"""
import collections
import concurrent.futures
import glob
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime

# 2 (28/11/2026) : les versions des interprètes lancés et les noms des contrôles — un témoin de la version 1 ne les a pas,
# la suite est rejouée une fois (tout doute rejoue)
VERSION_TEMOIN = 2
TEMOIN = ".temoin_tests"
SUIVI = os.path.join("outils", "suivi_tests")
# (03/12/2026) UN fil de calcul par suite. Le lanceur joue une suite par cœur, et numpy (OpenBLAS) lance, lui, un fil par
# cœur dans CHAQUE processus : à quatre suites de front sur quatre cœurs, seize fils s'attendent en tournant à vide. Mesuré
# ce jour-là : tests/test_audit_saf_sol.py, 22 s seule, 1 641 s dans un passage à quatre ; les contrôles rapides de
# tests/test_api_web_saf.py, 45 s d'horloge pour 155 s de processeur à quatre fils, 48 s pour 47 s à un seul — et la même
# sortie à l'octet, une durée imprimée mise à part (docs/TESTS.md). Qui veut une autre valeur la pose avant de lancer.
FILS_DE_CALCUL = "OPENBLAS_NUM_THREADS"


# ------------------------------------------------------------------ les arguments
def lire_arguments(argv):
    """Les options, en dictionnaire : filtres (liste), tout, pourquoi, n (processus), racine, module (None : pas de
    module ; « » : la liste des modules ; sinon la clé), transversales, comparer (dossier ou None)."""
    o = {"filtres": [], "tout": False, "pourquoi": False, "n": None, "racine": None, "module": None,
         "transversales": False, "comparer": None}
    argv = list(argv)
    i = 0
    while i < len(argv):
        a = argv[i]
        suivant = argv[i + 1] if i + 1 < len(argv) else None
        if a == "--tout":
            o["tout"] = True
        elif a == "--pourquoi":
            o["pourquoi"] = True
        elif a == "-j":
            o["n"] = int(suivant)
            i += 1
        elif a.startswith("-j"):
            o["n"] = int(a[2:])
        elif a == "--racine":
            o["racine"] = suivant
            i += 1
        elif a == "--comparer":
            o["comparer"] = suivant
            i += 1
        elif a.startswith("--module="):
            o["module"] = a.split("=", 1)[1]
        elif a == "--module":
            # « --module » seul (ou suivi d'une option) : la liste des modules ; sinon la clé qui suit
            if suivant is not None and not suivant.startswith("-"):
                o["module"] = suivant
                i += 1
            else:
                o["module"] = ""
        elif a == "--avec-transversales":
            o["transversales"] = True
        elif a.startswith("-"):
            sys.exit(f"argument inconnu : {a}")
        else:
            o["filtres"].append(a)
        i += 1
    o["n"] = o["n"] or max(1, os.cpu_count() or 1)
    return o


# ------------------------------------------------------------------ les empreintes
def empreinte_fichier(chemin):
    try:
        with open(chemin, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None                      # disparu : une dépendance qui manque est un changement


def listing(chemin):
    """Les noms d'un dossier, sans le bruit du cache Python (créé ou effacé au gré des exécutions)."""
    try:
        return sorted(n for n in os.listdir(chemin) if n != "__pycache__" and not n.endswith(".pyc"))
    except OSError:
        return None


def chemin_temoin(racine, suite):
    return os.path.join(racine, TEMOIN, os.path.basename(suite) + ".json")


def _lire_json(chemin):
    try:
        with open(chemin, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def lire_temoin(racine, suite):
    t = _lire_json(chemin_temoin(racine, suite))
    return t if t and t.get("version") == VERSION_TEMOIN else None


def raison_de_rejouer(racine, suite, temoin):
    """None si la suite est inchangée ; sinon pourquoi on la rejoue."""
    if temoin is None:
        return "jamais vue verte"
    if temoin.get("python") != sys.version.split()[0]:
        return f"Python {temoin.get('python')} → {sys.version.split()[0]}"
    if not temoin.get("suivie", False):
        return "non suivie : " + (temoin.get("raison") or "sous-processus")
    for nom, v in (temoin.get("outils") or {}).items():
        if nom not in OUTILS_PURS or version_outil(nom) != v:
            return f"{nom} : {v} → {version_outil(nom) if nom in OUTILS_PURS else 'inconnu'}"
    for commande, v in (temoin.get("interpretes") or {}).items():
        if version_interprete(commande, racine) != v:
            return f"l'interprète {commande} : {v} → {version_interprete(commande, racine)}"
    for rel, h in temoin["fichiers"].items():
        if empreinte_fichier(os.path.join(racine, rel)) != h:
            return f"{rel} a changé"
    for rel, noms in temoin["dossiers"].items():
        if listing(os.path.join(racine, rel if rel != "." else "")) != noms:
            return f"le dossier {rel}/ a changé"
    return None


# ------------------------------------------------------------------ le suivi d'une suite
def _est_python(commande):
    return os.path.basename(commande).lower().startswith("python")


# les OUTILS qui ne lisent que ce qu'on leur donne (l'entrée standard, les fichiers nommés sur leur ligne de commande) :
# un fils de cette liste n'empêche pas le suivi ; sa version (la commande qui la dit) est gardée au témoin
OUTILS_PURS = {"pdftotext": ["pdftotext", "-v"], "pdffonts": ["pdffonts", "-v"], "pdfinfo": ["pdfinfo", "-v"]}   # (poppler)


_VERSIONS = {}


def version_outil(nom):
    """La version d'un outil pur (sa première ligne non vide), ou « absent » — lue une fois par passage."""
    if nom not in _VERSIONS:
        try:
            p = subprocess.run(OUTILS_PURS[nom], capture_output=True, text=True, timeout=20)
            lignes = [l.strip() for l in (p.stdout + "\n" + p.stderr).splitlines() if l.strip()]
            _VERSIONS[nom] = lignes[0] if lignes else "absent"
        except (OSError, subprocess.SubprocessError):
            _VERSIONS[nom] = "absent"
    return _VERSIONS[nom]


# ce qu'on demande à un interprète Python pour sa version : ``sys.version`` entier (le numéro, la date de construction, le
# compilateur) — une mise à jour, même de correctif, ou un lien « python3 » qui change de cible, le change
VERSION_PYTHON = "import sys; print(sys.version)"
_INTERPRETES = {}


def version_interprete(commande, racine=None):
    """La version d'un interprète Python lancé par une suite (sa commande telle qu'elle l'a écrite : « python3.13 »,
    « /usr/bin/python3.12 », sys.executable…), ou « absent » — lue une fois par passage. Une commande relative avec un
    dossier (« bin/python ») se lit depuis la racine (le dossier où les suites tournent)."""
    cle = (commande, racine)
    if cle not in _INTERPRETES:
        exe = commande
        if racine and os.sep in commande and not os.path.isabs(commande):
            exe = os.path.join(racine, commande)
        env = {k: v for k, v in os.environ.items() if k not in ("STAB_SUIVI", "STAB_SUIVI_RACINE")}
        try:
            p = subprocess.run([exe, "-c", VERSION_PYTHON], capture_output=True, text=True, timeout=20, env=env)
            lignes = [l.strip() for l in p.stdout.splitlines() if l.strip()]
            _INTERPRETES[cle] = " ".join(lignes) if p.returncode == 0 and lignes else "absent"
        except (OSError, subprocess.SubprocessError):
            _INTERPRETES[cle] = "absent"
    return _INTERPRETES[cle]


def fichiers_nommes(racine, enfant, cwd=None):
    """Les fichiers DU DÉPÔT qu'un outil pur lirait : chaque argument qui n'est pas une option (« -layout ») ni « - »
    (l'entrée ou la sortie standard), résolu depuis ``cwd`` (la racine par défaut) ; ceux qui sont dans le dépôt."""
    out = []
    for a in enfant[1:]:
        if a == "-" or a.startswith("-"):
            continue
        chemin = os.path.abspath(os.path.join(cwd or racine, a))
        if os.path.commonpath([chemin, racine]) == racine and os.path.isfile(chemin):
            out.append(os.path.relpath(chemin, racine).replace(os.sep, "/"))
    return out


def depouiller_suivi(racine, suite, fichier_suivi):
    """Les empreintes de la suite depuis ce que le suivi a écrit : (suivie, raison, fichiers, dossiers, outils,
    interpretes) — ``interpretes`` : {commande : version} de chaque fils Python."""
    lignes = []
    try:
        with open(fichier_suivi, encoding="utf-8") as fh:
            for l in fh:
                l = l.strip()
                if l:
                    try:
                        lignes.append(json.loads(l))
                    except ValueError:
                        pass
    except OSError:
        pass
    principale = [l for l in lignes if l.get("argv") and os.path.normpath(l["argv"][0]) == os.path.normpath(suite)]
    if not principale:
        return False, "la suite n'a pas écrit son suivi", {}, {}, {}, {}
    suivie, raison = True, ""
    fichiers, dossiers = set(), set()
    outils, interpretes = {}, {}
    for l in lignes:
        fichiers.update(l.get("fichiers", []))
        dossiers.update(l.get("dossiers", []))
    for l in lignes:
        python_lances = 0
        for enfant in l.get("enfants", []):
            if not enfant:
                continue
            nom = os.path.basename(enfant[0])
            if nom in OUTILS_PURS:
                # (un outil pur : les fichiers du dépôt qu'il lit deviennent des dépendances, sa version est gardée)
                fichiers.update(fichiers_nommes(racine, enfant))
                outils[nom] = version_outil(nom)
                continue
            if not _est_python(enfant[0]):
                suivie, raison = False, f"sous-processus {nom}"
                break
            python_lances += 1
            # (sa version est gardée : une mise à jour de cet interprète — python3.13 — rejoue la suite)
            interpretes[enfant[0]] = version_interprete(enfant[0], racine)
        if not suivie:
            break
        # chaque fils Python a dû écrire sa propre ligne (son ppid est ce processus) ; « -I », « -E », « -S » et un
        # environnement refait sans PYTHONPATH l'en empêchent → non suivie
        ecrits = sum(1 for m in lignes if m.get("ppid") == l.get("pid"))
        if ecrits < python_lances:
            suivie, raison = False, f"{python_lances - ecrits} fils Python sans suivi (-I, -E ou environnement refait)"
            break
    fichiers.add(os.path.relpath(suite, racine).replace(os.sep, "/"))
    emp_f = {rel: empreinte_fichier(os.path.join(racine, rel)) for rel in sorted(fichiers)}
    emp_d = {rel: listing(os.path.join(racine, rel if rel != "." else "")) for rel in sorted(dossiers)}
    return suivie, raison, emp_f, emp_d, outils, interpretes


# ------------------------------------------------------------------ les NOMS des contrôles (28/11/2026)
# Une ligne de contrôle vert, sous ses quatre formes : « OK␣␣␣nom » (62 suites), « ␣␣OK␣␣␣␣nom » (102), « ␣␣OK␣␣␣nom »,
# « OK␣␣nom » ; rien ne suit le nom d'un contrôle vert (le détail n'est imprimé qu'en cas d'échec)
LIGNE_OK = re.compile(r"^ {0,2}OK {2,4}(\S.*?)\s*$")
# les lignes de DURÉE qu'une suite imprime déjà (« Durée : 12.3 s », « (pilotes : … 4.1 s) ») : gardées au témoin, à lire
LIGNE_DUREE = re.compile(r"^\s*(?:Durée\s*:.*\d\s*s\b.*|\(.*\b\d+(?:[.,]\d+)?\s?s\b.*\))\s*$")
NOMBRE = re.compile(r"\d+(?:[.,]\d+)*")


def cle_controle(nom: str) -> str:
    """Le nom d'un contrôle sans ses MESURES : certains noms disent une durée ou un compte (« 18 pages, 3.8 s ») qui varie
    d'un passage à l'autre — la comparaison les neutralise (« # pages, # s »). La même règle sert au parcours du
    navigateur (outils/parcours_parallele.py l'importe d'ici : une source)."""
    return NOMBRE.sub("#", nom)


def noms_controles(sortie: str) -> list:
    """Les noms des contrôles VERTS d'une sortie de suite, dans l'ordre, répétitions comprises."""
    return [m.group(1) for m in (LIGNE_OK.match(l) for l in sortie.splitlines()) if m]


def lignes_duree(sortie: str) -> list:
    return [l.strip() for l in sortie.splitlines() if LIGNE_DUREE.match(l) and not LIGNE_OK.match(l)][:40]


def jouer(racine, suite):
    """Joue une suite dans un sous-processus suivi ; rend (etat, ok, ko, duree, sortie, erreurs, temoin)."""
    os.makedirs(os.path.join(racine, TEMOIN), exist_ok=True)
    fichier_suivi = os.path.join(racine, TEMOIN, "_suivi_" + os.path.basename(suite) + ".jsonl")
    try:
        os.remove(fichier_suivi)
    except OSError:
        pass
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(racine, SUIVI) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["STAB_SUIVI"] = fichier_suivi
    env["STAB_SUIVI_RACINE"] = racine
    env.setdefault(FILS_DE_CALCUL, "1")
    t0 = time.time()
    # (29/12/2026) la sortie d'une suite se lit SANS exiger de l'UTF-8 juste : une bibliothèque peut y écrire un message
    # brut (MuPDF, sur des pages abîmées exprès par une mutation, y a écrit l'octet 0xB0). Lu strictement, cet octet
    # levait ici — et faisait tomber le LANCEUR. Un octet illisible devient « � » ; les noms des contrôles n'en ont pas.
    p = subprocess.run([sys.executable, suite], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       cwd=racine, env=env)
    duree = time.time() - t0
    m = re.findall(r"RÉSULTAT\s*(?:FINAL)?\s*:\s*(\d+) OK, (\d+) échec", p.stdout)
    ok, ko = (int(m[-1][0]), int(m[-1][1])) if m else (0, 1)
    # (03/12/2026) une suite qui MEURT est rouge, quoi qu'elle ait imprimé avant : « ignoré » ne se lit que d'une suite
    # sortie proprement (code 0). Avant, un nom de contrôle déjà imprimé (« … une clé mal formée est ignorée ») suffisait à
    # dire IGNORÉE une suite tombée sur un délai dépassé : ni rouge, ni comptée, et le lanceur rendait 0.
    ignore = "ignoré" in p.stdout and not m and p.returncode == 0
    etat = "IGNORÉ" if ignore else ("VERT" if p.returncode == 0 and ko == 0 else "ROUGE")
    temoin = None
    if etat == "VERT":
        suivie, raison, fichiers, dossiers, outils, interpretes = depouiller_suivi(racine, suite, fichier_suivi)
        noms = sorted(cle_controle(n) for n in noms_controles(p.stdout))
        temoin = {"version": VERSION_TEMOIN, "python": sys.version.split()[0], "quand": datetime.now().isoformat(timespec="seconds"),
                  "duree": round(duree, 1), "ok": ok, "suivie": suivie, "raison": raison, "fichiers": fichiers, "dossiers": dossiers,
                  "outils": outils, "interpretes": interpretes, "noms": noms, "durees": lignes_duree(p.stdout)}
    try:
        os.remove(fichier_suivi)
    except OSError:
        pass
    return etat, ok, ko, duree, p.stdout, p.stderr, temoin


def ecrire_temoin(racine, suite, temoin):
    chemin = chemin_temoin(racine, suite)
    if temoin is None:
        try:
            os.remove(chemin)               # rouge : le vert d'avant ne vaut plus
        except OSError:
            pass
        return
    with open(chemin, "w", encoding="utf-8") as fh:
        json.dump(temoin, fh, ensure_ascii=False, indent=0)


# ------------------------------------------------------------------ comparer deux passages (« aucun nom perdu »)
def _dossier_temoins(dossier):
    """Le dossier des témoins : ``dossier`` lui-même, ou son ``.temoin_tests/`` s'il en a un (une racine de dépôt)."""
    return os.path.join(dossier, TEMOIN) if os.path.isdir(os.path.join(dossier, TEMOIN)) else dossier


def temoins_du_dossier(dossier) -> dict:
    """{suite (« test_x.py ») : témoin} des témoins d'un dossier, de toute version."""
    d = _dossier_temoins(dossier)
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "test_*.py.json"))):
        t = _lire_json(f)
        if t is not None:
            out[os.path.basename(f)[:-5]] = t
    return out


def comparer(avant: dict, apres: dict, existantes=None, perimes=None) -> dict:
    """La comparaison des NOMS de contrôle de deux passages ({suite : témoin} chacun) : par suite, les noms disparus et
    apparus (en multiensemble) ; « perdus » : les noms disparus de l'ENSEMBLE des suites comparées (un contrôle déplacé
    d'une suite à l'autre n'est pas perdu : il est « déplacé ») ; « sans_noms » : les suites d'avant dont on ne peut rien
    dire (pas de noms gardés, pas de témoin après, ou un témoin après PÉRIMÉ : ``perimes`` {suite : pourquoi}).
    ``existantes`` : les suites qui existent encore — une suite RETIRÉE n'a pas de témoin après, et ses noms doivent se
    retrouver ailleurs (sinon : perdus)."""
    par_suite, sans_noms = {}, []
    perimes = perimes or {}
    tous_avant, tous_apres = collections.Counter(), collections.Counter()
    for s in sorted(set(avant) | set(apres)):
        a, b = avant.get(s), apres.get(s)
        na = collections.Counter((a or {}).get("noms") or [])
        nb = collections.Counter((b or {}).get("noms") or [])
        if a is not None and "noms" not in a:
            sans_noms.append((s, "avant : témoin sans noms (version 1)"))
            continue
        if b is not None and s in perimes:
            sans_noms.append((s, f"après : témoin périmé ({perimes[s]}) — rejouer la suite"))
            continue
        retiree = existantes is not None and s not in existantes
        if a is not None and not retiree and (b is None or "noms" not in b):
            sans_noms.append((s, "après : pas de témoin vert avec ses noms"))
            continue
        tous_avant.update(na)
        tous_apres.update(nb)
        par_suite[s] = {"avant": sum(na.values()), "apres": sum(nb.values()),
                        "disparus": sorted((na - nb).elements()), "apparus": sorted((nb - na).elements())}
    perdus = sorted((tous_avant - tous_apres).elements())
    deplaces = sorted(n for s, r in par_suite.items() for n in r["disparus"] if n not in set(perdus))
    return {"par_suite": par_suite, "perdus": perdus, "deplaces": sorted(set(deplaces)), "sans_noms": sans_noms,
            "avant": sum(tous_avant.values()), "apres": sum(tous_apres.values())}


def dire_comparaison(c: dict, filtre=None) -> int:
    for s, r in c["par_suite"].items():
        if filtre and s not in filtre:
            continue
        etat = "MÊMES" if not r["disparus"] and not r["apparus"] else ("MOINS" if r["disparus"] else "PLUS")
        print(f"{etat:7s} tests/{s:45s} {r['avant']:5d} → {r['apres']:5d} noms"
              + (f"  (−{len(r['disparus'])}, +{len(r['apparus'])})" if r["disparus"] or r["apparus"] else ""))
        for n in r["disparus"][:20]:
            print(f"        − {n[:150]}" + ("   (déplacé dans une autre suite)" if n in c["deplaces"] else ""))
        for n in r["apparus"][:10]:
            print(f"        + {n[:150]}")
    for s, pourquoi in c["sans_noms"]:
        print(f"{'?':7s} tests/{s:45s} {pourquoi}")
    print(f"\nCOMPARAISON : {c['avant']} noms avant, {c['apres']} après — {len(c['perdus'])} perdu(s), "
          f"{len(c['deplaces'])} déplacé(s), {len(c['sans_noms'])} suite(s) sans comparaison")
    for n in c["perdus"][:40]:
        print(f"   perdu : {n[:160]}")
    return 1 if c["perdus"] or c["sans_noms"] else 0


# ------------------------------------------------------------------ les MODULES (« --module », 28/11/2026)
# Une suite appartient à un module par son NOM (ses mots contiennent la clé du registre, l'adresse de son établi ou un
# module absorbé : « test_api_web_dalle_nappes », « test_poutre_bois_moteur », « test_predalle_moteur ») ou, sans nom de
# module, par ce que son TÉMOIN l'a vue lire : les fichiers d'un seul module (« test_barre_maj1 » lit acier/barre/…,
# fichiers du module profil). Les fichiers d'un module : ceux dont le CHEMIN le nomme (beton/dalle/moteur.py,
# api_web/dessin_dalle.py, api_web/note_dalle.py) et ceux que les seules suites nommées de ce module lisent
# (beton/maturite/… pour « age ») — hors des fichiers COMMUNS, que les suites de plus de la moitié des modules lisent
# (api_web/commun.py, acier/garde_corps/membres.py, ndc_pdf/…). Une suite qui lit les fichiers de plus de la moitié des
# modules est TRANSVERSALE (test_site_web, test_api_web_modules…) : elle touche tout, et n'est jouée par « --module »
# qu'avec « --avec-transversales ».
_MOT = re.compile(r"[a-z0-9]+")


def mots(texte: str) -> tuple:
    return tuple(_MOT.findall(texte.lower()))


def _charger(chemin, nom):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def modules_absorbes(racine) -> dict:
    """{ancien module : module qui le sert} (site/web/constantes_site.py, REDIRECTIONS : la prédalle → la dalle), {} sans
    ce fichier."""
    cst = os.path.join(racine, "site", "web", "constantes_site.py")
    return dict(getattr(_charger(cst, "_constantes_du_lanceur"), "REDIRECTIONS", {})) if os.path.isfile(cst) else {}


def modules_du_depot(racine) -> dict:
    """{clé : [suites de mots qui la nomment]} : les modules du REGISTRE (api_web/registre.py, sa clé et l'adresse de son
    établi) et les modules ABSORBÉS (``modules_absorbes`` : la clé de l'ancien module nomme celui qui le sert). {} sans
    registre (un dépôt d'essai sans modules)."""
    chemin = os.path.join(racine, "api_web", "registre.py")
    if not os.path.isfile(chemin):
        return {}
    reg = _charger(chemin, "_registre_du_lanceur")
    noms = {cle: [mots(cle)] + ([mots(page)] if mots(page) != mots(cle) else []) for cle, page in reg.pages().items()}
    for ancien, vers in modules_absorbes(racine).items():
        if vers in noms:
            noms[vers].append(mots(ancien))
    return noms


def _nomme(suite_mots, noms) -> tuple:
    """(module, longueur, position) du module que ces mots nomment : la plus LONGUE suite de mots (« poutre bois » l'emporte
    sur « poutre »), puis la plus à gauche (« test_poutre_taux » est de la poutre) ; (None, 0, 0) sinon."""
    meilleur = (None, 0, 0)
    for cle, listes in noms.items():
        for m in listes:
            n = len(m)
            for i in range(len(suite_mots) - n + 1):
                if suite_mots[i:i + n] == m:
                    if n > meilleur[1] or (n == meilleur[1] and i < meilleur[2]):
                        meilleur = (cle, n, i)
                    break
    return meilleur


def module_du_nom(suite, noms):
    """Le module que le NOM d'une suite nomme (« tests/test_api_web_dalle.py » → « dalle »), ou None."""
    base = os.path.basename(suite)
    base = base[len("test_"):] if base.startswith("test_") else base
    return _nomme(mots(base[:-3] if base.endswith(".py") else base), noms)[0]


def module_du_chemin(rel, noms):
    """Le module que le CHEMIN d'un fichier nomme (« beton/dalle/moteur.py », « api_web/dessin_dalle.py ») : la plus longue
    suite de mots dans un élément du chemin (« saf/fondation_grue/… » est des fondations de grue), puis le premier élément
    (« acier/assemblages/poutre_poutre/… » est des assemblages) ; None sinon."""
    meilleur = (None, 0, 0)
    for j, el in enumerate(rel.split("/")):
        cle, n, _ = _nomme(mots(os.path.splitext(el)[0]), noms)
        if cle and n > meilleur[1]:
            meilleur = (cle, n, j)
    return meilleur[0]


def fichiers_lus(racine, suite):
    """Les fichiers que le témoin d'une suite l'a vue lire (témoin de toute version : seule la liste sert ici), ou None."""
    t = _lire_json(chemin_temoin(racine, suite))
    return set((t or {}).get("fichiers") or {}) if t else None


def carte_des_modules(racine, suites) -> dict:
    """La répartition des suites par module : {"noms", "par_nom" {suite: module|None}, "lus" {suite: fichiers|None},
    "fichiers" {module: fichiers propres}, "communs", "modules_de" {suite: {module: [fichiers lus du module]}},
    "transversales"}."""
    noms = modules_du_depot(racine)
    par_nom = {s: module_du_nom(s, noms) for s in suites}
    lus = {s: fichiers_lus(racine, s) for s in suites}
    est_suite = re.compile(r"^tests/test_[^/]*\.py$")
    lecteurs = collections.defaultdict(set)          # fichier → modules dont une suite NOMMÉE le lit
    for s, f in lus.items():
        if f and par_nom[s]:
            for x in f:
                lecteurs[x].add(par_nom[s])
    moitie = len(noms) / 2
    communs = {x for x, m in lecteurs.items() if len(m) > moitie}
    fichiers = collections.defaultdict(set)
    for x in set(lecteurs) | {x for f in lus.values() if f for x in f}:
        if x in communs or est_suite.match(x):
            continue
        cle = module_du_chemin(x, noms)
        if cle is None and len(lecteurs.get(x, ())) == 1:
            cle = next(iter(lecteurs[x]))
        if cle:
            fichiers[cle].add(x)
    proprietaire = {x: cle for cle, fs in fichiers.items() for x in fs}
    modules_de = {}
    for s, f in lus.items():
        d = collections.defaultdict(list)
        for x in sorted(f or ()):
            if x in proprietaire:
                d[proprietaire[x]].append(x)
        modules_de[s] = dict(d)
    transversales = {s for s, d in modules_de.items() if len(d) > moitie}
    return {"noms": noms, "par_nom": par_nom, "lus": lus, "fichiers": dict(fichiers), "communs": communs,
            "modules_de": modules_de, "transversales": transversales}


def suites_du_module(carte, cle) -> dict:
    """{"propres": {suite: pourquoi}, "touchent": {suite: pourquoi}, "transversales": {suite: pourquoi}} d'un module :
    PROPRES, les suites qui le nomment, et celles qui ne nomment aucun module et ne lisent que ses fichiers ; qui le
    TOUCHENT, les autres suites qui lisent ses fichiers (ses consommateurs : le SAF calcule avec la dalle) ;
    TRANSVERSALES, celles qui lisent les fichiers de plus de la moitié des modules."""
    out = {"propres": {}, "touchent": {}, "transversales": {}}
    for s in sorted(carte["par_nom"]):
        nomme, lus_du = carte["par_nom"][s], carte["modules_de"][s]
        if nomme == cle:
            out["propres"][s] = "par son nom"
        elif nomme is None and set(lus_du) == {cle}:
            out["propres"][s] = "par ses fichiers lus : " + ", ".join(lus_du[cle][:3]) + (" …" if len(lus_du[cle]) > 3 else "")
        elif cle in lus_du:
            pourquoi = "lit " + ", ".join(lus_du[cle][:3]) + (" …" if len(lus_du[cle]) > 3 else "")
            # (relecture D2) une suite qui NOMME un module et lit les fichiers de celui-ci le touche, même si elle lit beaucoup de
            # modules : l'exclusion « transversale » ne vaut que pour les suites sans nom de module
            out["transversales" if (s in carte["transversales"] and nomme is None) else "touchent"][s] = pourquoi
        elif carte["lus"].get(s) is None:
            # (relecture D1) sans témoin (rouge au dernier passage, ou jamais jouée), on ne sait pas ce que la suite lit : elle
            # est jouée par prudence plutôt qu'oubliée
            out["touchent"][s] = "sans témoin (rouge au dernier passage ou jamais jouée) : jouée par prudence"
    return out


def cle_demandee(carte, demande):
    """La clé du module demandé : une clé du registre, ou un module absorbé (« predalle » → « dalle »), ou None."""
    if demande in carte["noms"]:
        return demande
    for cle, listes in carte["noms"].items():
        if mots(demande) in listes:
            return cle
    return None


def dire_modules(carte) -> None:
    """« --module » sans clé : chaque module, ses suites propres et celles qui le touchent ; puis les transversales et les
    suites sans module."""
    sans_temoin = [s for s, f in carte["lus"].items() if f is None]
    for cle in sorted(carte["noms"]):
        r = suites_du_module(carte, cle)
        alias = [" ".join(m) for m in carte["noms"][cle][1:]]
        print(f"{cle}" + (f"  ({', '.join(alias)})" if alias else "") + f" : {len(r['propres'])} suites propres, "
              f"{len(r['touchent'])} qui le touchent")
        print("    propres : " + ", ".join(os.path.basename(s)[5:-3] for s in r["propres"]))
        if r["touchent"]:
            print("    le touchent : " + ", ".join(os.path.basename(s)[5:-3] for s in r["touchent"]))
    hors = [s for s in carte["par_nom"] if carte["par_nom"][s] is None and not carte["modules_de"][s]]
    trans = sorted(carte["transversales"])
    print(f"\ntransversales ({len(trans)}, elles lisent les fichiers de plus de la moitié des modules) : "
          + ", ".join(os.path.basename(s)[5:-3] for s in trans))
    print(f"sans module ({len(hors)}) : " + ", ".join(os.path.basename(s)[5:-3] for s in hors))
    if sans_temoin:
        print(f"({len(sans_temoin)} suite(s) sans témoin : rangées par leur nom seulement — "
              + ", ".join(os.path.basename(s)[5:-3] for s in sans_temoin[:12]) + (" …" if len(sans_temoin) > 12 else "") + ")")


# ------------------------------------------------------------------ le lanceur
def principal(argv):
    o = lire_arguments(argv)
    racine = os.path.abspath(o["racine"] or os.path.dirname(os.path.abspath(__file__)))
    suites = sorted(f for f in glob.glob(os.path.join(racine, "tests", "test_*.py"))
                    if not o["filtres"] or any(x in os.path.basename(f) for x in o["filtres"]))
    suites = [os.path.relpath(f, racine) for f in suites]
    if o["comparer"]:
        # avant : toutes ses suites (une suite retirée depuis compte : ses noms doivent se retrouver ailleurs) ; après : les
        # témoins des suites qui EXISTENT (le témoin d'une suite retirée ne prouve rien) et qui sont à jour (un témoin suivi
        # dont une dépendance a bougé depuis est d'un autre état du dépôt)
        def choisie(s):
            return not o["filtres"] or any(x in s for x in o["filtres"])
        existantes = {os.path.basename(s) for s in suites}
        avant = {s: t for s, t in temoins_du_dossier(o["comparer"]).items() if choisie(s)}
        apres = {s: t for s, t in temoins_du_dossier(racine).items() if s in existantes}
        perimes = {}
        for s, t in apres.items():
            if t.get("suivie") and t.get("version") == VERSION_TEMOIN:
                r = raison_de_rejouer(racine, os.path.join("tests", s), t)
                if r is not None:
                    perimes[s] = r
            elif not t.get("suivie"):
                # (relecture D3) un témoin NON SUIVI ne garde pas ses dépendances : il ne prouve rien s'il n'est pas plus récent
                # que le fichier de la suite et que le témoin d'avant
                q, qa = t.get("quand", ""), (avant.get(s) or {}).get("quand", "")
                chemin = os.path.join(racine, "tests", s)
                mt = datetime.fromtimestamp(os.path.getmtime(chemin)).isoformat(timespec="seconds") if os.path.exists(chemin) else ""
                if q <= mt or (qa and q <= qa):
                    perimes[s] = "non suivie : témoin plus ancien que la suite ou que le témoin d'avant (la rejouer)"
        return dire_comparaison(comparer(avant, apres, existantes, perimes))
    if o["module"] is not None:
        carte = carte_des_modules(racine, suites)
        if not carte["noms"]:
            sys.exit("--module : pas de registre des modules (api_web/registre.py) dans ce dépôt")
        if o["module"] == "":
            dire_modules(carte)
            return 0
        cle = cle_demandee(carte, o["module"])
        if cle is None:
            sys.exit(f"--module {o['module']} : module inconnu (le registre : {', '.join(sorted(carte['noms']))})")
        r = suites_du_module(carte, cle)
        print(f"module {cle} : {len(r['propres'])} suites propres, {len(r['touchent'])} qui le touchent"
              + ("" if o["transversales"] else f" ; {len(r['transversales'])} transversales NON jouées (--avec-transversales)"))
        for titre, cles in (("propre", r["propres"]), ("le touche", r["touchent"]), ("transversale", r["transversales"])):
            for s, pourquoi in cles.items():
                print(f"   {titre:12s} {s:45s} {pourquoi[:110]}")
        print("   (un sous-ensemble : le lanceur sans option reste la règle avant de livrer)\n")
        choisies = set(r["propres"]) | set(r["touchent"]) | (set(r["transversales"]) if o["transversales"] else set())
        suites = [s for s in suites if s in choisies]
    temoins = {f: lire_temoin(racine, f) for f in suites}
    a_jouer, inchangees = [], []
    for f in suites:
        raison = "demandé (--tout)" if o["tout"] else raison_de_rejouer(racine, f, temoins[f])
        if raison is None:
            inchangees.append(f)
        else:
            a_jouer.append((f, raison))
    # les plus longues d'abord (meilleur remplissage des cœurs) ; les inconnues en tête
    a_jouer.sort(key=lambda fr: -(temoins[fr[0]] or {}).get("duree", 1e9))
    resume = []
    for f in inchangees:
        t = temoins[f]
        quand = datetime.fromisoformat(t["quand"]).strftime("%d/%m %H:%M")
        print(f"{'INCHANGÉ':7s} {f:45s} {t['ok']:4d} OK   0 échec(s)  {t['duree']:6.1f} s  (vert le {quand}, rien n'a bougé)")
        resume.append((f, t["ok"], 0, "INCHANGÉ", 0.0))
    debut = time.time()
    n_par = o["n"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, n_par)) as pool:
        futurs = {pool.submit(jouer, racine, f): (f, raison) for f, raison in a_jouer}
        for fut in concurrent.futures.as_completed(futurs):
            f, raison = futurs[fut]
            # (29/12/2026) le JEU d'une suite qui lève (hors de la suite elle-même) la rend ROUGE, avec sa raison ; les
            # autres suites sont rendues et le total est dit. Avant, l'exception sortait d'ici : les suites encore à
            # rendre tournaient jusqu'au bout pour rien (la sortie du bloc les attend) — ni verdict, ni témoin, ni total.
            try:
                etat, ok, ko, duree, sortie, erreurs, temoin = fut.result()
            except Exception as e:
                etat, ok, ko, duree, sortie, temoin = "ROUGE", 0, 1, 0.0, "", None
                erreurs = f"le lanceur n'a pas pu jouer cette suite — {type(e).__name__} : {e}"
            ecrire_temoin(racine, f, temoin)
            resume.append((f, ok, ko, etat, duree))
            suivi = "" if temoin is None or temoin["suivie"] else "  · non suivie, toujours rejouée"
            # (le compte des noms lus doit être celui du « RÉSULTAT » : sinon la comparaison des noms est incomplète)
            noms = "" if temoin is None or len(temoin["noms"]) == ok else f"  · {len(temoin['noms'])} noms lus pour {ok} OK"
            print(f"{etat:7s} {f:45s} {ok:4d} OK {ko:3d} échec(s)  {duree:6.1f} s" + (f"  ← {raison}" if o["pourquoi"] else "")
                  + suivi + noms, flush=True)
            if etat == "ROUGE":
                print("        " + (sortie.strip().splitlines() or [""])[-1][:160])
                for l in erreurs.strip().splitlines()[-3:]:
                    print("        " + l[:160])
    tot_ok = sum(r[1] for r in resume)
    tot_ko = sum(r[2] for r in resume)
    rouges = [r[0] for r in resume if r[3] == "ROUGE"]
    print(f"\nTOTAL : {tot_ok} OK, {tot_ko} échec(s) — {len(suites) - len(rouges)}/{len(suites)} suites vertes "
          f"({len(a_jouer)} jouée{'s' if len(a_jouer) > 1 else ''} en {time.time() - debut:.0f} s sur {n_par} processus, "
          f"{len(inchangees)} inchangée{'s' if len(inchangees) > 1 else ''})")
    return 1 if rouges else 0


if __name__ == "__main__":
    sys.exit(principal(sys.argv[1:]))
