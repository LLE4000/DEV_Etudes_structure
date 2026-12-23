# -*- coding: utf-8 -*-
"""La SONDE du corpus des notes (lot DH, G1) : joue UNE source et relève chaque appel d'un générateur de note
(``corpus.ENTREES``) avec ses entrées, copiées (pickle) au moment de l'appel — pour les rendre ensuite proprement,
hors de la suite et de ses mutations (``rendre.py``).

    python3.12 tests/outils_notes/sonde.py --suite tests/test_x.py <sortie.pkl>
    python3.12 tests/outils_notes/sonde.py --references <module> <sortie.pkl>

L'IDENTIFIANT d'une entrée (constat de relecture du 16/12/2026) : dans une suite, la suite, le genre et l'EMPREINTE de
ses entrées (``sources.nom_document``) — une ligne ajoutée à la suite ne renomme plus rien ; son ORIGINE (la ligne de la
suite qui a demandé la note, le cadre le plus extérieur dans le fichier de la suite, « #k » quand la même ligne fait
plusieurs notes) est gardée comme une information ; les tirages de test_note_a3_substitutions portent leur nom ; un cas
de référence, « ref:<module>:<nom du cas> ».

L'empreinte d'une entrée ne dépend pas du jour : les dates d'« aujourd'hui » de ses entrées (une date, une date écrite
« 16/12/2026 » par le code du site) y sont lues comme la date figée du corpus (``sources.neutre``). (La date n'est pas
figée pendant que la suite joue : remplacer les classes de ``datetime`` arrête une suite qui charge Streamlit —
test_assemblages_note s'arrêtait sans relevé.) Ni du fichier où la suite fait écrire la note (lot DH, étape 3, reliquat 7) :
les paramètres de SORTIE du générateur (``sources.PARAMS_CHEMIN`` : ``chemin``, ``path``, ``output_path``) y valent
None, comme au rendu (``sources.sans_chemin``). Un fichier temporaire tiré au hasard renommait 58 entrées (107 documents)
à chaque corpus complet ; deux appels qui ne diffèrent que par lui sont désormais le même document (un « doublon »).

Le relevé dit aussi, pour la garde du corpus, le CODE de fin de la suite (0, le code de son ``sys.exit``, ou l'exception
qui l'a arrêtée) et les fichiers du dépôt qu'elle a CHARGÉS (``fichiers``)."""
import copy
import functools
import hashlib
import importlib
import inspect
import io
import os
import pickle
import sys
import threading
import time

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))
os.chdir(RACINE)

from outils_notes import sources as CO  # noqa: E402

ENTREES, ERREURS, _VUES, _PAR_ORIGINE, _APPELS = [], [], set(), {}, set()
PERDUES = []                  # les notes que la source a faites et qu'aucune entrée ne porte : (genre, générateur, où, pourquoi)
_PORTEES = [0]                # combien d'appels une entrée a portés (ajoutée, ou « doublon » d'une entrée déjà là)
_LOCAL = threading.local()
SOURCE = None                 # le fichier de la suite jouée (pour l'origine)


def _origine():
    f, ligne = sys._getframe(2), None
    while f is not None:
        if SOURCE and os.path.abspath(f.f_code.co_filename) == SOURCE:
            ligne = f.f_lineno
        f = f.f_back
    return ligne


def relever(genre, cible, a3, args, kwargs, nom=None, ident=None, module_appelant=None, fn=None, ote=0):
    """Garde une entrée : rend « ajoutée », « doublon » (déjà relevée), ou None si ses entrées ne se copient pas
    (l'appel n'est alors pas relevé). ``fn`` : le générateur appelé (ses paramètres de sortie ne font pas l'empreinte :
    ``sources.neutre``) ; ``ote`` : ses premiers paramètres que ``args`` ne porte pas."""
    try:
        b = pickle.dumps((args, kwargs), protocol=4)
        bn = pickle.dumps(CO.neutre(cible, tuple(args), kwargs, fn, ote), protocol=4)
        ba = pickle.dumps(CO.neutre(cible, tuple(args), kwargs), protocol=4)
    except Exception as err:  # noqa: BLE001
        ERREURS.append((genre, cible, repr(err)[:200]))
        return None
    tete = (cible + "|" + (module_appelant or "")).encode()
    emp = hashlib.sha1(tete + bn).hexdigest()
    # l'ORIGINE compte les APPELS distincts de la ligne, fichier de sortie compris (comme avant l'étape 3 : un appel
    # extérieur retiré parce qu'il a fait une note A3 s'oublie, ``_envelopper``) : un appel qui ne diffère d'un autre que
    # par son fichier de sortie est le même DOCUMENT (un doublon, pas relevé), mais il reste un appel de la ligne —
    # l'origine des documents qui suivent ne change pas
    appel = hashlib.sha1(tete + ba).hexdigest()
    base = k = None
    if appel not in _APPELS:
        _APPELS.add(appel)
        base = f"{os.path.basename(SOURCE or '?')[:-3]}:{_origine()}"
        k = _PAR_ORIGINE.get(base, 0)
        _PAR_ORIGINE[base] = k + 1
    _PORTEES[0] += 1
    if emp in _VUES or base is None:
        return "doublon"
    _VUES.add(emp)
    origine = base + (f"#{k}" if k else "")
    if ident is None:
        ident = CO.nom_document(os.path.basename(SOURCE or "?")[:-3], genre, emp)
    ENTREES.append(dict(id=ident, genre=genre, cible=cible, a3=a3, args=b, nom=nom, empreinte=emp, origine=origine,
                        module_appelant=module_appelant, source=os.path.basename(SOURCE or "?"), appel=appel))
    return "ajoutée"


def _envelopper(genre, module, attr, a3):
    mod = importlib.import_module(module)
    porteur = mod
    parts = attr.split(".")
    for p in parts[:-1]:
        porteur = getattr(porteur, p)
    vraie = getattr(porteur, parts[-1])
    cible = f"{module}:{attr}"
    note = getattr(mod, CO.EQUIVALENTS[cible]) if cible in CO.EQUIVALENTS else None      # (la note que ce document fait)
    if note is not None:
        cible = f"{module}:{CO.EQUIVALENTS[cible]}"

    @functools.wraps(vraie)
    def enveloppe(*a, **k):
        if CO.dans_un_essai(sys._getframe(1)):          # (un ESSAI de mise en page n'est pas une note : décision R4)
            return vraie(*a, **k)
        pile = getattr(_LOCAL, "pile", None)
        if pile is None:
            pile = _LOCAL.pile = []
        if a3 is True:
            appelant = sys._getframe(1).f_globals.get("__name__", "?") if genre == "assemblages" else None
            args = (a[1],) + tuple(a[2:]) if genre == "assemblages" else a       # (T ne se copie pas : le module le refait)
            for cadre in pile:
                cadre["a3"] = True
            relever(genre, cible, True, args, k, module_appelant=appelant, fn=vraie,
                    ote=1 if genre == "assemblages" else 0)
            return vraie(*a, **k)
        if pile:                                         # un appel du dedans : l'appel extérieur le porte
            return vraie(*a, **k)
        n0 = len(ENTREES)
        if note is not None:                             # (les mêmes entrées, sans le fichier où la suite l'écrit)
            pris = inspect.signature(vraie).bind(*a, **k).arguments
            etat = relever(genre, cible, False, tuple(pris[p] for p in inspect.signature(note).parameters if p in pris),
                           {}, fn=inspect.unwrap(note))
        else:
            etat = relever(genre, cible, a3 if a3 == CO.DOCUMENT else False, a, k, fn=vraie)
        if etat is None:                                 # (entrées qui ne se copient pas : les appels du dedans)
            return _suivre(vraie, a, k, genre, cible)
        cadre = {"a3": False}
        pile.append(cadre)
        try:
            return vraie(*a, **k)
        finally:
            pile.pop()
            # il a fait une note A3 : elle est relevée à son générateur (un DOCUMENT est gardé : ses pages à lui)
            if cadre["a3"] and etat == "ajoutée" and a3 != CO.DOCUMENT:
                perdu = ENTREES.pop(n0)
                _VUES.discard(perdu["empreinte"])
                _APPELS.discard(perdu["appel"])

    setattr(porteur, parts[-1], enveloppe)


def _suivre(vraie, a, k, genre, cible):
    """L'appel ``vraie(*a, **k)`` d'un générateur dont les entrées ne se copient pas : un appel du DEDANS porte la note
    (le générateur du moteur qu'il appelle) ; à défaut, l'appel lui-même, le générateur reçu en argument donné par son NOM
    (``sources.nom_de``) — sinon elle est PERDUE pour le corpus, et cela se dit (``PERDUES``) : une note qui échappe aux
    gardes sans un mot les rendrait vertes pour rien."""
    pourquoi, portees, perdues = ERREURS[-1][2], _PORTEES[0], len(PERDUES)
    noms = [CO.nom_de(x) for x in a]
    avant = copy.deepcopy(([n or x for n, x in zip(noms, a)], k)) if any(noms) else None
    res = vraie(*a, **k)
    if _PORTEES[0] != portees or len(PERDUES) != perdues:
        return res
    if avant and relever(genre, cible, False, tuple(avant[0]), avant[1], fn=vraie) is not None:
        return res
    source = os.path.basename(SOURCE or "?")[:-3]
    if (source, cible) not in CO.PAS_DES_NOTES:
        PERDUES.append((genre, cible, f"{source}:{_origine()}", pourquoi))
    return res


def poser():
    for genre, module, attr, a3 in CO.ENTREES:
        _envelopper(genre, module, attr, a3)


# ------------------------------------------------------------------ les tirages de test_note_a3_substitutions
VARIANTE_MODULE = {
    "plat d'âme poutre–poutre": "acier.assemblages.poutre_poutre.plat_ame.note_a3",
    "plat d'âme sur poteau": "acier.assemblages.poutre_poteau.plat_ame_poteau.note_a3",
    "doubles cornières poutre–poutre": "acier.assemblages.poutre_poutre.doubles_cornieres.note_a3",
    "doubles cornières sur poteau": "acier.assemblages.poutre_poteau.doubles_cornieres_poteau.note_a3",
    "platine d'about poutre–poutre": "acier.assemblages.poutre_poutre.platine_about.note_a3",
    "platine d'about sur poteau": "acier.assemblages.poutre_poteau.platine_about_poteau.note_a3",
    "joint par éclisses": "acier.assemblages.poutre_poutre.eclisses.note_a3",
    "pied de poteau (vérification complète)": "acier.assemblages.pied_poteau.platine_beton.note_a3",
    "pied de poteau (calcul manuel)": "acier.assemblages.pied_poteau.platine_beton.note_a3",
}


def substitutions(g):
    """Les cas de test_note_a3_substitutions (la suite ne fait pas de PDF) en entrées de générateur."""
    from api_web import profil as P
    infos = {"nom_projet": "Essai", "partie": "A1"}
    for variante, cas in g.get("TOUS", {}).items():
        if variante in VARIANTE_MODULE:
            for nom, R in cas:
                relever("assemblages", "acier.assemblages.note_a3:generer", True, (R, infos), {}, nom=nom,
                        ident=f"subst:{variante}:{nom}", module_appelant=VARIANTE_MODULE[variante])
    for nom, R in g.get("CAS_CO", []):
        relever("corniere", "acier.corniere.note_a3:generer_note", True,
                ({"version": 2, "cornieres": [R.res["corniere"]]}, {"nom_projet": "Essai"}), {},
                nom=nom, ident=f"subst:cornière:{nom}")
    for nom, R in g.get("CAS_PR", []):
        ms = tuple(R.r["methodes"])
        imp = "deux" if len(ms) == 2 else ms[0]
        relever("profil", "api_web.note_profil_a3:generer_note", True,
                (P.etat_de([R.el], impression=imp), {"nom_projet": "Essai"}), {}, nom=nom,
                ident=f"subst:profil:{nom}:{imp}")
    for nom, R in g.get("CAS_SO", []):
        relever("soudures", "acier.soudures.note:_document", True, ({}, [R.cas], {"nom_projet": "Essai"}, None), {},
                nom=nom, ident=f"subst:soudures:{nom}")


# ------------------------------------------------------------------ les cas de référence
def references(module):
    """Joue chaque cas de référence du module par le routeur (avec son carnet), puis demande sa note."""
    import json
    import carnets_essai as CE
    from reference_refonte import cas as RC
    global SOURCE
    for c in RC.CAS.get(module, []):
        etat = None
        ok = True
        for pas in c["pas"]:
            q = dict(pas, module=module)
            if "etat" not in q and etat is not None:
                q["etat"] = etat
            try:
                r = json.loads(CE.traiter(json.dumps(q)))
            except Exception as err:  # noqa: BLE001
                ERREURS.append((module, c["nom"], repr(err)[:200]))
                ok = False
                break
            if not r.get("ok", True) or r.get("erreur"):
                ok = False
                break
            etat = r.get("etat", etat)
        if not ok or etat is None:
            continue
        for quoi in ("note_pdf", "rapport_projet"):
            n0, portees, perdues = len(ENTREES), _PORTEES[0], len(PERDUES)
            rep = ""
            try:
                rep = CE.traiter(json.dumps({"module": module, "action": "telecharger", "etat": etat, "quoi": quoi,
                                             "infos": {"nom": "Essai", "chantier": "Chantier", "indice": "B",
                                                       "date": "16/12/2026"}}))
            except Exception as err:  # noqa: BLE001
                ERREURS.append((module, c["nom"], quoi, repr(err)[:200]))
            if "application/pdf" in rep and _PORTEES[0] == portees and len(PERDUES) == perdues:
                PERDUES.append((module, f"telecharger « {quoi} »", c["nom"], "un PDF qu'aucun générateur relevé n'a fait "
                                "(sources.ENTREES)"))
            for k, e in enumerate(ENTREES[n0:]):
                e["id"] = f"ref:{module}:{c['nom']}:{quoi}" + (f"#{k}" if k else "")
                e["nom"] = c["nom"]


def main():
    global SOURCE
    sorte, quoi, sortie = sys.argv[1], sys.argv[2], sys.argv[3]
    poser()
    t0 = time.time()
    code = 0
    modules = None
    if sorte == "--suite":
        SOURCE = os.path.join(RACINE, quoi)
        g = {"__name__": "__main__", "__file__": SOURCE, "__builtins__": __builtins__}
        sys.argv = [SOURCE]
        sortie_std = sys.stdout
        try:
            exec(compile(open(SOURCE, encoding="utf-8").read(), SOURCE, "exec"), g)  # noqa: S102
        except SystemExit as e:
            code = e.code
        except BaseException as e:  # noqa: BLE001
            code = repr(e)[:300]
        sys.stdout = sortie_std
        if os.path.basename(SOURCE) == "test_note_a3_substitutions.py":
            substitutions(g)
    else:
        SOURCE = os.path.join(RACINE, "tests", "reference_refonte", "cas.py")
        references(quoi)
        modules = sorted(sys.modules["reference_refonte.cas"].CAS)
    fichiers = sorted({os.path.relpath(f, RACINE).replace(os.sep, "/") for f in
                       (getattr(m, "__file__", None) for m in list(sys.modules.values())) if f
                       and os.path.abspath(f).startswith(RACINE + os.sep)})
    if not isinstance(code, (int, type(None))):
        code = str(code)
    with open(sortie, "wb") as fh:
        pickle.dump(dict(source=quoi, code=code or 0, duree=time.time() - t0, entrees=ENTREES, erreurs=ERREURS,
                         perdues=PERDUES, modules=modules, fichiers=fichiers), fh, protocol=4)
    print(f"SONDE {quoi} : code {code}, {time.time() - t0:.1f} s, {len(ENTREES)} entrées, {len(ERREURS)} erreurs, "
          f"{len(PERDUES)} notes perdues", file=sys.stderr)
    os._exit(0)


if __name__ == "__main__":
    main()
