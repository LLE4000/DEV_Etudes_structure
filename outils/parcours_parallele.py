#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Le PARCOURS COMPLET du navigateur (site/web/verifier_site.js) joué EN MORCEAUX, plusieurs à la fois — le même parcours,
sans un contrôle de moins, en moins de temps (demande du propriétaire, 13/11/2026 : « si on sait faire plein de trucs en
même temps … sans se tromper »).

    python3 outils/parcours_parallele.py http://127.0.0.1:8770 <dossier>          # tout le parcours, 3 à la fois
    python3 outils/parcours_parallele.py http://127.0.0.1:8770 <dossier> -j 2     # 2 à la fois
    python3 outils/parcours_parallele.py … --reference <journal d'un passage complet>   # compare les contrôles
    python3 outils/parcours_parallele.py http://127.0.0.1:8770 <dossier> --module dalle  # le harnais d'UN module
    python3 outils/parcours_parallele.py --module                                  # chaque module et ses morceaux

Chaque MORCEAU est un filtre du parcours (« garde », « poutre », « formats »…), joué par son propre processus et son
propre navigateur, exactement comme on le joue à la main (``node site/web/verifier_site.js <base> <captures> <filtre>``).
Les morceaux couvrent TOUT le parcours : la liste MORCEAUX est liée par un test aux sections du fichier (chaque garde
« if (… FILTRE === 'x') » a son morceau), et « demarrage » (verifier_demarrage.js) en est un.

Ce qui garantit qu'on ne perd rien :
- chaque morceau rend son code de sortie ; un seul rouge (ou un « non mesuré », code 3) fait rougir le tout ;
- le COMPTE : la somme des contrôles est écrite, morceau par morceau ;
- la COUVERTURE (``--reference``) : chaque contrôle d'un passage complet de référence (son NOM, sans le détail mesuré)
  doit se retrouver dans l'union des morceaux ; un nom absent est dit, et le passage rougit ;
- l'empreinte de construction : chaque morceau la vérifie déjà (le parcours refuse de conclure si le site a été
  reconstruit sous lui).

Les durées du dernier passage (``.temoin_tests/parcours.json``, jamais versionné) ordonnent les morceaux, les plus longs
d'abord.

Les morceaux qui MESURENT DES TEMPS (``SEULS`` : « demarrage », ses délais de démarrage, ses tâches longues) sont joués
SEULS, APRÈS les autres : joués en même temps que deux autres navigateurs, la machine est trop chargée (14/11/2026 :
charge 3,8 à 6,9 sur 4 cœurs) — le morceau refuse alors de conclure (« temps : non mesurable », code 3) et ses contrôles
réglés sur des délais ne prouvent plus rien.

LE HARNAIS D'UN MODULE (``--module <clé>``, 28/11/2026 ; docs/TESTS.md, « Travailler sur un module ») : les morceaux
propres au module — « module:<clé> » et « formats:<clé> » (et ceux des modules qu'il a absorbés : la prédalle pour la
dalle), « note_pdf:<clé> » s'il fait sa note PDF, « lignes:<clé> », « boites:<clé> », « dessins:<clé> », et les SECTIONS du parcours que la table ``SECTIONS`` lui donne et que
« module:<clé> » ne joue pas déjà (« garde » pour le garde-corps, « meteo » pour l'âge du béton, « exporter » pour les
fondations de grue…). La table est écrite UNE fois, ici ; tests/test_parcours_parallele.py la lie aux gardes du parcours
(une section sans ligne fait rougir). Une feuille ou un script COMMUN (css/site.css, js/etabli.js, la charte) touche
tous les modules : alors le passage complet. Avec ``--module``, ``--reference`` est le DOSSIER des journaux d'un passage
en morceaux : ses contrôles rangés sous le module (par la table, et dans les journaux communs « modules », « formats »,
« note_pdf » par le module que leur préfixe nomme) doivent tous se retrouver.
"""
import argparse
import concurrent.futures
import glob
import importlib.util
import json
import os
import re
import subprocess
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIF = os.path.join(RACINE, "site", "web", "verifier_site.js")
TEMOIN = os.path.join(RACINE, ".temoin_tests", "parcours.json")
# les morceaux : l'union est le passage complet (test : tests/test_parcours_parallele.py)
MORCEAUX = ("formats", "modules", "garde", "poutre", "telecharger", "exporter", "meteo", "sonde", "enregistrement",
            "ouverture", "pilote", "corniere", "barres", "assemblages", "saf", "sol", "soudures", "prix_grues", "plaques", "piege", "bibliotheque", "note_pdf", "bureau",
            "lignes",
            "boites",
            "dessins",
            "demarrage")
# les morceaux joués SEULS, après les autres (ils mesurent des temps : une machine chargée les rend « non mesurés »)
SEULS = ("sonde", "demarrage")
LIGNE = re.compile(r"^(OK|KO)\s{2}(.*?)(?:\s{2}.*)?$")

# chaque SECTION du parcours (un filtre de verifier_site.js) → le module qu'elle contrôle, ou None : une mécanique COMMUNE
# (l'accueil, l'enregistrement, l'ouverture, le pilote, les bibliothèques, le bureau…). Les familles PAR MODULE
# (« module:<clé> », « formats:<clé> », « note_pdf:<clé> ») ne sont pas des sections : chaque module a la sienne.
SECTIONS = {
    "modules": None,          # (chaque module : « module:<clé> »)
    "formats": None,          # (chaque module : « formats:<clé> »)
    "note_pdf": None,         # (chaque module qui fait sa note : « note_pdf:<clé> »)
    "garde": "garde_corps",
    "poutre": "poutre",
    "telecharger": None,      # (le téléchargement d'un fichier du moteur, essayé sur la poutre)
    "exporter": "fondation_grue",   # (le menu d'export RBAR : plans, DWG, contrôle avant export)
    "meteo": "age",           # (la météo de la maturité du béton)
    "sonde": None,
    "enregistrement": None,
    "ouverture": None,
    "pilote": None,           # (la mécanique de l'établi, essayée sur la poutre et le garde-corps)
    "envoi": "poutre",        # (« Envoyer vers Taux d'armature », sur la page de la poutre ; joué aussi par « pilote »)
    "doigt": None,            # (les poignées d'un cadre au doigt, joué aussi par « pilote »)
    "corniere": "corniere",
    "barres": "profil",
    "assemblages": "assemblages",
    "saf": "saf",
    "sol": "sol",             # (03/12/2026 : l'essai sans frottement, collé puis découpé — joué aussi par « module:sol »)
    "soudures": "soudures",   # (04/12/2026 : l'écran « phrase », P1 à P12 et P14 aux cinq formats — joué aussi par « module:soudures »)
    "prix_grues": "prix_grues",
    "plaques": "dalle",       # (la dalle et la prédalle, module absorbé)
    "nappes": "dalle",
    "piege": None,
    "bibliotheque": None,
    "bibliotheque_acier": None,     # (01/12/2026 : la Bibliothèque Acier seule — joué aussi par « bibliotheque »)
    "bibliotheque_autres": None,
    "bureau": None,
    "lignes": None,           # (lot DH, étape 5 : où une ligne finit — chaque module : « lignes:<clé> » ; voir ECLATES)
    "boites": None,           # (lot DH, étape 5 : rien hors de sa boîte ni de la fenêtre — chaque module : « boites:<clé> » ; voir ECLATES)
    "dessins": None,          # (lot DH, étape 5 : les dessins de l'écran — chaque module : « dessins:<clé> » ; voir ECLATES)
    "demarrage": None,
}
# les familles de filtres PAR MODULE de verifier_site.js : « module:dalle », « formats:dalle », « note_pdf:dalle », « dessins:dalle »…
FAMILLES_PAR_MODULE = ("module:", "formats:", "note_pdf:", "lignes:", "boites:", "dessins:")
# les morceaux joués ÉCLATÉS, un par écran (« lignes:<clé> », « boites:<clé> », « dessins:<clé> ») : tout d'un trait, ils seraient les plus longs du
# passage. Ce qu'ils jouent hors des modules : les pages communes et les bibliothèques (js/modules.js, BIBLIOTHEQUES :
# tests/test_parcours_parallele.py les lie) ; pour les dessins, les pages des bibliothèques (site/web/outils/verifier_dessins.js,
# BIBLIOTHEQUES : le même test les lie)
_HORS_MODULES = ("pages", "biblio_beton", "biblio_acier", "biblio_autres")
ECLATES = {"lignes": _HORS_MODULES, "boites": _HORS_MODULES,
           "dessins": ("bibliotheque-beton", "bibliotheque-acier", "bibliotheque-autres")}


def _charger(chemin: str, nom: str):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# le lanceur des suites : la neutralisation des mesures d'un nom (``cle_controle``) et les modules du dépôt y ont leur
# source unique
_L = _charger(os.path.join(RACINE, "lancer_tests.py"), "_lanceur_du_parcours")
cle_controle = _L.cle_controle


def nom_controle(ligne: str):
    """(« OK » | « KO », le NOM du contrôle) d'une ligne du journal — le détail mesuré, après deux espaces, est retiré."""
    m = LIGNE.match(ligne.rstrip("\n"))
    return (m.group(1), m.group(2).strip()) if m else None


def lire_journal(texte: str):
    """[(etat, nom)] des contrôles d'un journal."""
    return [x for x in (nom_controle(l) for l in texte.splitlines()) if x]


def gardes(source: str):
    """Les gardes des sections : pour chaque « if (!FILTRE || … ) » (ou la liste des plaques), (position, les filtres qui
    la font jouer — les noms exacts « FILTRE === 'x' », « [...].includes(FILTRE) » —, les préfixes « FILTRE.startsWith('x') »,
    « `module:${k}` »)."""
    out = []
    for m in re.finditer(r"!FILTRE \|\|([^{\n]*)", source):
        corps = m.group(1)
        noms = set(re.findall(r"FILTRE === '([^']+)'", corps))
        for liste in re.findall(r"\[([^\]]*)\]\.includes\(FILTRE\)", corps):
            noms.update(re.findall(r"'([^']+)'", liste))
        prefixes = set(re.findall(r"FILTRE\.startsWith\('([^']+)'\)", corps))
        if "`module:${k}`" in corps:
            prefixes.add("module:")
        out.append((m.start(), noms, prefixes))
    return out


def sections_du_parcours(source: str) -> set:
    """Les SECTIONS que les gardes du parcours nomment (hors des familles par module), et « demarrage »."""
    return {n for _, noms, _ in gardes(source) for n in noms if ":" not in n} | {"demarrage"}


def _source() -> str:
    with open(VERIF, encoding="utf-8") as fh:
        return fh.read()


def note_pdf() -> tuple:
    """Les modules qui font leur note PDF (site/web/constantes_site.py, NOTE_PDF : une source)."""
    return tuple(_charger(os.path.join(RACINE, "site", "web", "constantes_site.py"), "_constantes_du_parcours").NOTE_PDF)


def eclater(morceaux) -> list:
    """Les morceaux à jouer : « lignes » devient « lignes:<clé> », « boites » « boites:<clé> », « dessins » « dessins:<clé> », pour chaque
    module servi (un module absorbé l'est par celui qui le sert), les pages communes et les bibliothèques ; les autres restent tels quels."""
    servis = sorted(set(_L.modules_du_depot(RACINE)) - set(_L.modules_absorbes(RACINE)))
    return [x for m in morceaux for x in ([f"{m}:{k}" for k in (*servis, *ECLATES[m])] if m in ECLATES else [m])]


def noms_du_module(cle: str) -> list:
    """La clé et celles des modules qu'il a absorbés (la prédalle pour la dalle : constantes_site.REDIRECTIONS)."""
    return [cle] + sorted(k for k, v in _L.modules_absorbes(RACINE).items() if v == cle)


def morceaux_du_module(cle: str, source: str = None, avec_note=None) -> list:
    """Les morceaux du harnais d'UN module : « module:<k> » et « formats:<k> » pour lui et chaque module absorbé,
    « note_pdf:<clé> » s'il fait sa note, « lignes:<clé> », « boites:<clé> », « dessins:<clé> », puis les sections que la table lui donne et que
    « module:<clé> » ne joue pas déjà (sa garde nomme « module:<clé> », ou tous les « module:… »)."""
    source = _source() if source is None else source
    noms = noms_du_module(cle)
    out = [f"{fam}{n}" for n in noms for fam in ("module:", "formats:")]
    if cle in (note_pdf() if avec_note is None else avec_note):
        out.append(f"note_pdf:{cle}")
    if cle not in _L.modules_absorbes(RACINE):
        out += [f"{m}:{cle}" for m in ECLATES]
    G = gardes(source)
    for s, m in SECTIONS.items():
        if m != cle:
            continue
        g = [x for x in G if s in x[1]]
        if any(f"module:{n}" in x[1] for x in g for n in noms) or any("module:" in x[2] for x in g):
            continue
        out.append(s)
    return out


def _nomme_le_module(nom: str, noms) -> bool:
    """Un contrôle d'un journal COMMUN (« modules », « formats », « note_pdf », « dessins ») est au module que son PRÉFIXE nomme : un
    segment, entre « · », de ce qui précède « : » (« dalle : … », « dalle · pc : … », « note PDF · dalle · tablette : … »)."""
    tete = nom.split(" : ")[0]
    return any(seg.strip() in noms for seg in tete.split("·"))


def reference_du_module(dossier: str, cle: str, source: str = None, avec_note=None) -> set:
    """Les clés des contrôles d'un passage en morceaux (``dossier`` : ses journaux ``<morceau>.log``) que la TABLE range
    sous le module : tout journal d'une section du module ou d'un de ses morceaux, et, dans les journaux communs, les
    contrôles que leur préfixe range sous lui."""
    noms = noms_du_module(cle)
    a_lui = {s for s, m in SECTIONS.items() if m == cle}
    a_lui |= {m.replace(":", "_") for m in morceaux_du_module(cle, source, avec_note)}
    ref = set()
    for f in sorted(glob.glob(os.path.join(dossier, "*.log"))):
        morceau = os.path.basename(f)[:-4]
        with open(f, encoding="utf-8", errors="replace") as fh:
            ctl = lire_journal(fh.read())
        if morceau in a_lui:
            ref |= {cle_controle(n) for _, n in ctl}
        elif morceau in ("modules", "formats", "note_pdf", "dessins"):
            ref |= {cle_controle(n) for _, n in ctl if _nomme_le_module(n, noms)}
    return ref


def jouer(base: str, dossier: str, morceau: str) -> dict:
    cap = os.path.join(dossier, f"cap_{morceau.replace(':', '_')}")
    os.makedirs(cap, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("PYTHON", sys.executable)
    t0 = time.time()
    p = subprocess.run(["node", VERIF, base, cap, morceau], cwd=RACINE, env=env, capture_output=True, text=True)
    duree = time.time() - t0
    journal = os.path.join(dossier, f"{morceau.replace(':', '_')}.log")
    with open(journal, "w", encoding="utf-8") as fh:
        fh.write(p.stdout)
        if p.stderr:
            fh.write("\n---- stderr\n" + p.stderr)
    ctl = lire_journal(p.stdout)
    return {"morceau": morceau, "code": p.returncode, "duree": duree, "ok": sum(1 for e, _ in ctl if e == "OK"),
            "ko": [n for e, n in ctl if e == "KO"], "noms": sorted({n for _, n in ctl}), "journal": journal}


def dire_modules() -> int:
    """« --module » sans clé : chaque module du registre et les morceaux de son harnais."""
    source = _source()
    for cle in sorted(_L.modules_du_depot(RACINE)):
        print(f"{cle:16s} {' '.join(morceaux_du_module(cle, source))}")
    return 0


def principal(argv) -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("base", nargs="?")
    a.add_argument("dossier", nargs="?")
    a.add_argument("-j", type=int, default=3)
    a.add_argument("--reference", help="le journal d'un passage complet : chacun de ses contrôles doit se retrouver "
                                       "(avec --module : le dossier des journaux d'un passage en morceaux)")
    a.add_argument("--module", nargs="?", const="", help="le harnais d'un module (sans clé : la liste des modules)")
    a.add_argument("morceaux", nargs="*", help="(défaut : tous)")
    x = a.parse_intermixed_args(argv)      # (« … -j 1 sonde demarrage » : les morceaux après une option)
    if x.module == "":
        return dire_modules()
    if not x.base or not x.dossier:
        a.error("il faut l'adresse du site et le dossier des captures")
    os.makedirs(x.dossier, exist_ok=True)
    if x.module is not None and x.module not in _L.modules_du_depot(RACINE):
        a.error(f"--module {x.module} : module inconnu (le registre : {', '.join(sorted(_L.modules_du_depot(RACINE)))})")
    morceaux = eclater(x.morceaux or (morceaux_du_module(x.module) if x.module else MORCEAUX))
    if x.module:
        print(f"module {x.module} : {' '.join(morceaux)}\n", flush=True)
    try:
        with open(TEMOIN, encoding="utf-8") as fh:
            durees = json.load(fh)
    except (OSError, ValueError):
        durees = {}
    morceaux.sort(key=lambda m: -durees.get(m, 1e9))
    ensemble = [m for m in morceaux if m not in SEULS]
    seuls = [m for m in morceaux if m in SEULS]
    t0 = time.time()
    res = []

    def dire(r):
        res.append(r)
        etat = "VERT " if r["code"] == 0 else ("NON MESURÉ" if r["code"] == 3 else "ROUGE")
        print(f"{etat:6} {r['morceau']:16} {r['ok']:5} OK  {len(r['ko']):3} KO  {r['duree']:7.1f} s", flush=True)
        for n in r["ko"][:10]:
            print(f"         KO  {n[:160]}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, x.j)) as ex:
        futs = {ex.submit(jouer, x.base, x.dossier, m): m for m in ensemble}
        for f in concurrent.futures.as_completed(futs):
            dire(f.result())
    for m in seuls:                       # (seuls, la machine au calme : ils mesurent des temps)
        dire(jouer(x.base, x.dossier, m))
    total = time.time() - t0
    durees.update({r["morceau"]: round(r["duree"], 1) for r in res})
    os.makedirs(os.path.dirname(TEMOIN), exist_ok=True)
    with open(TEMOIN, "w", encoding="utf-8") as fh:
        json.dump(durees, fh, ensure_ascii=False, indent=0)
    ok = sum(r["ok"] for r in res)
    ko = sum(len(r["ko"]) for r in res)
    rouges = [r["morceau"] for r in res if r["code"] != 0]
    manquants = []
    if x.reference:
        if x.module and os.path.isdir(x.reference):
            ref = reference_du_module(x.reference, x.module)
        else:
            with open(x.reference, encoding="utf-8") as fh:
                ref = {cle_controle(n) for _, n in lire_journal(fh.read())}
        vus = {cle_controle(n) for r in res for n in r["noms"]}
        manquants = sorted(ref - vus)
        print(f"\ncouverture : {len(ref) - len(manquants)}/{len(ref)} contrôles du passage de référence retrouvés")
        for n in manquants[:40]:
            print(f"   absent : {n[:160]}")
    somme = sum(r["duree"] for r in res)
    print(f"\nTOTAL : {ok} OK, {ko} KO — {len(res) - len(rouges)}/{len(res)} morceaux verts — {total:.0f} s "
          f"(joués à la suite : {somme:.0f} s ; {x.j} à la fois)")
    return 0 if not rouges and not manquants else 1


if __name__ == "__main__":
    sys.exit(principal(sys.argv[1:]))
