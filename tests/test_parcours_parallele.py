# -*- coding: utf-8 -*-
"""Le parcours du navigateur EN MORCEAUX (outils/parcours_parallele.py) : il joue le MÊME parcours que le passage
complet, sans un contrôle de moins.

- chaque section du parcours (une garde « if (!FILTRE || FILTRE === 'x' …) » de site/web/verifier_site.js) est jouée par
  au moins un morceau, et chaque morceau est un vrai filtre du parcours (ou « demarrage ») — une section ajoutée au
  parcours sans morceau fait rougir ce contrôle ;
- le journal se lit : les contrôles, OK ou KO, leur NOM sans le détail mesuré, et la clé de comparaison qui neutralise les
  mesures d'un nom (« 18 pages, 3.8 s ») ;
- la couverture : un contrôle du passage de référence absent de l'union des morceaux est nommé, et le passage rougit ;
- les morceaux SEULS (ceux qui mesurent des temps, « demarrage ») commencent quand tous les autres ont fini, et rien ne
  tourne avec eux (un faux « jouer » note les heures) ;
- mutations : un morceau retiré, une section nouvelle sans morceau, la clé sans neutralisation, aucun morceau seul —
  chacune fait rougir le contrôle qui la garde ;
- LE HARNAIS D'UN MODULE (« --module <clé> », 28/11/2026) : chaque section du parcours a sa ligne dans la table
  ``SECTIONS`` (section → module, ou commune), et rien d'autre ; chaque module de la table est au registre ; les morceaux
  d'un module (la dalle : module:dalle, formats:dalle, ceux de la prédalle absorbée, note_pdf:dalle — et ni « plaques »
  ni « nappes », que module:dalle joue déjà ; le garde-corps : « garde », que module:garde_corps ne joue pas) ; la
  référence d'un module se lit par la TABLE et non par le début des noms (un contrôle des plaques ne commence pas par
  « dalle ») ; mutations : une ligne retirée, une section nouvelle sans ligne, une valeur hors du registre, la référence
  par le début des noms, les morceaux sans le module absorbé — chacune fait rougir le contrôle qui la garde.

    /usr/bin/python3.12 tests/test_parcours_parallele.py
"""
import importlib.util
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

_spec = importlib.util.spec_from_file_location("parcours_parallele", os.path.join(RACINE, "outils", "parcours_parallele.py"))
PP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PP)

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


# ---------------------------------------------------------------- 1. les sections du parcours et les morceaux
SOURCE = open(os.path.join(RACINE, "site", "web", "verifier_site.js"), encoding="utf-8").read()


# (la lecture des gardes est celle de l'outil : outils/parcours_parallele.gardes — la table des sections s'en sert aussi)
gardes = PP.gardes


def couverte(garde, morceaux) -> bool:
    """Une section est jouée par l'un des morceaux : son nom exact, ou — pour une section à préfixe (« module: »,
    « formats: ») — le morceau qui joue toute la famille (« modules », « formats ») et qui figure dans ses noms."""
    _pos, noms, _prefixes = garde
    return bool(noms & set(morceaux))


G = gardes(SOURCE)
chk(f"le parcours a ses gardes de section, lues dans verifier_site.js ({len(G)})", len(G) >= 20, len(G))
non_couvertes = [(SOURCE[:pos].count("\n") + 1, sorted(noms)) for pos, noms, _ in G if not couverte((pos, noms, _), PP.MORCEAUX)]
chk("chaque section du parcours est jouée par au moins un morceau (outils/parcours_parallele.MORCEAUX)", not non_couvertes, non_couvertes)
filtres = set().union(*(noms for _, noms, _ in G)) | {"demarrage"}
inconnus = [m for m in PP.MORCEAUX if m not in filtres]
chk("chaque morceau est un vrai filtre du parcours (ou « demarrage »)", not inconnus, inconnus)
chk("les morceaux ne se répètent pas", len(set(PP.MORCEAUX)) == len(PP.MORCEAUX), PP.MORCEAUX)
chk("« demarrage » est un morceau : le passage complet le joue à la fin (verifier_demarrage.js)",
    "demarrage" in PP.MORCEAUX and "if (!FILTRE) {" in SOURCE and "jouerDemarrage(sousFiltresDemarrage(FILTRE))" in SOURCE)
# les seuls contrôles qu'aucun filtre ne joue seul : aucun, hors de « demarrage » (la garde « if (!FILTRE) » n'en a pas d'autre)
seuls_complet = [SOURCE[:m.start()].count("\n") + 1 for m in re.finditer(r"if \(!FILTRE\) \{", SOURCE)]
chk("une seule partie n'est jouée QUE par le passage complet : demarrage, que le morceau du même nom joue",
    len(seuls_complet) == 1, seuls_complet)

# mutations : un morceau retiré, une section nouvelle sans morceau
reduits = [m for m in PP.MORCEAUX if m != "bureau"]
chk("mutation · le morceau « bureau » retiré : sa section n'est plus couverte, le contrôle rougit",
    any(not couverte(g, reduits) for g in G))
mutant = SOURCE + "\n  if (!FILTRE || FILTRE === 'nouvelle_section') {\n  }\n"
chk("mutation · une section nouvelle (« nouvelle_section ») sans morceau : le contrôle rougit",
    any(not couverte(g, PP.MORCEAUX) for g in gardes(mutant)))

# ---------------------------------------------------------------- 2. le journal
JOURNAL = """---- garde
OK  accueil vide : il le dit
OK  poutre : le moteur démarre dans le navigateur  1234 ms
KO  note PDF · dalle · pc : le clic télécharge la note (« n.pdf », 18 pages, 3.8 s)  {"x":1}
une ligne qui n'est pas un contrôle
OK  deux  espaces dans le détail  {"a": "b  c"}
"""
lu = PP.lire_journal(JOURNAL)
chk("le journal se lit : quatre contrôles, OK ou KO, le nom sans le détail mesuré",
    lu == [("OK", "accueil vide : il le dit"), ("OK", "poutre : le moteur démarre dans le navigateur"),
           ("KO", "note PDF · dalle · pc : le clic télécharge la note (« n.pdf », 18 pages, 3.8 s)"), ("OK", "deux")], lu)
chk("la clé de comparaison neutralise les mesures d'un nom (« 18 pages, 3.8 s » → « # pages, # s »)",
    PP.cle_controle("le clic télécharge la note (« n.pdf », 18 pages, 3.8 s)") == "le clic télécharge la note (« n.pdf », # pages, # s)"
    and PP.cle_controle("le clic (7 pages, 4,1 s)") == PP.cle_controle("le clic (9 pages, 12,25 s)"))
vrai = PP.cle_controle
PP.cle_controle = lambda n: n
try:
    chk("mutation · la clé sans neutralisation : deux passages qui ne diffèrent que par une durée ne se reconnaissent plus",
        PP.cle_controle("le clic (7 pages, 4,1 s)") != PP.cle_controle("le clic (9 pages, 12,25 s)"))
finally:
    PP.cle_controle = vrai

# ---------------------------------------------------------------- 3. la couverture, sur deux journaux factices
import tempfile  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    ref = os.path.join(tmp, "ref.log")
    with open(ref, "w", encoding="utf-8") as fh:
        fh.write("OK  a\nOK  b (3 s)\nOK  c\n")
    morceaux = [{"morceau": "m1", "code": 0, "duree": 1.0, "ok": 2, "ko": [], "noms": ["a", "b (5 s)"], "journal": ""}]
    refs = {PP.cle_controle(n) for _, n in PP.lire_journal(open(ref, encoding="utf-8").read())}
    vus = {PP.cle_controle(n) for r in morceaux for n in r["noms"]}
    chk("couverture : le contrôle « c » de la référence, absent des morceaux, est nommé ; « b (3 s) » et « b (5 s) » sont le même",
        sorted(refs - vus) == ["c"], sorted(refs - vus))

# ---------------------------------------------------------------- 4. les morceaux SEULS : après les autres, sans personne
import threading  # noqa: E402

chk("« demarrage » est joué SEUL (il mesure des temps) ; c'est un vrai morceau", "demarrage" in PP.SEULS and set(PP.SEULS) <= set(PP.MORCEAUX), PP.SEULS)


def ordre_joue(seuls) -> dict:
    """Les heures (début, fin) de chaque morceau, joués par PP.principal avec un faux « jouer » (aucun navigateur) ;
    ``seuls`` remplace PP.SEULS le temps de l'essai, le témoin des durées est écrit à part."""
    heures, verrou = {}, threading.Lock()
    vrai_jouer, vrais_seuls, vrai_temoin = PP.jouer, PP.SEULS, PP.TEMOIN

    def faux(base, dossier, morceau):
        t0 = time.time()
        time.sleep(0.15)
        with verrou:
            heures[morceau] = (t0, time.time())
        return {"morceau": morceau, "code": 0, "duree": 0.15, "ok": 1, "ko": [], "noms": [f"{morceau} : un contrôle"], "journal": ""}
    with tempfile.TemporaryDirectory() as tmp:
        PP.jouer, PP.SEULS, PP.TEMOIN = faux, seuls, os.path.join(tmp, "parcours.json")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = PP.principal(["http://x", tmp, "-j", "3", "demarrage", "garde", "poutre", "bureau"])
        finally:
            PP.jouer, PP.SEULS, PP.TEMOIN = vrai_jouer, vrais_seuls, vrai_temoin
    return {"code": code, "heures": heures}


import contextlib  # noqa: E402
import io  # noqa: E402
import time  # noqa: E402

o = ordre_joue(PP.SEULS)
h = o["heures"]
autres = [v for k, v in h.items() if k != "demarrage"]
chk("« demarrage » commence quand les trois autres ont fini, et rien ne tourne avec lui (les trois autres, eux, tournent ensemble)",
    o["code"] == 0 and len(h) == 4 and h["demarrage"][0] >= max(f for _, f in autres) - 1e-6
    and max(d for d, _ in autres) < min(f for _, f in autres), {k: (round(a % 100, 2), round(b % 100, 2)) for k, (a, b) in h.items()})
m = ordre_joue(())
hm = m["heures"]
chk("mutation · aucun morceau seul : « demarrage » tourne avec les autres — le contrôle rougit",
    not (hm["demarrage"][0] >= max(f for k, (_, f) in hm.items() if k != "demarrage") - 1e-6))

# ---------------------------------------------------------------- 5. le harnais d'UN module (« --module », 28/11/2026)
sections = PP.sections_du_parcours(SOURCE)
chk(f"chaque section du parcours a sa ligne dans la table SECTIONS (section → module, ou commune), et rien d'autre ({len(sections)})",
    set(PP.SECTIONS) == sections, (sorted(sections - set(PP.SECTIONS)), sorted(set(PP.SECTIONS) - sections)))
CLES = set(PP._L.modules_du_depot(RACINE))
chk("chaque module de la table est un module du registre (api_web/registre.py)",
    {m for m in PP.SECTIONS.values() if m} <= CLES, sorted({m for m in PP.SECTIONS.values() if m} - CLES))
chk("chaque morceau du passage complet est une section de la table (les morceaux et la table parlent des mêmes sections)",
    set(PP.MORCEAUX) <= set(PP.SECTIONS), sorted(set(PP.MORCEAUX) - set(PP.SECTIONS)))
DALLE = PP.morceaux_du_module("dalle", SOURCE)
chk("la dalle : module:dalle, formats:dalle, ceux de la prédalle (module absorbé), note_pdf:dalle, lignes:dalle, boites:dalle, dessins:dalle — et ni « plaques » "
    "ni « nappes », que module:dalle joue déjà",
    DALLE == ["module:dalle", "formats:dalle", "module:predalle", "formats:predalle", "note_pdf:dalle", "lignes:dalle", "boites:dalle", "dessins:dalle"], DALLE)
GC = PP.morceaux_du_module("garde_corps", SOURCE)
chk("le garde-corps : sa section « garde », que module:garde_corps ne joue pas ; l'âge du béton : « meteo » ; les fondations de "
    "grue : « exporter » ; chaque module servi a sa note_pdf:<clé> (31/12/2026)",
    "garde" in GC and "meteo" in PP.morceaux_du_module("age", SOURCE) and "exporter" in PP.morceaux_du_module("fondation_grue", SOURCE)
    and all((f"note_pdf:{k}" in PP.morceaux_du_module(k, SOURCE)) == (k not in PP._L.modules_absorbes(RACINE)) for k in CLES), GC)
chk("les cornières, les barres, les assemblages : leur section est jouée par module:<clé> (sa garde le nomme) — pas deux fois",
    "corniere" not in PP.morceaux_du_module("corniere", SOURCE) and "barres" not in PP.morceaux_du_module("profil", SOURCE)
    and "assemblages" not in PP.morceaux_du_module("assemblages", SOURCE))
chk("verifier_site.js connaît le filtre « note_pdf:<clé> » (la note d'un seul module) et chaque famille par module",
    all(any(f in g[2] for g in G) for f in PP.FAMILLES_PAR_MODULE), PP.FAMILLES_PAR_MODULE)
filtres_reels = {n for _, noms, _ in G for n in noms} | {"demarrage"}
_tous = [m for k in sorted(CLES) for m in PP.morceaux_du_module(k, SOURCE)]
chk("chaque morceau d'un module est un vrai filtre du parcours (une section, ou une famille par module)",
    all(m in filtres_reels or any(m.startswith(p) for p in PP.FAMILLES_PAR_MODULE) for m in _tous),
    [m for m in _tous if not (m in filtres_reels or any(m.startswith(p) for p in PP.FAMILLES_PAR_MODULE))])


def morceaux_joues(argv):
    """(code, morceaux joués) de PP.principal avec un faux « jouer » (aucun navigateur)."""
    joues = []
    vrai_jouer, vrai_temoin = PP.jouer, PP.TEMOIN

    def faux(base, dossier, morceau):
        joues.append(morceau)
        return {"morceau": morceau, "code": 0, "duree": 0.0, "ok": 1, "ko": [], "noms": [f"{morceau} : un contrôle"], "journal": ""}
    with tempfile.TemporaryDirectory() as tmp:
        PP.jouer, PP.TEMOIN = faux, os.path.join(tmp, "parcours.json")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = PP.principal(["http://x", tmp] + argv)
        finally:
            PP.jouer, PP.TEMOIN = vrai_jouer, vrai_temoin
    return code, sorted(joues)


_code_m, _joues_m = morceaux_joues(["--module", "dalle", "-j", "2"])
chk("« --module dalle » à la ligne de commande joue exactement les morceaux du harnais de la dalle, et rien d'autre",
    _code_m == 0 and _joues_m == sorted(DALLE), _joues_m)

# « lignes », « boites » et « dessins » (lot DH, étape 5) : joués ÉCLATÉS, un morceau par écran — l'union des morceaux est ce que le filtre
# joue seul (site/web/verifier_lignes.js, verifier_boites.js : les modules servis, les pages communes, les bibliothèques de js/modules.js ;
# site/web/outils/verifier_dessins.js : les modules servis et les PAGES des bibliothèques, sa constante BIBLIOTHEQUES)
_mjs = open(os.path.join(RACINE, "site", "web", "js", "modules.js"), encoding="utf-8").read()
_bibs = sorted(re.findall(r'"([a-z_]+)"\s*:\s*\{[^{}]*?"page"\s*:\s*"bibliotheque-', _mjs))


_pages_bibs = sorted(set(re.findall(r'"page"\s*:\s*"(bibliotheque-[a-z]+)', _mjs)))
_vd = open(os.path.join(RACINE, "site", "web", "outils", "verifier_dessins.js"), encoding="utf-8").read()
chk("les pages des bibliothèques : celles du registre du site (js/modules.js) sont celles que le bloc « dessins » ouvre (BIBLIOTHEQUES)",
    len(_pages_bibs) == 3 and sorted(re.findall(r"'([a-z-]+)'", re.search(r"const BIBLIOTHEQUES = \[(.*?)\];", _vd).group(1))) == _pages_bibs, _pages_bibs)


def eclats_attendus(m):
    # (une note PDF est celle d'un module : ni les pages communes, ni les bibliothèques n'en font)
    hors = [] if m == "note_pdf" else _pages_bibs if m == "dessins" else ["pages"] + [f"biblio_{k}" for k in _bibs]
    return sorted(f"{m}:{k}" for k in [k for k in CLES if k not in PP._L.modules_absorbes(RACINE)] + hors)


_eclates = PP.eclater(PP.MORCEAUX)
for _m in PP.ECLATES:
    chk(f"« {_m} » se joue éclaté : chaque module servi{', les pages communes, chaque bibliothèque' * (_m != 'note_pdf')} ({len(eclats_attendus(_m))} morceaux)",
        len(_bibs) == 3 and sorted(x for x in _eclates if x.split(":")[0] == _m) == eclats_attendus(_m), (_bibs, _eclates))
chk("les autres morceaux restent tels quels", [x for x in _eclates if x.split(":")[0] not in PP.ECLATES] == [x for x in PP.MORCEAUX if x not in PP.ECLATES])
_vrais = PP.ECLATES
PP.ECLATES = {m: tuple(k for k in l if not k.endswith("acier")) for m, l in _vrais.items()}
try:
    _amoindri = PP.eclater(PP.MORCEAUX)
finally:
    PP.ECLATES = _vrais
chk("mutation · une bibliothèque oubliée des morceaux éclatés : le contrôle rougit",
    all(sorted(x for x in _amoindri if x.split(":")[0] == m) != eclats_attendus(m) for m, hors in PP.ECLATES.items() if hors))

# la référence d'un module, sur des journaux factices : la table, et non le début des noms
with tempfile.TemporaryDirectory() as tmp:
    for nom, texte in (("plaques", "OK  accueil vide : il le dit\nOK  plaque · prédalle · pc : la plaque se dessine\n"),
                       ("modules", "OK  dalle : le résultat s'affiche\nOK  poutre : le résultat s'affiche\nOK  modules : age, dalle au registre\n"),
                       ("note_pdf", "OK  note PDF · dalle · pc : le clic télécharge la note (« n.pdf », 4 pages, 1.2 s)\nOK  note PDF · bois · pc : idem\n"),
                       ("garde", "OK  garde : un contrôle du garde-corps\n")):
        with open(os.path.join(tmp, nom + ".log"), "w", encoding="utf-8") as fh:
            fh.write(texte)
    REF = PP.reference_du_module(tmp, "dalle", SOURCE)
    chk("la référence de la dalle : tout le journal des plaques (que la TABLE lui donne : ses noms ne commencent pas par « dalle »), "
        "et des journaux communs les seuls contrôles que leur préfixe range sous elle",
        REF == {"accueil vide : il le dit", "plaque · prédalle · pc : la plaque se dessine", "dalle : le résultat s'affiche",
                "note PDF · dalle · pc : le clic télécharge la note (« n.pdf », # pages, # s)"}, sorted(REF))
    vraie = PP.SECTIONS
    PP.SECTIONS = {k: v for k, v in vraie.items() if k not in ("plaques", "nappes")}
    try:
        par_nom = PP.reference_du_module(tmp, "dalle", SOURCE)
    finally:
        PP.SECTIONS = vraie
    chk("mutation · la référence par le début des noms (la table sans les plaques) : les contrôles des plaques ne sont plus attendus — "
        "le contrôle rougit", "plaque · prédalle · pc : la plaque se dessine" not in par_nom)

# mutations de la table : une ligne retirée, une section nouvelle sans ligne, une valeur hors du registre, sans l'absorbé
_moins = {k: v for k, v in PP.SECTIONS.items() if k != "meteo"}
chk("mutation · la ligne « meteo » retirée de la table : la section n'y est plus, le contrôle rougit", set(_moins) != sections)
chk("mutation · une section nouvelle (« nouvelle_section ») sans ligne : le contrôle rougit",
    PP.sections_du_parcours(SOURCE + "\n  if (!FILTRE || FILTRE === 'nouvelle_section') {\n  }\n") != set(PP.SECTIONS))
chk("mutation · une valeur hors du registre (« meteo » → « meteo_beton ») : le contrôle rougit",
    not ({m for m in {**PP.SECTIONS, "meteo": "meteo_beton"}.values() if m} <= CLES))
_vrai_absorbes = PP._L.modules_absorbes
PP._L.modules_absorbes = lambda racine: {}
try:
    _sans = PP.morceaux_du_module("dalle", SOURCE)
finally:
    PP._L.modules_absorbes = _vrai_absorbes
chk("mutation · sans les modules absorbés : la dalle perd module:predalle et formats:predalle — le contrôle rougit",
    _sans != DALLE and "module:predalle" not in _sans)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
