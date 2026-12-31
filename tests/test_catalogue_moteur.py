# -*- coding: utf-8 -*-
"""Moteur de la page « Catalogue des profilés » (acier/profiles/consultation.py) : la PARITÉ GELÉE avec l'écran
Streamlit modules/tableau_profiles.py v1.0, la référence d'origine. Chaque contrôle rougit si l'on retire ce qu'il protège.

(27/12/2026, migration vers le seul site, étape 3) L'écran est retiré avec l'application. Jusque-là cette suite le
rejouait (AppTest) et comparait, après chaque exécution, ce qu'il montrait à ce que le module calcule depuis les mêmes
réglages. Ce qu'elle prouvait est gardé ainsi : les 236 états par lesquels l'écran est passé ce jour-là — 36 cas tirés
au hasard, geste par geste, et les cas ciblés — sont RELEVÉS (tests/parite_gelee/catalogue_etats.json : les réglages, les
profilés personnalisés, ce que l'utilisateur avait voulu) ; le module les rejoue, et ce qu'il en calcule est comparé à
son EMPREINTE de ce jour-là, où chaque valeur était celle de l'écran (tests/parite_gelee/__init__.py).
Les constantes que l'écran portait en double (point 1 d'alors) n'ont plus qu'une source, le module ; les gestes que seul
l'écran savait faire (écrire les préférences du poste) sont partis avec lui.

  2. Parité gelée, état par état : ce que le module calcule depuis les réglages de l'écran —
       a) la liste (noms et ordre), les colonnes du tableau, CHAQUE cellule (valeur arrondie, absente) ;
       b) le compteur (texte exact) et la légende du titre ;
       c) l'état qui suit les clics : familles et colonnes remises dans leur ordre, fiche qui passe au premier
          profilé (et ne revient pas), comparaison qui perd les profilés sortis du tableau, réglages d'ouverture ;
       d) la fiche : l'enregistrement entier du profilé, ses pastilles, la table de ses propriétés, « It : … » ;
       e) la comparaison ;
       f) les deux fichiers : le texte du CSV et la fiche JSON (et son nom) ;
       g) le profilé personnalisé : l'enregistrement calculé (chaque grandeur, au bit près), son nom, sa place, le refus.
  2 bis. Bout à bout gelé : sur 18 états posés requête par requête, ce que le SITE affiche (routeur → HTML) — compteur,
     colonnes, cellules, CSV, fiche, comparaison, sélecteur — relu dans sa page et comparé à son empreinte.
  3. Mutations : chaque fonction du module est faussée à son tour ; chacune doit faire rougir au moins une empreinte du
     point 2 — sinon la parité gelée ne la protège pas. Trois mutations du site font rougir le bout à bout.
  4. Pureté : le module (et le module du site qui l'appelle) se charge et calcule dans un sous-processus où
     sys.meta_path REFUSE streamlit, pandas, matplotlib, scipy, reportlab, PIL et fitz.

    /usr/bin/python3.12 tests/test_catalogue_moteur.py
"""
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.profiles import catalogue as CAT  # noqa: E402
from acier.profiles import consultation as CO  # noqa: E402
from acier.profiles import familles as F  # noqa: E402
from acier.profiles.designation import ecrite  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:400]}]" if info and not cond else ""))


from parite_gelee import Gel, conclure  # noqa: E402

GEL = Gel("catalogue_moteur")
with open(os.path.join(RACINE, "tests", "parite_gelee", "catalogue_etats.json"), encoding="utf-8") as fh:
    RELEVE = json.load(fh)
OBS = RELEVE["etats"]          # chaque exécution de l'écran : ses réglages, ses personnalisés, ce que l'utilisateur a voulu
PREFS_ORIG = CAT.CHEMIN_PREFS
TMP = tempfile.mkdtemp(prefix="cat_prefs_")


def prefs_temp(contenu) -> str:
    """Le fichier des préférences du poste, détourné vers un fichier temporaire qui porte ``contenu``."""
    f = os.path.join(TMP, f"prefs_{len(os.listdir(TMP))}.json")
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(contenu, fh)
    return f


def condense(x) -> str:
    """L'empreinte EXACTE d'un grand tableau (JSON, les flottants en repr qui se relit au bit près) : le gel n'en garde que
    ce condensé — écrire une à une, sous leur forme canonique, les 1,9 million de cellules du relevé décuplerait la suite."""
    return hashlib.sha256(json.dumps(x, ensure_ascii=False).encode("utf-8")).hexdigest()


def persos_de(o) -> list:
    """Les profilés personnalisés d'un état : l'écran en gardait l'enregistrement calculé, le relevé la forme et les
    dimensions — le module les recalcule (au bit près, c'était le point g)."""
    return [CO.calculer_perso(fam, dims) for fam, dims in o["persos"]]


def liste_de(o) -> list:
    e = o["etat"]
    return CO.liste(e["familles"], e["recherche"], e["filtres"], e["courants"], persos_de(o), e["tri"], e["decroissant"])


def calcule(o) -> dict:
    """Ce que le module calcule depuis les réglages d'un état relevé — tout ce que la suite comparait à l'écran."""
    e, a, out = o["etat"], o["attendu"], {"légende du titre": CO.legende_page()}
    # c) l'état qui suit les clics
    if "familles" in a:
        out["familles"] = CO.familles_ordonnees(a["familles"])
    if "colonnes" in a:
        out["colonnes"] = CO.colonnes_ordonnees(a["colonnes"])
    if "reglages" in a:
        CAT.CHEMIN_PREFS = prefs_temp(a["prefs"])        # le fichier des préférences tel qu'il était à l'ouverture
        try:
            out["réglages"] = getattr(CO, a["reglages"])()      # par son NOM : une mutation du module doit y porter
        finally:
            CAT.CHEMIN_PREFS = PREFS_ORIG
    persos = persos_de(o)
    lst = CO.liste(e["familles"], e["recherche"], e["filtres"], e["courants"], persos, e["tri"], e["decroissant"])
    noms = [p["nom"] for p in lst]
    # a) la liste, les colonnes, les cellules ; f) le CSV
    cols = CO.colonnes_visibles(lst, e["colonnes"])
    lignes = CO.lignes_tableau(lst, cols)
    out["liste"], out["colonnes du tableau"], out["cellules"] = noms, (list(lignes[0].keys()) if lignes else []), condense(lignes)
    out["CSV"] = CO.texte_tableau(lignes, ";")
    # b) le compteur
    out["compteur"] = CO.compteur(len(lst), e["familles"], CO.n_persos_affiches(e["recherche"], e["filtres"], persos))
    # c) la fiche et la comparaison qui suivent le tableau
    if "fiche_avant" in a:
        out["fiche retenue"] = CO.fiche_retenue(a["fiche_avant"], noms)
    if "compare_avant" in a:
        out["comparaison retenue"] = CO.compares_retenus(a["compare_avant"], noms)
    # d) la fiche
    par = {p["nom"]: p for p in lst}
    p = par.get(e["fiche"])
    if p is not None:
        out["fiche"] = {"profilé": p, "pastilles": CO.chips_fiche(p), "table": CO.fiche(p), "It": CO.methode_it(p),
                        "JSON": CO.fiche_json(p), "fichier": CO.nom_fichier_fiche(p)}
    # e) la comparaison
    if len(e["compare"]) >= 2:
        out["comparaison"] = CO.comparaison([par[n] for n in e["compare"] if n in par],
                                            CO.colonnes_comparaison(CO.colonnes_visibles(lst, e["colonnes"])))
    # g) les profilés personnalisés
    out["personnalisés"] = [[list(q), q] for q in persos]
    if "persos_attendus" in a:
        out["noms des personnalisés"] = [CO.nom_perso(fam, dims) for fam, dims in a["persos_attendus"]]
    if "erreur_perso" in a:
        try:
            CO.controle_ecran(*a["erreur_perso"])
            out["refus"] = None
        except ValueError as x:
            out["refus"] = str(x)
    return out


def cle(k) -> str:
    return f"état {k:03d} · {OBS[k]['quoi']}"


def etat_nomme(quoi) -> dict:
    return next(o for o in OBS if o["quoi"] == quoi)


# ====================================================================== 2. la parité gelée, état par état
print("=== 2. Parité gelée : les états de l'écran, rejoués sur le module ===")
LISTES = [liste_de(o) for o in OBS]
n_vides = sum(1 for lst in LISTES if not lst)
n_comp = sum(1 for o in OBS if len(o["etat"]["compare"]) >= 2)
n_pers = sum(1 for o in OBS if o["persos"])
n_tri = sum(1 for o in OBS if o["etat"]["tri"])
n_fil = sum(1 for o in OBS if any(x["cle"] for x in o["etat"]["filtres"]))
n_cel = sum(len(lst) * (2 + len(CO.colonnes_visibles(lst, o["etat"]["colonnes"]))) for o, lst in zip(OBS, LISTES) if lst)
print(f"  {len(OBS)} exécutions relevées · {n_cel} cellules · {n_vides} tableaux vides · {n_comp} comparaisons · "
      f"{n_pers} avec personnalisés · {n_tri} triées · {n_fil} filtrées")
mauvais = [cle(k) for k, o in enumerate(OBS) if not GEL.tenir(cle(k), calcule(o))]
chk(f"parité gelée : chaque exécution relevée sur l'écran ({len(OBS)}) redonne ce que le module calculait le jour du retrait "
    "(listes, cellules, textes, fichiers)", not mauvais and len(OBS) == 236, mauvais[:3])
chk("couverture : des tableaux vides, des comparaisons, des personnalisés, des tris, des filtres, plus de 100 000 cellules",
    n_vides >= 3 and n_comp >= 10 and n_pers >= 10 and n_tri >= 10 and n_fil >= 15 and n_cel > 100000,
    (n_vides, n_comp, n_pers, n_tri, n_fil, n_cel))
formes_vues = {F.FAMILLES[p["famille"]]["forme"] for o, lst in zip(OBS, LISTES) for p in lst if p["nom"] == o["etat"]["fiche"]}
chk("couverture : les deux sens du tri, les séries courantes, une fiche de CHAQUE forme de contour (I, I conique, U, "
    "U conique, L, creux rond et rectangulaire, plat, rond)",
    any(o["etat"]["decroissant"] and o["etat"]["tri"] for o in OBS) and any(o["etat"]["courants"] for o in OBS)
    and formes_vues == {d["forme"] for d in F.FAMILLES.values()}, sorted({d["forme"] for d in F.FAMILLES.values()} - formes_vues))
chk("couverture : une fiche hors de la liste revient au premier, une comparaison perd un profilé sorti",
    any(o["attendu"].get("fiche_avant") and o["attendu"]["fiche_avant"] != o["etat"]["fiche"] and o["etat"]["fiche"] for o in OBS)
    and any(len(o["attendu"].get("compare_avant") or []) > len(o["etat"]["compare"]) for o in OBS))

# ---------------------------------------------------------------------- les cas ciblés : ce qu'ils disaient, lu dans le module
o = etat_nomme("deux filtres sur Iy")
chk("deux filtres sur Iy (≥ 10 000 puis ≤ 5 000) : seul le second compte (défaut de l'écran, reproduit)",
    o["etat"]["filtres"][0]["min"] == 10000.0 and o["etat"]["filtres"][1]["max"] == 5000.0 and liste_de(o)
    and max(p["Iy"] for p in liste_de(o)) <= 5000, [p["nom"] for p in liste_de(o)][:3])
o = etat_nomme("min > max")
chk("masse ≥ 50 et ≤ 20 : liste vide, aucune fiche retenue", not liste_de(o) and CO.fiche_retenue(o["attendu"]["fiche_avant"], []) is None)
o = etat_nomme("effacer après min > max")
chk("filtres effacés : la fiche revient au premier profilé",
    bool(liste_de(o)) and CO.fiche_retenue(None, [p["nom"] for p in liste_de(o)]) == liste_de(o)[0]["nom"] == o["etat"]["fiche"])
BORNES = (("PRS", {"h": 24.0, "b": 200.0, "tw": 8.0, "tf": 12.0}, False),       # 2·tf = h : refusé
          ("PRS", {"h": 24.5, "b": 200.0, "tw": 8.0, "tf": 12.0}, True),
          ("CAISSON", {"h": 200.0, "b": 300.0, "t": 100.0}, False),             # 2·t = min(h, b)
          ("CAISSON", {"h": 200.0, "b": 300.0, "t": 99.5}, True),
          ("TUBE", {"d": 100.0, "t": 50.0}, False),
          ("TUBE", {"d": 100.0, "t": 49.5}, True),
          ("PRS", {"h": 400.0, "b": 200.0, "tw": 300.0, "tf": 12.0}, True),     # t_w > b : calculé, sans le dire
          ("PLAT", {"h": 0.1, "b": 0.1}, True),
          ("ROND", {"d": 40.0}, True))


def admis(fam, dims) -> bool:
    try:
        CO.controle_ecran(fam, dims)
        return True
    except ValueError:
        return False


chk("profilés personnalisés aux bornes exactes des contrôles : calculés ou refusés comme le faisait l'écran, et relevés",
    all(admis(fam, dims) == possible for fam, dims, possible in BORNES)
    and all(any(o["attendu"].get("erreur_perso") == [fam, dims] for o in OBS) for fam, dims, _p in BORNES),
    [(CO.nom_perso(fam, dims), admis(fam, dims)) for fam, dims, possible in BORNES if admis(fam, dims) != possible])
prs = CO.calculer_perso("PRS", {"h": 400.0, "b": 200.0, "tw": 300.0, "tf": 12.0})
chk("PRS 400x200x300x12 (t_w > b) : c_f/t_f = −4,17 calculé sans refus (comme l'écran) ; le module le signale",
    prs["nom"] == "PRS 400x200x300x12" and round(prs["cf_tf"], 2) == -4.17 and CO.avertissements_perso("PRS", prs["dims"]), prs["cf_tf"])
o = etat_nomme("Aucune famille, des personnalisés")
chk("« Aucune » famille : les profilés personnalisés restent au tableau (familles ignorées)",
    o["etat"]["familles"] == [] and liste_de(o) and all(p["famille"] in CO.formes_perso() for p in liste_de(o)))
o = etat_nomme("recherche « caisson »")
chk("recherche « caisson » : un seul personnalisé, compteur « **1 profilé** · 1 personnalisé »",
    calcule(o)["compteur"] == "**1 profilé** · 1 personnalisé", calcule(o)["compteur"])
# h) « Méthode et sources » : le module rend la méta, les chemins du dépôt seuls en moins
# (26/12/2026, réunion de l'étape 5 : le site n'écrit plus le chemin d'un fichier du dépôt dans « Calcul » et « Contrôle croisé »
#  — ``consultation._sans_chemin``, part E3)
m, brut = CO.methode_et_sources(), CAT.meta()
sans = {k: CO._sans_chemin(brut[k]) for k in ("calcul", "controle")}
chk("méthode et sources : le module rend la méta, les chemins du dépôt seuls en moins",
    not any(m[k] != sans[k] or re.search(r"[\w-]+/[\w.-]+\.(?:md|py|json)\b|\b(?:acier|docs|tools)/", m[k]) for k in sans),
    {k: m[k][:80] for k in sans})

# ====================================================================== 2 bis. bout à bout : ce que le SITE affiche
print("\n=== 2 bis. Bout à bout gelé : ce que le SITE affiche (routeur → HTML) ===")
import html as _html  # noqa: E402

from api_web import catalogue as M  # noqa: E402
from api_web import routeur as R  # noqa: E402

# la DIVERGENCE NOMMÉE du site (un PRS prend I_t, I_w et A_v du module Barres, acier/barre/prs.py — prouvée par
# tests/test_barre_prs.py) est RETIRÉE le temps du bout à bout : tout le reste était la copie de l'écran
chk("la seule divergence du site avec l'écran est nommée (api_web/catalogue.PRS_BARRES) : retirée pour le bout à bout", M.PRS_BARRES is True)
M.PRS_BARRES = False


def _site(etat, **k):
    r = json.loads(R.traiter(json.dumps(dict(module="catalogue", etat=etat, **k))))
    if not r["ok"]:
        raise RuntimeError(r["erreur"])
    return r


def _txt(h):
    return _html.unescape(re.sub(r"<[^>]+>", "", h))


def poser(nom_cas, fam=None, rech=None, filtres=None, courants=None, tri=None, desc=None, cols=None, persos=(), fiche=None, compare=None):
    """Un état posé sur le site requête par requête, comme le navigateur ; rend l'état du site. La fiche ouverte est celle
    que l'écran tenait après les mêmes gestes (relevée : l'écran les appliquait en une exécution, le site un à un)."""
    e = _site(None, action="nouveau")["etat"]

    def m(chemin, valeur):
        nonlocal e
        r = _site(e, action="modifier", chemin=chemin, valeur=valeur)
        if r["message"]:
            raise RuntimeError(f"{chemin} : {r['message']}")
        e = r["etat"]
    m(["lignes"], "0")
    for f, dims in persos:
        m(["perso", "forme"], f)
        for k, x in dims.items():
            m(["perso", "dims", f, k], str(x).replace(".", ","))
        m(["perso", "+"], "1")
    if fam is not None:
        m(["familles", "aucune"], "1")
        for f in fam:
            m(["familles", f], True)
    if rech is not None:
        m(["recherche"], rech)
    for i, f in enumerate(filtres or []):
        m(["filtres", str(i), "cle"], f["cle"])
        for b in ("min", "max"):
            if f[b] is not None:
                m(["filtres", str(i), b], repr(f[b]).replace(".", ","))
    if courants is not None:
        m(["courants"], courants)
    if tri is not None:
        m(["tri"], tri)
    if desc is not None:
        m(["ordre"], "decroissant" if desc else "croissant")
    if cols is not None:
        for c in CLES:
            m(["colonnes", c], c in cols)
    if RELEVE["fiches_bout"][nom_cas] is not None:
        e = _site(e, action="choisir", role="fiche", nom=RELEVE["fiches_bout"][nom_cas])["etat"]
    for n in compare or []:
        e = _site(e, action="choisir", role="compare", nom=n)["etat"]
    return e


def vu_site(nom_cas, e) -> dict:
    """Ce que le site AFFICHE pour un état, relu dans sa page : le compteur, les colonnes et les cellules du tableau, les
    deux textes d'export, la fiche, la comparaison, le sélecteur de la fiche."""
    res = _site(e, action="calculer")
    vt = next(v for v in res["vues"] if v["cle"] == "tableau")
    # (le compteur se lit en tête du tableau, avant l'ordre des lignes : la légende de la vue le répétait, 31/12/2026)
    out = {"compteur": _txt(res["phrase"]).rsplit(" · ", 1)[0], "vide": CO.MESSAGE_VIDE in _txt(res["resultat"])}
    tete = re.search(r"<thead>(.*?)</thead>", vt["svg"], re.S)
    if tete:
        th = re.findall(r"<th([^>]*)>(.*?)</th>", tete.group(1), re.S)
        out["colonnes"] = [(_html.unescape(t.group(1)).split(" — ")[0] if (t := re.search(r'title="([^"]*)"', a)) else _txt(x).strip())
                           for a, x in th]
        corps = re.search(r"<tbody>(.*?)</tbody>", vt["svg"], re.S).group(1)
        out["cellules"] = [[_txt(td) for td in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)] for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", corps, re.S)]
        e2 = copy.deepcopy(e)
        e2["recherches"][e2["actif"]]["export"] = {"tableau": True, "fiche": True}
        d2 = _site(e2, action="calculer")["donnees"]
        for quoi in ("texte_tableau", "texte_fiche"):
            z = re.search(rf'<textarea data-chemin="export/{quoi}"[^>]*>(.*?)</textarea>', d2, re.S)
            out[quoi] = _html.unescape(z.group(1)) if z else None
    fi = re.search(r'<div class="cat-fiche">(.*?)</table>', res["resultat"], re.S)
    if fi:
        out["fiche"] = [(_txt(x), _txt(y), _txt(z_)) for x, y, z_ in
                        re.findall(r'<td class="s"[^>]*>(.*?)</td><td class="n">(.*?)</td><td class="u">(.*?)</td>', fi.group(1), re.S)]
        nom = RELEVE["fiches_bout"][nom_cas]
        # (lot DH, étape 4, P11, K4.7 : le site ÉCRIT la désignation, designation.ecrite — « L 70x70x9 » s'écrit « L 70×70×9 »)
        out["nom de la fiche écrit"] = f"<b>{_html.escape(ecrite(nom))}</b>" in res["resultat"]
        it = CO.methode_it(CAT.par_nom()[nom]) if nom in CAT.par_nom() else None
        out["méthode de I_t dite"] = None if not it else it.replace(".", ",") in _txt(res["resultat"]).replace(".", ",")
    vc = next((v for v in res["vues"] if v["cle"] == "comparaison"), None)
    if vc:
        corps = re.search(r"<tbody>(.*?)</tbody>", vc["svg"], re.S).group(1)
        out["comparaison"] = [[_txt(td) for td in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)] for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", corps, re.S)]
    out["sélecteur de la fiche"] = [_html.unescape(x) for x in
                                    re.findall(r'data-choix="([^"]*)"', _site(e, action="selecteur", role="fiche")["html"])]
    return out


CLES = CO.cles_colonnes()
IPE80 = CAT.par_nom()["IPE 80"]
TOUTES = CO.toutes_familles()
CAS_BOUT = [
    ("ouverture", {}),
    ("« heb 3 », I_y décroissant", dict(rech="heb 3", tri="Iy", desc=True)),
    ("cornières, 50 ≤ I_y ≤ 200, colonnes des L", dict(fam=["L", "LI"], filtres=[{"cle": "Iy", "min": 50.0, "max": 200.0}],
                                                    cols=["h", "b", "t", "Iy", "Iz", "Iu", "Iv", "alpha_deg", "masse"], fiche="L 100x65x8")),
    ("CHS, masse ≤ 30, tri masse, torsion", dict(fam=["CHS"], filtres=[{"cle": "masse", "min": None, "max": 30.0}], tri="masse",
                                                cols=["d", "t", "A", "It", "Wt", "masse"])),
    ("toutes, séries courantes, « 200 », tri A", dict(fam=TOUTES, courants=True, rech="200", tri="A")),
    ("min > max : vide", dict(filtres=[{"cle": "masse", "min": 50.0, "max": 20.0}])),
    ("aucune famille + PRS 600x250x10x20", dict(fam=[], persos=[("PRS", {"h": 600, "b": 250, "tw": 10, "tf": 20})])),
    ("caisson + recherche « caisson »", dict(persos=[("CAISSON", {"h": 300, "b": 200, "t": 10})], rech="caisson")),
    ("tube 168,3x5 (décimale)", dict(persos=[("TUBE", {"d": 168.3, "t": 5})], rech="TUBE")),
    ("plat 0,1x0,1 (minimum exact)", dict(persos=[("PLAT", {"h": 0.1, "b": 0.1})], rech="plat")),
    ("PRS t_w > b", dict(persos=[("PRS", {"h": 400, "b": 200, "tw": 300, "tf": 12})], rech="PRS")),
    ("comparaison IPE/HEA/HEB 300, 39 colonnes", dict(rech="300", cols=CLES, compare=["IPE 300", "HEA 300", "HEB 300"])),
    ("comparaison de 5 mêlés (U, L, creux)", dict(fam=TOUTES, compare=["UPN 200", "L 100x65x8", "RHS 200x100x8", "CHS 168.3x5", "HEB 300"])),
    ("pile à la limite : I_y(IPE 80) ≤ I_y ≤ I_y(IPE 80), valeur exacte", dict(fam=["IPE"], filtres=[{"cle": "Iy", "min": IPE80["Iy"], "max": IPE80["Iy"]}])),
    ("HD (noms à point), 39 colonnes, I_w décroissant", dict(fam=["HD"], cols=CLES, tri="Iw", desc=True)),
    ("UPE/UPN, tri y_s, colonnes des U", dict(fam=["UPE", "UPN"], tri="y_s", cols=["h", "b", "y_s", "Iw", "It", "cf_tf", "cw_tw"])),
    ("formés à froid, trois filtres", dict(fam=["SHS-F", "RHS-F", "CHS-F"], filtres=[{"cle": "h", "min": 100.0, "max": None},
                                                                               {"cle": "t", "min": None, "max": 5.0},
                                                                               {"cle": "masse", "min": None, "max": 20.0}])),
    ("recherche « hea   2 », tri W_pl,y", dict(rech="  hea   2", tri="Wpl_y")),
]
ETATS_SITE = [(nom_cas, poser(nom_cas, **k)) for nom_cas, k in CAS_BOUT]
VUS = {nom_cas: vu_site(nom_cas, e) for nom_cas, e in ETATS_SITE}
n_val = sum(sum(map(len, v.get("cellules", []))) + len(v.get("fiche", [])) + sum(map(len, v.get("comparaison", []))) for v in VUS.values())
mauvais_site = [nom_cas for nom_cas, v in VUS.items() if not GEL.tenir(f"bout à bout · {nom_cas}", v)]
chk(f"bout à bout gelé : {len(CAS_BOUT)} états, {n_val} valeurs (cellules, fiche, comparaison) + CSV, JSON, compteur, ordre du "
    "sélecteur : ce que le SITE affiche est ce qu'il affichait le jour du retrait", not mauvais_site and n_val > 40000
    and all(v.get("nom de la fiche écrit", True) and v.get("méthode de I_t dite") is not False for v in VUS.values()),
    (mauvais_site[:2], n_val))
_valeur, _table_fiche, _ent = M._valeur, M._table_fiche, M.colonnes_affichees
for nom_mut, muter in (("cellule écrite avec une décimale de moins", lambda: setattr(M, "_valeur", lambda v, c: _valeur(v, c)[:-1] if v else _valeur(v, c))),
                       ("fiche sans sa dernière ligne", lambda: setattr(M, "_table_fiche", lambda p, f: re.sub(r"<tr><td class=\"s\"(?:(?!<tr).)*</tr></table>", "</table>", _table_fiche(p, f), flags=re.S))),
                       ("colonne vide affichée", lambda: setattr(M, "colonnes_affichees", lambda r, v: _ent(r, v) + ["Iu"] if "Iu" not in _ent(r, v) else _ent(r, v)))):
    muter()
    try:
        rouges = sum(1 for nom_cas, e in ETATS_SITE if not GEL.egal(f"bout à bout · {nom_cas}", vu_site(nom_cas, e)))
    finally:
        M._valeur, M._table_fiche, M.colonnes_affichees = _valeur, _table_fiche, _ent
    chk(f"mutation du SITE « {nom_mut} » : le bout à bout rougit ({rouges} état(s))", rouges > 0)

M.PRS_BARRES = True                   # (la divergence nommée rendue au site)

# la réserve sur I_t des PRS (Σ b·t³/3, non conservatif) : ses chiffres sont MESURÉS contre Saint-Venant
from acier.profiles import geometrie as G  # noqa: E402
ecarts_it = {}
for nom_prs, d in (("PRS 400x200x8x12", {"h": 400.0, "b": 200.0, "tw": 8.0, "tf": 12.0}),
                   ("PRS 200x150x15x30", {"h": 200.0, "b": 150.0, "tw": 15.0, "tf": 30.0})):
    p_ = CO.calculer_perso("PRS", d)
    sv = G.torsion_saint_venant(F.contours("PRS", d), min(d["tw"], d["tf"]) / 16) / 1e4      # mm⁴ → cm⁴
    ecarts_it[nom_prs] = round(100 * (p_["It"] / sv - 1))
chk("réserve I_t des PRS : Σ b·t³/3 surestime de +2 % (400x200x8x12) et +10 % (200x150x15x30) contre Saint-Venant — "
    "les chiffres écrits", ecarts_it == {"PRS 400x200x8x12": 2, "PRS 200x150x15x30": 10}
    and all(f"+{v} %" in CO.reserve_torsion(CO.calculer_perso("PRS", {"h": 400.0, "b": 200.0, "tw": 8.0, "tf": 12.0})) for v in ecarts_it.values()),
    ecarts_it)

# la réserve sur A_v,z des PRS (formule des laminés) : ses chiffres sont MESURÉS contre η·h_w·t_w (§6.2.6(3)(d))
p_ = CO.calculer_perso("PRS", {"h": 300.0, "b": 300.0, "tw": 20.0, "tf": 40.0})
hw_tw = (300.0 - 2 * 40.0) * 20.0 / 100.0                                                   # cm², η = 1
chk("réserve A_v,z des PRS : 52,0 cm² (t_w·(h − t_f)) contre η·h_w·t_w = 44,0 cm² (η = 1,0) : +18 %, le chiffre écrit ; "
    "en dessous avec η = 1,2 (52,8 cm²) ; aucune réserve pour un laminé",
    round(p_["Avz"], 6) == 52.0 and hw_tw == 44.0 and round(100 * (p_["Avz"] / hw_tw - 1)) == 18 and p_["Avz"] <= 1.2 * hw_tw
    and "+18 %" in CO.reserve_cisaillement(p_) and CO.reserve_cisaillement(CAT.par_nom()["HEB 300"]) is None, p_["Avz"])

# ====================================================================== 3. les mutations
print("\n=== 3. Mutations : chacune doit rougir ===")
_B = {k: getattr(CO, k) for k in dir(CO) if callable(getattr(CO, k)) and not k.startswith("_")}
MUTATIONS = {
    "bornes : le PREMIER filtre gagne": lambda: setattr(CO, "bornes", lambda fs: {f["cle"]: (f["min"], f["max"]) for f in reversed(fs) if f["cle"]}),
    "liste : les personnalisés filtrés par familles": lambda: setattr(CO, "liste", lambda fa, re_, fi, co, pe, tr, de: (
        lambda out: CAT.trier(out, tr, de) if tr else out)(CAT.filtrer(CAT.profils(), fa, re_, CO.bornes(fi), co) + CAT.filtrer(pe, fa, re_, CO.bornes(fi), False))),
    "liste : le tri avant les personnalisés": lambda: setattr(CO, "liste", lambda fa, re_, fi, co, pe, tr, de: (
        CAT.trier(CAT.filtrer(CAT.profils(), fa, re_, CO.bornes(fi), co), tr, de) if tr else CAT.filtrer(CAT.profils(), fa, re_, CO.bornes(fi), co))
        + CAT.filtrer(pe, None, re_, CO.bornes(fi), False)),
    "compteur : sans pluriel": lambda: setattr(CO, "compteur", lambda n, fa, np_: _B["compteur"](n, fa, np_).replace("profilés**", "profilé**")),
    "personnalisés comptés sans filtre": lambda: setattr(CO, "n_persos_affiches", lambda re_, fi, pe: len(pe)),
    "lignes du tableau : sans arrondi": lambda: setattr(CO, "lignes_tableau", lambda lst, cols: [
        dict({"Profilé": p["nom"], "Famille": p["famille"]}, **{CO.entete(c): p.get(c) for c in cols}) for p in lst]),
    "colonnes vides gardées": lambda: setattr(CO, "colonnes_visibles", lambda lst, cols: list(cols)),
    "fiche : revient quand elle reparaît": lambda: setattr(CO, "fiche_retenue", lambda f, noms: noms[-1] if noms and f not in noms else f),
    "comparaison : garde les profilés sortis": lambda: setattr(CO, "compares_retenus", lambda c, noms: list(c)),
    "fiche : aide perdue": lambda: setattr(CO, "fiche", lambda p: [(g, [(c, l, v, u, "") for c, l, v, u, _a in pr]) for g, pr in _B["fiche"](p)]),
    "pastilles : sans « personnalisé »": lambda: setattr(CO, "chips_fiche", lambda p: _B["chips_fiche"](p)[:2]),
    "comparaison : lignes vides gardées": lambda: setattr(CO, "comparaison", lambda ps, cols: [
        (c, CO.entete(c), [CAT.formater(p.get(c), c) for p in ps]) for c in cols]),
    "comparaison : toujours les colonnes par défaut": lambda: setattr(CO, "colonnes_comparaison", lambda cv: list(CAT.DEFAUT_COLONNES)),
    "CSV : le défaut des noms « corrigé »": lambda: setattr(CO, "texte_tableau", lambda lig, sep=";": _B["texte_tableau"](lig, sep).replace("x54,1", "x54.1")),
    "fiche JSON : indentation 2": lambda: setattr(CO, "fiche_json", lambda p: json.dumps(p, ensure_ascii=False, indent=2)),
    "nom du personnalisé : une décimale": lambda: setattr(CO, "nom_perso", lambda fam, d: f"{fam} " + "x".join(f"{float(d[k]):.1f}" for k in F.FAMILLES[fam]["dims"])),
    "contrôle du PRS : > au lieu de ≥": lambda: setattr(CO, "controle_ecran", lambda fam, d: (_B["controle_ecran"](fam, d)
                                                                                             if not (fam == "PRS" and 2 * d["tf"] == d["h"]) else None)),
    "familles : ordre des clics": lambda: setattr(CO, "familles_ordonnees", lambda ch: [f for f in ch if f in CO.toutes_familles()]),
    "colonnes : ordre des clics": lambda: setattr(CO, "colonnes_ordonnees", lambda ch: [c for c in ch if c in CO.cles_colonnes()]),
    "Rétablir : décroissant gardé": lambda: setattr(CO, "reglages_livres", lambda: dict(_B["reglages_livres"](), decroissant=True)),
    "légende du titre : version 1.1": lambda: setattr(CO, "legende_page", lambda: _B["legende_page"]().replace("version 1.0", "version 1.1")),
    "méthode de It : texte tronqué": lambda: setattr(CO, "methode_it", lambda p: (p.get("methode_It") or "")[:12] or None),
}
for nom, muter in MUTATIONS.items():
    muter()
    try:
        rouges = sum(1 for k, o in enumerate(OBS) if not GEL.egal(cle(k), calcule(o)))
    except Exception as e:  # noqa: BLE001 — une mutation qui casse le calcul rougit aussi
        rouges = f"exception {type(e).__name__}"
    finally:
        for k, f in _B.items():
            setattr(CO, k, f)
    chk(f"mutation « {nom} » : rougit ({rouges} exécution(s))", rouges != 0, rouges)
chk("après les mutations, le module rétabli redonne la parité gelée", all(GEL.egal(cle(k), calcule(o)) for k, o in enumerate(OBS)))

# ====================================================================== 4. la pureté
print("\n=== 4. Pureté : sans streamlit ni pandas ===")
sonde = f"""
import sys, json
sys.path.insert(0, {RACINE!r})
class Refus:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("streamlit", "pandas", "matplotlib", "scipy", "reportlab", "PIL", "fitz"):
            raise ImportError("refusé : " + name)
sys.meta_path.insert(0, Refus())
from acier.profiles import consultation as CO
from api_web import catalogue as M
lst = CO.liste(["IPE", "HEB"], "", [{{"cle": "Iy", "min": 1000.0, "max": None}}], False, [], "masse", False)
p = CO.calculer_perso("PRS", {{"h": 500.0, "b": 200.0, "tw": 8.0, "tf": 12.0}})
r = M.resultat(M.nouvel_etat())
print(json.dumps([len(lst), lst[0]["nom"], round(p["Iy"], 6), len(r["resultat"]) > 100,
                  sorted(m for m in sys.modules if m.split(".")[0] in ("streamlit", "pandas"))]))
"""
pr = subprocess.run([sys.executable, "-c", sonde], capture_output=True, text=True, cwd=RACINE)
try:
    rep = json.loads(pr.stdout.strip().splitlines()[-1])
except (ValueError, IndexError):
    rep = None
lst_ref = CO.liste(["IPE", "HEB"], "", [{"cle": "Iy", "min": 1000.0, "max": None}], False, [], "masse", False)
chk("le module et le site se chargent et calculent sans streamlit ni pandas (sous-processus qui les refuse)",
    rep is not None and rep[0] == len(lst_ref) and rep[1] == lst_ref[0]["nom"] and rep[3] and rep[4] == []
    and rep[2] == round(CO.calculer_perso("PRS", {"h": 500.0, "b": 200.0, "tw": 8.0, "tf": 12.0})["Iy"], 6), (rep, pr.stderr[-600:]))

# ====================================================================== la parité gelée : le bilan
print("\n=== La parité gelée : le bilan ===")
conclure(chk, GEL, 250)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
