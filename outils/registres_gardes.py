# -*- coding: utf-8 -*-
"""Les REGISTRES des gardes de classe du moteur, du routeur et du code (lot DH, part P2, 16/12/2026) — l'outil HORS
SUITE qui les écrit (jamais une suite ne les écrit) : tests/donnees/registres/<garde>.json.

    /usr/bin/python3.12 outils/registres_gardes.py --compter <garde>   ce que la garde trouve, par correction du plan (rien n'est écrit)
    /usr/bin/python3.12 outils/registres_gardes.py --ecrire <garde>    la PREMIÈRE fois seulement : refuse un registre qui existe
    /usr/bin/python3.12 outils/registres_gardes.py --retirer <garde>   retire ce qui ne se reproduit plus ; n'ajoute JAMAIS rien

Gardes : formats_lus, grilles, notation_fleche, barre_extremes, point_decimal, saisies_relues.

Chaque entrée porte la correction du plan du lot DH qui la retirera (« K4.1 », « K7.1 »…), ou « en attente de Qn » (une
question au propriétaire), ou « hors plan » quand aucune correction du plan ne la retire (le dire est le but : une
faute que personne n'a prévu de corriger se voit dans le registre). Les règles de ce classement sont ICI, lisibles :
elles nomment les sites du plan (fichier et lignes de 38a8e33, ou fonction).
"""
import collections
import importlib.util
import json
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "tests"))
sys.path.insert(0, RACINE)

from outils_gardes import registre as RG  # noqa: E402

BASE = "38a8e33"


def _suite(nom: str):
    """Le module de la suite tests/test_<nom>.py, chargé sans la lancer (son main n'est pas appelé)."""
    spec = importlib.util.spec_from_file_location(f"suite_{nom}", os.path.join(RACINE, "tests", f"test_{nom}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ====================================================================== formats_lus : les sites du plan
def _lignes(*plages):
    out = set()
    for p in plages:
        if isinstance(p, tuple):
            out |= set(range(p[0], p[1] + 1))
        else:
            out.add(p)
    return out


# (fichier → lignes de 38a8e33) : les sites que chaque correction nomme
SITES_FORMATS = {
    "K4.1": {
        "acier/soudures/groupe.py": _lignes(164, (250, 256)),
        "acier/soudures/etat.py": _lignes((243, 247), (254, 262), (401, 408), 468, 472, (553, 555)),
        "acier/soudures/controles.py": _lignes((138, 145), (170, 175), (221, 222)),
        "acier/soudures/configurations.py": _lignes(161, 167, (197, 198), 503, 506, 609, 669),
        "acier/soudures/libres.py": _lignes(134, 335, 366),
        "acier/soudures/trace.py": _lignes(353),
        "acier/soudures/arc.py": _lignes((201, 203)),
        "acier/soudures/methode.py": _lignes((87, 94)),
        "api_web/soudures.py": _lignes(980),
    },
    "K4.2": {
        "plancher/charges/methode.py": _lignes(43, 44),
        "plancher/charges/verification.py": _lignes(84, 500),       # (500 : « étais en place : portée réduite à 4.20 m »)
        "plancher/charges/operations.py": _lignes((151, 153)),
    },
    "K4.4": {
        "acier/garde_corps/fixation.py": _lignes((425, 438)),
        "acier/garde_corps/etat.py": _lignes(744, 764, 789),
    },
    "K4.5": {
        "beton/poutre/entree.py": _lignes(179, 181),
        "rdm/section_formes.py": _lignes(85),
    },
}
# des fichiers ENTIERS (le plan dit « … » : tous leurs {x:g})
FICHIERS_FORMATS = {
    "K4.3": {"beton/fondation_grue/formules.py", "beton/fondation_grue/geometrie.py", "beton/fondation_grue/schemas.py"},
}
# les convertisseurs après coup que le plan retire, par (fichier, fonction)
CONVERTISSEURS = {
    ("api_web/soudures.py", "texte_fr"): "K4.1 (gardé tant que le cliquet des soudures n'est pas à 0, puis retiré)",
    ("grues/prix/calcul.py", "_fr"): "K5.3d/K4.9",
    ("api_web/prix_grues_commun.py", "nombre"): "K5.3d/K4.9",
    ("acier/corniere/entree.py", "designation"): "K4.7",
    ("api_web/soudures_phrase.py", "nom_profil"): "K4.7",
    ("acier/soudures/scene.py", "nom_profil"): "K4.7",
}


def correction_format(o: dict) -> str:
    """La correction du plan qui retirera cette occurrence (fichier, ligne de 38a8e33, fonction), ou « hors plan »."""
    f, ln = o["fichier"], o["ligne"]
    if o["motif"] == "→,":
        for (fic, fon), k in CONVERTISSEURS.items():
            if f == fic and (o["fonction"] == fon or o["fonction"].startswith(fon + ".")):
                return k
        return "hors plan (convertisseur après coup)"
    for k, sites in SITES_FORMATS.items():
        if ln in sites.get(f, ()):
            return k
    for k, fs in FICHIERS_FORMATS.items():
        if f in fs and o["motif"] == ":g":
            return k
    if f == "api_web/soudures.py" and ln == 981:
        return "K4.1 ? (la ligne voisine de :980, « ELS k Eurocode = … » : à ajouter au plan)"
    return "hors plan"


def entrees_formats_lus():
    S = _suite("formats_lus")
    par = collections.defaultdict(list)
    for rel in S.fichiers_expedies():
        for o in S.occurrences(rel):
            if o["compte"]:
                par[(rel, o["motif"])].append(o)
    out = []
    for (rel, motif), occ in sorted(par.items()):
        ks = collections.Counter(correction_format(o) for o in occ)
        out.append({"cle": f"{rel} · {motif}", "n": len(occ),
                    "retiree_par": " ; ".join(f"{k} ×{n}" for k, n in sorted(ks.items())),
                    "occurrences": [{"ligne": o["ligne"], "fonction": o["fonction"], "texte": o["texte"][:120],
                                     "retiree_par": correction_format(o)} for o in occ]})
    entete = {"garde": "tests/test_formats_lus.py",
              "lire": ("Le cliquet du point décimal sur le CODE expédié : par fichier et par motif (« :g », « :.Nf », « !r », "
                       "« str(float) » placés dans un texte lu ; « →, » un convertisseur posé après coup), le compte d'aujourd'hui. "
                       "Un compte qui monte rougit ; un compte qui baisse rougit tant que ce registre ne suit pas "
                       "(outils/registres_gardes.py --retirer formats_lus). « retiree_par » : la correction du plan du lot DH qui "
                       "fera baisser le compte, occurrence par occurrence (lignes de " + BASE + ")."),
              "base": BASE, "ecrit_par": "outils/registres_gardes.py (hors suite)"}
    return entete, out


# ====================================================================== grilles : les sites non justifiés
_K71_ENV = ("K7.1 — l'enveloppe devient exacte (grille ∪ sections ∪ racines) SANS retouche ici : le site passe alors à "
            "JUSTIFIES de tests/test_grilles.py, sa preuve étant tests/test_barre_extremes.py")
CORRECTIONS_GRILLES = {
    ("rdm/poutres.py", "_extremes"): "K7.1 — le crible de 32 parts remplacé par le chercheur d'extrêmes exact",
    ("acier/barre/moteur.py", "_fleche_retenue"): "K7.1 — la flèche de service (moteur.historique) lue sur la grille ET aux racines de θ",
    ("acier/barre/moteur.py", "_chargee.ec3"): "K7.1 — le δ de C_mi,0 lu sur la grille ET aux racines de θ",
    ("acier/barre/ec3_deversement.py", "formule_annexe_e"): "K7.1 — M_Ed et le test de signe de (E.1) sur la grille ET les sections",
    ("api_web/dessin_barre.py", "_diagramme"): _K71_ENV,
    ("api_web/profil.py", "_bande"): _K71_ENV,
    ("acier/barre/moteur.py", "_Lc_historique"): "en attente de Q5 (méthode ELS : le signe de M lu en 23 points décide du maintien d'une semelle)",
    ("beton/fondation_grue/classeur.py", "tableau_support"): "en attente de Q6 (fondations de grue : M lu tous les 5 cm, comme le classeur)",
    ("beton/fondation_grue/classeur.py", "semelles8"): "en attente de Q6 (fondations de grue : M de la semelle en 101 points, comme le classeur)",
    ("beton/fondation_grue/moteur.py", "_element_support"): "en attente de Q6 (fondations de grue : l'enveloppe lue tous les 5 cm)",
    ("beton/fondation_grue/schemas.py", "diagrammes"): "en attente de Q6 (fondations de grue : le dessin des mêmes enveloppes)",
    ("beton/fondation_grue/schemas.py", "diagrammes.diagramme"): "en attente de Q6 (fondations de grue : le dessin des mêmes enveloppes)",
    ("plancher/charges/verification.py", "_efforts_hourdis"): "K7.2 — M_Ed aussi aux points où V s'annule",
    ("plancher/charges/verification.py", "_efforts_dalle"): "K7.2 — M_Ed aussi aux points où V s'annule",
    ("rdm/plaques.py", "calculer"): ("hors plan — plaques : grille de 33 points puis recherche locale, jamais éprouvée sur "
                                     "plusieurs bosses (manques, classe 7)"),
    ("rdm/formulaire_plaques.py", "_max_bord"): "hors plan — plaques du formulaire : grille de 13 points sur le bord",
    ("acier/barre/mcr.py", "moment_critique"): ("hors plan — le M_max de M_cr : grille de 801 points ∪ sections (la quadrature de "
                                                "M_cr est une autre classe, inventaire D)"),
}


def entrees_grilles():
    S = _suite("grilles")
    par = collections.defaultdict(list)
    for s in S.sites():
        if s["raison"] is None:
            par[S.cle(s)].append(s)
    out = []
    for k, ss in sorted(par.items()):
        corr = CORRECTIONS_GRILLES.get((ss[0]["fichier"], ss[0]["fonction"]), "hors plan — à instruire")
        out.append({"cle": k, "n": len(ss), "retiree_par": corr,
                    "lieux": [{"ligne": s["ligne"], "source": s["source"][:140]} for s in ss]})
    entete = {"garde": "tests/test_grilles.py",
              "lire": ("Les extrêmes (max, min, any, all, signe, max tenu à la main) pris sur une SUBDIVISION RÉGULIÈRE dans le code "
                       "expédié, que la liste JUSTIFIES de la suite ne justifie pas : chacun attend sa correction (K7.1, K7.2) "
                       "ou la réponse du propriétaire (Q5, Q6). Clé : fichier · fonction · sorte ; « n » : combien de fois dans la "
                       "fonction ; lignes de " + BASE + "."),
              "base": BASE, "ecrit_par": "outils/registres_gardes.py (hors suite)"}
    return entete, out


# ====================================================================== barre_extremes : les écarts à l'exact
def correction_extreme(cle: str) -> str:
    if "flèche de service" in cle:
        return "K7.1 — la flèche lue sur la grille ET aux racines de θ (moteur.historique)"
    if "E-Mb" in cle:
        return "K7.1 — M_Ed de (E.1) sur la grille ET les sections du sous-tronçon"
    if "E-Vz" in cle:
        return "K7.1 — les sommets de V (là où la densité de charge s'annule) parmi les sections (statique.sections)"
    if "E-My" in cle:
        return "K7.1 — les extrêmes de M aux racines de V"
    if "C_mi,0" in cle:
        return "K7.1 — le δ de C_mi,0 lu sur la grille ET aux racines de θ (moteur.ec3)"
    if "en-tête" in cle:
        return "K7.1 — l'enveloppe sur la grille ∪ sections ∪ racines : l'en-tête (profil._bande) devient exact sans retouche"
    return "hors plan — à instruire"


def entrees_barre_extremes():
    S = _suite("barre_extremes")
    from acier.barre import moteur as MO  # noqa: E402
    from api_web import profil as PROFIL  # noqa: E402
    with open(S.EXACTS, encoding="utf-8") as f:
        ex = json.load(f)
    par = collections.defaultdict(list)
    for nom, c in ex["cas"].items():
        for k, d in S.fautes(nom, c, MO, PROFIL):
            par[k].append(d)
    out = [{"cle": k, "n": len(ds), "retiree_par": correction_extreme(k), "ecart": ds[0][:400]} for k, ds in sorted(par.items())]
    entete = {"garde": "tests/test_barre_extremes.py",
              "lire": ("Les grandeurs PUBLIÉES par le choix de profilé qui ne sont pas l'extrême exact (à 10⁻⁹ près) de "
                       "tests/donnees/barre_extremes_exacts.json (l'oracle rationnel) : la flèche de service des 35 barres de "
                       "l'oracle figé, des 4 cas construits et des 150 barres dures ; E-My, E-Vz, E-Mb (E.1), le δ de C_mi,0 et "
                       "l'en-tête des vues des cas construits. « ecart » : ce qui était publié en " + BASE + " et l'exact."),
              "base": BASE, "ecrit_par": "outils/registres_gardes.py (hors suite)"}
    return entete, out


GARDES = {"formats_lus": entrees_formats_lus, "grilles": entrees_grilles, "barre_extremes": entrees_barre_extremes}


# ====================================================================== l'outil
def _par_correction(entrees) -> dict:
    c = collections.Counter()
    for e in entrees:
        occ = e.get("occurrences")
        if occ:
            for o in occ:
                c[o["retiree_par"]] += 1
        else:
            c[e.get("retiree_par", "?")] += e.get("n", 1)
    return dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))


def main(argv) -> int:
    if len(argv) != 2 or argv[0] not in ("--compter", "--ecrire", "--retirer") or argv[1] not in GARDES:
        print(__doc__)
        return 2
    action, nom = argv
    entete, entrees = GARDES[nom]()
    total = sum(e.get("n", 1) for e in entrees)
    print(f"{nom} : {len(entrees)} entrées, {total} fautes")
    for k, n in _par_correction(entrees).items():
        print(f"   {n:6d}  {k}")
    if action == "--compter":
        return 0
    existant = RG.lire(nom)
    if action == "--ecrire":
        if existant is not None:
            print(f"REFUS : {RG.chemin(nom)} existe — un registre ne s'écrit qu'une fois ; « --retirer » le fait rétrécir.")
            return 1
        print("écrit :", RG.ecrire(nom, entete, entrees))
        return 0
    # --retirer : garder chaque entrée existante, son « n » ramené à ce qui se reproduit ; rien de nouveau
    trouve = {e["cle"]: e for e in entrees}
    gardees, retirees, refusees = [], [], []
    for e in existant.get("entrees", []):
        t = trouve.get(e["cle"])
        n = min(e.get("n", 1), t["n"]) if t else 0
        if n <= 0:
            retirees.append(e["cle"])
            continue
        if n < e.get("n", 1):
            retirees.append(f"{e['cle']} : {e.get('n', 1)} → {n}")
        e2 = dict(t if t else e, n=n)
        gardees.append(e2)
    connues = {e["cle"] for e in existant.get("entrees", [])}
    refusees = [k for k, t in trouve.items() if k not in connues or t["n"] > next(e.get("n", 1) for e in existant["entrees"] if e["cle"] == k)]
    for r in retirees:
        print("   retirée :", r)
    for r in refusees:
        print("   REFUSÉE (faute nouvelle, le registre ne grandit pas) :", r)
    RG.ecrire(nom, existant, gardees)
    print(f"{len(retirees)} retrait(s), {len(refusees)} refus")
    return 1 if refusees else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
