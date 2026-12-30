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
import re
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
    ("api_web/soudures_resultat.py", "texte_fr"): "K4.1 (gardé tant que le cliquet des soudures n'est pas à 0, puis retiré)",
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
    ("acier/barre/moteur.py", "_moment_extreme"): ("K7.1 — le moment d'un tronçon (sa semelle comprimée) lu sur 25 points ∪ les "
                                                   "sections : exact quand les sections portent les racines de V (constat de "
                                                   "relecture du 16/12/2026 : la concaténation « grille + sections »)"),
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
        if nom.startswith("bibliotheque/"):
            continue
        for k, d, e in S.fautes(nom, c, MO, PROFIL):
            par[k].append((d, e))
    out = [{"cle": k, "n": len(ds), "retiree_par": correction_extreme(k), "ecart": ds[0][0][:400], "borne": max(e for _d, e in ds)}
           for k, ds in sorted(par.items())]
    entete = {"garde": "tests/test_barre_extremes.py",
              "lire": ("Les grandeurs PUBLIÉES par le choix de profilé qui ne sont pas l'extrême exact (à 10⁻⁹ près) de "
                       "tests/donnees/barre_extremes_exacts.json (l'oracle rationnel) : la flèche de service des 35 barres de "
                       "l'oracle figé, des 4 cas construits et des 150 barres dures ; E-My, E-Vz, E-Mb (E.1), le δ de C_mi,0 et "
                       "l'en-tête des vues des cas construits. « ecart » : ce qui était publié en " + BASE + " et l'exact ; « borne » : "
                       "l'écart relatif d'alors, que la faute ne doit pas dépasser (une faute qui s'AGGRAVE rougit)."),
              "base": BASE, "ecrit_par": "outils/registres_gardes.py (hors suite)"}
    return entete, out


# ====================================================================== notation_fleche
_BOIS_LIMITES = ("hors plan — les LIMITES de la poutre bois (« L/300 », EN 1995-1-1 tableau 7.2) écrites sur place : à faire "
                 "passer par le formateur ou à justifier dans la suite (le plan ne le dit pas ; K6.1 ne fait passer que le RAPPORT "
                 "de la note du bois)")
_BOIS_RAPPORT = ("hors plan — l'ÉCRAN du bois écrit son rapport « (L/610) » lui-même : K6.1 ne fait passer par le formateur que "
                 "la NOTE du bois (l'écran garde son empreinte)")


def correction_notation(cle: str) -> str:
    if cle.startswith("convention"):
        return "K6.0 — rdm.poutres.FACTEUR_BOUT_LIBRE, importé par le moteur et la bibliothèque"
    if cle.startswith("garde-corps"):
        return "K6.2 (décision Q4 a : « H/100 » pour le montant, « L/100 » pour la lisse ; la limite calculée ne change pas)"
    if cle.startswith("bibliothèque"):
        return "K6.1 — le formateur commun (C.rapport_fleche) : la base, le plus petit L_i/|f_i|, « L/> 100 000 »"
    if cle.startswith("choix de profilé") and "très grand" in cle:
        return "K6.1 — « L/> 100 000 » pour les trois écrans"
    if cle.startswith("choix de profilé"):
        return "K7.1 — la flèche exacte (aujourd'hui lue sur la grille : L/… trop grand de 1 à 8 unités)"
    if cle.startswith("code · "):
        f = cle.split(" · ")[1]
        if f in ("api_web/biblio_poutres.py", "api_web/biblio_plaques.py"):
            return "K6.1 — la bibliothèque passe par le formateur commun"
        if f.startswith(("acier/garde_corps/", "api_web/garde_corps.py")):
            return "K6.2 (décision Q4 a)"
        if f == "bois/poutre/note.py" and "_blocs" not in cle:
            return "K6.1 (le rapport de la note du bois par le formateur) — la LIMITE « L/{n} » de la même ligne : " + _BOIS_LIMITES[11:]
        if f in ("api_web/bois.py", "api_web/dessin_bois.py") and ("_comparaison" in cle or "_rapport" in cle):
            return _BOIS_RAPPORT
        if f.startswith(("api_web/bois.py", "api_web/dessin_bois.py", "bois/")):
            return _BOIS_LIMITES
    return "hors plan — à instruire"


def entrees_notation_fleche():
    S = _suite("notation_fleche")
    trouve, details = collections.Counter(), {}
    for k, d in S.fautes_rendues() + S.fautes_convention():
        trouve[k] += 1
        details.setdefault(k, str(d)[:300])
    for e in S.ecrivains_tous():
        k = f"code · {e['fichier']} · {e['fonction']} · {e['motif']}"
        trouve[k] += 1
        details.setdefault(k, f":{e['ligne']} {e['source'][:200]}")
    out = [{"cle": k, "n": n, "retiree_par": correction_notation(k), "vu": details[k]} for k, n in sorted(trouve.items())]
    entete = {"garde": "tests/test_notation_fleche.py",
              "lire": ("Les fautes de NOTATION du rapport de flèche en " + BASE + " : rendues par le routeur (facteur devant L, base "
                       "absente, rapport écrit hors du formateur, très grand rapport en chiffres, rapport qui n'est pas le plus petit "
                       "L_zone/max|f_zone|, limite du montant de garde-corps écrite avec L), la convention du bout libre à deux "
                       "sources (K6.0), et chaque écriture de « L/{…} », « 2L », « L/x » hors du formateur dans le code expédié."),
              "base": BASE, "ecrit_par": "outils/registres_gardes.py (hors suite)"}
    return entete, out


# ====================================================================== point_decimal
def correction_point(cle: str, brut: str = "") -> str:
    """La correction du plan qui retirera une faute du point : par la clé, et par le contexte lu tel quel (``brut``)."""
    module, surface, ctx = (cle.split(" · ", 2) + ["", ""])[:3]
    ctx = ctx + " ¦ " + brut
    if "désignation de profilé" in ctx:
        return "K4.7 — une fonction des désignations (acier/profiles/designation.py : la virgule et ×)"
    if "exigés ; a =" in ctx or "ne compte pas" in ctx:
        return ("K4.1 — le message des cordons qui ne comptent pas (acier/soudures/etat.py:401-408), "
                "lu aussi par " + module.replace("_", "-"))
    if re.search(r"reçu|attendu|n'est pas propos|introuvable|filtre|refus|abîmée", ctx, re.I) and surface in ("message", "écran"):
        if module in ("soudures",):
            return "K4.1 — le refus d'une note abîmée (api_web/soudures.py:211, « g = 9.8 N/kg »)"
        if module == "taux":
            return ("K4.5 — à ÉTENDRE : beton/taux/entree.py:198 ({x!r}) n'est pas dans les fichiers de K4.5 "
                    "(les refus répètent la saisie telle que tapée)")
        return "K4.5 — les refus répètent la saisie telle que tapée (formats.nb, signe « − »)"
    if module == "soudures":
        return "K4.1 — les soudures écrivent à la française au moment où le moteur compose (formats.F, nb)"
    if module == "plancher":
        return "K4.2 — plancher : γG, γQ, x/y, portée réduite et le champ « Parts C.1 » à la française"
    if module == "fondation_grue":
        return "K4.3 — fondations de grue : {x:g} → formats.nb"
    if module == "garde_corps":
        return "K4.4/K5.3b — garde-corps : {x:g} → formats.nb"
    if module == "saf" and surface == "note":
        return "K4.6 — note SAF : les colonnes « X/Y DU SAF » à la française (le fichier garde son format)"
    if module == "profil" and surface == "infobulle":
        return "K4.8/K2.4 — les deux infobulles citent un article : « § 13.3 », « § 7.7 »"
    if module == "prix_grues":
        return "K5.3d/K4.9 — Prix des grues : ses formateurs privés disparaissent"
    return "hors plan — à instruire"


def entrees_point_decimal():
    S = _suite("point_decimal")
    R = S.Releve()
    S.releve_complet(R)
    out = [{"cle": k, "n": n, "retiree_par": correction_point(k, R.contextes.get(k, "")), "vu": R.exemples.get(k, "")[:200],
            "lu": R.contextes.get(k, "")} for k, n in sorted(R.fautes.items())]
    entete = {"garde": "tests/test_point_decimal.py",
              "lire": ("Les nombres écrits au POINT que l'œil lit en " + BASE + ", par le routeur : texte visible, valeur et texte "
                       "indicatif des champs, infobulles, <title> des dessins, messages, notes PDF des cas de référence ; cas de "
                       "référence des 20 modules, 3 bibliothèques, saisies décimales tapées en français, refus provoqués. Clé : module "
                       "· surface · contexte en mots (chaque suite de chiffres en « # »). « vu » : le premier cas où la faute se "
                       "lit ; « lu » : son contexte tel quel."),
              "base": BASE, "ecrit_par": "outils/registres_gardes.py (hors suite)"}
    return entete, out


# ---------------------------------------------------------------------- saisies relues (classe 5)
_SAISIES = {"profil": "K5.2 — choix de profilé : la saisie relue par C.saisie(x, 2, 3) partout (note, écran, dessin)",
            "corniere": "K5.3a — cornière : la saisie relue telle que saisie (C.saisie à l'écran, formats.nb dans le moteur)",
            "assemblages": "K5.3a — assemblages : la saisie relue telle que saisie (C.saisie à l'écran, formats.nb dans le moteur)",
            "garde_corps": "K4.4/K5.3b — garde-corps : la saisie relue telle que saisie (C.saisie ou formats.nb)"}
for _m in ("plancher", "saf", "taux", "dalle", "poutre", "fondation_grue"):
    _SAISIES[_m] = f"K5.3c — {_m.replace('_', ' ')} : la saisie relue telle que saisie (C.saisie à l'écran, formats.nb dans le moteur et la note)"
for _m in ("bois", "sol", "age", "flambement"):
    _SAISIES[_m] = f"K5.3d/K4.9 — {_m.replace('_', ' ')} : la saisie relue telle que saisie (C.saisie, formats.nb)"
_SAISIES["prix_grues"] = "K5.3d/K4.9 — Prix des grues : ses deux formateurs privés (arrondi AU PAIR) disparaissent ; la saisie par C.saisie"


def correction_saisie(cle: str) -> str:
    module = cle.split(" · ", 1)[0]
    if "ne montre pas la valeur gardée" in cle:
        return "K5.1 — le CHAMP (C.num) ne montre jamais moins de décimales que la valeur gardée"
    return _SAISIES.get(module, f"hors plan — à instruire ({module} n'est dans aucune correction de la classe 5)")


def entrees_saisies_relues():
    S = _suite("saisies_relues")
    fautes, exemples, comptes = S.differentiel()
    out = [{"cle": k, "n": n, "retiree_par": correction_saisie(k), "vu": exemples.get(k, "")[:260]}
           for k, n in sorted(fautes.items())]
    entete = {"garde": "tests/test_saisies_relues.py",
              "lire": ("Les lieux qui RÉPÈTENT une saisie et ne l'écrivent pas exactement, en " + BASE + " : le différentiel champ "
                       "par champ (avant b ; sondes b + Δ et b + 2Δ ; saisie b + δ tapée en français), écran, infobulles, messages "
                       "et note PDF ; et les champs qui ne montrent pas la valeur gardée. Clé : module · surface · champ (gabarit) · "
                       "les deux mots qui précèdent le nombre · δ. « vu » : le premier cas, la saisie et ce qui est écrit. Un lieu "
                       "qui écrit une position CALCULÉE égale à la saisie (plan K5.2) ne se corrige pas : il se justifie dans "
                       "JUSTIFIES (tests/test_saisies_relues.py), avec sa raison, puis « --retirer »."),
              "comptes": dict(comptes), "base": BASE, "ecrit_par": "outils/registres_gardes.py (hors suite)"}
    return entete, out


GARDES = {"formats_lus": entrees_formats_lus, "grilles": entrees_grilles, "barre_extremes": entrees_barre_extremes,
          "notation_fleche": entrees_notation_fleche, "point_decimal": entrees_point_decimal,
          "saisies_relues": entrees_saisies_relues}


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
    # --retirer : garder chaque entrée existante, son « n » ramené à ce qui se reproduit, sa borne au plus petit ; rien de
    # nouveau, rien d'aggravé — et RIEN n'est écrit s'il y a un refus (constat de relecture du 16/12/2026)
    trouve = {e["cle"]: e for e in entrees}
    gardees, retirees, refusees = RG.retirer(existant, trouve)
    if nom == "formats_lus":                    # une baisse qui n'est pas une correction : la valeur est devenue NUE
        refusees += [f"{x} (le compte baisse, le point reste)" for x in _suite("formats_lus").devenus_nus(existant)]
    for r in retirees:
        print("   retirée :", r)
    for r in refusees:
        print("   REFUSÉE (faute nouvelle ou aggravée, le registre ne grandit pas) :", r)
    if refusees:
        print(f"{len(retirees)} retrait(s), {len(refusees)} refus : RIEN n'est écrit (le registre reste tel quel)")
        return 1
    RG.ecrire(nom, existant, gardees)
    print(f"{len(retirees)} retrait(s), 0 refus")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
