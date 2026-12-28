# -*- coding: utf-8 -*-
"""UNE BIBLIOTHÈQUE PAR SUJET : une donnée a un lecteur, une liste a une écriture (migration, étape 4, 28/12/2026).

Pourquoi : le même tableau était ouvert par cinq fichiers (``beton_classes.json`` : la poutre, la dalle, leurs deux notes
PDF, les charges sur plancher), la même liste de classes de béton écrite trois fois, la même liste de diamètres deux
fois — et rien ne disait qu'elles devaient rester égales. Elles sont réunies ; cette suite garde la réunion :

  1. UN FICHIER DE DONNÉES, UN LECTEUR — chaque fichier de données du code n'est nommé que par son lecteur déclaré ; les
     autres fichiers qui le nomment sont des exceptions INSCRITES ici, chacune avec sa raison, et la liste ne peut que
     rétrécir (une exception qui ne nomme plus le fichier rougit aussi) ;
  2. LES CLASSES DE BÉTON — le lecteur rend le fichier, et une copie à qui la demande ; le tableau du bureau est fait de
     lignes du tableau 3.1 de l'EN 1992-1-1 ; chaque liste de classes d'un module est figée (contenu, ordre, type) et
     prise dans le tableau 3.1 ; plus aucune liste de classes n'est écrite à la main ;
  3. LES ARMATURES — les nuances, les deux listes de diamètres communes et la masse volumique sont figées, les modules
     les DÉSIGNENT (le même objet), et toute liste de diamètres que le site propose est prise dans la série du tableau
     des armatures du bureau ;
  4. LES ACIERS — une seule fonction rend les nuances de la bibliothèque des aciers (soudures, garde-corps, plancher), et
     chaque liste de nuances d'un module est prise dans LA table (``acier/materiaux.py``) ;
  5. LE BOIS — les bois du menu du plancher sont des classes de ``bois/poutre/donnees.py`` ;
  6. LES CONSTANTES PHYSIQUES écrites dans plusieurs moteurs (le module de l'acier, sa masse volumique) valent partout
     la même chose — des copies tenues, pas des secondes vérités ;
  7. les contrôles 1 à 3 et 6 savent rougir, sur des fichiers fabriqués.

    python3 tests/test_bibliotheques_sources.py
"""
import ast
import json
import os
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from acier import bibliotheques as BQ  # noqa: E402
from acier import materiaux as MA  # noqa: E402
from acier.assemblages import materiau as AMT  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import entrees as PB  # noqa: E402
from acier.barre import nuances as BNU  # noqa: E402
from acier.garde_corps import etat as GET  # noqa: E402
from acier.soudures import etat as SET  # noqa: E402
from acier.soudures import methode as SME  # noqa: E402
from api_web import note_dalle as NOTE_DALLE  # noqa: E402
from api_web import note_poutre as NOTE_POUTRE  # noqa: E402
from beton.armatures import tableau as TAB  # noqa: E402
from beton.bibliotheque import aciers as SAC  # noqa: E402
from beton.bibliotheque import ancrages as ANC  # noqa: E402
from beton.bibliotheque import fers as FERS  # noqa: E402
from beton.dalle import entree as DE  # noqa: E402
from beton.dalle import moteur as DM  # noqa: E402
from beton.donnees import armatures as ARM  # noqa: E402
from beton.donnees import classes as CB  # noqa: E402
from beton.donnees import consultation as CONS  # noqa: E402
from beton.donnees import ec2 as EC  # noqa: E402
from beton.fondation_grue import donnees as FGD  # noqa: E402
from beton.fondation_grue import entree as FGE  # noqa: E402
from beton.maturite import lois as MAT  # noqa: E402
from beton.poutre import entree as PE  # noqa: E402
from beton.poutre import moteur as PM  # noqa: E402
from beton.poutre import taux as PTX  # noqa: E402
from beton.predalle import entree as PDE  # noqa: E402
from beton.taux import entree as TE  # noqa: E402
from bois.poutre import donnees as BD  # noqa: E402
from plancher.charges import bibliotheque as PBIB  # noqa: E402
from plancher.charges import operations as POP  # noqa: E402
from plancher.charges import resistances as PRS  # noqa: E402
from saf.fondation_grue import armatures as SAR  # noqa: E402
from saf.fondation_grue import projet as SPR  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:500]}"))


# ============================================================ le code du site : ses fichiers et ce qu'ils écrivent
HORS_CODE = ("tests/", "outils/", "tools/", "site/", "docs/", ".github/", ".devcontainer/")


def suivis():
    """Les fichiers du dépôt : suivis par git, et ceux qui vont l'être (ni ignorés ni retirés)."""
    sortie = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], capture_output=True, text=True,
                            cwd=RACINE).stdout
    return sorted(f for f in sortie.split("\n") if f and os.path.isfile(os.path.join(RACINE, f)))


def arbre_de(texte):
    return ast.parse(texte)


_CHAINES = {}


def chaines(arbre):
    """Les textes écrits dans le CODE d'un fichier : ses constantes, sans ses docstrings (relevés une fois par arbre)."""
    if id(arbre) not in _CHAINES:
        _CHAINES[id(arbre)] = (arbre, _chaines(arbre))        # (l'arbre est gardé : son identité ne sert pas deux fois)
    return _CHAINES[id(arbre)][1]


def _chaines(arbre):
    docs = set()
    for n in ast.walk(arbre):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
            docs.add(id(n.body[0].value))
    return [n.value for n in ast.walk(arbre) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]


FICHIERS = suivis()
SOURCES = {f: arbre_de(open(os.path.join(RACINE, f), encoding="utf-8").read())
           for f in FICHIERS if f.endswith(".py") and not f.startswith(HORS_CODE)}
DONNEES = [f for f in FICHIERS if f.endswith(".json") and not f.startswith(HORS_CODE) and "/reference/" not in f]

# ============================================================ 1. un fichier de données, un lecteur
# fichier de données → (son lecteur, {autre fichier qui le NOMME dans son code : pourquoi ce n'est pas un second lecteur,
# ou pourquoi c'en est un qu'on garde})
LECTEURS = {
    "beton_classes.json": ("beton/donnees/classes.py", {}),
    "acier/donnees/bibliotheques.json": ("acier/bibliotheques.py", {
        "acier/tiges.py": "le nomme dans un texte de source affiché (« redonne … ») : il ne l'ouvre pas, il lit DB"}),
    "acier/donnees/profiles.json": ("acier/profiles/catalogue.py", {
        "acier/profiles/consultation.py": "le nomme dans la fiche du catalogue affichée : il ne l'ouvre pas",
        "plancher/charges/migration.py": "une clé de sa table des anciennes sources d'une note : il ne l'ouvre pas",
        "rdm/section_profils.py": "un SECOND lecteur, gardé : acier/profiles charge numpy, que le chemin de calcul du "
                                  "navigateur n'a pas — copie tenue par tests/test_rdm_section_libre.py"}),
    "acier/donnees/preferences_profiles.json": ("acier/profiles/catalogue.py", {}),
    "beton/donnees/ancrages_recouvrements.json": ("beton/donnees/ancrages.py", {}),
    "beton/donnees/hourdis/ergon_2018.json": ("beton/hourdis/catalogue.py", {}),
    "grues/chassis/donnees/chassis_grues.json": ("grues/chassis/acces.py", {}),
    "plancher/donnees/engins.json": ("plancher/charges/bibliotheque.py", {
        "plancher/charges/etat.py": "le demande au lecteur (BIB._lire) : il ne l'ouvre pas"}),
    "plancher/donnees/hourdis.json": ("plancher/charges/bibliotheque.py", {
        "plancher/charges/migration.py": "le demande au lecteur (BIB._lire) : il ne l'ouvre pas"}),
    "plancher/donnees/plateaux.json": ("plancher/charges/bibliotheque.py", {
        "plancher/charges/etat.py": "le demande au lecteur (BIB._lire) : il ne l'ouvre pas"}),
    "saf/fondation_grue/ndc_type.json": ("saf/fondation_grue/ecriture.py", {}),
}


def qui_nomme(donnee, sources):
    """Les fichiers de code qui écrivent le NOM du fichier de données (son nom court) dans leur code."""
    base = os.path.basename(donnee)
    return sorted(f for f, arbre in sources.items() if any(base in c for c in chaines(arbre)))


def ecarts_lecteurs(donnees, sources, lecteurs):
    """[(fichier de données, ce qui ne va pas)] : sans lecteur déclaré, nommé par un fichier non inscrit, ou une
    exception inscrite qui ne le nomme plus."""
    out = []
    for d in donnees:
        if d not in lecteurs:
            out.append((d, "fichier de données sans lecteur déclaré (LECTEURS)"))
            continue
        lecteur, exceptions = lecteurs[d]
        nomment = qui_nomme(d, sources)
        attendus = sorted({lecteur} | set(exceptions))
        if nomment != attendus:
            out.append((d, f"nommé par {nomment}, attendu {attendus}"))
    out += [(d, "déclaré, mais le fichier de données n'existe plus") for d in lecteurs if d not in donnees]
    return out


e1 = ecarts_lecteurs(DONNEES, SOURCES, LECTEURS)
chk(f"1. un fichier de données, un lecteur : les {len(DONNEES)} fichiers de données du code ont chacun leur lecteur déclaré, "
    "et seuls lui et les exceptions inscrites les nomment", not e1 and len(DONNEES) == len(LECTEURS), e1)
chk("1. un seul second lecteur est gardé, et il dit pourquoi (les profilés de la bibliothèque RDM, sans numpy)",
    [(d, f) for d, (_, ex) in LECTEURS.items() for f, r in ex.items() if "SECOND lecteur" in r] == [("acier/donnees/profiles.json", "rdm/section_profils.py")])

# ============================================================ 2. les classes de béton
with open(os.path.join(RACINE, "beton_classes.json"), encoding="utf-8") as _f:
    FICHIER = json.load(_f)
chk("2. le lecteur rend le fichier du bureau, et le lit une fois", CB.lues() == FICHIER and CB.lues() is CB.lues()
    and os.path.samefile(CB.CHEMIN, os.path.join(RACINE, "beton_classes.json")) and CB.FICHIER == "beton_classes.json")
copie = CB.table()
copie["C30/37"]["alpha_b"] = -1.0
copie["C99/999"] = {}
chk("2. table() rend une copie : la modifier ne change pas ce que le site lit", CB.lues() == FICHIER and CB.table() == FICHIER)
chk("2. la poutre, la dalle, la prédalle et leurs notes PDF prennent le tableau au lecteur (une copie chacune)",
    PE.classes_beton is CB.table and DE.classes_beton is CB.table and PDE.classes_beton is CB.table
    and PM.classes_beton is CB.table and DM.classes_beton is CB.table
    and not hasattr(NOTE_POUTRE, "_beton") and not hasattr(NOTE_DALLE, "_beton")
    and not hasattr(PE, "_classes_lues") and not hasattr(DE, "_classes_lues"))
chk("2. les charges sur plancher ont le tableau du bureau, dans une copie à elles", PRS.BETON == FICHIER and PRS.BETON is not CB.lues())
chk("2. les données béton nomment le fichier par le lecteur", CONS.FICHIER_CLASSES == CB.FICHIER
    and [c["nom"] for c in CONS.classes()] == list(FICHIER))

NOMS_14 = ("C12/15", "C16/20", "C20/25", "C25/30", "C30/37", "C35/45", "C40/50", "C45/55", "C50/60", "C55/67", "C60/75",
           "C70/85", "C80/95", "C90/105")
chk("2. les quatorze noms du tableau 3.1, dans son ordre", CB.NOMS_3_1 == NOMS_14 and tuple(CB.RESISTANCES_3_1) == NOMS_14
    and tuple(CB.RESISTANCES_3_1.values()) == EC.CLASSES_3_1 and CB.nom(30, 37) == "C30/37")
chk("2. le tableau du bureau est fait de lignes du tableau 3.1, dans son ordre (f_ck et f_ck,cube les mêmes)",
    all(CB.RESISTANCES_3_1.get(n) == (v["fck"], v["fck_cube"]) for n, v in FICHIER.items())
    and list(FICHIER) == [n for n in NOMS_14 if n in FICHIER] and tuple(FICHIER) == CB.plage("C20/25", "C40/50"), list(FICHIER))
chk("2. plage() : les deux bouts compris, une seule classe, et un nom inconnu refusé",
    CB.plage("C20/25", "C30/37") == ("C20/25", "C25/30", "C30/37") and CB.plage("C30/37", "C30/37") == ("C30/37",)
    and CB.plage("C12/15", "C90/105") == NOMS_14)
try:
    CB.plage("C20/25", "C52/62")
    refus = False
except ValueError:
    refus = True
chk("2. plage() refuse une classe qui n'est pas au tableau 3.1 (une faute de frappe casse au chargement, pas à l'écran)", refus)

SEPT = ("C20/25", "C25/30", "C30/37", "C35/45", "C40/50", "C45/55", "C50/60")
chk("2. les ancrages : C20/25 à C50/60, un tuple (les colonnes de la NIT 260)", ANC.CLASSES == SEPT and type(ANC.CLASSES) is tuple)
chk("2. le pied de poteau sur béton : C20/25 à C50/60, une liste (son menu)", PB.BETONS == list(SEPT) and type(PB.BETONS) is list)
chk("2. le générateur SAF : C20/25 à C50/60, un tuple", SPR.BETONS == SEPT and type(SPR.BETONS) is tuple)
MATURITE = {"C16/20": (16.0, 20.0), "C20/25": (20.0, 25.0), "C25/30": (25.0, 30.0), "C30/37": (30.0, 37.0),
            "C35/45": (35.0, 45.0), "C40/50": (40.0, 50.0), "C45/55": (45.0, 55.0), "C50/60": (50.0, 60.0)}
chk("2. la maturité : C16/20 à C50/60, (f_ck, f_ck,cube) en nombres à virgule, dans l'ordre",
    MAT.CLASSES == MATURITE and list(MAT.CLASSES) == list(MATURITE)
    and all(type(t) is tuple and all(type(v) is float for v in t) for t in MAT.CLASSES.values()), MAT.CLASSES)
chk("2. les fondations de grue : les cinq classes de R'wk (le classeur du bureau) sont des classes du tableau 3.1, dans son ordre",
    FGD.BETONS == tuple(n for n in NOMS_14 if n in FGD.RWK) and len(FGD.BETONS) == 5 and FGD.BETONS == tuple(FICHIER))

CLASSE = re.compile(r"^C\d\d/\d\d\d?$")
# les fichiers qui gardent une liste de classes écrite : pourquoi
LISTES_DE_CLASSES = {"beton/fondation_grue/donnees.py": "R'wk par classe : la table du classeur du bureau (« Base de données »!B3:F3), ses valeurs "
                                                        "ne se déduisent de rien"}


def _noms_de_classes(noeuds):
    return len(noeuds) >= 3 and all(isinstance(e, ast.Constant) and isinstance(e.value, str) and CLASSE.match(e.value) for e in noeuds)


def listes_de_classes(sources):
    """[(fichier, ligne)] : chaque tuple, liste ou dictionnaire (par ses clés) fait d'au moins trois noms de classes."""
    out = []
    for f, arbre in sources.items():
        for n in ast.walk(arbre):
            if isinstance(n, (ast.Tuple, ast.List, ast.Set)) and _noms_de_classes(n.elts):
                out.append((f, n.lineno))
            elif isinstance(n, ast.Dict) and _noms_de_classes([k for k in n.keys if k is not None]) and len(n.keys) == len([k for k in n.keys if k is not None]):
                out.append((f, n.lineno))
    return sorted(out)


e2 = listes_de_classes(SOURCES)
chk("2. plus aucune liste de classes de béton n'est écrite à la main dans le code (une seule table gardée : R'wk)",
    sorted({f for f, _ in e2}) == sorted(LISTES_DE_CLASSES) and len(e2) == 1, e2)

# ============================================================ 3. les armatures
SERIE = (6, 8, 10, 12, 14, 16, 20, 25, 28, 30, 32, 40)
chk("3. la série : les douze diamètres du tableau des armatures du bureau", TAB.DIAMETRES == SERIE)
chk("3. les nuances, les deux listes de diamètres communes et la masse volumique, figées",
    ARM.NUANCES == (400, 500) and ARM.DIAMETRES_COURANTS == (6, 8, 10, 12, 16, 20, 25, 32, 40)
    and ARM.DIAMETRES_EN_10080 == (6, 8, 10, 12, 14, 16, 20, 25, 28, 32, 40) and ARM.MASSE_VOLUMIQUE == 7850.0
    and type(ARM.MASSE_VOLUMIQUE) is float and all(type(n) is int for n in ARM.NUANCES))
chk("3. B400 et B500 : la poutre, la dalle, la prédalle, les ancrages et les aciers d'armature désignent la même liste",
    PE.NUANCES is ARM.NUANCES and DE.NUANCES is ARM.NUANCES and PDE.NUANCES is ARM.NUANCES and ANC.NUANCES is ARM.NUANCES
    and SAC.NUANCES is ARM.NUANCES)
chk("3. la poutre, la dalle et la prédalle désignent la même liste de diamètres (les barres courantes)",
    PE.DIAMETRES is ARM.DIAMETRES_COURANTS and DE.DIAMETRES is ARM.DIAMETRES_COURANTS and PDE.DIAMETRES is ARM.DIAMETRES_COURANTS)
chk("3. le taux d'armature et les fondations de grue désignent la même liste de diamètres (la série EN 10080)",
    TE.DIAMETRES is ARM.DIAMETRES_EN_10080 and FGE.DIAMETRES is ARM.DIAMETRES_EN_10080)
chk("3. 7 850 kg/m³ : le taux d'armature de la poutre et les aciers d'armature désignent la même valeur ; le tableau des "
    "armatures du bureau garde la sienne (7 860, l'en-tête de son image)",
    PTX.RHO_ACIER is ARM.MASSE_VOLUMIQUE and SAC.MASSE_VOLUMIQUE is ARM.MASSE_VOLUMIQUE and TAB.MASSE_VOLUMIQUE == 7860)
chk("3. γ_c et γ_s des ancrages sont ceux du tableau 2.1N écrit une fois (ec2.py)", ANC.GAMMA_C is EC.GAMMA_C and ANC.GAMMA_S is EC.GAMMA_S
    and EC.GAMMA_C == 1.5 and EC.GAMMA_S == 1.15)
PROPOSEES = {"barres courantes (poutre, dalle, prédalle)": ARM.DIAMETRES_COURANTS, "série EN 10080 (taux, fondations de grue)": ARM.DIAMETRES_EN_10080,
             "étriers de la poutre": PE.DIAMETRES_ETRIERS, "armatures latérales de la poutre": PE.DIAMETRES_LATERAUX,
             "barres proposées par la poutre": PM.CANDIDATS_D, "cadres du taux d'armature": TE.DIAMETRES_ETRIERS,
             "barres d'une nappe de dalle": DM.CANDIDATS_D, "treillis du générateur SAF": SPR.DIAMETRES_TREILLIS,
             "barres du générateur SAF": SAR.DIAMETRES, "renforts du générateur SAF": SAR.DIAMETRES_RENFORT,
             "gamme publiée d'un producteur (BE 500 S)": FERS.RIVA_BE500S["diametres"], "résistance des barres (bibliothèque)": FERS.DIAMETRES}
hors = {k: v for k, v in PROPOSEES.items() if not (set(v) <= set(SERIE) and list(v) == sorted(set(v)))}
chk(f"3. les {len(PROPOSEES)} listes de diamètres que le site propose sont prises dans la série, en ordre croissant", not hors, hors)
chk("3. les tableaux de la NIT 260 gardent les diamètres de leur source (le Ø 50 n'est pas de la série du bureau)",
    ANC.DIAMETRES == (6, 8, 10, 12, 14, 16, 20, 25, 32, 40, 50) and set(ANC.DIAMETRES) - set(SERIE) == {50})

# les listes de diamètres écrites dans le code du béton et du générateur SAF : fichier → combien, et lesquelles
LISTES_DE_DIAMETRES = {
    "beton/armatures/tableau.py": 1,       # la série
    "beton/donnees/armatures.py": 2,       # les deux listes communes
    "beton/bibliotheque/ancrages.py": 1,   # les lignes des tableaux de la NIT 260
    "beton/bibliotheque/fers.py": 1,       # la gamme publiée d'un producteur
    "beton/dalle/moteur.py": 1,            # les barres d'une nappe de dalle
    "beton/poutre/entree.py": 2,           # les étriers, les armatures latérales
    "beton/taux/entree.py": 1,             # les cadres
}
DIAMETRES_CONNUS = set(SERIE) | {50}


def listes_de_diametres(sources, dossiers=("beton/", "saf/")):
    """{fichier: nombre} des tuples et listes d'au moins quatre entiers croissants, tous des diamètres de barres."""
    out = {}
    for f, arbre in sources.items():
        if not f.startswith(dossiers):
            continue
        for n in ast.walk(arbre):
            if isinstance(n, (ast.Tuple, ast.List)) and len(n.elts) >= 4 and all(isinstance(e, ast.Constant) and type(e.value) is int for e in n.elts):
                v = [e.value for e in n.elts]
                if set(v) <= DIAMETRES_CONNUS and v == sorted(set(v)):
                    out[f] = out.get(f, 0) + 1
    return out


e3 = listes_de_diametres(SOURCES)
chk("3. aucune autre liste de diamètres n'est écrite dans le code du béton et du générateur SAF : une liste commune se "
    "désigne (beton/donnees/armatures.py), une liste propre à un module s'inscrit ici", e3 == LISTES_DE_DIAMETRES, e3)

# ============================================================ 4. les aciers
chk("4. les nuances de la bibliothèque des aciers : une fonction, que les soudures, le garde-corps et le plancher désignent",
    SET.nuances is BQ.nuances and GET.nuances is BQ.nuances and PBIB.aciers is BQ.nuances
    and BQ.nuances() == {a["n"]: a for a in BQ.DB["aciers"]} and list(BQ.nuances()) == [a["n"] for a in BQ.DB["aciers"]])
LISTES_NUANCES = {"les modules (flambement, cornière, catalogue)": MA.NUANCES, "le module Barres": BNU.NUANCES,
                  "la méthode équivalente des soudures": SME.NUANCES_EQUIV, "la pleine résistance des assemblages": AMT.NUANCES_PLEINE_RESISTANCE,
                  "le menu du plancher": POP.ACIERS_MATERIAU, "la bibliothèque des aciers": tuple(BQ.nuances())}


def dans_la_table(n):
    try:
        return bool(MA.ligne(n)) and MA.fy(n, 10.0) > 0
    except Exception:
        return False


hors = {k: [n for n in v if not dans_la_table(n)] for k, v in LISTES_NUANCES.items()}
chk(f"4. les {len(LISTES_NUANCES)} listes de nuances du site sont prises dans LA table (acier/materiaux.py : f_y s'y lit pour chacune)",
    not any(hors.values()), hors)
chk("4. chaque liste est rangée par limite élastique croissante",
    all([MA.nominale(n) for n in v] == sorted(MA.nominale(n) for n in v) for v in LISTES_NUANCES.values()))

# ============================================================ 5. le bois
chk("5. les bois du menu du plancher sont des classes de bois/poutre/donnees.py (C24, D70)",
    set(PBIB.CLASSES_BOIS.values()) <= set(BD.CLASSES) and PBIB.CLASSES_BOIS == {"Bois C24": "C24", "Azobé": "D70"})

# ============================================================ 6. les constantes physiques écrites plusieurs fois
# nom de la constante (au premier niveau d'un fichier) → sa valeur ; {fichier: (valeur, raison)} pour qui en garde une autre
CONSTANTES = {
    "E_ACIER": (210000.0, {}),                                             # N/mm² — EN 1993-1-1 §3.2.6
    "RHO_ACIER": (7850.0, {}),                                             # kg/m³
    "MASSE_VOLUMIQUE": (7850.0, {"beton/armatures/tableau.py": (7860, "l'en-tête de l'image du tableau des armatures du bureau")}),
}


def constantes_ecrites(sources):
    """{nom: {fichier: valeur}} : les constantes suivies, là où un fichier leur donne un NOMBRE écrit (une constante
    qui en désigne une autre — ``RHO_ACIER = ARM.MASSE_VOLUMIQUE`` — n'est pas une écriture)."""
    out = {}
    for f, arbre in sources.items():
        for n in arbre.body:
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id in CONSTANTES \
                    and isinstance(n.value, ast.Constant) and type(n.value.value) in (int, float):
                out.setdefault(n.targets[0].id, {})[f] = n.value.value
    return out


def ecarts_constantes(sources):
    out = []
    for nom, ou in constantes_ecrites(sources).items():
        valeur, autres = CONSTANTES[nom]
        out += [(nom, f, v) for f, v in sorted(ou.items()) if (v != valeur or type(v) is not type(valeur)) and autres.get(f, (None,))[0] != v]
    return out


ecrites = constantes_ecrites(SOURCES)
chk(f"6. le module de l'acier (210 000 N/mm², écrit dans {len(ecrites.get('E_ACIER', {}))} moteurs) et sa masse volumique "
    f"(7 850 kg/m³, {len(ecrites.get('RHO_ACIER', {})) + len(ecrites.get('MASSE_VOLUMIQUE', {}))} écritures) valent partout la même chose",
    not ecarts_constantes(SOURCES) and len(ecrites.get("E_ACIER", {})) >= 5, (ecarts_constantes(SOURCES), ecrites))

# ============================================================ 7. les contrôles savent rougir
faux = dict(SOURCES)
faux["api_web/note_poutre.py"] = arbre_de('import json\ndef _beton():\n    return json.load(open("beton_classes.json"))\n')
chk("7. un second lecteur du tableau du béton fait rougir le contrôle 1",
    ecarts_lecteurs(DONNEES, faux, LECTEURS) == [("beton_classes.json", "nommé par ['api_web/note_poutre.py', 'beton/donnees/classes.py'], "
                                                                           "attendu ['beton/donnees/classes.py']")])
faux = dict(SOURCES)
faux["acier/tiges.py"] = arbre_de("X = 1\n")
chk("7. une exception inscrite qui ne nomme plus le fichier fait rougir le contrôle 1 (la liste ne peut que rétrécir)",
    [d for d, _ in ecarts_lecteurs(DONNEES, faux, LECTEURS)] == ["acier/donnees/bibliotheques.json"])
chk("7. un fichier de données nouveau, sans lecteur déclaré, fait rougir le contrôle 1",
    ecarts_lecteurs(DONNEES + ["beton/donnees/nouveau.json"], SOURCES, LECTEURS) == [("beton/donnees/nouveau.json", "fichier de données sans lecteur déclaré (LECTEURS)")])
chk("7. une docstring qui nomme le fichier ne compte pas (elle ne lit rien)",
    qui_nomme("beton_classes.json", {"a.py": arbre_de('"""Lit beton_classes.json."""\nX = 1\n')}) == [])
faux = dict(SOURCES)
faux["saf/fondation_grue/projet.py"] = arbre_de('BETONS = ("C20/25", "C25/30", "C30/37")\nD = {"C20/25": 1, "C25/30": 2, "C30/37": 3}\n')
chk("7. une liste de classes de béton écrite à la main fait rougir le contrôle 2 (un tuple, et un dictionnaire par ses clés)",
    [x for x in listes_de_classes(faux) if x[0] == "saf/fondation_grue/projet.py"] == [("saf/fondation_grue/projet.py", 1), ("saf/fondation_grue/projet.py", 2)])
chk("7. deux noms de classes (un défaut, un exemple) ne sont pas une liste",
    listes_de_classes({"a.py": arbre_de('X = ("C25/30", "C30/37")\nY = [("XC1", "C30/37"), ("XC2", "C35/45"), ("XC4", "C40/50")]\n')}) == [])
faux = dict(SOURCES)
faux["beton/dalle/entree.py"] = arbre_de("DIAMETRES = (6, 8, 10, 12, 16, 20, 25, 32, 40)\n")
chk("7. une liste de diamètres réécrite dans un module fait rougir le contrôle 3",
    listes_de_diametres(faux) == {**LISTES_DE_DIAMETRES, "beton/dalle/entree.py": 1})
chk("7. une liste d'espacements ou de trois diamètres n'est pas comptée",
    listes_de_diametres({"beton/a.py": arbre_de("E = (100, 125, 150, 200, 250)\nR = (12, 16, 20)\nH = [10, 9, 8, 6]\n")}) == {})
faux = dict(SOURCES)
faux["acier/nouveau.py"] = arbre_de("E_ACIER = 200000.0\nRHO_ACIER = 7850\n")
chk("7. un module de l'acier différent, ou une masse volumique d'un autre type, fait rougir le contrôle 6",
    ecarts_constantes(faux) == [("E_ACIER", "acier/nouveau.py", 200000.0), ("RHO_ACIER", "acier/nouveau.py", 7850)])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:500])
sys.exit(1 if KO else 0)
