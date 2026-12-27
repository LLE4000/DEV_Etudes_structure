# -*- coding: utf-8 -*-
"""Le module « Fondations de grues » du site (docs/beton/FONDATIONS_GRUE.md ; l'étude des quatre classeurs :
docs/beton/FONDATIONS_GRUE_ETUDE.md ; le moteur : ``beton/fondation_grue``), sur l'ÉTABLI COMPACT — le format de la
poutre béton armé (api_web/etabli_compact.py, js/compact.js) :

- à gauche, la ligne de la fondation ouverte (son nom, la liste des fondations de la note, copier, supprimer) puis
  ses six rubriques : 1 Fondation (le schéma — 8 pieux sur semelles ou contre une paroi de pieux sécants, 4 pieux en
  cadre, 8 pieux sous poutres primaires —, le chantier, la grue, « reprendre un classeur »), 2 Matériaux,
  3 Géométrie, 4 Tolérances d'exécution, 5 Charges de la grue, 6 Armatures choisies ;
- au centre, la VUE EN PLAN (redessinée à chaque saisie) puis, pour chaque poutre et chaque semelle, son schéma sur
  deux appuis — une rangée par position de tolérance — et ses diagrammes M et V : une courbe par position, l'enveloppe
  en trait fort, les valeurs que le classeur retient en tireté (beton/fondation_grue/schemas.py) ;
- à droite, la tête, le VERDICT (le taux le plus fort et son état), un bloc par partie du classeur (poutres, semelles,
  pieux, renfort au droit du pieu, effort horizontal) — chaque ligne dit ce qu'elle compare, l'état que les règles du
  CLASSEUR lui donnent (OK, LIMITE, PAS OK, A VERIFIER) et ouvre SA fenêtre de calcul —, les contrôles de géométrie, les
  ÉCARTS relevés dans le classeur (les deux chiffres), puis l'export. Une exception, décision du bureau du 16/12/2026
  (``beton/fondation_grue/classeur.py``) : le moment maximal de la poutre support et de la semelle est publié EXACT — le
  classeur le lit sur ses tableaux —, et la flexion de la poutre support le suit ; quand son état n'est plus celui du
  classeur, l'écran dit les deux (``etat_publie``, ``texte_etat``) et l'écart E8 donne la valeur du classeur ;
- les FENÊTRES DE CALCUL : chaque formule du classeur avec ses valeurs et la CELLULE d'où elle vient (aucune pour le
  moment maximal exact et ce qui en découle) ; les grands tableaux des cas de la grue ; le contrôle des données avant
  export.

Ce fichier MET EN FORME : il ne calcule rien et n'écrit aucune formule ; il choisit parmi ce que le moteur a nommé.
Toute saisie passe par ``moteur.normaliser`` : hors domaine, elle est REFUSÉE avec le message du moteur et la
fondation reste intacte. L'export (RBAR, DXF, tableau) vient de ``beton/fondation_grue/export.py`` : il ne recalcule
rien et refuse de partir quand une vérification du classeur est « PAS OK ».
"""
import copy
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from beton.fondation_grue import classeur as K
from beton.fondation_grue import conception as CO
from beton.fondation_grue import donnees as D
from beton.fondation_grue import ecarts as EC
from beton.fondation_grue import ecriture as W
from beton.fondation_grue import entree as EN
from beton.fondation_grue import export as X
from beton.fondation_grue import moteur as MO
from beton.fondation_grue import ouvrage as O
from beton.fondation_grue import schemas as SC

from . import commun as C
from . import dessin_formats as DF
from . import etabli_compact as E

MODULE = "fondation_grue"
PAGE = "fondations-grues"
VERSION = 1                     # l'état de la note : {"version": 1, "fondations": [...], "actif": 0}
GENRE = E.Genre("Fondations", "la fondation", "cette fondation", "une fondation")
NOM_DEFAUT = "F1"               # « F1 », « F2 »… : court, comme « V1 » de la poutre (la ligne de l'élément, au doigt, n'a pas la place d'un nom long)

S8, C4, D8 = EN.SEMELLES8, EN.CADRE4, EN.DIAGONALES8
SEGMENTS_COTE_B = ((EN.COTE_SEMELLES, "Semelles"), (EN.COTE_PAROI, "Paroi de pieux sécants"))
SEGMENTS_ETAT_CAS = ((EN.SERVICE, "En service"), (EN.HORS, "Hors service"))
OPTIONS_DIAMETRE = tuple((d, str(d)) for d in EN.DIAMETRES)
# les champs ENTIERS (un nombre de barres, de brins) et les champs à MENU (un diamètre) : par la fin de leur chemin
FINS_ENTIER = ("n", "brins", "brins_base")
# les options de conception (le dessin seulement : beton/fondation_grue/conception.py), par sorte de champ — le chemin
# est « conception/<ceci> »
CONCEPTION_TEXTES = ("perfos/remarque", "textes/plan", "textes/support", "textes/semelle", "textes/chassis", "textes/pose")
CONCEPTION_CHOIX = ("mise_en_page", "support/retour", "semelle/retour", "support/coupes", "semelle/coupes")
CONCEPTION_CASES = ("support/recouvrement_lat", "semelle/recouvrement_lat")
CONCEPTION_FACULTATIFS = ("niveaux/dessus_m", "niveaux/recepage_m")
CONCEPTION_ENTIERS = ("laterales", "cage_cadres_long", "cage_cadres_travers")
FINS_DIAMETRE = ("d",)
TEXTES_CAS = ("nom",)
# le nom COURT d'une vérification (1ʳᵉ ligne d'un résultat) : la fin de sa clé
COURTS = {"hauteur": "Hauteur utile", "inf": "Armatures inf.", "sup": "Armatures sup.",
          "etriers": "Étriers", "etriers_extremites": "Étriers extrémités", "etriers_centre": "Étriers centre",
          "etriers_appui": "Étriers appui", "etriers_travee": "Étriers travée", "pieux": "Pieu le plus chargé",
          "perfos": "Perfos"}
# le nom COURT d'un bloc (son en-tête dans la colonne des résultats) : par sa clé ; le nom du classeur reste dans les fenêtres
COURTS_BLOC = {"support": "Poutre support", "semelle": "Semelle sur pieux", "pieux": "Pieux", "renfort": "Renfort au pieu",
               "horizontal": "Effort horizontal", "poutre": "Poutre", "secondaire": "Poutre secondaire", "primaire": "Poutre primaire"}
# ce qu'une vérification compare : (la grandeur calculée, la grandeur disponible), par la fin de sa clé
COMPARE = {"hauteur": ("néc.", "d"), "pieux": ("sollicitation", "capacité")}
COMPARE_ETRIERS = ("pas", "pas max")
COMPARE_DEFAUT = ("néc.", "posé")
NIVEAUX_ETAT = {MO.OK: "p", MO.WARN: "v", MO.NOK: "r", MO.INFO: "c"}
CLASSES_BLOC = {MO.OK: "ok", MO.WARN: "warn", MO.NOK: "nok"}
MOTS_BLOC = {MO.OK: "Conforme", MO.WARN: "À vérifier", MO.NOK: "Non conforme"}
# la couleur d'un ÉCART relevé dans le classeur : orange quand il va contre la sécurité, qu'il manque une vérification ou
# que deux cellules se contredisent ; neutre quand il est du côté de la sécurité ou qu'il borne le domaine du classeur
NIVEAUX_GRAVITE = {EC.NON_CONSERVATIF: "v", EC.INCOHERENCE: "v", EC.MANQUE: "v", EC.CONSERVATIF: "c", EC.LIMITE: "c"}
DECIMALES = {"mm": 0, "mm²": 0, "cm": 1, "m": 2, "kN": 1, "kN/m": 2, "kN·m": 1, "T": 1, "N/mm²": 3, "%": 1}

# les requêtes de plus pour le parcours (api_web/parcours.py) et le relevé du paquet : chaque schéma, la paroi de pieux
# sécants, les quatre classeurs, un cas de la grue ajouté puis retiré, des saisies refusées
PARCOURS = [
    {"action": "modifier", "chemin": ["type"], "valeur": C4},
    {"action": "modifier", "chemin": ["type"], "valeur": D8},
    {"action": "modifier", "chemin": ["cote_b"], "valeur": EN.COTE_PAROI},
    {"action": "modifier", "chemin": ["exemple"], "valeur": "GWW"},
    {"action": "modifier", "chemin": ["exemple"], "valeur": "VAR4"},
    {"action": "modifier", "chemin": ["exemple"], "valeur": "VAR8"},
    {"action": "modifier", "chemin": ["charges", "cas", "+"], "valeur": "1"},
    {"action": "modifier", "chemin": ["charges", "cas", "0", "-"], "valeur": "1"},
    {"action": "modifier", "chemin": ["e_support"], "valeur": "80"},
    {"action": "modifier", "chemin": ["support", "inf", "0", "n"], "valeur": "2"},
    {"action": "modifier", "chemin": ["pieux", "capacite"], "valeur": "40"},
    {"action": "modifier", "chemin": ["conception", "support", "retour"], "valeur": CO.RETOUR_ARRET},
    {"action": "modifier", "chemin": ["conception", "mise_en_page"], "valeur": CO.RBAR_CHOISIT},
    {"action": "modifier", "chemin": ["conception", "niveaux", "dessus_m"], "valeur": ""},
    {"action": "telecharger", "quoi": "ouvrage"},
    {"action": "telecharger", "quoi": "rbar"},
    {"action": "telecharger", "quoi": "dxf"},
    {"action": "telecharger", "quoi": "tableau"},
]


# ------------------------------------------------------------------ l'état de la note : des fondations
def nouvel_etat() -> Dict:
    """Une note neuve : une fondation à 8 pieux sur quatre semelles, aux valeurs du classeur BASE (chantier et grue
    vides)."""
    return {"version": VERSION, "fondations": [MO.nouvelle_fondation(S8, NOM_DEFAUT)], "actif": 0}


def _indice(x) -> int:
    """L'indice de la fondation ouverte, lu sans faire tomber la note : un nombre entier fini, sinon la première."""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return 0
    return int(x)


def normaliser(etat: Dict) -> Dict:
    """L'état reçu de l'écran (ou d'un fichier .stab) relu par le moteur ; une fondation illisible lève une erreur
    claire. Une note sans fondation est une note neuve ; une note d'une version plus récente est refusée."""
    fondations = etat.get("fondations") if isinstance(etat, dict) else None
    if not fondations:
        return nouvel_etat()
    if not isinstance(fondations, list):
        raise ValueError("note abîmée : « fondations » doit être une liste")
    version = etat.get("version", VERSION)
    if isinstance(version, (int, float)) and not isinstance(version, bool) and version > VERSION:
        raise ValueError(f"note enregistrée par une version plus récente du site (version {version}) : elle ne se relit pas ici")
    out = {"version": VERSION, "fondations": []}
    for i, f in enumerate(fondations):
        if not isinstance(f, dict):
            raise ValueError(f"fondation n° {i + 1} illisible : un groupe de champs est attendu")
        try:
            out["fondations"].append(MO.normaliser(f))
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"fondation « {f.get('nom', i + 1)} » : {e}") from None
    out["actif"] = min(max(0, _indice(etat.get("actif"))), len(out["fondations"]) - 1)
    return out


def _fondation(etat: Dict) -> Dict:
    return etat["fondations"][etat["actif"]]


def _nom_libre(fs: List[Dict]) -> str:
    pris = {f.get("nom") for f in fs}
    k = len(fs) + 1
    while f"F{k}" in pris:
        k += 1
    return f"F{k}"


def gerer_elements(etat: Dict, action: str, index: Optional[int] = None) -> None:
    """Les fondations de la note : en ouvrir une, en ajouter une (du schéma de celle qui est ouverte), en copier une
    (la copie s'insère juste après), en supprimer une (jamais la dernière)."""
    fs = etat["fondations"]
    if action == "activer":
        etat["actif"] = min(max(0, _indice(index)), len(fs) - 1)
    elif action == "ajouter":
        fs.append(MO.nouvelle_fondation(_fondation(etat)["type"], _nom_libre(fs)))
        etat["actif"] = len(fs) - 1
    elif action == "dupliquer":
        i = etat["actif"] if index is None else min(max(0, _indice(index)), len(fs) - 1)
        f = copy.deepcopy(fs[i])
        f["nom"] = f"{f.get('nom') or 'Fondation'} (copie)"[:EN.NOM_MAX]
        fs.insert(i + 1, f)
        etat["actif"] = i + 1
    elif action == "supprimer" and len(fs) > 1:
        i = min(max(0, _indice(index)), len(fs) - 1)
        del fs[i]
        if etat["actif"] > i or etat["actif"] >= len(fs):
            etat["actif"] = max(0, etat["actif"] - 1)


# ------------------------------------------------------------------ la saisie
def _changer_schema(f: Dict, type_: str) -> Dict:
    """Le schéma change : la fondation repart des valeurs du classeur de ce schéma ; le nom, le chantier, la grue, les
    matériaux et les options de conception (le dessin) sont gardés."""
    neuve = MO.nouvelle_fondation(type_, f.get("nom") or NOM_DEFAUT)
    for cle in ("projet", "grue", "beton", "acier", "conception"):
        if cle in f:
            neuve[cle] = f[cle]
    return neuve


def _poser_conception(f: Dict, cles: List[str], valeur) -> None:
    """Écrit une option de conception (« conception/support/retour_mm »…) ; le moteur relit ensuite toute la
    fondation (``conception.normaliser``) et refuse ce qui sort du domaine. KeyError : champ inconnu ; ValueError :
    saisie illisible (message à montrer)."""
    sous, chemin = "/".join(cles[1:]), "/".join(cles)
    EN.lire(f, chemin)                                          # KeyError : le champ n'existe pas
    if sous in CONCEPTION_TEXTES:
        EN.poser(f, chemin, str(valeur if valeur is not None else ""))
    elif sous in CONCEPTION_CHOIX:
        EN.poser(f, chemin, str(valeur))
    elif sous in CONCEPTION_CASES:
        if not isinstance(valeur, bool):
            raise ValueError("case à cocher : vrai ou faux attendu")
        EN.poser(f, chemin, valeur)
    elif sous in CONCEPTION_FACULTATIFS:
        EN.poser(f, chemin, C.lire_auto(valeur))                # vidé : None, la valeur n'est pas écrite sur le plan
    else:
        x = C.lire_nombre(valeur)
        if x is None:
            raise ValueError(_illisible(valeur))
        if cles[-1] in CONCEPTION_ENTIERS:
            if not float(x).is_integer():
                raise ValueError(f"nombre entier attendu : « {valeur} »")
            x = int(x)
        EN.poser(f, chemin, x)


def _illisible(valeur) -> str:
    """Le refus d'un nombre qu'on ne lit pas ; un champ VIDÉ le dit (plus « Nombre illisible : «  » » — audit FGE-11)."""
    if valeur is None or not str(valeur).strip():
        return "Valeur attendue : le champ est vide"
    return f"Nombre illisible : « {valeur} »"


def _nom_de_cas_pris(cas: List[Dict], i: int, valeur) -> Optional[str]:
    """Deux cas de la grue ne portent pas le même nom : les libellés des grands tableaux le reprennent (« (Vent
    service.b-A/B) ») et désigneraient deux cas à la fois (audit FGE-04). Le nom vidé devient « CAS i » (le moteur)."""
    nom = " ".join(str(valeur if valeur is not None else "").split()) or f"CAS {i + 1}"
    if any(c["nom"] == nom for k, c in enumerate(cas) if k != i):
        return f"Deux cas de la grue ne peuvent pas porter le même nom : « {nom} » est déjà pris"
    return None


def _cas_neuf(cas: List[Dict]) -> Dict:
    pris = {c["nom"] for c in cas}
    k = len(cas) + 1
    while f"CAS {k}" in pris:
        k += 1
    return {"nom": f"CAS {k}", "etat": EN.SERVICE, "A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}


def modifier(etat: Dict, chemin: Sequence, valeur) -> Optional[str]:
    """Écrit une saisie dans la fondation ouverte ; ``chemin`` : « chassis », « support/inf/0/n », « charges/cas/2/B »…
    Le moteur relit la fondation : une valeur hors de son domaine est REFUSÉE avec son message, et la fondation reste
    intacte. Les saisies qui font plus qu'écrire une valeur : « type » (le schéma : la fondation repart des valeurs de
    son classeur), « exemple » (toutes les valeurs d'un des quatre classeurs ; le nom est gardé), « charges/cas/+ » et
    « charges/cas/<i>/- » (un cas de la grue de plus, de moins)."""
    f = _fondation(etat)
    avant = copy.deepcopy(f)
    cles = [str(c) for c in chemin]
    cle = "/".join(cles)
    fin = cles[-1] if cles else ""
    try:
        if cle == "nom":
            nom = str(valeur if valeur is not None else "").strip()
            if len(nom) > EN.NOM_MAX:
                return f"Nom trop long : {len(nom)} caractères (au plus {EN.NOM_MAX})"
            f["nom"] = nom or NOM_DEFAUT
        elif cle == "type":
            if valeur not in EN.TYPES:
                return f"Schéma inconnu : « {valeur} »"
            if valeur != f["type"]:
                f = _changer_schema(f, valeur)
        elif cle == "exemple":
            if valeur in ("", None):
                return None
            if valeur not in EN.EXEMPLES:
                return f"Classeur inconnu : « {valeur} »"
            nom, conception = f.get("nom") or NOM_DEFAUT, f.get("conception")
            f = MO.exemple(valeur)
            f["nom"] = nom
            if conception is not None:                          # les options du dessin restent celles de la fondation
                f["conception"] = conception
        elif cle == "charges/cas/+":
            if f["type"] != S8:
                return "Ce schéma n'a pas de tableau des cas de la grue"
            if len(f["charges"]["cas"]) >= EN.N_CAS_MAX:
                return f"Au plus {EN.N_CAS_MAX} cas de la grue"
            f["charges"]["cas"].append(_cas_neuf(f["charges"]["cas"]))
        elif len(cles) == 4 and cles[:2] == ["charges", "cas"] and fin == "-":
            cas = f["charges"]["cas"] if f["type"] == S8 else []
            i = int(cles[2]) if cles[2].isdigit() else -1
            if not 0 <= i < len(cas):
                return "Cas de la grue introuvable"
            if len(cas) == 1:
                return "Il faut au moins un cas de la grue"
            del cas[i]
        elif cle in EN.CHAMPS_TEXTE or (cles[:2] == ["charges", "cas"] and fin in TEXTES_CAS):
            if cles[:2] == ["charges", "cas"] and len(cles) == 4 and cles[2].isdigit() and f["type"] == S8 \
                    and int(cles[2]) < len(f["charges"]["cas"]):
                pris = _nom_de_cas_pris(f["charges"]["cas"], int(cles[2]), valeur)
                if pris:
                    return pris
            EN.poser(f, cle, str(valeur if valeur is not None else ""))
        elif cle in ("beton", "acier", "cote_b") or (cles[:2] == ["charges", "cas"] and fin == "etat"):
            EN.poser(f, cle, valeur)
        elif cles[0] == "conception":
            _poser_conception(f, cles, valeur)
        else:
            EN.lire(f, cle)                                     # KeyError : le champ n'existe pas dans ce schéma
            x = C.lire_nombre(valeur)
            if x is None:
                return _illisible(valeur)
            if fin in FINS_ENTIER or fin in FINS_DIAMETRE:
                if not float(x).is_integer():
                    return f"Nombre entier attendu : « {valeur} »"
                x = int(x)
            EN.poser(f, cle, x)
        etat["fondations"][etat["actif"]] = MO.normaliser(f)
    except KeyError:
        etat["fondations"][etat["actif"]] = avant
        return f"Champ inconnu : « {cle} »"
    except (ValueError, TypeError, IndexError) as e:
        etat["fondations"][etat["actif"]] = avant
        texte = str(e)
        return f"Saisie refusée : {texte[:1].lower() + texte[1:]}"
    return None


def choisir_section(etat: Dict, role: str, nom: str) -> None:
    """Aucun sélecteur dans ce module (les armatures se choisissent dans la rubrique 6)."""
    return None


def selecteur(etat: Dict, role: str, familles=None, froid: bool = True) -> str:
    return ""


# ------------------------------------------------------------------ les nombres
def _n(x: Optional[float], unite: str = "") -> str:
    """Un résultat à la précision d'usage de son unité (mm et mm² entiers, kN et kN·m au dixième, τ au millième) ; un
    nombre négatif porte le vrai signe moins, comme dans les dessins et les formules (« −71,2 », pas « -71,2 »)."""
    if x is None:
        return "—"
    return C.fr(x, DECIMALES.get(unite, 2)).replace("-", "−")


def _nu(x: Optional[float], unite: str) -> str:
    """Un résultat suivi de son unité (insécable)."""
    if x is None:
        return "—"
    return f"{_n(x, unite)}{C.NBSP}{unite}" if unite else _n(x, unite)


def _g(x: float) -> str:
    """Une donnée saisie, écrite sans zéros inutiles (« 140 », « 62,5 »), les milliers à l'espace fine (« 1 296 ») —
    l'écrivain de la saisie (``C.saisie``, copie nommée de celui du moteur : lot DH, étape 4, K4.3 et reliquat 16)."""
    return C.saisie(x, 0, 3)


NOMS_VARIANTE = {"diagonale": "en diagonale", "cote": "par côté"}


def _val_ecart(x, saisi: bool = False) -> str:
    """Une valeur d'un écart (« classeur », « redémontré ») : un nombre, ou plusieurs nommés (« en diagonale 27,05 ·
    par côté 33,56 ») quand la grandeur se redémontre de deux façons ; « — » sans valeur. ``saisi`` : la valeur que le
    moteur nomme saisie (``ecart["saisie"]``) s'écrit telle que saisie (« 50,125 », jamais « 50,12 »)."""
    if x is None:
        return "—"
    if saisi and not isinstance(x, dict):
        return C.saisie(x)
    if isinstance(x, dict):
        return " · ".join(f"{C.esc(NOMS_VARIANTE.get(k, k))} {_g(round(v, 2)).replace('-', '−')}" for k, v in x.items())
    return _g(round(x, 2)).replace("-", "−")


def _pct(t: Optional[float]) -> str:
    return f"{C.pc(C.pct(t, 1))}{C.NBSP}%" if t is not None else "—"


def _niv(v: Dict) -> str:
    """La couleur d'une vérification : celle de l'ÉTAT que le classeur lui donne — rouge « PAS OK », orange « LIMITE »
    ou « A VERIFIER » ; « OK » prend la couleur de son taux."""
    if v["etat"] != MO.OK:
        return NIVEAUX_ETAT[v["etat"]]
    return C.niveau(v["taux"]) if v["taux"] is not None else "p"


def _niv_res(r: Dict) -> str:
    """La couleur d'une fondation ; « x » (calcul impossible) sans résultat (``_calculer``)."""
    if "statut" not in r:
        return "x"
    if r["statut"] != MO.OK:
        return NIVEAUX_ETAT[r["statut"]]
    return C.niveau(r["taux_max"])


# ------------------------------------------------------------------ le cadre Données : les six rubriques
def _num(f: Dict, chemin: str, unite: str = "", entier: bool = False) -> str:
    return C.num(chemin.split("/"), EN.lire(f, chemin), unite, entier=entier)


def _texte(f: Dict, chemin: str, indice: str = "") -> str:
    return C.texte(chemin.split("/"), EN.lire(f, chemin), indice)


def _diametre(f: Dict, chemin: str) -> str:
    return C.choix(chemin.split("/"), EN.lire(f, chemin), OPTIONS_DIAMETRE)


def _lit(f: Dict, base: str, nom: str, aide: str = "") -> str:
    """Un groupe de barres « n Ø d » sur une ligne : le nombre (entier) et le diamètre (menu)."""
    return C.ligne2((nom, _num(f, base + "/n", "", True), aide), ("Ø", _diametre(f, base + "/d"), ""))


def _cadres(f: Dict, base: str, nom: str, aide: str = "") -> str:
    """Des étriers : les brins et le diamètre sur une ligne, le pas sur la suivante."""
    return (C.ligne2((nom, _num(f, base + "/brins", "", True), aide or "Nombre de brins verticaux de l'étrier (2 brins par cadre)."),
                     ("Ø", _diametre(f, base + "/d"), ""))
            + C.ligne("pas", _num(f, base + "/pas", "mm"), "s"))


def _titre(texte: str) -> str:
    return f'<div class="fg-st">{C.esc(texte)}</div>'


def _rubrique_fondation(f: Dict) -> str:
    """1 Fondation : le schéma, le côté b (semelles ou paroi de pieux sécants), le chantier, la grue ; et « reprendre
    un classeur » : toutes les valeurs d'un des quatre classeurs validés, pour comparer."""
    s = C.ligne("Schéma", C.choix(["type"], f["type"], [(t, EN.LIBELLES_TYPE[t]) for t in EN.TYPES]), "",
                "Les trois schémas des classeurs du bureau. Changer de schéma repart des valeurs de son classeur ; le nom, le chantier, "
                "la grue et les matériaux sont gardés.", full=True)
    if f["type"] == S8:
        s += C.ligne("Côté b", C.segments(["cote_b"], f["cote_b"], SEGMENTS_COTE_B), "",
                     "Du côté b, les poutres support reposent sur deux semelles de deux pieux (8 pieux) ou directement sur une paroi de "
                     "pieux sécants (4 pieux et la paroi). Le calcul des poutres est le même : seule la distance b compte.", full=True)
    s += C.ligne("Chantier", _texte(f, "projet", "nom du chantier"), "", "", full=True)
    s += C.ligne("Grue", _texte(f, "grue", "type de grue"), "", "", full=True)
    if f["type"] == S8:
        s += C.ligne2(("Flèche", _texte(f, "fleche"), ""), ("H crochet", _texte(f, "hauteur_crochet"), "Hauteur sous crochet."))
        s += C.ligne2(("Niveau", _texte(f, "niveau_beton"), "Niveau du béton de la fondation."),
                      ("Châssis", _texte(f, "dimensions_chassis"), "Les dimensions du châssis, telles que la fiche de la grue les donne (texte)."))
    s += C.ligne("Reprendre", C.choix(["exemple"], "", [("", "— un classeur validé —")] + [(k, EN.LIBELLES_EXEMPLE[k]) for k in EN.EXEMPLES]), "",
                 "Reprend TOUTES les valeurs d'un des quatre classeurs validés par le bureau (le nom de la fondation est gardé) : pour "
                 "comparer le calcul au classeur, ligne par ligne.", full=True)
    return s


def _rubrique_materiaux(f: Dict, r: Dict) -> str:
    m = r["materiaux"]
    s = C.ligne2(("Béton", C.choix(["beton"], f["beton"], [(b, b) for b in D.BETONS]), "La classe du béton fixe R'wk, donc σ'b = R'wk / 2,7 et les "
                  "seuils de cisaillement (base de données du classeur)."),
                 ("Acier", C.choix(["acier"], f["acier"], [(a, a) for a in D.ACIERS]), "La nuance fixe σ_adm = f_y / 1,5 et le coefficient μ."))
    if f["type"] == S8:
        s += C.ligne("enrobage", _num(f, "enrobage", "mm"), "c", "Enrobage des armatures : il entre dans la hauteur utile d (h − c − Ø étrier − Ø/2).")
    s += C.aide(f"R'<sub>wk</sub> = {_g(m['Rwk'])} · σ'<sub>b</sub> = {C.fr(m['sigma_b'], 2)} · σ<sub>adm</sub> = {C.fr(m['sigma_adm'], 2)} N/mm² · "
                f"μ = {C.fr(m['mu'], 4)}")
    return s


def _rubrique_geometrie(f: Dict) -> str:
    t = f["type"]
    s = C.ligne("châssis", _num(f, "chassis", "cm"), "L<sub>c</sub>", "La largeur du châssis de la grue : l'entraxe de ses pieds (carré).")
    if t == S8:
        s += C.ligne2(("a", _num(f, "dist_a", "cm"), "Distance du pied de la grue à l'axe de la semelle, du côté a."),
                      ("b", _num(f, "dist_b", "cm"), "Distance du pied de la grue à l'axe de l'appui du côté b (semelle ou paroi)."))
        s += _titre("Poutre support châssis")
        s += C.ligne2(("b", _num(f, "support/b", "cm"), "Largeur."), ("h", _num(f, "support/h", "cm"), "Hauteur."))
        s += _titre("Semelle sur pieux")
        s += C.ligne2(("b", _num(f, "semelle/b", "cm"), "Largeur."), ("h", _num(f, "semelle/h", "cm"), "Hauteur."))
        s += C.ligne("longueur", _num(f, "semelle/L", "cm"), "L<sub>s</sub>")
        s += C.ligne("appui", _num(f, "c_appui", "cm"), "c", "Longueur sur laquelle la poutre support appuie sur la semelle (charge répartie sur c).")
        s += _titre("Pieux")
        s += C.ligne2(("Ø", _num(f, "pieux/D", "cm"), "Diamètre des pieux."), ("entraxe", _num(f, "pieux/entraxe", "cm"), "Entredistance des deux pieux d'une semelle."))
        s += C.ligne("capacité", _num(f, "pieux/capacite", "T"), "", "Capacité portante d'un pieu, en tonnes (à l'ELS), donnée par l'étude de sol.")
    elif t == C4:
        s += _titre("Poutre")
        s += C.ligne2(("b", _num(f, "poutre/b", "cm"), "Largeur."), ("h", _num(f, "poutre/h", "cm"), "Hauteur."))
        s += _titre("Pieux")
        s += C.ligne2(("Ø", _num(f, "pieux/D", "cm"), "Diamètre des pieux."), ("capacité", _num(f, "pieux/capacite", "kN"), "Capacité portante d'un pieu (kN)."))
    else:
        s += _titre("Poutre secondaire")
        s += C.ligne2(("b", _num(f, "secondaire/b", "cm"), "Largeur."), ("h", _num(f, "secondaire/h", "cm"), "Hauteur."))
        s += _titre("Poutre primaire (à 45°, sur 2 pieux)")
        s += C.ligne2(("b", _num(f, "primaire/b", "cm"), "Largeur."), ("h", _num(f, "primaire/h", "cm"), "Hauteur."))
        s += C.ligne("longueur", _num(f, "primaire/L", "cm"), "L<sub>p</sub>")
        s += _titre("Pieux")
        s += C.ligne2(("Ø", _num(f, "pieux/D", "cm"), "Diamètre des pieux."), ("entraxe", _num(f, "pieux/entraxe", "cm"), "Entredistance des deux pieux d'une poutre primaire."))
    return s


AIDE_TOLERANCE = ("Tolérance d'exécution : le pieu (ou le châssis) peut être décalé de e. La poutre est calculée sur deux appuis dans "
                  "chaque position décalée, et l'enveloppe est retenue.")


def _rubrique_tolerances(f: Dict) -> str:
    t = f["type"]
    if t == S8:
        return (C.ligne("poutre support", _num(f, "e_support", "cm"), "e", AIDE_TOLERANCE)
                + C.ligne("semelle", _num(f, "e_semelle", "cm"), "e", AIDE_TOLERANCE))
    if t == C4:
        return C.ligne("pieux", _num(f, "e", "cm"), "e", AIDE_TOLERANCE)
    return (C.ligne("poutre secondaire", _num(f, "e_secondaire", "cm"), "e", AIDE_TOLERANCE)
            + C.ligne("poutre primaire", _num(f, "e_primaire", "cm"), "e", AIDE_TOLERANCE))


def _cas(f: Dict) -> str:
    """Le tableau des cas de la grue (8 pieux sur semelles) : un cas par carte — son nom, en service ou hors service,
    la charge verticale de chaque pied (kN)."""
    cas = f["charges"]["cas"]
    out = ""
    for i, c in enumerate(cas):
        base = ["charges", "cas", i]
        pieds = "".join(f'<label><span>{p}</span></label>{C.num(base + [p], c[p], "kN")}' for p in EN.PIEDS)
        # (retirer : une icône sur la ligne du nom — le chemin finit par « - », comme etabli_compact.retirer)
        retirer = (f'<button type="button" class="et-ret fg-ret" data-chemin="{C._attr_chemin(base + ["-"])}" data-valeur="1" title="Retirer ce cas" '
                   f'aria-label="Retirer ce cas">{C.icon("trash-2")}</button>') if len(cas) > 1 else ""
        out += (f'<div class="fg-cas" data-cas="{i}"><div class="fg-cas-h">{C.texte(base + ["nom"], c["nom"], "nom du cas")}'
                f'{C.segments(base + ["etat"], c["etat"], SEGMENTS_ETAT_CAS)}{retirer}</div><div class="fg-cas-v">{pieds}</div></div>')
    if len(cas) < EN.N_CAS_MAX:
        out += E.plus(["charges", "cas", "+"], "1", "Cas de la grue")
    return out


def _rubrique_charges(f: Dict) -> str:
    ch = f["charges"]
    s = ""
    if f["type"] == S8:
        s += C.aide("Réactions de la grue, par pied (A, B, C, D en tournant), en kN — telles que la fiche de la grue les donne, cas par cas. "
                    "Chaque cas est essayé dans les huit orientations de la grue.")
        s += _cas(f)
    else:
        s += C.ligne("par pied", _num(f, "charges/P", "kN"), "P", "Réaction verticale maximale d'un pied de la grue.")
    s += _titre("Efforts horizontaux et moment")
    s += C.ligne2(("H<sub>s</sub>", _num(f, "charges/H_s", "kN"), "Charge horizontale en service."),
                  ("H<sub>hs</sub>", _num(f, "charges/H_hs", "kN"), "Charge horizontale hors service."))
    s += C.ligne("moment", _num(f, "charges/M_s", "kN·m"), "M<sub>s</sub>", "Moment en service (torsion du châssis), repris en couple par les pieds.")
    return s


# où la part de V entre, schéma par schéma (audit FGE-06 : une seule phrase disait « les étriers de cette zone », faux en
# VAR4 — C63 seul, les pas C66 et C70 sur 100 % de V, écart E6 — et inexact en BASE, où elle vaut pour les deux zones)
AIDES_PART_V = {
    S8: "Part de l'effort tranchant comptée dans τ et dans le pas des étriers des deux zones (extrémités et partie centrale) ; "
        "le classeur la saisit en %.",
    C4: "Part de l'effort tranchant comptée dans τ seulement : le pas des étriers (appui, travée) est calculé sur 100 % de V "
        "(écart E6). Le classeur la saisit en %.",
    D8: "Part de l'effort tranchant comptée dans τ et dans le pas des étriers de la poutre secondaire ; le classeur la saisit en %.",
}


def _section_armatures(f: Dict, base: str, deux: bool, zones: Sequence[Tuple[str, str]], part_v: bool) -> str:
    """Les armatures d'une poutre ou d'une semelle : inférieures, supérieures (deux groupes de barres dans le classeur
    BASE), puis ses zones d'étriers."""
    s = ""
    for cle, nom in (("inf", "inf."), ("sup", "sup.")):
        if deux:
            s += _lit(f, f"{base}/{cle}/0", nom, "Premier groupe de barres.") + _lit(f, f"{base}/{cle}/1", "+", "Second groupe de barres (0 : aucun).")
        else:
            s += _lit(f, f"{base}/{cle}", nom)
    for cle, nom in zones:
        s += _cadres(f, f"{base}/{cle}", nom)
    if part_v:
        s += C.ligne("part de V", _num(f, f"{base}/part_V", "%"), "", AIDES_PART_V[f["type"]])
    return s


def _rubrique_armatures(f: Dict) -> str:
    t = f["type"]
    if t == S8:
        s = (_titre("Poutre support châssis")
             + _section_armatures(f, "support", True, (("etriers_extremites", "étr. extrémités"), ("etriers_centre", "étr. centre")), True)
             + _titre("Semelle sur pieux") + _section_armatures(f, "semelle", True, (("etriers", "étriers"),), False))
    elif t == C4:
        s = _titre("Poutre") + _section_armatures(f, "poutre", False, (("etriers_appui", "étr. appui"), ("etriers_travee", "étr. travée")), True)
    else:
        s = (_titre("Poutre secondaire") + _section_armatures(f, "secondaire", False, (("etriers", "étriers"),), True)
             + _titre("Poutre primaire") + _section_armatures(f, "primaire", False, (("etriers", "étriers"),), False))
    s += _titre("Renfort au droit du pieu")
    s += C.ligne2(("brins", _num(f, "renfort/brins", "", True), "Brins verticaux des étriers de renfort posés au droit de chaque pieu."),
                  ("Ø", _diametre(f, "renfort/d"), ""))
    if t == S8:
        s += C.ligne("brins de base", _num(f, "renfort/brins_base", "", True), "", "Brins des étriers courants de la semelle qui passent au droit du pieu "
                     "et que le classeur compte avec le renfort.")
    s += _titre("Perfos (effort horizontal)")
    s += _lit(f, "perfos", "par pied", "Barres de couture qui reprennent l'effort horizontal sous chaque pied de la grue.")
    return s


def _resume_charges(f: Dict) -> str:
    ch = f["charges"]
    if f["type"] == S8:
        p = max(c[k] for c in ch["cas"] for k in EN.PIEDS)
        return f"{len(ch['cas'])} cas · P max {_g(p)} kN"
    return f"P {_g(ch['P'])} kN · H {_g(max(ch['H_s'], ch['H_hs']))} kN"


def _resume_geometrie(f: Dict) -> str:
    t = f["type"]
    if t == S8:
        return f"châssis {_g(f['chassis'])} · a {_g(f['dist_a'])} · b {_g(f['dist_b'])} cm"
    if t == C4:
        return f"châssis {_g(f['chassis'])} · poutre {_g(f['poutre']['b'])} × {_g(f['poutre']['h'])} cm"
    return f"châssis {_g(f['chassis'])} · entraxe {_g(f['pieux']['entraxe'])} cm"


def _resume_tolerances(f: Dict) -> str:
    t = f["type"]
    es = (f["e_support"], f["e_semelle"]) if t == S8 else (f["e"],) if t == C4 else (f["e_secondaire"], f["e_primaire"])
    return "e = " + " et ".join(_g(e) for e in es) + " cm"


AIDES_CONCEPTION = {
    "mise_en_page": "Le format et les échelles des deux feuilles (coffrage, armatures) que RBAR dessine. « Selon le châssis » : la "
                    "ligne de la table du bureau pour ce châssis, sinon celle du châssis immédiatement plus grand.",
    "retour": "Longueur fixe : le retour hors tout des barres inférieures et supérieures aux abouts (0 : barres droites). "
              "Arrêté sous la face opposée : le retour monte (ou descend) jusqu'à la distance donnée de la face opposée "
              "(h − enrobage − Ø étrier − arrêt). Il doit tenir dans les étriers.",
    "zone": "Longueur de chaque zone d'étriers serrés, aux deux abouts de la poutre support (les étriers des extrémités du "
            "calcul) ; entre les deux, les étriers de la partie centrale.",
    "laterales": "Rangées de barres latérales par face (le classeur prescrit 2Ø12 tous les 30 à 40 cm sans en fixer le nombre).",
    "cage": "La cage de renfort au droit de chaque pieu : des cadres en U deux à deux, le Ø du calcul. Le classeur vérifie des "
            "brins ; le nombre de cadres dessinés vient d'ici (règle de passage à confirmer).",
    "perfos": "Les barres scellées de chaque plaque de répartition (les perfos du calcul : leur nombre et leur Ø), posées en "
              "triangle sous le pied de la grue comme sur le plan de Greenwood.",
    "niveaux": "Niveaux relatifs au ±0,00 du chantier. Vidé : le niveau n'est pas écrit sur le plan.",
    "pose": "Les remarques de pose du plan d'armatures : une ligne par remarque, 8 au plus.",
}


def _rubrique_conception(f: Dict) -> str:
    """7 Options de conception (schéma 8 pieux sur semelles) : ce que le PLAN demande et que le calcul ne fixe pas —
    elles ne changent aucun résultat ; elles partent dans le fichier pour RBAR (``beton/fondation_grue/ouvrage.py``).
    Valeurs de Greenwood par défaut (``beton/fondation_grue/conception.py``)."""
    c = f["conception"]
    L = C.ligne
    b = "conception/"

    def n(chemin, unite="mm", entier=False):
        return _num(f, b + chemin, unite, entier)

    def choix(chemin, options):
        return C.choix((b + chemin).split("/"), EN.lire(f, b + chemin), options)

    ligne, pourquoi = CO.mise_en_page(f)
    out = C.aide("Ces options ne changent aucun résultat du calcul : elles décrivent le plan que RBAR dessine. Valeurs de "
                 "Greenwood par défaut.")
    out += _titre("Mise en page des plans")
    out += L("Feuilles", choix("mise_en_page", CO.CHOIX_MISE_EN_PAGE), "", AIDES_CONCEPTION["mise_en_page"], full=True)
    detail = ("RBAR choisit le format et les échelles" if ligne is None else
              f"{ligne[1]} · plan 1/{ligne[2]} · détails 1/{ligne[3]} · familles 1/{ligne[4]} · coupes 1/{ligne[5]} · "
              f"croisements 1/{ligne[6]} · implantation 1/{ligne[7]}")
    out += C.aide(C.esc(f"{pourquoi[:1].upper() + pourquoi[1:]} : {detail}."))
    for piece, titre in (("support", "Poutres support"), ("semelle", "Semelles sur pieux")):
        p = c[piece]
        out += _titre(titre)
        out += L("Retours", choix(f"{piece}/retour", CO.CHOIX_RETOUR), "", AIDES_CONCEPTION["retour"], full=True)
        if p["retour"] == CO.RETOUR_FIXE:
            out += L("retour", n(f"{piece}/retour_mm"), "")
        else:
            out += L("arrêt", n(f"{piece}/arret_mm"), "", "Distance du bout du retour à la face opposée de la poutre.")
        # le retour que le plan recevra (le moteur le calcule : conception.retour) — ou pourquoi il ne tient pas
        try:
            rt = CO.retour(c, piece, f[piece]["h"] * 10, f["enrobage"],
                           f[piece]["etriers_centre" if piece == "support" else "etriers"]["d"])
            if p["retour"] != CO.RETOUR_FIXE:
                out += C.aide(C.esc(f"Retour obtenu : {_g(rt / 10)} cm hors tout (h − enrobage − Ø étrier − arrêt)."))
            elif rt <= 0:
                out += C.aide("Retour nul : barres droites.")
        except ValueError as err:
            out += C.message(C.esc(str(err)), grave=True)
        out += L("retour latérales", n(f"{piece}/retour_lat_mm"), "")
        if piece == "support":
            out += L("zone serrée", n("support/zone_serree_mm"), "", AIDES_CONCEPTION["zone"])
        out += L("latérales / face", n(f"{piece}/laterales", "", True), "", AIDES_CONCEPTION["laterales"])
        out += C.case((b + f"{piece}/recouvrement_lat").split("/"), p["recouvrement_lat"], "Latérales : recouvrement au milieu")
        out += L("Coupes", choix(f"{piece}/coupes", CO.COUPES_SUPPORT if piece == "support" else CO.COUPES_SEMELLE), "", full=True)
        if piece == "semelle":
            out += _titre("Cages de renfort au droit des pieux")
            out += C.aide(C.esc(AIDES_CONCEPTION["cage"]))
            out += L("longueur", n("semelle/cage_long_mm"), "") + L("largeur", n("semelle/cage_larg_mm"), "")
            out += L("cadres en long", n("semelle/cage_cadres_long", "", True), "")
            out += L("cadres en travers", n("semelle/cage_cadres_travers", "", True), "")
            out += L("jambe des cadres", n("semelle/cage_jambe_mm"), "")
    out += _titre("Barres scellées (perfos)")
    out += C.aide(C.esc(AIDES_CONCEPTION["perfos"]))
    out += L("longueur", n("perfos/longueur_mm"), "") + L("dont scellée", n("perfos/scelle_mm"), "")
    out += L("remarque", C.texte_long((b + "perfos/remarque").split("/"), EN.lire(f, b + "perfos/remarque")), "", full=True)
    out += _titre("Niveaux")
    out += C.aide(C.esc(AIDES_CONCEPTION["niveaux"]))
    for cle, nom in (("dessus_m", "dessus des poutres"), ("recepage_m", "recépage des pieux")):
        out += L(nom, C.num((b + "niveaux/" + cle).split("/"), c["niveaux"][cle], "m", dec=2, auto="non écrit"), "")
    out += _titre("Textes du plan")
    for cle, nom in (("plan", "titre du plan"), ("support", "poutres support"), ("semelle", "semelles"), ("chassis", "châssis")):
        out += L(nom, _texte(f, b + "textes/" + cle), "", full=True)
    # (« remarques », comme les autres libellés du groupe : « Remarques de pose » était coupé hors du PC — harnais
    #  « formats », 12/11/2026 ; l'aide dit la phrase entière)
    out += L("remarques", C.zone_texte((b + "textes/pose").split("/"), c["textes"]["pose"], 4), "", AIDES_CONCEPTION["pose"],
             full=True)
    return out


def _resume_conception(f: Dict) -> str:
    """Le résumé de la rubrique 7 : la mise en page, et si les options sont celles de Greenwood."""
    ligne, _ = CO.mise_en_page(f)
    mp = "RBAR choisit" if ligne is None else f"{ligne[1]} · 1/{ligne[2]}"
    return f"{mp} · " + ("valeurs de Greenwood" if f["conception"] == CO.defauts() else "modifiées")


def formulaire(etat: Dict, r: Optional[Dict] = None) -> str:
    """Les rubriques de la fondation ouverte : six pour le calcul, et — 8 pieux sur semelles — la septième, les options
    de conception du plan (secondaire). ``r`` : son calcul (``MO.verifier``), refait s'il manque."""
    f = _fondation(etat)
    r = r or MO.verifier(f)
    n_arm = sum(1 for a in r["armatures"] if a.get("saisie"))
    out = (C.section(1, "Fondation", C.esc(EN.COURTS_TYPE[f["type"]]), _rubrique_fondation(f), True, "fo")
           + C.section(2, "Matériaux", f"{C.esc(f['beton'])} · {C.esc(f['acier'])}", _rubrique_materiaux(f, r), False, "ma")
           + C.section(3, "Géométrie", _resume_geometrie(f), _rubrique_geometrie(f), True, "ge")
           + C.section(4, "Tolérances d'exécution", _resume_tolerances(f), _rubrique_tolerances(f), False, "to")
           + C.section(5, "Charges de la grue", _resume_charges(f), _rubrique_charges(f), False, "ch")
           + C.section(6, "Armatures choisies", f"{n_arm} postes", _rubrique_armatures(f), False, "ar"))
    if f["type"] == S8:
        out += C.section(7, "Options de conception", C.esc(_resume_conception(f)), _rubrique_conception(f), False, "oc",
                         secondaire=True)
    return out


def _dims(f: Dict) -> str:
    """« · 8 pieux · semelles » : le schéma d'une fondation dans la liste de la note (HTML)."""
    return f"· {C.esc(EN.COURTS_TYPE.get(f.get('type'), ''))}"


def arbre(etat: Dict, r: Optional[Dict] = None) -> str:
    """La colonne de gauche COMPACTE : la ligne de la fondation ouverte (son nom, la liste, copier, supprimer), puis
    ses rubriques."""
    elements = [(f.get("nom") or f"Fondation {i + 1}", _dims(f), False) for i, f in enumerate(etat["fondations"])]
    return E.arbre(GENRE, elements, etat["actif"], formulaire(etat, r), "fondation", compact=True)


# ------------------------------------------------------------------ le résultat
def _court(v: Dict) -> str:
    """Le nom court d'une vérification : la fin de sa clé (« support.inf » → « Armatures inférieures »)."""
    return COURTS.get(v["cle"].rsplit(".", 1)[-1], v["nom"])


_CADRES = re.compile(r"^(\d+) brins Ø(\d+) – (\d+(?:[.,]\d+)?) mm$")
_RENFORT = re.compile(r"^(\d+) brins Ø(\d+) \+ (\d+) brins Ø\d+ de base$")


def _piece(v: Dict) -> str:
    """La pièce d'une vérification, en court pour la 1ʳᵉ ligne d'un résultat (HTML) : « 6 brins Ø12 – 100 mm » →
    « 6 br. Ø12/100 » ; l'écriture entière reste dans la fenêtre de calcul."""
    p = v["piece"]
    m = _CADRES.match(p)
    if m:
        return f"{m.group(1)}{C.NBSP}br. Ø{m.group(2)}/{m.group(3)}"
    m = _RENFORT.match(p)
    if m:
        return f"{m.group(1)} + {m.group(3)}{C.NBSP}br. Ø{m.group(2)}"
    return C.esc(p.replace("brins horizontaux des étriers", "brins horizontaux"))


def _libelles(v: Dict) -> Tuple[str, str]:
    """Ce qu'une vérification compare : (la grandeur calculée, la grandeur disponible)."""
    fin = v["cle"].rsplit(".", 1)[-1]
    if fin.startswith("etriers") and v["unite"] == "mm":
        return COMPARE_ETRIERS
    return COMPARE.get(fin, COMPARE_DEFAUT)


def _cote(v: Dict, cote: str, x: Optional[float] = None) -> str:
    """Un côté d'une comparaison (« valeur » ou « limite » ; ``x`` : la valeur écrite à sa place — la sollicitation
    majorée du pieu). Le côté que le moteur NOMME saisi (``v["saisie"]`` : le pas choisi des étriers, la capacité d'un
    pieu, la hauteur utile d — déduite exactement des saisies) s'écrit tel que saisi, au moins à la précision de son
    unité (``C.saisie``) ; l'autre côté, calculé, avec les décimales qui l'en départagent (``C.ecart`` : jamais
    « pas 150,2 ≤ pas max 150 mm ») ; sans saisie nommée, chacun à la précision de son unité (lot DH, étape 4, K5.3c)."""
    u, x = v["unite"], v[cote] if x is None else x
    nd, saisi = DECIMALES.get(u, 2), v.get("saisie")
    if saisi == cote:
        return C.saisie(x, nd, 3)
    if saisi in ("valeur", "limite") and v.get(saisi) is not None:
        return C.ecart(x, v[saisi], nd, nd)
    # (lot DH, étape 4, Traitement — constat de relecture « calcul » 2 ; la règle « jamais a < a ») sans saisie
    # nommée, les DEUX côtés sont calculés : à la précision de leur unité, ou plus quand elle les écrirait égaux sous une
    # relation stricte (« néc. 203 > posé 203 mm² » pour 203,4 > 203,2 : « 203,4 > 203,2 ») — les mêmes décimales des deux
    # côtés, l'ordre écrit est celui des valeurs
    if x is None:
        return _n(x, u)
    autre = v["limite"] if cote == "valeur" else v["valeur"]
    d = decimales_relation(x, autre, nd)
    return _n(x, u) if d == nd else C.fr(x, d).replace("-", "−")


def decimales_relation(a: Optional[float], b: Optional[float], nd: int) -> int:
    """Les décimales communes (``nd`` au moins) auxquelles deux valeurs CALCULÉES différentes ne s'écrivent pas égales
    (« 203,4 > 203,2 », jamais « 203 > 203 ») : écrites aux mêmes décimales, leur ordre écrit est celui des valeurs, et
    une relation stricte se lit. ``nd`` quand elles sont égales, l'une absente, ou quand aucune décimale ne les sépare (l'écart est
    celui de l'arithmétique : « 203 ≤ 203 », jamais « 203,000000 ≤ 203,000000 »)."""
    if a is None or b is None or a == b:
        return nd
    return next((d for d in range(nd, C.ECART_DECIMALES_MAX + 1) if C.fr(a, d) != C.fr(b, d)), nd)


def cellule(c: Dict) -> str:
    """La CELLULE du classeur d'un contrôle de géométrie, telle que l'écran ET la note l'écrivent (une source) : « — »
    quand le contrôle n'en a pas (un contrôle du site, hors classeur : « lit inférieur ≤ largeur entre les étriers »).
    Avant, l'écran écrivait « None » (le None de Python) et la note une case vide (lot DH, étape 4, Traitement —
    constat de relecture « écritures » 3)."""
    return str(c.get("cellule") or "").strip() or "—"


def _cote_u(v: Dict, cote: str) -> str:
    """Un côté d'une comparaison suivi de son unité (insécable) : la case « Valeur » ou « Limite » d'une fenêtre."""
    if v[cote] is None:
        return "—"
    u = v["unite"]
    return _cote(v, cote) + (f"{C.NBSP}{u}" if u else "")


def _comparaison(v: Dict, etat: bool = True) -> str:
    """« néc. 2 458 ≤ posé 2 513 mm² » ; ``etat`` : suivi de l'état que le classeur donne quand ce n'est pas « OK »."""
    if v["valeur"] is None or v["limite"] is None:
        return C.esc(v.get("texte") or "—")
    a, b = _libelles(v)
    u = v["unite"]
    lim = _cote_u(v, "limite")
    maj = v.get("majoration")
    if maj:
        # (le pieu de la fiche BASE : l'état vient de la sollicitation MAJORÉE — « 63,8 × 1,05 = 67,0 > 66,0 T »)
        signe = "&lt;" if maj["valeur"] < v["limite"] else "≥"
        # (la sollicitation majorée et la limite, toutes deux calculées : écrites aux décimales qui les départagent)
        d = decimales_relation(maj["valeur"], v["limite"], DECIMALES.get(u, 2)) if not v.get("saisie") else None
        maj_txt = _cote(v, 'valeur', maj['valeur']) if d is None else C.fr(maj["valeur"], d).replace("-", "−")
        lim = lim if d is None or d == DECIMALES.get(u, 2) else f"{C.fr(v['limite'], d)}{C.NBSP}{u}".replace("-", "−")
        s = (f"{a} {_n(v['valeur'], u)} × {C.fr(maj['facteur'], 2)} = {maj_txt} {signe} "
             f"{b} {lim}")
    else:
        signe = "≤" if v["valeur"] <= v["limite"] else "&gt;"
        s = f"{a} {_cote(v, 'valeur')} {signe} {b} {lim}"
    if etat and v["etat_classeur"] != K.OK:
        s += f' · <b class="fg-mot {_niv(v)}">{C.esc(v["etat_classeur"])}</b>'
    return s


def _nom_bloc(b: Dict) -> str:
    return COURTS_BLOC.get(b["cle"], b["nom"])


VERIFICATION, ZONE, GEOMETRIE, NON_VERIFIE = "verification", "zone", "geometrie", "non_verifie"      # (la sorte d'un point à regarder)


def _points_a_regarder(r: Dict) -> List[Tuple[str, str, bool, str]]:
    """Ce qui n'est pas « OK » dans le classeur, point par point : (le texte, sa sorte, « PAS OK » — la raison d'un « Non
    conforme » —, la clé de la fenêtre de calcul qui le montre, « » sans fenêtre). Les vérifications LIMITE, A VERIFIER ou
    PAS OK, le cisaillement en zone 3 ou au-delà (« cisaillement en zone 3 : poutre support, semelle sur pieux ») ; puis
    les contrôles de géométrie non respectés (leur fenêtre : ``_cle_controles``) et ce que rien ne vérifie (la paroi de
    pieux sécants)."""
    out = [(f"{_court(v).lower()} ({_nom_bloc(next(b for b in r['blocs'] if b['cle'] == v['bloc'])).lower()}) : {v['etat_classeur']}",
            VERIFICATION, v["etat"] == MO.NOK, v["cle"]) for v in r["verifications"] if v["etat"] != MO.OK]
    zones = {}
    for b in r["blocs"]:
        for i in b["informations"]:
            if i["etat"] in (MO.WARN, MO.NOK) and i.get("zone"):
                zones.setdefault(i["zone"].lower(), []).append(_nom_bloc(b).lower())
    return (out + [(f"cisaillement en {z} : {', '.join(noms)}", ZONE, False, "") for z, noms in zones.items()]
            + [(f"contrôle de géométrie non respecté : {c['texte']}", GEOMETRIE, False, _cle_controles(r)) for c in r["controles"] if not c["ok"]]
            + [(t, NON_VERIFIE, False, "") for t in r.get("non_verifies", [])])


def _cle_controles(r: Dict) -> str:
    """La clé de la fenêtre « contrôles de géométrie » (``_volets`` : elle suit celles des blocs)."""
    return f"s{len(r['blocs'])}"


def _a_regarder(r: Dict) -> List[str]:
    """Les points à regarder, en texte (``_points_a_regarder``) : ce que disent la conclusion de la note et le contrôle
    avant export (audit du 28/11/2026, FGE-02 et FG-02) ; l'écran les dit sous le verdict (``_avis_a_regarder``)."""
    return [p[0] for p in _points_a_regarder(r)]


def _tete_du_verdict(r: Dict, v: Dict) -> Dict:
    """La vérification que le verdict nomme : celle qui gouverne (le taux le plus fort) ; mais quand la fondation est
    « Non conforme » sans qu'elle soit « PAS OK », la vérification PAS OK au plus fort taux — un verdict rouge ne nomme
    pas une ligne « OK » (audit FGE-07). Le taux de la pastille reste le plus fort."""
    if r["statut"] != MO.NOK or v["etat"] == MO.NOK:
        return v
    nok = [x for x in r["verifications"] if x["etat"] == MO.NOK]
    return max(nok, key=lambda x: x["taux"] or 0) if nok else v


def etat_publie(v: Dict) -> Tuple[str, Optional[str], Optional[str]]:
    """(l'état PUBLIÉ d'une vérification, l'état que le CLASSEUR lui donne quand ce n'est pas le même — None sinon —, la
    cellule de l'état du classeur). La flexion de la poutre support suit le moment maximal exact (décision du bureau du
    16/12/2026, ``beton/fondation_grue/classeur.py``) : son état peut être plus sévère que celui du classeur, qui lit le
    moment sur ses tableaux ; partout ailleurs, l'état publié EST celui du classeur. Écran et note (source unique)."""
    cl = v.get("classeur") or {}
    autre = cl["etat"] if cl and cl["etat"] != v["etat_classeur"] else None
    return v["etat_classeur"], autre, v.get("cellule_etat") or cl.get("cellule")


def texte_etat(v: Dict) -> str:
    """« état du classeur : OK » ; « état : LIMITE (le classeur dirait OK) » quand l'état publié n'est pas celui du
    classeur (une espace insécable devant « : », pour que la fin de ligne ne l'en sépare pas)."""
    etat, autre, _ = etat_publie(v)
    return f"état du classeur : {etat}" if autre is None else f"état{C.NBSP}: {etat} (le classeur dirait {autre})"


def corrige_e8(r: Dict) -> bool:
    """Un écart E8 de la poutre support est relevé : son moment maximal, que le classeur lit sur ses tableaux, est
    publié exact (décision du bureau du 16/12/2026) — l'écart est corrigé, les autres ne le sont pas."""
    return any(e["code"] == "E8" and e["bloc"] == "support" for e in r["ecarts"])


def texte_ecarts(r: Dict) -> str:
    """La phrase qui ouvre les écarts (fenêtre de l'écran et note) : ce que le module corrige — le moment maximal, publié
    exact — et ce qu'il ne corrige pas ; ce que « classeur » et « redémontré » veulent dire. Des espaces insécables
    tiennent « Classeur » et « redémontré » dans leurs guillemets, « : » et « ; » à leur mot (la note coupe ses lignes aux
    espaces ordinaires)."""
    if r["fondation"]["type"] != S8:              # (les variantes 4 et 8 pieux : aucun moment n'y est lu sur un tableau)
        return ("Le calcul est celui du classeur : aucun de ces écarts n'est corrigé. « Classeur » est la valeur de la fiche ; "
                "« redémontré », celle que donne la même vérification refaite à partir de la statique (la poutre sur deux appuis).")
    nb = C.NBSP
    return ("Le calcul est celui du classeur, sauf le moment maximal, publié exact (le classeur le lit sur ses "
            f"tableaux){nb}: les autres écarts ne sont pas corrigés. «{nb}Classeur{nb}» est la valeur que donne la règle du "
            f"classeur{nb}; «{nb}redémontré{nb}», celle que donne la même vérification refaite à partir de la statique (la "
            "poutre sur deux appuis) — pour le moment maximal, la valeur publiée.")


def _verdict(r: Dict) -> str:
    g = r["gouvernant"]
    if g is None:
        return ""
    v = next(x for x in r["verifications"] if x["cle"] == g["cle"])
    t = _tete_du_verdict(r, v)
    bloc = next(b for b in r["blocs"] if b["cle"] == t["bloc"])
    taux = ""
    if t is not v:
        bv = next(b for b in r["blocs"] if b["cle"] == v["bloc"])
        taux = (f'<br>taux le plus fort : {C.esc(_nom_bloc(bv).lower())} · {C.esc(_court(v).lower())} ({_pct(v["taux"])}), '
                f'{C.esc(texte_etat(v))}')
    # (25/12/2026) le MOT du verdict est dans la tête, à droite du nom ; ce qui reste à regarder, une ligne par point, sous
    # lui (``_avis_a_regarder``) ; ici, la vérification que le verdict nomme et SON taux (``commun.gouverne``)
    return C.gouverne(f'{C.esc(_nom_bloc(bloc))} · {C.esc(_court(t).lower())}', f'{_comparaison(t, etat=False)}<br>{C.esc(texte_etat(t))}{taux}',
                      None if t["taux"] is None else C.pct(t["taux"]), _niv(t), t["cle"])


def _avis_a_regarder(r: Dict) -> str:
    """Ce qui reste à regarder, sous le verdict, UNE ligne par point (charte d'ergonomie E18 — avant : un paragraphe orange
    de dix lignes à côté du verdict) : les mots de ``_a_regarder``, ceux de la note et du contrôle avant export. Une
    vérification « PAS OK » — la raison d'un « Non conforme » — est en rouge (E20) ; la ligne d'une vérification ouvre son
    calcul. PLUSIEURS contrôles de géométrie non respectés tiennent en une ligne, « Géométrie : 3 contrôles non
    respectés », qui ouvre leur fenêtre : chacun y est nommé avec sa valeur et sa limite, comme dans le bloc « Contrôles de
    géométrie » du tableau ; un seul se dit en entier."""
    points = _points_a_regarder(r)
    n_geo = sum(1 for p in points if p[1] == GEOMETRIE)
    out, dit = "", False
    for texte, sorte, grave, cle in points:
        if sorte == GEOMETRIE and n_geo > 1:
            if not dit:
                out += C.avis(f"Géométrie : {n_geo} contrôles non respectés", calcul=cle)
                dit = True
            continue
        out += C.avis(_ecart_html(C.majuscule(texte)), grave=grave, calcul=cle)          # (chaque symbole avec son indice : étape 5, E3)
    return out


def _efforts(r: Dict, b: Dict) -> str:
    """La ligne d'efforts d'un bloc : la pièce, et les sollicitations que sa vérification retient (« dimensionnant » : le
    moment maximal exact pour la poutre support, décision du bureau du 16/12/2026 ; ailleurs, celles du classeur)."""
    s = C.esc(b["piece"])
    el = next((e for e in r["elements"] if e["cle"] == b["cle"]), None)
    if el is None:
        return s
    d = el["dimensionnant"]
    for sym, cle, unite in (("M<sub>max</sub>", "M_max", "kN·m"), ("M<sub>min</sub>", "M_min", "kN·m"), ("V<sub>max</sub>", "V_max", "kN")):
        if d.get(cle) is not None:
            s += f" · {sym}{C.NBSP}{_nu(d[cle], unite)}"
    return s


def _info_txt(i: Dict) -> str:
    """Une information du classeur (une valeur, une prescription), en HTML."""
    val = f"{C.symb_math(i['nom'])} = {_nu(i['valeur'], i.get('unite', ''))}" if i.get("valeur") is not None else C.symb_math(i["nom"])
    return val + (f" · {C.esc(i['texte'])}" if i.get("texte") else "")


def _cle_info(b: Dict, k: int) -> str:
    return f"{b['cle']}.i{k}"


def _blocs(r: Dict) -> str:
    """Un bloc par partie du classeur ; puis les contrôles de géométrie et les écarts relevés dans le classeur."""
    gov = r["gouvernant"]["cle"] if r["gouvernant"] else None
    out, i = "", 0
    for i, b in enumerate(r["blocs"]):
        rows, pied = "", ""
        for v in b["verifications"]:
            taux = C.pct(v["taux"]) if v["taux"] is not None else None
            rows += C.ligne_verif(_court(v), _comparaison(v), taux, _niv(v), calcul=v["cle"], piece=_piece(v), gov=v["cle"] == gov,
                                  etat_txt=v["etat_classeur"])
        for k, info in enumerate(b["informations"]):
            if "formule" in info:
                rows += C.ligne_verif(info["nom"], _info_txt(info).split(" = ", 1)[-1], None, NIVEAUX_ETAT[info["etat"]],
                                      calcul=_cle_info(b, k), etat_txt=(info.get("zone") or "valeur").capitalize())
            else:
                pied += C.aide(_info_txt(info))
        if b["cle"] == "support" and "tableau_cas" in r:      # les grands tableaux du classeur, résumés
            pied += (f'<button type="button" class="fg-lien" data-calcul="cas" title="Pour chaque position de tolérance : le cas de la grue et '
                     f'l\'orientation qui gouvernent">{C.icon("file-text")}Cas de la grue : ce qui gouverne</button>')
        # l'en-tête d'un bloc dit son MOT, jamais son taux : il se lit sur ses lignes, juste dessous (charte d'ergonomie E26 —
        # avant, « À vérifier · 99,6 % » dans l'en-tête et « 100 % » sur la ligne)
        etat_txt = MOTS_BLOC[b["etat"]]
        out += E.bloc(i, _nom_bloc(b), CLASSES_BLOC[b["etat"]], etat_txt, _efforts(r, b), rows, f'<div class="fg-infos">{pied}</div>' if pied else "",
                      theme=True)
    n = len(r["blocs"])
    if r["controles"]:
        rows = ""
        for c in r["controles"]:
            tete, _, _ = c["texte"].partition(" ≥ ") if " ≥ " in c["texte"] else c["texte"].partition(" ≤ ")
            signe = "≥" if " ≥ " in c["texte"] else "≤"
            cmp_ = f"{_g(c['valeur'])} {signe if c['ok'] else ('&lt;' if signe == '≥' else '&gt;')} {_g(c['limite'])}{C.NBSP}{C.esc(c['unite'])} · {C.esc(c['texte'])}"
            rows += C.ligne_verif(tete[:1].upper() + tete[1:], cmp_, None, "p" if c["ok"] else "r", etat_txt="OK" if c["ok"] else "Non respecté")
        ko = sum(1 for c in r["controles"] if not c["ok"])
        out += E.bloc(n, "Contrôles de géométrie", "nok" if ko else "ok", f"{ko} non respecté{'s' if ko > 1 else ''}" if ko else "Respectés",
                      "les conditions que le classeur vérifie sur les dimensions saisies", rows, theme=True)
        n += 1
    if r["ecarts"]:
        rows = ""
        for e in r["ecarts"]:
            niv = "r" if e["change_verdict"] else NIVEAUX_GRAVITE.get(e["gravite"], "c")
            u = f"{C.NBSP}{C.esc(e.get('unite') or '')}"
            if e.get("classeur") is not None and e.get("redemontre") is not None:
                cmp_ = (f"classeur {_val_ecart(e['classeur'], e.get('saisie') == 'classeur')}{u} · "
                        f"redémontré {_val_ecart(e['redemontre'], e.get('saisie') == 'redemontre')}{u}")
            elif e.get("classeur") is not None:
                cmp_ = f"classeur {_val_ecart(e['classeur'], e.get('saisie') == 'classeur')}{u}"
            else:
                cmp_ = C.esc(EC.LIBELLES_GRAVITE.get(e["gravite"], ""))
            bloc = next((_nom_bloc(b) for b in r["blocs"] if b["cle"] == e["bloc"]), "")
            rows += C.ligne_verif(f"{e['code']} · {bloc}" if bloc else e["code"], f"{_ecart_html(e['titre'])} — {cmp_}", None, niv, calcul="ecarts",
                                  etat_txt="change le verdict" if e["change_verdict"] else EC.LIBELLES_GRAVITE.get(e["gravite"], "écart"))
        out += E.bloc(n, "Écarts relevés dans le classeur", "inc", f"{len(r['ecarts'])} à connaître",
                      "le calcul reproduit le classeur" + (", sauf le moment maximal, publié exact" if r["fondation"]["type"] == S8
                                                           else " tel qu'il est")
                      + " : ces points sont signalés, jamais corrigés en silence", rows, theme=True)
    return out


AIDE_DWG = "Dans AutoCAD : commande RBAROUVRAGE, puis choisir ce fichier."


def _export(r: Dict) -> str:
    """Le pied du résultat : UN bouton « Exporter » (le menu du kit, ``E.exporter``) — une ligne par fichier, avec ce
    qu'il produit ; rien n'a disparu des exports d'avant, tout y est rangé. Une ligne qui ne peut pas partir est éteinte
    et dit pourquoi ; le blocage du fichier RBAR est aussi dit au-dessus du bouton."""
    f = r["fondation"]
    ctl_o = O.controle(r)
    ctl = X.controle(r)
    raison = O.possible(f)
    # (une ligne de texte chacune : le menu tient dans la colonne courte des résultats en tablette portrait — harnais
    #  « exporter », 12/11/2026 ; une raison de blocage, elle, se dit en entier)
    lignes = [E.ligne_export('data-calcul="export"', "file-text", "Contrôle avant export",
                             "Ce qui part, d'où, ce qui manque ou bloque")]
    if raison:
        texte_dwg = raison[:1].upper() + raison[1:] + "."
    elif not ctl_o["pret"]:
        texte_dwg = "Bloqué : " + " ; ".join(ctl_o["bloquants"]) + "."
    else:
        texte_dwg = "Fichier RBAR, puis RBAROUVRAGE dans AutoCAD"
    # les PLANS en PDF : le moteur de RBAR dans le navigateur (js/plans.js) les fait du même fichier que « DWG pour
    # AutoCAD » (data-ouvrage) — UN fichier, une page par feuille (coffrage, puis armatures ; RBAR 0.4.40, « unSeulPdf ») :
    # un geste, un téléchargement (le téléphone ne demande pas d'autoriser plusieurs téléchargements)
    nom_pdf = f"{f.get('nom') or NOM_DEFAUT} - plans"
    lignes.append(E.ligne_export(f'data-plans="tous" data-ouvrage="ouvrage" data-nom="{C.esc(nom_pdf)}"', "file-text", "Plans PDF",
                                 "Coffrage et armatures, dessinés par RBAR" if ctl_o["pret"] else texte_dwg, actif=ctl_o["pret"]))
    lignes.append(E.ligne_export('data-telecharger="ouvrage"', "file-down", "DWG pour AutoCAD", texte_dwg, actif=ctl_o["pret"]))
    lignes.append(E.ligne_export('data-telecharger="dxf"', "download", "Plan de principe (.dxf)",
                                 "Pieux, contours et axes, en cm"))
    lignes.append(E.ligne_export('data-telecharger="tableau"', "download", "Armatures (.csv)",
                                 "Armatures choisies, cellules du classeur"))
    if f["type"] == S8:
        lignes.append(E.ligne_export('data-telecharger="cas"', "download", "Cas de la grue (.csv)",
                                     "Chaque cas de la grue, colonne par colonne"))
    lignes.append(E.ligne_export('data-telecharger="rbar"', "download", "Modèles de poutre pour RBAR (.json)",
                                 "Ancien fichier, pour la palette de RBAR"
                                 if ctl["pret"] else "Bloqué : " + " ; ".join(ctl["bloquants"]) + ".", actif=ctl["pret"]))
    bloque = ""
    if not raison and not ctl_o["pret"]:
        bloque = C.message("<b>Fichier pour RBAR bloqué</b> : " + C.esc(" ; ".join(ctl_o["bloquants"])) + ".", grave=True)
    return f'{bloque}<div class="fg-exp">{E.exporter(lignes)}</div>'


# ------------------------------------------------------------------ les fenêtres de calcul
def _fx(fx: Dict, noms=()) -> str:
    """Une formule du classeur : « symbole = expression = valeurs = résultat », puis la CELLULE dont elle reproduit la
    valeur. Le gabarit et ses termes viennent du moteur ; ``ecriture`` les écrit, comme dans la note PDF (le test relit
    la chaîne imprimée). ``noms`` : les noms TAPÉS des cas de la grue, que le libellé d'une colonne cite (« M_hor,éq — A.a
    (LEVAGE_1.a-B/A) ») : lus tels quels."""
    parts, res = W.morceaux(fx)
    cel = f' <span class="fg-cel" title="Cellule du classeur">{C.esc(fx["cellule"])}</span>' if fx.get("cellule") else ""
    return C.ligne_fx([C.symb_math(parts[0], noms)] + [C.terme_fx(p) for p in parts[1:]], C.esc(res), fin=cel)


def _groupe(titre: str, formules: Sequence[Dict], sous: str = "", noms=()) -> str:
    if not formules:
        return ""
    st = f'<span class="ck-comb">{C.esc(sous)}</span>' if sous else ""
    return f'<div class="ck-g"><div class="ck-t">{C.esc(titre)}{st}</div>{"".join(_fx(f, noms) for f in formules)}</div>'


def _hyps(r: Dict) -> List[str]:
    """Les hypothèses d'une fenêtre, en pastilles : la méthode, les matériaux et les contraintes de la base de données."""
    m = r["materiaux"]
    z = " / ".join(C.fr(x, 2) for x in m["tau_zones"])
    return ["Méthode du classeur : <b>contraintes admissibles</b>",
            f"Béton <b>{C.esc(m['beton'])}</b> · R'<sub>wk</sub> = {_g(m['Rwk'])} · σ'<sub>b</sub> = {C.fr(m['sigma_b'], 2)} N/mm²",
            f"Acier <b>{C.esc(m['acier'])}</b> · σ<sub>adm</sub> = {C.fr(m['sigma_adm'], 2)} N/mm² · μ = {C.fr(m['mu'], 4)}",
            f"Cisaillement : zones 1 / 2 / 3 jusqu'à {z} N/mm²",
            f"Classeur de référence : <b>{C.esc(r['classeur'])}</b>"]


def _ligne_tableau(v: Dict, gov: bool) -> Dict:
    a, b = _libelles(v)
    formule = C.symb_math(W.litteral(v["formules"][0])) if v["formules"] and v["formules"][0]["gabarit"] else ""
    etat, autre, cellule = etat_publie(v)
    return {"nom": C.esc(_court(v)), "sous": f"{C.esc(v['piece'])} · classeur : {C.esc(autre or etat)} ({C.esc(cellule)})",
            "formule": formule, "valeur": f"{a} = {_cote_u(v, 'valeur')}", "limite": f"{b} = {_cote_u(v, 'limite')}",
            "taux": C.pct(v["taux"]) if v["taux"] is not None else None, "niveau": _niv(v), "gov": gov}


def texte_pied(r: Dict) -> str:
    """« Formules, unités et arrondis : ceux des classeurs … . Chaque ligne … » : le pied des fenêtres de calcul de l'écran
    ET de chaque page de la note — une SOURCE UNIQUE (relecture du 17/12/2026 : la note écrivait encore « Chaque formule
    porte, à droite, la cellule de la fiche dont elle reproduit la valeur », devenu faux pour les lignes publiées exactes).
    Le moment maximal de la poutre support et de la semelle est publié EXACT (décision du bureau du 16/12/2026) : ses lignes
    et celles qui en découlent ne reproduisent plus une valeur de la fiche, elles n'en portent plus la cellule ; les
    variantes 4 et 8 pieux ne lisent aucun moment sur un tableau : leur phrase est celle d'avant. Des espaces insécables
    tiennent « : » et « ; » à leur mot (la note coupe ses lignes aux espaces ordinaires)."""
    nb = C.NBSP
    if r["fondation"]["type"] == S8:
        cellules = (f"Chaque ligne qui reproduit une valeur de la fiche porte sa cellule{nb}; le moment maximal, publié exact, et ce "
                    "qui en découle n'en portent pas — l'écart E8 donne la valeur du classeur")
    else:
        cellules = "Chaque ligne porte la cellule de la fiche dont elle reproduit la valeur"
    return f"Formules, unités et arrondis{nb}: ceux des {r['reference']}. {cellules}"


# Les symboles des ÉCARTS tels que le moteur les écrit (``ecarts.SYMBOLES`` : « RA max », « Ω inf », d'un tenant pour la note ; et « RB = »
# d'un appui soulevé) → la notation des formules du même écran (« R_A,max », « Ω_inf ») : la même grandeur s'y lisait de deux façons (lot
# DH, étape 5 ; tests/test_api_web_fondation_grue.py lie les deux listes)
SYMBOLES_ECARTS = ((EC.M_MAX_EQ, "M_max,éq"), (EC.M_MAX, "M_max"), (EC.V_MAX, "V_max"), (EC.RA_MAX, "R_A,max"), (EC.RB_MAX, "R_B,max"),
                   (EC.R_MAX, "R_max"), (EC.OMEGA_INF, "Ω_inf"), (EC.OMEGA_ETRIERS, "Ω_étriers"), ("RB = ", "R_B = "))


def _ecart_html(texte: str) -> str:
    """Le titre ou la phrase d'un écart, posé dans la page : échappé, chaque symbole avec son indice."""
    for brut, sym in SYMBOLES_ECARTS:
        texte = re.sub(rf"(?<!\w){re.escape(brut)}(?!\w)" if brut[-1] != " " else rf"(?<!\w){re.escape(brut)}", sym, texte)
    return C.symb_math(texte)


def _pied_fenetre(r: Dict) -> str:
    return (f'<div class="ck-autres fg-pied">{C.esc(texte_pied(r))}{C.NBSP}; '
            f'les écarts relevés sont dans le bloc « Écarts ».</div>')


def _fenetre_ecarts(r: Dict, nom: str, hyps: List[str]) -> str:
    lignes, detail = [], ""
    for e in r["ecarts"]:
        niv = "r" if e["change_verdict"] else NIVEAUX_GRAVITE.get(e["gravite"], "c")
        bloc = next((b["nom"] for b in r["blocs"] if b["cle"] == e["bloc"]), "")
        u = f"{C.NBSP}{C.esc(e.get('unite') or '')}"
        lignes.append({"nom": f"{C.esc(e['code'])} · {_ecart_html(e['titre'])}", "sous": C.esc(bloc), "formule": C.esc(e.get("cellule") or ""),
                       "valeur": f"{_val_ecart(e['classeur'], e.get('saisie') == 'classeur')}{u}" if e.get("classeur") is not None else "—",
                       "limite": f"{_val_ecart(e['redemontre'], e.get('saisie') == 'redemontre')}{u}" if e.get("redemontre") is not None else "—",
                       "niveau": niv, "etat_txt": "change le verdict" if e["change_verdict"] else EC.LIBELLES_GRAVITE.get(e["gravite"], "écart")})
        detail += f'<div class="ck-g"><div class="ck-t">{C.esc(e["code"])} · {_ecart_html(e["titre"])}</div><div class="fg-msg">{_ecart_html(e["message"])}</div></div>'
    pied = f'<div class="ck-autres fg-pied">{C.esc(texte_ecarts(r))}</div>'
    return C.fenetre_calcul("ecarts", f"{nom} · écarts relevés dans le classeur", f"classeur {C.esc(r['classeur'])} · {len(r['ecarts'])} point(s)", hyps,
                            lignes, detail, pied, colonnes=("Écart", "Cellule", "Classeur", "Redémontré", "Effet"))


def _liste(titre: str, items) -> str:
    return (f'<div class="ck-g"><div class="ck-t">{C.esc(titre)}</div><ul class="fg-li">{"".join(f"<li>{_ecart_html(x)}</li>" for x in items)}</ul></div>'
            if items else "")


def _fenetre_export(r: Dict, nom: str, hyps: List[str]) -> str:
    """La fenêtre « Contrôle avant export ». 8 pieux sur semelles : le fichier « rbar.ouvrage » — chaque valeur qui part
    et d'où elle vient (le calcul et sa cellule, la géométrie, une option de conception), ce qui est à regarder, ce qui
    est absent du fichier, ce qui bloque ; les autres schémas : l'ancien fichier des modèles de poutre."""
    if O.possible(r["fondation"]) is None:
        return _fenetre_ouvrage(r, nom, hyps)
    ctl = X.controle(r)
    mots = {MO.OK: ("p", "OK"), MO.WARN: ("v", "LIMITE"), MO.NOK: ("r", "PAS OK"), MO.INFO: ("c", "prescription")}
    lignes = [{"nom": C.esc(li["element"]), "sous": "", "formule": C.esc(li["poste"]), "valeur": C.esc(li["valeur"]), "limite": C.esc(li["cellules"] or "—"),
               "niveau": mots[li["etat"]][0], "etat_txt": mots[li["etat"]][1]} for li in ctl["lignes"]]
    detail = (_liste("Ce qui bloque l'export", ctl["bloquants"]) + _liste("À regarder avant d'envoyer", ctl["a_regarder"])
              + _liste("Ce que le calcul ne fixe pas (à compléter par le dessinateur)", ctl["manques"])
              + _liste("Ce que RBAR ne reprend pas d'un fichier", X.LIMITES_RBAR) + _liste("Écarts relevés dans le classeur", ctl["ecarts"]))
    etat = "prêt à partir" if ctl["pret"] else "bloqué"
    pied = ('<div class="ck-autres fg-pied">Les valeurs exportées sont celles du calcul : l\'export ne recalcule rien. Le fichier RBAR porte les modèles '
            'de poutre (palette › modèles › « Importer JSON… »), les types de pieux et de massifs, l\'implantation en mm et le tableau des armatures.</div>')
    return C.fenetre_calcul("export", f"{nom} · contrôle avant export", f"vers RBAR (AutoCAD) · {etat}", hyps, lignes, detail, pied,
                            colonnes=("Élément", "Poste", "Valeur exportée", "Cellules de saisie", "État"))


def _fenetre_ouvrage(r: Dict, nom: str, hyps: List[str]) -> str:
    ctl = O.controle(r)
    lignes = [{"nom": C.esc(li["quoi"]), "sous": "", "formule": C.esc(li["source"]), "valeur": C.esc(li["valeur"]), "limite": "",
               "niveau": "p", "etat_txt": "part"} for li in ctl["lignes"]]
    detail = (_liste("Ce qui bloque l'envoi", ctl["bloquants"]) + _liste("À regarder avant d'envoyer", ctl["a_regarder"])
              + _liste("Absent du fichier (RBAR prend son standard, ou ne le dessine pas)", ctl["manques"])
              + _liste("Écarts relevés dans le classeur", X.controle(r)["ecarts"]))
    etat = "prêt à partir" if ctl["pret"] else "bloqué"
    pied = ('<div class="ck-autres fg-pied">Le fichier « rbar.ouvrage » décrit la fondation pour RBAR : pieux, poutres support, '
            'semelles, leurs armatures (celles que la note vérifie), les cages, les barres scellées, les textes et la mise en page. '
            f'RBAR en fait le plan de coffrage, le plan d\'armatures et le bordereau. {AIDE_DWG}</div>')
    return C.fenetre_calcul("export", f"{nom} · contrôle avant export", f"fichier pour RBAR · {etat}", hyps, lignes, detail, pied,
                            colonnes=("Ce qui part", "D'où elle vient", "Valeur", "", "État"))


GRANDEURS_CAS = (("RA", "R_A,max", "kN"), ("RB", "R_B,max", "kN"), ("RB_resp", "R_B respectif", "kN"), ("RB_symm", "R_B symétrique", "kN"),
                 ("V_max", "V_max", "kN"), ("V_central", "V_central", "kN"), ("M_max", "M_max", "kN·m"), ("M_max_eq", "M_max,éq", "kN·m"))


def _colonne(x: Dict) -> str:
    """La colonne du classeur qui donne un maximum (« CAS 1.a-B/A ») ; « — » quand aucune ne le donne (une grandeur
    que le classeur ne calcule que pour les cas symétriques, sans cas symétrique)."""
    return (x.get("libelle") or "—").strip("()")


def _fenetre_cas(r: Dict, nom: str, hyps: List[str]) -> str:
    """Les quatre grands tableaux du classeur (8 pieux sur semelles), résumés : pour chaque position de tolérance, la
    portée et, pour chaque grandeur, son maximum sur les 48 colonnes (6 cas × 8 orientations) et la colonne qui le
    donne. Toutes les colonnes sont dans le fichier « Cas de la grue (.csv) »."""
    lignes, detail = [], ""
    pos = {p["cle"]: p for el in r["elements"] if el["cle"] == "support" for p in el["positions"]}
    for t in r["tableau_cas"]:
        g, mx = t["geometrie"], t["max"]
        p = pos.get(t["sous_cas"], {})
        lignes.append({"nom": f"CAS {C.esc(t['sous_cas'])}", "sous": C.esc(p.get("texte", "")), "formule": f"L = {C.fr(g['L'], 2)}{C.NBSP}m",
                       "valeur": f"M = {_nu(mx['M_max']['valeur'], 'kN·m')}", "limite": f"V = {_nu(mx['V_max']['valeur'], 'kN')}",
                       "niveau": "c", "etat_txt": _colonne(mx["M_max"])})
        corps = "".join(C.ligne_fx([C.symb_math(sym)], _nu(mx[k]["valeur"], u), fin=f' <span class="fg-cel">{C.esc(_colonne(mx[k]))}</span>')
                        for k, sym, u in GRANDEURS_CAS if k in mx)
        detail += (f'<div class="ck-g"><div class="ck-t">CAS {C.esc(t["sous_cas"])}<span class="ck-comb">feuille « {C.esc(t["feuille"])} » · '
                   f'{len(t["colonnes"])} colonnes</span></div>{corps}</div>')
    pied = ('<div class="ck-autres fg-pied">Chaque position de tolérance est calculée pour chaque cas de la grue dans les huit orientations (A/B, B/A, '
            'B/C, C/B, C/D, D/C, D/A, A/D) : le maximum de chaque grandeur et la colonne qui le donne, tels que les tableaux du classeur les '
            'donnent — le moment y est lu tous les 5 cm ; celui que la poutre support vérifie est le maximum exact. Le détail de toutes les '
            'colonnes se télécharge (« Cas de la grue (.csv) ») pour être comparé aux feuilles du classeur.</div>')
    return C.fenetre_calcul("cas", f"{nom} · cas de la grue et positions de tolérance", "poutre support châssis · les grands tableaux du classeur", hyps,
                            lignes, detail, pied, colonnes=("Position", "Portée", "Moment max", "Tranchant max", "Colonne qui gouverne M"))


def _volets(r: Dict, nom: str, noms=()) -> str:
    """Les fenêtres de calcul : une par vérification (son tableau, les sollicitations de sa pièce, ses formules), une
    par valeur calculée (τ), « tout le calcul » de chaque bloc (s<i>), les écarts, le contrôle avant export et, pour
    les 8 pieux sur semelles, les cas de la grue."""
    hyps, pied = _hyps(r), _pied_fenetre(r)
    gov = r["gouvernant"]["cle"] if r["gouvernant"] else None
    out = ""
    for i, b in enumerate(r["blocs"]):
        base = f"{C.esc(b['nom'])} · {C.esc(b['piece'])}"
        soll = _groupe("Sollicitations", b["sollicitations"], b["nom"], noms)
        tout = soll
        for v in b["verifications"]:
            g = _groupe(v["nom"], v["formules"], noms=noms)
            tout += g
            out += C.fenetre_calcul(v["cle"], f"{nom} · {C.esc(_court(v).lower())}", base, hyps, [_ligne_tableau(v, True)], soll + g, pied)
        for k, info in enumerate(b["informations"]):
            if "formule" not in info:
                continue
            g = _groupe(info["nom"], [info["formule"]], noms=noms)
            tout += g
            niv = NIVEAUX_ETAT[info["etat"]]
            ligne = {"nom": C.symb_math(info["nom"]), "sous": C.esc(info.get("texte") or ""), "formule": C.symb_math(W.litteral(info["formule"])),
                     "valeur": _nu(info["valeur"], info.get("unite", "")), "limite": "—", "niveau": niv,
                     "etat_txt": (info.get("zone") or "valeur").capitalize()}
            out += C.fenetre_calcul(_cle_info(b, k), f"{nom} · {C.symb_math(info['nom'])}", base, hyps, [ligne], soll + g, pied)
        lignes = [_ligne_tableau(v, v["cle"] == gov) for v in b["verifications"]]
        out += C.fenetre_calcul(f"s{i}", f"{nom} · {C.esc(b['nom'].lower())}", f"{base} · tout le calcul", hyps, lignes, tout, pied)
    n = len(r["blocs"])
    if r["controles"]:
        lignes = [{"nom": C.esc(c["texte"]), "sous": "", "formule": C.esc(cellule(c)), "valeur": f"{_g(c['valeur'])}{C.NBSP}{C.esc(c['unite'])}",
                   "limite": f"{_g(c['limite'])}{C.NBSP}{C.esc(c['unite'])}", "niveau": "p" if c["ok"] else "r",
                   "etat_txt": "OK" if c["ok"] else "Non respecté"} for c in r["controles"]]
        out += C.fenetre_calcul(f"s{n}", f"{nom} · contrôles de géométrie", "les conditions que le classeur vérifie sur les dimensions", hyps, lignes, "",
                                pied, colonnes=("Condition", "Cellule", "Valeur", "Limite", "État"))
        n += 1
    if r["ecarts"]:
        out += _fenetre_ecarts(r, nom, hyps)
        out += _fenetre_ecarts(r, nom, hyps).replace('id="ck-ecarts"', f'id="ck-s{n}"', 1)
    out += _fenetre_export(r, nom, hyps)
    if "tableau_cas" in r:
        out += _fenetre_cas(r, nom, hyps)
    return out


# ------------------------------------------------------------------ les vues
def _entete(r: Dict, titre: str, legende: str, cle: str) -> str:
    """L'en-tête technique d'une vue : le schéma et les matériaux ; les charges ; les tolérances ; à droite, pour une
    poutre ou une semelle, les sollicitations que le classeur retient."""
    f, m = r["fondation"], r["materiaux"]
    el = next((e for e in r["elements"] if "mv_" + e["cle"] == cle), None)
    bande = None
    if el is not None:
        d = el["dimensionnant"]
        bande = [(s, x, d[k], u) for s, x, k, u in (("M", "max", "M_max", "kN·m"), ("M", "min", "M_min", "kN·m"), ("V", "max", "V_max", "kN"))
                 if d.get(k) is not None]
    pieux = next(p for p in r["pieces"] if p["cle"] == "pieux")
    lignes = [f"{_resume_charges(f)} · {_resume_tolerances(f)}",
              f"{pieux['nombre']} pieux Ø{_g(pieux['D'])} cm" + (f" · entraxe {_g(pieux['entraxe'])} cm" if pieux.get("entraxe") else "")
              if el is None else f"{el['nom']} sur deux appuis · {len(el['positions'])} positions de tolérance"]
    sous = f"{C.esc(EN.COURTS_TYPE[f['type']])} · {C.esc(m['beton'])} · {C.esc(m['acier'])}"
    return E.entete(titre, sous, lignes, bande, legende)


def _vues(r: Dict, ident: str) -> List[Dict]:
    """La vue en plan puis, pour chaque poutre et chaque semelle, son schéma et ses diagrammes M et V."""
    return [{"cle": cle, "titre": titre, "court": court, "svg": _dessin(r, cle, f"{ident}_{cle}", titre), "entete": _entete(r, titre, legende, cle),
             "legende": legende, "echelle": echelle} for cle, titre, court, echelle, legende in SC.liste(r)]


K_MAX_DEBOUT = 1.3             # le corps de la feuille de la tablette debout grandit au plus de 30 % pour tenir la règle des 9 px
ENVELOPPE = "enveloppe de toutes les positions"     # (le début de la dernière ligne de la légende : schemas.diagrammes)


def _replier_enveloppe(sc, largeur: float):
    """(écran) La dernière ligne de la légende des diagrammes — « enveloppe de toutes les positions et de tous les cas de la grue »,
    en gras — repliée quand sa largeur PRUDENTE (``C.largeur_ecran``) passe la marge de droite de la feuille ; la scène, rendue.

    (27/12/2026, réunion de l'étape 5 — le juge des dessins a TROUVÉ : au téléphone, dans la police de secours, cette ligne sortait
    de la feuille de 15 px. Le schéma, partagé avec la note, l'écrit d'une ligne : sa feuille de 660 la tient, celle de 440 non.
    Le repli se fait ici tant que ``beton/fondation_grue/schemas.py`` ne se touche pas ; sa place est dans le schéma.)"""
    i = next((i for i, it in enumerate(sc.items) if it[0] == "texte" and it[3].startswith(ENVELOPPE)), None)
    if i is None:
        return sc
    _, x, y, s, taille, ancre, couleur, gras, angle = sc.items[i]
    lignes = C.replier(s, largeur - SC.MD - x, taille, gras)
    if len(lignes) > 1:
        pas = 1.35 * taille
        sc.items[i:i + 1] = [("texte", x, y + n * pas, ligne, taille, ancre, couleur, gras, angle) for n, ligne in enumerate(lignes)]
        cx, cy, cl, ch = sc.cadre
        sc.cadre = (cx, cy, cl, ch + (len(lignes) - 1) * pas)
    return sc


def _dessin(r: Dict, cle: str, ident: str, titre: str) -> str:
    """(étape 5, E2b) Une vue de l'écran, ses trois compositions (``dessin_formats``) : le plan, ses textes agrandis pour chaque
    feuille ; les diagrammes, sur la feuille de chacune (``schemas.Feuille``)."""
    if cle == "plan":
        def plan(nom: str, places) -> str:
            return DF.assez_grand(lambda k: SC.svg(SC.plan(r, k, ecran=True), f"{ident}_{nom}", titre), places, k_max=2.4)
        return DF.deux(ident, titre, plan("l", DF.PC), plan("e", DF.ETROITES), moyen=plan("m", DF.DEBOUT))

    def mv(nom: str, feuille, k: float = 1.0) -> str:
        sc = SC.scene(r, cle, SC.Feuille(feuille.largeur, feuille.fs * k, feuille.hauteur))
        return SC.svg(_replier_enveloppe(sc, feuille.largeur), f"{ident}_{nom}", titre)
    # (27/12/2026, réunion de l'étape 5 — le juge des dessins a TROUVÉ : à la tablette tenue debout, l'en-tête d'une vue prend deux
    #  lignes dès qu'il est long (la poutre secondaire de la variante à 8 pieux) ; la place du dessin perd 50 px de haut, et ses plus
    #  petits textes tombaient à 8,8 px. La feuille se compose pour la place BASSE : son corps grandit jusqu'à la règle des 9 px.)
    debout = DF.assez_grand(lambda k: mv("m", SC.FEUILLE_DEBOUT, k), DF.DEBOUT_BASSE, k_max=K_MAX_DEBOUT)
    return DF.deux(ident, titre, mv("l", SC.FEUILLE_LARGE), mv("e", SC.FEUILLE_ETROITE), moyen=debout)


def _calculer(f: Dict) -> Dict:
    """Le calcul d'une AUTRE fondation de la note (le résumé) : une fondation qui ne se calcule pas ne fait pas tomber
    celle qui est ouverte — ArithmeticError compris (une division par zéro, un nombre démesuré : audit FG-01)."""
    try:
        return MO.verifier(f)
    except (ValueError, KeyError, TypeError, ArithmeticError) as e:   # pragma: no cover — normaliser l'a déjà refusé
        return {"erreur": str(e)}


def resume_note(etat: Dict, resultats: List[Dict]) -> Dict:
    """Le résumé de la NOTE (l'accueil, la liste des notes) : sa fondation la plus chargée, le niveau de la pire (``C.pire_niveau``)."""
    vals = [(x["taux_max"], i) for i, x in enumerate(resultats) if x.get("taux_max") is not None]
    if not vals:
        return {"taux": None, "niveau": "x", "statut": "Calcul impossible", "gouvernant": ""}
    t, i = max(vals)
    x = resultats[i]
    niv = C.pire_niveau(map(_niv_res, resultats))
    return {"taux": C.pct(t), "niveau": niv, "statut": C.STATUTS[niv][1],
            "gouvernant": f"{etat['fondations'][i].get('nom') or 'Fondation'} · {x['gouvernant']['nom'].lower()}"}


def elements(etat: Dict, resultats: List[Dict]) -> str:
    """Rien : les fondations de la note sont la LIGNE de l'élément de la colonne de gauche (``arbre``)."""
    return ""


def resultat(etat: Dict) -> Dict:
    """Le résultat de la fondation ouverte : la tête, le verdict, les blocs, l'export ; les fenêtres de calcul, les
    vues, la colonne de gauche, le résumé de la note."""
    f = _fondation(etat)
    r = MO.verifier(f)
    resultats = [r if i == etat["actif"] else _calculer(x) for i, x in enumerate(etat["fondations"])]
    nom = C.esc(f.get("nom") or "Fondation")
    # (25/11/2026 : plus de cadre d'information au pied du résultat — ``commun.infos`` ; il reste la barre d'ACTIONS)
    pied = f'<div class="pactions">{_export(r)}</div>'
    resume = resume_note(etat, resultats)
    # (25/12/2026) le MOT du verdict de la fondation ouverte, à droite de son nom ; au téléphone il ne se répète pas quand
    # c'est aussi celui de la note, que dit la barre du haut
    tete = E.tete_resultats(nom, f"{C.esc(EN.COURTS_TYPE[f['type']])} · {C.esc(f['beton'])} · {C.esc(f['acier'])}",
                            C.verdict_mot(_niv_res(r), None if r.get("taux_max") is None else C.pct(r["taux_max"])),
                            redit=_niv_res(r) == resume["niveau"])
    statut = C.statut(resume["niveau"]) if len(resultats) > 1 else ""
    corps = f'<div class="pbody">{tete}{_avis_a_regarder(r)}{_verdict(r)}<div class="et-blocs">{_blocs(r)}</div></div>{pied}'
    return {"resultat": corps, "volets": _volets(r, nom, [c.get("nom") for c in f["charges"].get("cas") or ()]), "vues": _vues(r, f"fg{etat['actif']}"), "phrase": "", "statut_html": statut,
            "resume": resume, "donnees": arbre(etat, r), "elements": elements(etat, resultats)}


# ------------------------------------------------------------------ les fichiers à télécharger
def telecharger(etat: Dict, quoi: str, infos: Optional[Dict] = None) -> Optional[Dict]:
    """« note_pdf » : la note de calcul PDF de TOUTE la note (une garde, puis les pages de chaque fondation —
    ``note_fondation_grue``, chargé à la demande : reportlab n'est pas dans le paquet du moteur) ; « rbar » : le fichier
    d'échange vers RBAR (JSON ; refusé avec un message quand une vérification du classeur est PAS OK) ; « dxf » : le plan
    de principe (DXF R12, en cm) ; « tableau » : le tableau des armatures (CSV) ; « cas » : toutes les colonnes des grands
    tableaux des cas de la grue (CSV, 8 pieux sur semelles) ; « ouvrage » : le fichier « rbar.ouvrage » que RBAR dessine
    (``beton/fondation_grue/ouvrage.py`` ; la ligne « DWG pour AutoCAD » du menu Exporter)."""
    if quoi == "note_pdf":
        from . import note_fondation_grue as NF
        return NF.fichier(etat, infos)
    f = _fondation(etat)
    nom = f.get("nom") or "Fondation de grue"
    if quoi not in ("rbar", "dxf", "tableau", "cas", "ouvrage"):
        return None
    r = MO.verifier(f)
    if quoi == "ouvrage":                   # le fichier « rbar.ouvrage » (ValueError, message à montrer, s'il est bloqué)
        d = O.fichier(r, infos)
        return {"nom": C.nom_fichier(d["nom"], "json"), "type": d["type"], "texte": d["texte"]}
    if quoi == "rbar":
        return {"nom": C.nom_fichier(f"{nom} - RBAR", "json"), "type": "application/json", "texte": X.rbar_texte(r, infos)}
    if quoi == "dxf":
        return {"nom": C.nom_fichier(f"{nom} - plan de principe", "dxf"), "type": "text/plain", "texte": X.dxf(r, infos)}
    if quoi == "tableau":
        return {"nom": C.nom_fichier(f"{nom} - armatures", "csv"), "type": "text/csv", "texte": X.tableau(r)}
    if "tableau_cas" not in r:
        raise ValueError("Ce schéma n'a pas de tableau des cas de la grue (une seule charge par pied).")
    return {"nom": C.nom_fichier(f"{nom} - cas de la grue", "csv"), "type": "text/csv", "texte": X.tableau_cas(r)}
