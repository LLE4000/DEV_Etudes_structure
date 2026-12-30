# -*- coding: utf-8 -*-
"""Le module « Charges sur plancher » du site : charges temporaires de chantier (engins sur stabilisateurs ou sur
roues, étançons, files d'étais, stocks) sur un plancher de hourdis, une dalle coulée en place ou une prédalle ; les
plateaux et les filières qui répartissent ; plusieurs cas par note — rendus en fragments HTML.

Le calcul est celui du moteur ``plancher/charges`` (le même que l'écran Streamlit modules/charges_plancher.py, qui
reste le secours) : l'état de la note EST l'état du moteur (etat.py : cas multiples, fiches ajoutées), construit en
objets par ``etat.construire`` et vérifié par ``verification.verifier`` ; les opérations que l'écran d'origine faisait
lui-même (proposer une filière, les fiches, les parts de l'annexe C…) sont extraites dans ``operations.py`` et leur
parité est prouvée (tests/test_charges_plancher_parite.py). Ce fichier MET EN FORME : il ne calcule rien. Les
formules des fenêtres de calcul substituent les valeurs que le moteur a nommées ; les sélecteurs (plateau sous un
appui, profilé d'une filière) relancent le moteur pour chaque ligne, comme la proposition de filière.

Ce que le plan cliquable de l'écran d'origine réglait à la souris (glisser un engin, un plateau, une filière, la cote
L, le sens porteur, le nombre de hourdis, les fenêtres de chaque objet) se SAISIT ici dans le cadre Données : position
x, y et rotation de chaque charge, répartiteur de chaque appui, élément, longueur, orientation et position de chaque
filière ; le plan à l'échelle se redessine. La note PDF se fait sur le site (``telecharger``, api_web/note_cas.py) par le
générateur validé de l'écran d'origine.

L'écran est l'établi COMPACT (api_web/etabli_compact.py, la mise en forme des poutres — 12/11/2026) : à gauche la ligne
du cas ouvert (son nom, la liste, copier, supprimer) et sept rubriques en accordéon, les mêmes numéros qu'avant (les
messages du moteur y renvoient : « Section 3 « Charges » ») — Plancher, Hourdis ou Dalle, Charges, Répartiteurs,
Bibliothèque et fiches, puis deux secondaires : Hypothèses, Affichage et note ; au centre les vues sous leur en-tête
technique ; à droite la tête, le verdict, les alertes, puis des blocs — « Vérifications » (une ligne par famille : ce
qu'elle compare, sa jauge) et un bloc par engin (« Appuis de E1 » : chaque appui, son répartiteur qui se choisit,
l'élément qui le porte), enfin les étançons.

Ce fichier tient l'ÉTAT de la note, ce qu'une saisie écrit, les sélecteurs et la réponse du module ; le cadre Données est
dans api_web/plancher_saisie.py, les fenêtres de calcul dans plancher_fenetres.py, le cadre Résultat dans
plancher_resultat.py.
"""
import copy
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from acier import ecriture as ECR
from plancher.charges import bibliotheque as BIB
from plancher.charges import etat as ET
from plancher.charges import methode as MET
from plancher.charges import migration as MIG
from plancher.charges import operations as OP
from plancher.charges import resistances as RS
from plancher.charges import verification as V
from plancher.charges.parametres import DEFAUT as PAS

from . import commun as C
from . import dessin_plancher as DP
from . import elements as EL
from . import etabli_compact as E
from . import note_cas as NC
from . import plancher_fenetres as PF
from . import plancher_resultat as PR
from . import plancher_saisie as PS

MODULE = "plancher"
PAGE = "charges-plancher"
GENRE = E.Genre("Cas", "le cas", "ce cas", "un cas")

# Les fichiers que le moteur ne lit que sur des chemins rares (une filière d'un profilé du catalogue lit la nuance
# d'acier) sont lus ICI, au chargement : le relevé du paquet du site (site/web/construire.py) les voit toujours.
BIB.aciers()
BIB.profils()
FAM_FIL = ("IPE", "HEA", "HEB", "FICHE")
LIB_FAM_FIL = {"IPE": "IPE", "HEA": "HEA", "HEB": "HEB", "FICHE": "Fiches"}
UNITES = {"kN·m": 1, "kN": 1, "kN/m": 2, "kN·m/m": 2, "N/mm²": 2, "mm": 0}


# ------------------------------------------------------------------ l'état de la note
def _site_defaut() -> Dict:
    """Les brouillons des formulaires de la note (nouvelle fiche d'engin, nouvel élément de répartition, nom d'une
    fiche de hourdis) : l'écran d'origine les tenait dans ses widgets, le site les garde dans la note."""
    return {"fiche_engin": {"nom": "", "type_appuis": "pieds", **OP.FICHE_ENGIN_DEFAUT, "source": "",
                            "appuis": copy.deepcopy(OP.APPUIS_FICHE_DEFAUT)},
            "fiche_rep": dict(OP.FICHE_REP_DEFAUT), "nom_fiche_hourdis": ""}


def _site_cas() -> Dict:
    """Ce que le site garde par cas en plus de l'état du moteur : l'engin balayé et la dernière proposition."""
    return {"balaye": None, "proposition": None}


def nouvel_etat() -> Dict:
    """La note neuve : celle de l'écran d'origine (un cas C1, hourdis générique à renseigner, aucune charge)."""
    e = ET.nouvel_etat()
    e["cas"][0]["site"] = _site_cas()
    e["site"] = _site_defaut()
    return e


def _lu(x) -> str:
    """Ce qu'un fichier donnait à la place d'une valeur, écrit pour le message de son refus : un nombre à la virgule
    (C.nb), un texte entre guillemets — jamais la représentation de Python (« -20.0 », « 'abc' » ; lot DH, K4.2)."""
    if x is None or isinstance(x, bool):
        return "rien" if x is None else ("vrai" if x else "faux")
    if isinstance(x, (int, float)):
        return C.saisie(x, 0, 6) if math.isfinite(x) else "un nombre infini"
    return f"« {x} »"


def _nombre(x, ou: str, nul: bool = False):
    if x is None and nul:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{ou} : nombre attendu, lu {_lu(x)}")
    return x


def _texte(x, ou: str) -> str:
    if x is None:
        return ""
    if not isinstance(x, str):
        raise ValueError(f"{ou} : texte attendu, lu {_lu(x)}")
    return x


def _parmi(x, options, ou: str):
    if x not in options:
        raise ValueError(f"{ou} : {_lu(x)} n'est pas une valeur admise ({', '.join(map(str, options))})")
    return x


def _completer(d: Dict, defaut: Dict) -> Dict:
    """Complète ``d`` avec les clés manquantes de ``defaut``, en profondeur (les fichiers anciens)."""
    for k, v in defaut.items():
        if k not in d:
            d[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and v and isinstance(d[k], dict):
            _completer(d[k], v)
    return d


NULS_HOURDIS = ("I", "M_Rd_chape", "V_Rd_chape", "e_chape", "M_cr", "p_loc_adm")
NOMBRES_HOURDIS = ("b_element", "h", "g", "E", "M_Rd", "V_Rd")
NOMBRES_DALLE = ("h", "d", "As_inf", "fyk", "gamma_s", "h1", "largeur")
NOMBRES_PREDALLE = NOMBRES_DALLE + ("b_predalle",)
NULS_PARAMS = ("k_flexion_heft240", "joint_adm_kN_m", "joint_longueur_m", "coef_vrd_max")
CLES_CHARGE = {"engin": ("x", "y"), "ponctuel": ("x", "y", "a", "b", "P", "phi"),
               "lineaire": ("x", "y", "longueur", "largeur", "p", "phi"), "surfacique": ("x0", "y0", "lx", "ly", "q")}


def _relire_fiches(f) -> Dict:
    if f is None:
        f = {}
    if not isinstance(f, dict):
        raise ValueError("fiches : dictionnaire attendu")
    out = {"engins": [], "repartiteurs": [], "hourdis": []}
    for k in out:
        lst = f.get(k) or []
        if not isinstance(lst, list) or not all(isinstance(x, dict) for x in lst):
            raise ValueError(f"fiches {k} : liste de fiches attendue")
        out[k] = lst
    for i, g in enumerate(out["engins"]):
        ou = f"fiche d'engin {i + 1}"
        _texte(g.get("nom"), ou)
        if not g.get("nom") or not isinstance(g.get("appuis"), list):
            raise ValueError(f"{ou} : nom et appuis attendus")
        for a in g["appuis"]:
            if not isinstance(a, dict):
                raise ValueError(f"{ou} : appui illisible")
            _texte(a.get("nom"), ou)
            for c in ("dx", "dy", "a", "b"):
                _nombre(a.get(c), f"{ou}, appui {c}")
            _nombre(a.get("P", 0.0), f"{ou}, appui P")
            _nombre(a.get("phi", 1.0), f"{ou}, appui φ")
    for i, d in enumerate(out["repartiteurs"]):
        ou = f"fiche de répartiteur {i + 1}"
        if not isinstance(d.get("nom"), str) or not d["nom"]:
            raise ValueError(f"{ou} : nom attendu")
        _parmi(d.get("type"), ("plateau", "filiere"), ou)
        _nombre(d.get("f"), f"{ou}, f", nul=True)
        if d.get("E") == 0:                                # (0 : vide, comme à la saisie ; un E illisible se dit au calcul)
            d["E"] = None
        if d["type"] == "plateau":
            for c in ("t", "A", "Bp"):
                _nombre(d.get(c), f"{ou}, {c}")
            if "p_adm_declare" in d:                      # (0 : non renseignée, comme à la saisie)
                d["p_adm_declare"] = _nombre(d["p_adm_declare"], f"{ou}, pression admissible", nul=True) or None
        else:
            sec = d.get("section")
            if not isinstance(sec, dict) or not (sec.get("profil") in BIB.profils() or ("b" in sec and "h" in sec)):
                raise ValueError(f"{ou} : section (profilé du catalogue ou b × h) attendue")
            if not sec.get("profil"):
                _nombre(sec["b"], f"{ou}, b")
                _nombre(sec["h"], f"{ou}, h")
    for i, d in enumerate(out["hourdis"]):
        if not isinstance(d.get("nom"), str) or not d["nom"]:
            raise ValueError(f"fiche de hourdis {i + 1} : nom attendu")
    return out


def _relire_cas(cas, i: int, etat: Dict) -> Dict:
    """Un cas relu : clés manquantes complétées (défauts de l'écran d'origine), types contrôlés."""
    ou = f"cas {i + 1}"
    if not isinstance(cas, dict):
        raise ValueError(f"{ou} : dictionnaire attendu")
    # (complété des valeurs NEUTRES — ET.cas_neutre —, jamais de celles du type de hourdis d'un cas neuf)
    _completer(cas, ET.cas_neutre(cas.get("nom") if isinstance(cas.get("nom"), str) else f"C{i + 1}"))
    _completer(cas, {"site": _site_cas()})
    cas["nom"] = _texte(cas["nom"], f"{ou}, nom")
    pl = cas["plancher"]
    _parmi(pl["type"], tuple(PS.TYPES_COURTS), f"{ou}, type de plancher")
    _parmi(pl["sens"], (1, 2), f"{ou}, sens")
    _nombre(pl["L"], f"{ou}, L")
    _nombre(pl["q_presentes"], f"{ou}, q")
    h = pl["hourdis"]
    for k in NOMBRES_HOURDIS:
        _nombre(h[k], f"{ou}, hourdis {k}")
    h["n_elements"] = int(_nombre(h["n_elements"], f"{ou}, nombre d'éléments"))
    for k in NULS_HOURDIS:                    # (0 : non renseigné, comme à la saisie)
        h[k] = _nombre(h[k], f"{ou}, hourdis {k}", nul=True) or None
    _parmi(h["etat"], tuple(OP.ETATS_H), f"{ou}, état des hourdis")
    _parmi(h["nature"], ("Rd", "service"), f"{ou}, nature")
    _texte(h["type_cat"], f"{ou}, type de hourdis")
    h["source"] = _texte(h["source"], f"{ou}, source")
    ch = h["chape"]
    for k in ("epaisseur", "fck_t"):
        _nombre(ch[k], f"{ou}, chape {k}")
    _nombre(ch["fck_exigee"], f"{ou}, classe exigée", nul=True)
    ch["oui"], ch["collaborante"] = bool(ch["oui"]), bool(ch["collaborante"])
    if h["parts_annexe_C"] is not None:
        if not isinstance(h["parts_annexe_C"], dict):
            raise ValueError(f"{ou} : parts de l'annexe C illisibles")
        h["parts_annexe_C"] = {str(int(k)): float(_nombre(v, f"{ou}, part {k}")) for k, v in h["parts_annexe_C"].items()} or None
    for t, cles in (("dalle", NOMBRES_DALLE), ("predalle", NOMBRES_PREDALLE)):
        d = pl[t]
        for k in cles:
            _nombre(d[k], f"{ou}, {t} {k}")
        _nombre(d["fck_t"], f"{ou}, {t} fck(t)", nul=True)
        _parmi(d["beton"], tuple(RS.BETON), f"{ou}, béton")
        d["armature_transversale_ok"] = bool(d["armature_transversale_ok"])
    pd = pl["predalle"]
    pd["joints_armes"], pd["chape_durcie"] = bool(pd["joints_armes"]), bool(pd["chape_durcie"])
    _nombre(pd["portee_etayee"], f"{ou}, portée étayée", nul=True)
    pr = cas["params"]
    for k, v in pr.items():
        _nombre(v, f"{ou}, paramètre {k}", nul=k in NULS_PARAMS)
        if ("params", k) in CHAMPS and CHAMPS[("params", k)]["sorte"] == "nul":
            pr[k] = v or None
    # les bornes hautes du site (LIMITES) : un fichier ne doit pas pouvoir bloquer le navigateur
    for x, lim, quoi in ((pl["L"], LIMITES["L"], "portée L (m)"), (h["n_elements"], LIMITES["n_elements"], "nombre d'éléments"),
                         (h["b_element"], LIMITES["b_element"], "largeur d'élément (m)"), (pl["dalle"]["largeur"], LIMITES["largeur"], "largeur de dalle (m)"),
                         (pl["predalle"]["largeur"], LIMITES["largeur"], "largeur de prédalle (m)")):
        if x > lim:
            raise ValueError(f"{ou} : {quoi} = {C.nb(x)}, au plus {C.nb(lim)}")
    gabs = ET.gabarits(etat)
    if not isinstance(cas["charges"], list):
        raise ValueError(f"{ou} : liste de charges attendue")
    for c in cas["charges"]:
        if not isinstance(c, dict):
            raise ValueError(f"{ou} : charge illisible")
        _parmi(c.get("type"), tuple(PS.TYPES_CHARGE), f"{ou}, type de charge")
        if not isinstance(c.get("ref"), str) or not c["ref"]:
            raise ValueError(f"{ou} : charge sans référence")
        for k in CLES_CHARGE[c["type"]]:
            _nombre(c.get(k), f"{ou}, charge {c['ref']} {k}")
        if c["type"] == "engin":
            if c.get("gabarit") not in gabs:
                raise ValueError(f"{ou} : engin {c['ref']} — fiche « {c.get('gabarit')} » absente de la bibliothèque du fichier")
            c["angle"] = int(_parmi(c.get("angle", 0), (0, 90, 180, 270), f"{ou}, angle de {c['ref']}"))
            if not isinstance(c.get("P") or {}, dict):
                raise ValueError(f"{ou} : charges par appui de {c['ref']} illisibles")
            c["P"] = {str(k): _nombre(v, f"{ou}, {c['ref']}.{k}") for k, v in (c.get("P") or {}).items()}
        if c["type"] == "lineaire":
            _parmi(c.get("orientation", "y"), ("x", "y"), f"{ou}, orientation de {c['ref']}")
            if c["longueur"] > LIMITES["L"]:
                raise ValueError(f"{ou} : longueur de {c['ref']} hors de ]0 ; {C.nb(LIMITES['L'])}] m")
        if c["type"] == "surfacique":
            if math.ceil(c["lx"] / PAS.pas_surfacique) * math.ceil(c["ly"] / PAS.pas_surfacique) > LIMITES["morceaux_stock"]:
                raise ValueError(f"{ou} : stock {c['ref']} de {C.nb(c['lx'])}{C.NBSP}×{C.NBSP}{C.nb(c['ly'])}{C.NBSP}m hors des limites du site")
    if not isinstance(cas["repartiteurs"], dict):
        raise ValueError(f"{ou} : répartiteurs illisibles")
    for ref, rp in cas["repartiteurs"].items():
        if not isinstance(rp, dict) or rp.get("type") not in ("plateau", "filiere"):
            raise ValueError(f"{ou} : répartiteur de {ref} illisible")
        if rp["type"] == "plateau":
            _texte(rp.get("nom"), f"{ou}, plateau de {ref}")
            rp.setdefault("dx", 0.0)
            rp.setdefault("dy", 0.0)
            _nombre(rp["dx"], f"{ou}, décalage de {ref}")
            _nombre(rp["dy"], f"{ou}, décalage de {ref}")
        else:
            _texte(rp.get("id"), f"{ou}, filière de {ref}")
    if not isinstance(cas["filieres"], list):
        raise ValueError(f"{ou} : liste de filières attendue")
    for f in cas["filieres"]:
        if not isinstance(f, dict) or not isinstance(f.get("id"), str) or not isinstance(f.get("nom"), str):
            raise ValueError(f"{ou} : filière illisible")
        for k in ("longueur", "x", "y"):
            _nombre(f.get(k), f"{ou}, filière {f['id']} {k}")
        f.setdefault("orientation", "y")
        _parmi(f["orientation"], ("x", "y"), f"{ou}, orientation de {f['id']}")
    for k in ("cotes", "aires", "taux"):
        cas["options"][k] = bool(cas["options"].get(k, True))
    for k in ("projet", "partie", "indice"):
        cas["identification"][k] = str(cas["identification"].get(k) or ("0" if k == "indice" else ""))
    if cas["selection"] is not None and not isinstance(cas["selection"], str):
        cas["selection"] = None
    s = cas["site"] if isinstance(cas["site"], dict) else _site_cas()
    p = s.get("proposition")
    if p is not None and not (isinstance(p, dict) and isinstance(p.get("empreinte"), str) and isinstance(p.get("trouve"), bool)):
        p = None
    cas["site"] = {"balaye": s.get("balaye") if isinstance(s.get("balaye"), str) else None, "proposition": p}
    return cas


def _relire_site(s) -> Dict:
    """Les brouillons des formulaires : relus s'ils sont lisibles, remis à neuf sinon (ils ne sont pas des données)."""
    d = _site_defaut()
    if not isinstance(s, dict):
        return d
    try:
        fe = _completer(dict(s.get("fiche_engin") or {}), d["fiche_engin"])
        _texte(fe["nom"], "")
        _texte(fe["source"], "")
        _parmi(fe["type_appuis"], [k for k, _ in PS.TYPES_APPUIS], "")
        for k in ("longueur", "largeur", "fleche"):
            _nombre(fe[k], "")
        if not isinstance(fe["appuis"], list) or not fe["appuis"]:
            raise ValueError
        for a in fe["appuis"]:
            _texte(a["nom"], "")
            for k in ("dx", "dy", "a", "b", "P", "phi"):
                _nombre(a[k], "")
        d["fiche_engin"] = fe
    except (ValueError, KeyError, TypeError):
        pass
    try:
        fr_ = _completer(dict(s.get("fiche_rep") or {}), d["fiche_rep"])
        _parmi(fr_["type"], ("plateau", "filiere"), "")
        _parmi(fr_["materiau"], OP.MATERIAUX, "")
        for k in ("nom", "source", "profil"):
            _texte(fr_[k], "")
        for k in ("f", "E", "masse", "A", "B", "t"):
            _nombre(fr_[k], "", nul=k == "E")
        if fr_["E"] == BIB.E_ACIER and fr_["materiau"] not in BIB.aciers():
            fr_["E"] = BIB.module_E(fr_["materiau"])       # une fiche en cours d'avant le 24/12/2026 : le E proposé était celui de l'acier
        _nombre(fr_["p_adm_declare"], "", nul=True)
        _parmi(fr_["rigide_declare"], (True, False), "")
        d["fiche_rep"] = fr_
    except (ValueError, KeyError, TypeError):
        pass
    if isinstance(s.get("nom_fiche_hourdis"), str):
        d["nom_fiche_hourdis"] = s["nom_fiche_hourdis"]
    return d


def normaliser(etat) -> Dict:
    """L'état reçu de l'écran (ou d'un fichier .stab) relu : clés manquantes complétées, types contrôlés ; une note
    illisible lève une erreur claire."""
    if etat is None or etat == {}:
        return nouvel_etat()
    if not isinstance(etat, dict) or not isinstance(etat.get("cas"), list) or not etat["cas"]:
        raise ValueError("note « Charges sur plancher » illisible : il lui faut une liste de cas")
    e = copy.deepcopy(etat)
    base = {"version": ET.VERSION, "actif": 0, "cas": e["cas"], "fiches": _relire_fiches(e.get("fiches"))}
    base["actif"] = EL.rang(e.get("actif"), base["cas"])
    MIG.migrer(base)              # (les textes de gabarit d'une note enregistrée avant le 19/12/2026, mot pour mot : reliquat 51)
    base["cas"] = [_relire_cas(c, i, base) for i, c in enumerate(base["cas"])]
    base["site"] = _relire_site(e.get("site"))
    # (reliquat 62) … et ses positions hors du millimètre, nommées à l'écran, jamais écrites arrondies
    toutes = [x for c in base["cas"] for _nom, x in _positions(c)]
    C.retenir_hors_mm(toutes)
    ECR.retenir_hors_mm(toutes)
    return base


def _positions(cas: Dict) -> List[Tuple[str, float]]:
    """[(nom, position en m)] des positions SAISIES d'un cas — celles que l'écran lit au millimètre (``POS``)."""
    out = [(f"{c.get('ref') or 'charge'}, {k[0]}", c.get(k)) for c in cas.get("charges") or [] for k in ("x", "y", "x0", "y0")]
    out += [(f"{f.get('nom') or 'filière'}, {k}", f.get(k)) for f in cas.get("filieres") or [] for k in ("x", "y")]
    return [(nom, x) for nom, x in out if isinstance(x, (int, float)) and not isinstance(x, bool)]


def gerer_elements(etat: Dict, action: str, index: Optional[int] = None) -> None:
    """Les cas de la note (l'écran d'origine : sélecteur de cas, « ＋ Cas », « ⧉ », « 🗑️ ») : en ouvrir un, en ajouter
    (C2, C3…), en copier un (``index`` ; sans : le cas ouvert — la copie s'insère juste après), en supprimer un (jamais
    le dernier)."""
    EL.gerer(etat, "cas", action, index, lambda cs: dict(ET.nouveau_cas(f"C{len(cs) + 1}"), site=_site_cas()), "")


# ------------------------------------------------------------------ la saisie
def _S(sorte: str, nom: str = "", unite: str = "", mini=None, strict: bool = False, maxi=None, ech: float = 1.0, arrondi=None,
       options=None, motif: str = "") -> Dict:
    """La définition d'un champ : sa sorte (nombre, nul = vide ou 0 → non renseigné, entier, texte, case, choix), son
    domaine (``mini`` inclus, ou exclu si ``strict`` ; ``motif`` : pourquoi cette borne, en quelques mots), l'échelle d'affichage (mm
    affichés pour des m stockés)."""
    return {"sorte": sorte, "nom": nom, "unite": unite, "mini": mini, "strict": strict, "maxi": maxi, "ech": ech, "arrondi": arrondi,
            "options": options, "motif": motif}


# Bornes HAUTES du site, que l'écran d'origine n'a pas : une saisie absurde (portée de 1 000 m, 10 000 éléments…) ne
# donnerait aucun résultat utile et bloquerait le navigateur (le balayage refait le calcul tous les 10 cm de la portée,
# un stock est découpé en charges de 0,30 m). Larges : aucun plancher réel n'en approche.
LIMITES = {"L": 40.0, "n_elements": 100, "b_element": 5.0, "epaisseur": 2.0, "largeur": 100.0, "gamma": 5.0, "semelle_mm": 5000.0,
           "morceaux_stock": 2500, "fyk": 600.0}


def _champs_fixes() -> Dict[Tuple, Dict]:
    c = {("nom",): _S("texte", "Nom du cas"),
         ("plancher", "type"): _S("choix", options=list(PS.TYPES_COURTS.items())),
         ("plancher", "sens"): _S("choix", options=PS.SENS),
         ("plancher", "L"): _S("nombre", "Portée L", "m", mini=0.5, maxi=LIMITES["L"]),
         ("plancher", "q_presentes"): _S("nombre", "Charges présentes", "kN/m²", mini=0.0),
         ("plancher", "hourdis", "n_elements"): _S("entier", "Nombre d'éléments", "", mini=1, maxi=LIMITES["n_elements"]),
         ("plancher", "hourdis", "b_element"): _S("nombre", "Largeur d'élément", "m", mini=0.0, strict=True, maxi=LIMITES["b_element"]),
         ("plancher", "hourdis", "h"): _S("nombre", "Hauteur", "m", mini=0.0, strict=True, maxi=LIMITES["epaisseur"]),
         ("plancher", "hourdis", "g"): _S("nombre", "Poids propre", "kN/m²", mini=0.0),
         ("plancher", "hourdis", "M_Rd"): _S("nombre", "M_Rd", "kN·m", mini=0.0),
         ("plancher", "hourdis", "V_Rd"): _S("nombre", "V_Rd", "kN", mini=0.0),
         ("plancher", "hourdis", "I"): _S("nul", "Inertie I", "m⁴", mini=0.0, strict=True),
         ("plancher", "hourdis", "p_loc_adm"): _S("nul", "Pression admissible", "N/mm²", mini=0.0, strict=True),
         ("plancher", "hourdis", "M_cr"): _S("nul", "M_cr", "kN·m", mini=0.0, strict=True),
         ("plancher", "hourdis", "M_Rd_chape"): _S("nul", "M_Rd avec chape", "kN·m", mini=0.0, strict=True),
         ("plancher", "hourdis", "V_Rd_chape"): _S("nul", "V_Rd avec chape", "kN", mini=0.0, strict=True),
         ("plancher", "hourdis", "e_chape"): _S("nul", "Épaisseur exigée", "m", mini=0.0, strict=True, maxi=LIMITES["epaisseur"]),
         ("plancher", "hourdis", "nature"): _S("choix", options=PS.NATURES),
         ("plancher", "hourdis", "etat"): _S("choix", options=list(OP.ETATS_H.items())),
         ("plancher", "hourdis", "chape", "oui"): _S("case"),
         ("plancher", "hourdis", "chape", "collaborante"): _S("case"),
         ("plancher", "hourdis", "chape", "epaisseur"): _S("nombre", "Épaisseur de chape", "m", mini=0.0, strict=True, maxi=LIMITES["epaisseur"]),
         ("plancher", "hourdis", "chape", "fck_t"): _S("nombre", "fck(t) de la chape", "MPa", mini=0.0),
         ("plancher", "hourdis", "chape", "fck_exigee"): _S("nul", "Classe exigée", "MPa", mini=0.0, strict=True),
         ("plancher", "hourdis", "source"): _S("texte"),
         # audit du 28/11/2026 (PL-E12) : un γ < 1 sur une action défavorable n'a pas de sens à l'ELU (γ = 1 retrouve le
         # service, la nature « service » existe pour cela) — 0,1 était accepté et divisait le taux par 14
         ("params", "gamma_G"): _S("nombre", "γG", "", mini=1.0, maxi=LIMITES["gamma"]),
         ("params", "gamma_Q"): _S("nombre", "γQ", "", mini=1.0, maxi=LIMITES["gamma"]),
         ("params", "part_tranchant_element"): _S("nombre", "Part du tranchant", "", mini=0.0, maxi=1.0),
         # 24/12/2026 : le plus grand k du Heft 240 est celui d'une poutre sur deux appuis ; 25 (la virgule oubliée) donnait une largeur
         # efficace égale à toute la dalle
         ("params", "k_flexion_heft240"): _S("nul", "k (Heft 240)", "", mini=0.0, strict=True, maxi=2.5, motif="celui d'une poutre sur deux appuis"),
         ("params", "joint_adm_kN_m"): _S("nul", "Résistance du joint", "kN/m", mini=0.0, strict=True),
         ("params", "joint_longueur_m"): _S("nul", "Longueur de joint", "m", mini=0.0, strict=True),
         ("params", "alpha_cc"): _S("nombre", "αcc", "", mini=0.0, strict=True, maxi=1.0),
         ("options", "cotes"): _S("case"), ("options", "aires"): _S("case"), ("options", "taux"): _S("case")}
    for k in ("projet", "partie", "indice"):
        c[("identification", k)] = _S("texte")
    for t in ("dalle", "predalle"):
        c.update({("plancher", t, "h"): _S("nombre", "Épaisseur h", "m", mini=0.0, strict=True, maxi=LIMITES["epaisseur"]),
                  ("plancher", t, "d"): _S("nombre", "Hauteur utile d", "m", mini=0.0, strict=True, maxi=LIMITES["epaisseur"]),
                  ("plancher", t, "As_inf"): _S("nombre", "As inférieure", "mm²/m", mini=0.0),
                  ("plancher", t, "h1"): _S("nombre", "Revêtement h1", "m", mini=0.0, maxi=LIMITES["epaisseur"]),
                  ("plancher", t, "fyk"): _S("nombre", "fyk", "MPa", mini=0.0, strict=True, maxi=LIMITES["fyk"]),
                  ("plancher", t, "largeur"): _S("nombre", "Largeur", "m", mini=0.5, maxi=LIMITES["largeur"]),
                  ("plancher", t, "gamma_s"): _S("nombre", "γs", "", mini=1.0, maxi=LIMITES["gamma"]),
                  ("plancher", t, "fck_t"): _S("nul", "fck(t)", "MPa", mini=0.0, strict=True),
                  ("plancher", t, "beton"): _S("choix", options=[(k, k) for k in RS.BETON]),
                  ("plancher", t, "armature_transversale_ok"): _S("case")})
    c.update({("plancher", "predalle", "b_predalle"): _S("nombre", "Largeur de prédalle", "m", mini=0.0, strict=True),
              ("plancher", "predalle", "joints_armes"): _S("case"), ("plancher", "predalle", "chape_durcie"): _S("case"),
              ("plancher", "predalle", "portee_etayee"): _S("nul", "Entraxe des étais", "m", mini=0.0, strict=True)})
    return c


CHAMPS = _champs_fixes()
POS = _S("nombre", "Position", "m", arrondi=3)
CHAMPS_CHARGE = {
    "engin": {"x": POS, "y": POS, "angle": _S("choix", options=PS.ANGLES)},
    "ponctuel": {"x": POS, "y": POS, "P": _S("nombre", "Charge P", "kN", mini=0.0),
                 "a": _S("nombre", "Semelle a", "mm", mini=0.0, strict=True, maxi=LIMITES["semelle_mm"], ech=1e3),
                 "b": _S("nombre", "Semelle b", "mm", mini=0.0, strict=True, maxi=LIMITES["semelle_mm"], ech=1e3)},
    "lineaire": {"x": POS, "y": POS, "p": _S("nombre", "Charge p", "kN/m", mini=0.0),
                 "longueur": _S("nombre", "Longueur", "m", mini=0.0, strict=True, maxi=LIMITES["L"]),
                 "orientation": _S("choix", options=PS.ORIENT_CHARGE)},
    "surfacique": {"x0": POS, "y0": POS, "q": _S("nombre", "Charge q", "kN/m²", mini=0.0),
                   "lx": _S("nombre", "Longueur", "m", mini=0.0, strict=True, maxi=LIMITES["L"]),
                   "ly": _S("nombre", "Largeur", "m", mini=0.0, strict=True, maxi=LIMITES["largeur"])},
}
CHAMPS_FIL = {"longueur": _S("nombre", "Longueur de filière", "m", mini=0.1, maxi=LIMITES["largeur"]), "x": POS, "y": POS,
              "orientation": _S("choix", options=PS.ORIENT_FIL)}
CHAMPS_FICHE_ENGIN = {"nom": _S("texte"), "source": _S("texte"), "type_appuis": _S("choix", options=PS.TYPES_APPUIS),
                      "longueur": _S("nombre", "Longueur du châssis", "m", mini=0.0, strict=True),
                      "largeur": _S("nombre", "Largeur du châssis", "m", mini=0.0, strict=True),
                      "fleche": _S("nombre", "Flèche", "m", mini=0.0)}
CHAMPS_APPUI_FICHE = {"nom": _S("texte"), "dx": _S("nombre", "dx", "m"), "dy": _S("nombre", "dy", "m"),
                      "a": _S("nombre", "Empreinte a", "m", mini=0.0, strict=True), "b": _S("nombre", "Empreinte b", "m", mini=0.0, strict=True),
                      "P": _S("nombre", "Charge P", "kN", mini=0.0), "phi": _S("nombre", "φ", "", mini=1.0, motif="il amplifie la charge")}
CHAMPS_FICHE_REP = {"nom": _S("texte"), "source": _S("texte"), "type": _S("choix", options=[("plateau", "Plateau"), ("filiere", "Filière")]),
                    "materiau": _S("choix", options=[(m, m) for m in OP.MATERIAUX]),
                    "f": _S("nombre", "f", "MPa", mini=0.0), "E": _S("nul", "E", "MPa", mini=0.0, strict=True),
                    "masse": _S("nombre", "Masse", "", mini=0.0), "A": _S("nombre", "A ou b", "mm", mini=0.0, strict=True),
                    "B": _S("nombre", "B ou h", "mm", mini=0.0, strict=True), "t": _S("nombre", "Épaisseur t", "mm", mini=0.0, strict=True),
                    "rigide_declare": _S("case"), "p_adm_declare": _S("nul", "Pression admissible", "N/mm²", mini=0.0, strict=True)}


# Ce qu'un fichier porte et que l'écran ne montre pas (l'écran d'origine non plus) : ses bornes, lues à l'ouverture (hors_bornes)
CHAMPS_FICHIER = {("params", "gamma_c"): _S("nombre", "γc", "", mini=1.0, maxi=LIMITES["gamma"]),
                  ("params", "coef_vrd_max"): _S("nombre", "Coefficient de v_Rd,max", "", mini=0.0, strict=True, maxi=0.5),
                  ("plancher", "hourdis", "E"): _S("nombre", "Module E du hourdis", "MPa", mini=0.0)}
CHAMPS_CHARGE_FICHIER = {"ponctuel": {"phi": CHAMPS_APPUI_FICHE["phi"]},
                         "lineaire": {"phi": CHAMPS_APPUI_FICHE["phi"], "largeur": _S("nombre", "Largeur", "m", mini=0.0, strict=True)}}
CHAMPS_CHAPE = ("chape", "e_chape", "M_Rd_chape", "V_Rd_chape")        # employés et montrés avec la couche de compression seulement


def _hors_borne(spec: Dict, x: float) -> Optional[str]:
    """Le message d'une valeur ``x`` (dans l'unité du champ) hors du domaine de son champ ; None si elle y est. La SEULE lecture des
    bornes : la saisie (``_lire``) et une note ouverte (``hors_bornes``)."""
    nom, u, motif = spec["nom"], spec["unite"], f", {spec['motif']}" if spec["motif"] else ""
    if spec["mini"] is not None and (x < spec["mini"] or (spec["strict"] and x <= spec["mini"])):
        borne = "strictement positif" if spec["strict"] and spec["mini"] == 0 else f"au moins {C.nb(spec['mini'])} {u}".strip()
        return f"{nom} : {borne}{motif} (saisi : {C.saisie(x, 0, 6)})"
    if spec["maxi"] is not None and x > spec["maxi"]:
        return f"{nom} : au plus {C.nb(spec['maxi'])} {u}".strip() + f"{motif} (saisi : {C.saisie(x, 0, 6)})"
    return None


def _lire(spec: Dict, valeur, actuel):
    """La valeur saisie lue selon son champ ; (valeur, message) — un message dit pourquoi la saisie est refusée."""
    s = spec["sorte"]
    if s == "texte":
        return ("" if valeur is None else str(valeur)), None
    if s == "case":
        return bool(valeur), None
    if s == "choix":
        for k, _ in spec["options"]:
            if str(k) == str(valeur):
                return k, None
        return actuel, f"Choix inconnu : « {valeur} »"
    x = C.lire_nombre(valeur) if not (s == "nul" and (valeur is None or str(valeur).strip() == "")) else 0.0
    if x is None or not math.isfinite(x):
        # audit du 28/11/2026 (PL-E16) : NaN passait la borne (NaN < 0,5 est faux) et le résultat plantait
        return actuel, f"Nombre illisible : « {valeur} »"
    if s == "nul" and x == 0.0:
        return None, None
    msg = _hors_borne(spec, x)
    if msg:
        return actuel, msg
    nom, u = spec["nom"], spec["unite"]
    if s == "entier":
        if x != int(x):
            return actuel, f"{nom} : nombre entier attendu (saisi : {C.saisie(x, 0, 6)})"
        return int(x), None
    x = x / spec["ech"]
    if spec["arrondi"] is not None:
        # (lot DH, étape 4, R8 — décision du bureau du 19/12/2026) une POSITION se saisit au millimètre : au-delà, elle est
        #  REFUSÉE avec son message, l'état inchangé (jamais arrondie en silence — la règle de la longueur du profil) ;
        #  elle se relit alors telle que saisie (« 2,005 m »)
        r = round(x, spec["arrondi"])
        if abs(x - r) > 1e-9:
            return actuel, f"{nom} : au millimètre près ({C.metres(r)} {u}, saisi : {C.saisie(x, 0, 6)})".strip()
        x = r
    return x, None


def _meme_choix(spec: Dict, valeur, actuel) -> bool:
    """Le même choix que l'actuel (l'écran d'origine ne rappelle rien) ; un choix inconnu n'est PAS le même : il sera
    refusé par _ecrire avec son message."""
    v, msg = _lire(spec, valeur, actuel)
    return msg is None and v == actuel


def _ecrire(d: Dict, k, spec: Dict, valeur) -> Optional[str]:
    v, msg = _lire(spec, valeur, d.get(k))
    if msg:
        return msg
    d[k] = v
    return None


def _entier(c):
    return int(c) if isinstance(c, str) and c.lstrip("-").isdigit() and c != "-" else c


def modifier(etat: Dict, chemin: Sequence, valeur) -> Optional[str]:
    """Écrit une saisie dans le cas ouvert (ou dans la note : « note/… »), avec les mêmes effets que l'écran
    d'origine. Rend un message si la saisie est refusée — la note reste alors intacte —, None sinon."""
    avant = copy.deepcopy(etat)
    ch = [_entier(c) for c in chemin]
    try:
        msg = _note(etat, ch[1:], valeur) if ch and ch[0] == "note" else _saisie(etat, PS._cas(etat), ch, valeur)
    except (ValueError, KeyError, IndexError, TypeError) as e:
        msg = f"Saisie refusée : {e}"
    if msg:
        etat.clear()
        etat.update(avant)
    return msg


def _saisie(etat: Dict, cas: Dict, ch: List, v) -> Optional[str]:
    k = tuple(ch)
    if k == ("plancher", "hourdis", "type_cat"):
        types = ET.types_hourdis(etat)
        if v not in types:
            return f"Type de hourdis inconnu : « {v} »"
        if v != cas["plancher"]["hourdis"].get("type_cat"):
            ET.appliquer_type_hourdis(cas, types[v])
        return None
    if k == ("plancher", "hourdis", "parts_annexe_C"):
        return _parts(cas, "" if v is None else str(v))
    if k in CHAMPS:
        d = cas
        for c in k[:-1]:
            d = d[c]
        actuel = d.get(k[-1])
        if CHAMPS[k]["sorte"] == "choix" and _meme_choix(CHAMPS[k], v, actuel):
            return None                                   # le même choix : rien ne change (l'écran d'origine ne rappelle rien)
        return _ecrire(d, k[-1], CHAMPS[k], v) or _coherence(cas, k)
    if k == ("selection",):
        refs = [f"rep:{r}" for r in _refs(etat, cas)]
        if v not in refs:
            return f"Appui inconnu : « {v} »"
        if v != PS._appui_coupe(cas, [r[4:] for r in refs]):          # l'appui déjà montré : rien ne change
            cas["selection"] = v
        return None
    if k == ("site", "balaye"):
        if v not in [c["ref"] for c in cas["charges"] if c["type"] == "engin"]:
            return f"Engin inconnu : « {v} »"
        if v != PS._balaye(cas):                                       # l'engin déjà balayé : rien ne change
            cas["site"]["balaye"] = v
        return None
    if ch[0] == "charges":
        return _saisie_charge(etat, cas, ch[1:], v)
    if ch[0] == "appuis":
        return _saisie_appui(etat, cas, ch[1], ch[2], v)
    if ch[0] == "filieres":
        return _saisie_filiere(etat, cas, ch[1], ch[2:], v)
    if k == ("proposition", "+"):
        r = _calculer(etat, cas)
        if "res" not in r:
            return "Proposition impossible : " + r.get("erreur", "calcul refusé")
        prop = OP.proposer_filiere(etat, cas, r["res"], r["plancher"], r["index"])
        prop["empreinte"] = PS._empreinte(cas)
        cas["site"]["proposition"] = prop
        return None
    if k == ("proposition", "appliquer"):
        prop = cas["site"].get("proposition")
        if not prop or prop.get("empreinte") != PS._empreinte(cas) or not prop.get("trouve"):
            return "Aucune proposition à appliquer (le cas a changé depuis : relancer la proposition)"
        _ids_libres(cas, prop)
        OP.appliquer_proposition(cas, prop)
        cas["site"]["proposition"] = None
        return None
    return f"Champ inconnu : {'/'.join(map(str, ch))}"


def _parts(cas: Dict, s: str) -> Optional[str]:
    """« Parts annexe C » : lues par ``operations.lire_parts_annexe_c`` — « 0:0,5 ; 1:0,25 », la virgule ou le point
    décimal, l'ancienne écriture « 0:0.5, 1:0.25 » comprise (lot DH, K4.2) ; un couple illisible ou négatif est REFUSÉ."""
    try:
        parts = OP.lire_parts_annexe_c(s)
    except ValueError:
        return f"Parts annexe C illisibles : « {s} » — écrire « {PS.EXEMPLE_PARTS} » (couples « rang:part » séparés par « ; »)"
    msg = _erreur_parts(parts)
    if msg:
        return msg
    cas["plancher"]["hourdis"]["parts_annexe_C"] = {str(k): p for k, p in parts.items()} if parts else None
    return _coherence(cas, ("plancher", "hourdis", "parts_annexe_C"))


def _erreur_parts(parts: Optional[Dict[int, float]]) -> Optional[str]:
    """Pourquoi des parts de l'annexe C sont refusées, à la saisie comme dans une note ouverte ; None si elles sont justes."""
    if parts and any(k < 0 or p < 0 for k, p in parts.items()):
        return "Parts annexe C : rangs et parts positifs ou nuls"
    if parts:
        # audit du 28/11/2026 (F10, PL-E09) : le moteur compte chaque rang k ≥ 1 DES DEUX CÔTÉS et renormalise en silence —
        # « 0:0.6 ; 1:0.3 ; 2:0.1 » (somme 1,4) donnait 0,43 à l'élément chargé au lieu de 0,6, « 1:0.25 » ne lui laissait
        # rien, « 0:1 ; 3:1 » envoyait la charge trois éléments plus loin
        if parts.get(0, 0.0) <= 0.0:
            return f"Parts annexe C : la part de l'élément chargé (rang 0) est obligatoire et positive — écrire « {PS.EXEMPLE_PARTS} »"
        rangs = sorted(parts)
        if rangs != list(range(len(rangs))):
            return f"Parts annexe C : rangs consécutifs à partir de 0 (lus : {', '.join(map(str, rangs))})"
        if any(parts[k + 1] > parts[k] + 1e-12 for k in rangs[:-1]):
            return "Parts annexe C : une part ne croît pas avec le rang (l'élément chargé porte le plus)"
        somme = parts[0] + 2.0 * sum(parts[k] for k in rangs[1:])
        if abs(somme - 1.0) > 0.01:
            return (f"Parts annexe C : part 0 + 2 × (somme des voisins) = {C.nb(somme, 3)}, il faut 1 — chaque voisin compte des "
                    f"DEUX côtés (« {PS.EXEMPLE_PARTS} » : 0,5 + 2 × 0,25 = 1)")
    return None


def _ids_libres(cas: Dict, prop: Dict) -> None:
    """Défaut de l'écran d'origine : une deuxième proposition reprend l'identifiant « F1p0 » d'une filière déjà
    appliquée (ref_libre ne connaît que « F1 ») et crée une filière fantôme. Le site donne un identifiant libre."""
    pris = {f["id"] for f in cas.get("filieres", [])} | {c["ref"] for c in cas["charges"]}
    for f in prop["filieres"]:
        if f["id"] in pris:
            n, neuf = 1, f["id"]
            while neuf in pris:
                n += 1
                neuf = f"F{n}p{f['id'].split('p')[-1]}"
            for rp in prop["repartiteurs"].values():
                if rp.get("id") == f["id"]:
                    rp["id"] = neuf
            f["id"] = neuf
        pris.add(f["id"])


def _champ_charge(ref: str, nom: str) -> Dict:
    """Le champ de la charge d'un appui d'engin (E1.P1)."""
    return _S("nombre", f"Charge de {ref}.{nom}", "kN", mini=0.0)


def _saisie_charge(etat: Dict, cas: Dict, ch: List, v) -> Optional[str]:
    if ch == ["+"]:
        if v not in ("ponctuel", "lineaire", "surfacique"):
            return f"Charge inconnue : « {v} »"
        ET.ajouter_charge(etat, cas, v)
        return None
    if ch == ["+engin"]:
        if v not in ET.gabarits(etat):
            return f"Engin inconnu : « {v} »"
        ET.ajouter_engin(etat, cas, v)
        return None
    c = cas["charges"][ch[0]]
    if ch[1] == "-":
        ET._action_charge(cas, c, "Supprimer")
        return None
    if ch[1] == "dupliquer":
        ET._action_charge(cas, c, "Dupliquer")
        return None
    if ch[1] == "P" and c["type"] == "engin":
        gab = ET.gabarits(etat)[c["gabarit"]]
        nom = gab["appuis"][ch[2]]["nom"]
        return _ecrire(c.setdefault("P", {}), nom, _champ_charge(c["ref"], nom), v)
    spec = CHAMPS_CHARGE[c["type"]].get(ch[1])
    if spec is None:
        return f"Champ inconnu : {ch[1]}"
    if spec["sorte"] == "choix" and _meme_choix(spec, v, c.get(ch[1])):
        return None
    msg = _ecrire(c, ch[1], spec, v)
    if msg is None and c["type"] == "surfacique":
        n = math.ceil(c["lx"] / PAS.pas_surfacique - 1e-9) * math.ceil(c["ly"] / PAS.pas_surfacique - 1e-9)
        if n > LIMITES["morceaux_stock"]:
            msg = (f"Stock de {C.nb(c['lx'])}{C.NBSP}×{C.NBSP}{C.nb(c['ly'])}{C.NBSP}m : {n} charges de {C.nb(PAS.pas_surfacique)} m à calculer, au plus "
                   f"{LIMITES['morceaux_stock']} — une charge répartie sur tout le plancher se saisit en « charges présentes » (section 1)")
    return msg


PART_TRANCHANT_MIN = 0.5             # sans parts de l'annexe C : l'élément chargé garde au moins la moitié de la réaction


def _coherence(cas: Dict, k: Tuple) -> Optional[str]:
    """Ce qu'une saisie ne peut pas rendre incohérent : la hauteur utile d'une dalle reste sous son épaisseur (l'écran
    d'origine acceptait d ≥ h, et le moment admissible grandissait avec d : non conservatif) ; f_ck(t) a sa classe de béton ;
    l'élément chargé ne garde jamais moins de tranchant que sa part de flexion dans l'annexe C (24/12/2026 : à 0, il en portait moins
    que ses voisins)."""
    dl = cas["plancher"][k[1]] if len(k) == 3 and k[:2] in (("plancher", "dalle"), ("plancher", "predalle")) else None
    if dl and k[2] in ("h", "d") and not dl["d"] < dl["h"]:
        return f"Hauteur utile d = {C.nb(dl['d'])} m : elle doit rester sous l'épaisseur h = {C.nb(dl['h'])} m"
    if dl and k[2] == "fck_t" and dl["fck_t"] is not None and RS.classe_pour_fck(dl["fck_t"]) is None:
        mini = min(RS.BETON.items(), key=lambda kv: kv[1]["fck"])
        return f"fck(t) = {C.nb(dl['fck_t'])} MPa : sous la plus petite classe ({mini[0]}, fck = {C.nb(mini[1]['fck'])} MPa)"
    if k in (("params", "part_tranchant_element"), ("plancher", "hourdis", "parts_annexe_C")):
        parts, ptr = cas["plancher"]["hourdis"]["parts_annexe_C"], cas["params"]["part_tranchant_element"]
        mini = min((parts or {}).get("0", PART_TRANCHANT_MIN), 1.0)       # (≤ 1 : la note d'un fichier faux reste corrigeable)
        if ptr < mini - 1e-9:
            return (f"Part du tranchant : au moins {C.nb(mini, 3)}, " + ("la part de l'élément chargé dans l'annexe C" if parts else
                                                                         "sur l'élément chargé") + f" (saisi : {C.nb(ptr, 6)})")
    return None


def hors_bornes(etat: Dict, cas: Dict) -> List[Tuple[str, bool]]:
    """Les valeurs du cas que l'écran REFUSE à la saisie, venues d'un fichier (une note ancienne, ou retouchée) : [(le message de la
    saisie, une longueur ?)]. Les tables et les règles de la saisie (24/12/2026 : γQ = 0,5 ou d > h se relisaient sans un mot et
    donnaient un taux), sur ce que le calcul de ce cas emploie : le plancher de son type, les hypothèses, les charges, les filières et
    les fiches sous elles."""
    out: List[Tuple[str, bool]] = []
    faux = set()

    def voir(spec, v, qui="", ch=None):
        if spec["sorte"] in ("nombre", "nul", "entier") and isinstance(v, (int, float)) and not isinstance(v, bool):
            msg = _hors_borne(spec, v * spec["ech"])
            if msg:
                out.append((qui + msg, spec["unite"] in ("m", "mm")))
                faux.add(ch)
    pl, t = cas["plancher"], cas["plancher"]["type"]
    for ch, spec in {**CHAMPS, **CHAMPS_FICHIER}.items():
        if ch[0] not in ("plancher", "params") or (len(ch) > 2 and (ch[1] != t or (ch[2] in CHAMPS_CHAPE and not pl[t]["chape"]["oui"]))):
            continue
        d = cas
        for c in ch:
            d = d[c]
        voir(spec, d, ch=ch)
    if t == "hourdis":
        parts, ptr = pl[t]["parts_annexe_C"], ("params", "part_tranchant_element")
        regles = [(_erreur_parts({int(k): p for k, p in parts.items()} if parts else None) or (None if ptr in faux else _coherence(cas, ptr)), False)]
    else:
        regles = [(_coherence(cas, ("plancher", t, k)), k == "d") for k, lus in (("d", "hd"), ("fck_t", ("fck_t",)))
                  if not faux & {("plancher", t, x) for x in lus}]
    out += [(msg, longueur) for msg, longueur in regles if msg]
    gabs, dispo = ET.gabarits(etat), ET.repartiteurs_disponibles(etat)
    for c in cas["charges"]:
        for k, spec in {**CHAMPS_CHARGE[c["type"]], **CHAMPS_CHARGE_FICHIER.get(c["type"], {})}.items():
            voir(spec, c.get(k), f"{c['ref']}, ")
        for nom, P in (c.get("P") or {}).items() if c["type"] == "engin" else ():
            voir(_champ_charge(c["ref"], nom), P)
    for f in cas["filieres"]:
        for k, spec in CHAMPS_FIL.items():
            voir(spec, f.get(k), f"{f['id']}, ")
    for nom in dict.fromkeys(c["gabarit"] for c in cas["charges"] if c["type"] == "engin"):
        for k in ("a", "b", "P", "phi"):                      # (une fois par valeur fausse, avec les appuis qui la portent)
            par: Dict[float, List[str]] = {}
            for a in gabs[nom]["appuis"]:
                par.setdefault(a.get(k), []).append(a["nom"])
            for v, appuis in par.items():
                voir(CHAMPS_APPUI_FICHE[k], v, f"fiche « {nom} », {', '.join(appuis)}, ")
    for nom in dict.fromkeys([rp["nom"] for rp in cas["repartiteurs"].values() if rp["type"] == "plateau"] + [f["nom"] for f in cas["filieres"]]):
        d = dispo.get(nom, {})
        sec = d.get("section") or {}
        for k, v in (("f", d.get("f")), ("E", d.get("E")), ("masse", d.get("masse")), ("t", d.get("t")), ("A", d.get("A", sec.get("b"))),
                     ("B", d.get("Bp", sec.get("h"))), ("p_adm_declare", d.get("p_adm_declare"))):
            voir(CHAMPS_FICHE_REP[k], v, f"fiche « {nom} », ")
    return out


def _refs(etat: Dict, cas: Dict) -> List[str]:
    """Les appuis du cas (engins et étançons), dans l'ordre du moteur ; [] si le cas ne se construit pas."""
    r = _calculer(etat, cas, verifier=False)
    return list(r["index"]["empreintes"]) if "index" in r else []


def _saisie_appui(etat: Dict, cas: Dict, i: int, champ: str, v) -> Optional[str]:
    refs = _refs(etat, cas)
    ref = refs[i]
    if champ == "repartiteur":
        v = str(v)
        if v == PS._choix_repartiteur(cas, ref):
            return None
        dispo = ET.repartiteurs_disponibles(etat)
        if v == "aucun":
            ET.regler_repartiteur(etat, cas, ref, "type", "aucun")
        elif v.startswith("plateau:"):
            nom = v[len("plateau:"):]
            if dispo.get(nom, {}).get("type") != "plateau":
                return f"Plateau inconnu : « {nom} »"
            if (cas["repartiteurs"].get(ref) or {}).get("type") != "plateau":
                ET.regler_repartiteur(etat, cas, ref, "type", "plateau")
            ET.regler_repartiteur(etat, cas, ref, "element", nom)
        elif v == "filiere:nouvelle":
            ET.regler_repartiteur(etat, cas, ref, "type", "filiere")
        elif v.startswith("filiere:"):
            fid = v[len("filiere:"):]
            if fid not in [f["id"] for f in cas.get("filieres", [])]:
                return f"Filière inconnue : « {fid} »"
            cas["repartiteurs"][ref] = {"type": "filiere", "id": fid}
        else:
            return f"Répartiteur inconnu : « {v} »"
        return None
    if champ == "idem":
        ET.regler_repartiteur(etat, cas, ref, "idem", "oui")
        return None
    if champ in ("dx", "dy"):
        rp = cas["repartiteurs"].get(ref)
        if not rp or rp["type"] != "plateau":
            return f"Pas de plateau sous {ref}"
        return _ecrire(rp, champ, _S("nombre", "Décalage", "m"), v)
    return f"Champ inconnu : {champ}"


def _saisie_filiere(etat: Dict, cas: Dict, i: int, ch: List, v) -> Optional[str]:
    f = cas["filieres"][i]
    if ch == ["-"]:
        ET.supprimer_filiere(cas, f["id"])
        return None
    if ch[0] == "nom":
        dispo = ET.repartiteurs_disponibles(etat)
        if dispo.get(v, {}).get("type") != "filiere":
            return f"Élément de filière inconnu : « {v} »"
        f["nom"] = v
        return None
    if ch[0] == "porte":
        ref = _refs(etat, cas)[ch[1]]
        lie = (cas["repartiteurs"].get(ref) or {}).get("id") == f["id"]
        if bool(v) and not lie:
            cas["repartiteurs"][ref] = {"type": "filiere", "id": f["id"]}
        elif not bool(v) and lie:
            cas["repartiteurs"].pop(ref, None)
        return None
    spec = CHAMPS_FIL.get(ch[0])
    if spec is None:
        return f"Champ inconnu : {ch[0]}"
    if spec["sorte"] == "choix" and _meme_choix(spec, v, f.get(ch[0])):
        return None
    return _ecrire(f, ch[0], spec, v)


def _note(etat: Dict, ch: List, v) -> Optional[str]:
    """Les saisies de la NOTE : brouillons des fiches, leur enregistrement."""
    s = etat["site"]
    cas = PS._cas(etat)
    if ch == ["nom_fiche_hourdis"]:
        s["nom_fiche_hourdis"] = "" if v is None else str(v)
        return None
    if ch == ["fiche_hourdis", "enregistrer"]:
        nom = s["nom_fiche_hourdis"].strip()
        if not nom:
            return "Donner un nom à la fiche"
        ET.ajouter_fiche_hourdis(etat, cas, nom)
        s["nom_fiche_hourdis"] = ""
        return None
    if ch[0] == "fiche_engin":
        fe = s["fiche_engin"]
        if ch[1:] == ["enregistrer"]:
            return _enregistrer_engin(etat, fe)
        if ch[1] == "appuis":
            if ch[2:] == ["+"]:
                fe["appuis"].append({"nom": f"P{len(fe['appuis']) + 1}", "dx": 0.0, "dy": 0.0, "a": 0.3, "b": 0.3, "P": 0.0, "phi": 1.0})
                return None
            if ch[3:] == ["-"]:
                if len(fe["appuis"]) <= 1:
                    return "Il faut au moins un appui"
                del fe["appuis"][ch[2]]
                return None
            return _ecrire(fe["appuis"][ch[2]], ch[3], CHAMPS_APPUI_FICHE[ch[3]], v)
        spec = CHAMPS_FICHE_ENGIN[ch[1]]
        if spec["sorte"] == "choix" and _meme_choix(spec, v, fe[ch[1]]):
            return None
        return _ecrire(fe, ch[1], spec, v)
    if ch[0] == "fiche_rep":
        fr_ = s["fiche_rep"]
        if ch[1:] == ["enregistrer"]:
            return _enregistrer_rep(etat, fr_)
        if ch[1] == "profil":
            if v != OP.RECTANGLE and v not in BIB.profils():
                return f"Profilé inconnu : « {v} »"
            fr_["profil"] = v
            return None
        spec = CHAMPS_FICHE_REP[ch[1]]
        if spec["sorte"] == "choix" and _meme_choix(spec, v, fr_[ch[1]]):
            return None
        msg = _ecrire(fr_, ch[1], spec, v)
        if msg is None and ch[1] == "materiau":
            fr_["E"] = BIB.module_E(fr_["materiau"])       # E suit le matériau, comme f_y la nuance ; vide (OSB, « Autre ») : à saisir
        return msg
    return f"Champ inconnu : note/{'/'.join(map(str, ch))}"


def _enregistrer_engin(etat: Dict, fe: Dict) -> Optional[str]:
    noms = [a["nom"].strip() for a in fe["appuis"]]
    if not fe["nom"].strip():
        return "Un nom est nécessaire."
    if any(not n for n in noms) or len(set(noms)) != len(noms):
        return "Chaque appui a un nom, différent des autres"
    fiche = OP.fiche_engin(fe["nom"], fe["type_appuis"], fe["longueur"], fe["largeur"], fe["fleche"], fe["appuis"], fe["source"])
    etat["fiches"]["engins"].append(fiche)
    etat["site"]["fiche_engin"] = _site_defaut()["fiche_engin"]
    return None


def _enregistrer_rep(etat: Dict, fr_: Dict) -> Optional[str]:
    if not fr_["nom"].strip():
        return "Un nom est nécessaire."
    nom = fr_["nom"].strip()
    livres = {k for k, d in ET.repartiteurs_disponibles(etat).items() if d.get("origine") != "fiche"}
    if nom in livres:
        return f"« {nom} » est déjà un élément de la bibliothèque livrée : choisir un autre nom"
    autre = next((d for d in etat["fiches"]["repartiteurs"] if d["nom"] == nom and d.get("type") != fr_["type"]), None)
    if autre:
        return f"« {nom} » est déjà une fiche d'un autre type : choisir un autre nom"
    if fr_["type"] == "filiere" and not fr_["E"]:
        return f"Module E de la filière à renseigner ({fr_['materiau']}) : sa raideur partage la charge entre les éléments."
    fiche = OP.fiche_repartiteur(fr_["type"], fr_["nom"], fr_["materiau"], fr_["f"], fr_["E"], fr_["masse"], fr_["source"],
                                 fr_["A"], fr_["B"], fr_["t"], fr_["profil"], fr_["rigide_declare"], fr_["p_adm_declare"])
    etat["fiches"]["repartiteurs"].append(fiche)
    etat["site"]["fiche_rep"] = dict(OP.FICHE_REP_DEFAUT, type=fr_["type"])
    return None


# ------------------------------------------------------------------ le calcul
def _noms_fiches(etat: Dict) -> Tuple[str, ...]:
    """Les NOMS de fiches qu'une phrase du moteur peut citer et dont un nombre se grouperait (« Plaque de grue composite · 1000 × 1000 ·
    déclarée rigide », « Panneau OSB/3 · 1250 × 625 × 18 », une fiche de la note) : la phrase les écrit comme la liste et le sélecteur
    (``commun.phrase``, ``noms``)."""
    noms = [n for n in ET.repartiteurs_disponibles(etat) if re.search(r"\d{4}", n)]
    return tuple(dict.fromkeys(noms + [PS._court(n) for n in noms]))            # (le nom entier, et son bref : « Plaque 1000 × 1000 »)


def _calculer(etat: Dict, cas: Dict, verifier: bool = True) -> Dict:
    """Le moteur sur un cas : (plancher, charges, répartiteurs, paramètres, index) d'``etat.construire`` puis
    ``verification.verifier`` — exactement l'enchaînement de l'écran d'origine. Une donnée qui empêche la construction
    (l'écran d'origine s'arrêtait sur « Donnée manquante ») rend {"erreur": …}. Une valeur hors de son domaine, venue d'un
    fichier (``hors_bornes``), aussi : aucun calcul tant qu'elle n'est pas corrigée."""
    fautes = hors_bornes(etat, cas) if verifier else []
    a_corriger = f"À corriger avant le calcul : {' ; '.join(m for m, _ in fautes)}." if fautes else ""
    try:
        plancher, charges, reps, params, index = ET.construire(etat, cas)
    except Exception as e:  # noqa: BLE001 — une note qui ne se construit pas se DIT, l'écran reste utilisable
        return {"erreur": a_corriger or f"Donnée manquante : {motif_calcul(etat, cas, e)}", "a_corriger": bool(fautes)}
    # les AVIS : une fiche d'acier enregistrée avec le nombre du nom quand la table donne moins, deux pièces à la même place
    out = {"plancher": plancher, "charges": charges, "reps": reps, "params": params, "index": index,
           "avis": ET.avis(etat, cas, index), "noms": _noms_fiches(etat)}
    if fautes:                                 # (une longueur fausse ne se dessine pas non plus)
        out.update(erreur=a_corriger, a_corriger=True, sans_dessin=any(longueur for _, longueur in fautes))
    elif verifier:
        try:
            out["res"] = V.verifier(plancher, charges, reps, params)
        except Exception as e:  # noqa: BLE001 — l'écran d'origine s'arrêtait sur l'exception
            out["erreur"] = f"Calcul impossible : {motif_calcul(etat, cas, e)}"
    return out


# les messages de PYTHON (en anglais) d'une conversion de nombre ratée : ils ne s'écrivent jamais à l'écran
_MOTIFS_PYTHON = ("could not convert", "invalid literal", "unsupported operand")


def motif_calcul(etat: Dict, cas: Dict, e: Exception) -> str:
    """Ce que « Calcul impossible » (ou « Donnée manquante », à la construction) dit, en FRANÇAIS (lot B, brief v12
    § 19.2) : une fiche employée dont une donnée n'est pas un nombre (« la fiche « Tôle abc » a une résistance f illisible
    (« abc ») : à corriger dans la fiche ») ; une autre erreur de type ou de conversion (un message de Python, en
    anglais) : une phrase générale ; sinon le message du moteur, déjà en français."""
    illisibles = ET.fiches_illisibles(etat, cas)
    if illisibles:
        return " ; ".join(illisibles) + " : à corriger dans la fiche."
    if isinstance(e, TypeError) or (isinstance(e, ValueError) and any(m in str(e) for m in _MOTIFS_PYTHON)):
        return "une donnée de la note n'est pas un nombre (fichier modifié à la main ?)."
    return str(e)


def _taux(res: Optional[Dict]) -> Optional[float]:
    if not res or res.get("statut") in (None, "refus"):
        return None
    return res.get("taux_max")


def _niveau_entete(res: Dict) -> str:
    """Le niveau d'un cas dans la pastille de l'en-tête. L'écran d'origine passe tout le cas en « attention » quand une HYPOTHÈSE
    l'est (P-8 : étais en place, charges reportées sur l'étage inférieur non modélisé) : le site le dit aussi, quel que soit le
    taux — et même pour une note d'un seul cas (le verdict, lui, ne colore que le taux)."""
    niv = PR._niveau(res)
    return "f" if niv == "p" and any(v["famille"] == "hypothese" and v["statut"] == "attention" for v in res["verifications"]) else niv


def resume_note(etat: Dict, resultats: List[Dict]) -> Dict:
    """Le résumé de la NOTE : le PIRE de ses cas (``C.pire_niveau`` : un cas impossible, à compléter ou non conforme passe
    devant un cas conforme), le plus chargé à niveau égal ; le taux est le sien quand il n'est pas conforme, sinon celui du
    cas le plus chargé ; aucun taux tant qu'une valeur d'un cas est à corriger."""
    if any((r or {}).get("a_corriger") for r in resultats):
        return {"taux": None, "niveau": "x", "statut": "Calcul impossible", "gouvernant": ""}
    niv = C.pire_niveau(PR._niveau(r) for r in resultats)
    t, i = max((_taux(r) or 0.0, i) for i, r in enumerate(resultats) if PR._niveau(r) == niv)
    if niv != "r":
        t = max((x for x in map(_taux, resultats) if x is not None), default=None)
    g = resultats[i].get("gouverne") or {}
    gouv = f"{etat['cas'][i]['nom']} · {g.get('famille', '').capitalize()} · {MET.nom_ligne(g) if g else ''}".rstrip(" ·")
    return {"taux": C.pct(t), "niveau": niv, "statut": C.STATUTS[niv][1], "gouvernant": gouv if g or len(resultats) > 1 else ""}


def elements(etat: Dict, resultats: List[Dict]) -> str:
    """Rien : les cas de la note sont la LIGNE de l'élément, en tête de la colonne de gauche (``arbre``)."""
    return ""


def arbre(etat: Dict, calc: Dict) -> str:
    """La colonne de gauche COMPACTE (api_web/etabli_compact.arbre_compact, la même que la poutre) : la ligne du cas
    ouvert (son nom, qu'un clic modifie ; la liste des cas de la note ; copier, supprimer), que l'écran pose dans
    l'en-tête du panneau, puis ses sept rubriques."""
    noms = [(c["nom"] or f"C{i + 1}", PS._dims(c), False) for i, c in enumerate(etat["cas"])]
    return E.arbre(GENRE, noms, etat["actif"], PS.formulaire(etat, calc), "casplancher", compact=True)


def resultat(etat: Dict) -> Dict:
    """Le calcul du cas ouvert et sa mise en forme : la tête (le nom du cas ; le plancher), le verdict, les alertes qui se
    lisent AVANT les lignes, le bloc « Vérifications » (une ligne par famille), un bloc par engin (ses appuis) et celui des
    étançons, les messages ; les fenêtres de calcul, les vues sous leur en-tête technique, la colonne de gauche."""
    cas = PS._cas(etat)
    calc = _calculer(etat, cas)
    resultats = [r.get("res") or {"statut": None, "a_corriger": r.get("a_corriger", False)}
                 for r in (calc if k == etat["actif"] else _calculer(etat, c) for k, c in enumerate(etat["cas"]))]
    res = calc.get("res")
    tot = OP.total_charges(cas)
    blocs = ""
    if res and res["statut"] != "refus":
        t = res["taux_max"]
        niv = PR._niveau(res)
        fam, fens = PR._lignes_familles(calc)
        # la fenêtre qu'ouvre « tout le calcul » : celle de la vérification qui gouverne, sinon la première qui existe
        g = res.get("gouverne") or {}
        v_g = next((x for x in res["verifications"] if x["famille"] == g.get("famille") and x["objet"] == g.get("objet")), None)
        f_g = (PR._calcul_de(g["famille"], v_g, calc) if v_g else "") or next((k for k in fens if k), "")
        k = 0
        appuis = list(PR._blocs_appuis(etat, cas, calc))
        seul = bool(fam) + len(appuis) == 1
        if fam:
            p = calc["params"]
            nature = getattr(calc["plancher"], "nature", "service")
            regle = (f"ELU · γ<sub>G</sub> = {C.nb(p.gamma_G)} · γ<sub>Q</sub> = {C.nb(p.gamma_Q)}" if nature == "Rd"
                     else "valeurs admissibles de service · coefficients 1")
            blocs += E.bloc(k, "Vérifications", PR.CLASSES_BLOC.get(niv, "inc"), PR._etat_bloc(t, niv, seul), regle, fam, theme=True, calcul=f_g)
            k += 1
        for titre, rows, tb, cal, quoi, nb in appuis:
            blocs += E.bloc(k, titre, PR.CLASSES_BLOC.get(nb, "inc"), PR._etat_bloc(tb, nb, seul), quoi, rows, theme=True, calcul=cal or f_g)
            k += 1
    # l'en-tête dit l'état de la NOTE : le pire de ses cas, qu'il soit ouvert ou non
    niv_note = C.pire_niveau(_niveau_entete(r) for r in resultats)
    # (25/12/2026) le MOT du verdict du cas ouvert, à droite de son nom ; au téléphone il ne se répète pas quand c'est
    # aussi celui de la note (``resume_note`` : le même niveau), que dit la barre du haut
    resume = resume_note(etat, resultats)
    niv_c = PR._niveau(resultats[etat["actif"]])
    # (25/12/2026, lot 3 — une information se lit UNE fois) un cas SEUL dit son mot dans la tête, à droite de son nom : l'en-tête
    # des résultats, trente pixels au-dessus, ne le redit pas. Il reste écrit dès deux cas (l'état de la NOTE), et pour un cas
    # seul dont une HYPOTHÈSE est en attention (P-8 : « Conforme, attention » — un autre mot que celui de la tête, qui ne lit
    # que le taux)
    statut = C.statut(niv_note) if len(resultats) > 1 or niv_note != niv_c else ""
    sans_calcul = not res or res["statut"] == "refus"
    tete = E.tete_resultats(C.esc(cas["nom"] or "Cas"), C.esc(OP.resume_plancher(cas)),
                            C.verdict_mot(niv_c, None if sans_calcul else C.pct(res["taux_max"])), redit=niv_c == resume["niveau"]) + C.longueurs_a_ressaisir(_positions(cas))
    pied = ""         # (25/11/2026 : plus de cadre au pied du résultat ; le total des engins se lit dans l'en-tête des vues)
    vues = PR._vues(etat, cas, calc)
    charges_txt = (f"{C.compte(len(cas['charges']), 'objet')} · {OP.fmt(tot, 0)} kN d'engins et d'étançons (charges de service)"
                   if cas["charges"] else "aucune charge posée")
    for v in vues:
        v["entete"] = E.entete(v["titre"], C.esc(OP.resume_plancher(cas)), [charges_txt], None, v.get("legende", ""))
    corps = f'<div class="et-blocs">{blocs}</div>' if blocs else ""
    return {"resultat": f'<div class="pbody">{tete}{PR._verdict(calc)}{PR._alertes(etat, cas, calc)}{corps}{PR._messages(cas, calc)}</div>{pied}',
            "volets": PR._fenetres(cas, calc), "vues": vues, "phrase": "", "statut_html": statut, "resume": resume,
            "donnees": arbre(etat, calc), "elements": elements(etat, resultats)}


# ------------------------------------------------------------------ la note PDF
# le générateur VALIDÉ de l'écran Streamlit (plancher/charges/note.py), deux pages par cas (api_web/note_cas.py) ; sa
# page 2 reçoit l'échelle du plan de la page 1 ; l'identification imprimée est celle de la note du site (celle de chaque
# cas dans l'état, « identification », venue de Streamlit, ne s'imprime pas et ne se montre plus)
NOTE = NC.Generateur("plancher.charges.note", "Charges sur plancher", lambda n1: (n1.echelle_plan,),
                     ("plancher/charges/note.py", "plancher/charges/peintre.py"))


def telecharger(etat: Dict, quoi: str, infos: Optional[Dict] = None) -> Optional[Dict]:
    """« note_pdf » : la note de calcul PDF de TOUTE la note (chaque cas, deux pages), faite par le générateur validé de
    l'écran Streamlit ; ``infos`` : le nom, le chantier, l'indice et la date de la note du site. Un cas que le moteur ne
    sait pas construire ou pas vérifier (l'écran le dit : « Donnée manquante : … », « Calcul impossible : … ») arrête la
    note, avec le même message."""
    if quoi != "note_pdf":
        return None
    for i, cas in enumerate(etat["cas"]):
        err = _calculer(etat, cas).get("erreur")
        if err:
            raise ValueError(f"Cas « {cas.get('nom') or f'Cas {i + 1}'} » : {err} — la note PDF n'est pas préparée.")
    return NC.fichier(NOTE, etat, infos)


# ------------------------------------------------------------------ les sélecteurs : répartiteur d'un appui, profilé d'une filière
def _options_selecteur(etat: Dict, cas: Dict, role: str) -> List[Tuple[str, str, float, str]]:
    """Les lignes d'un sélecteur : (nom affiché, valeur à saisir, masse en kg, propriétés) — triées par masse."""
    dispo = ET.repartiteurs_disponibles(etat)
    if role.startswith("rep-"):
        out = [(PS.SANS, "aucun", 0.0, "l'appui charge le plancher directement")]
        noms = [(n, d) for n, d in dispo.items() if d.get("type") == "plateau"]
        courts = [PS._court(n) for n, _ in noms]
        for (n, d), c in zip(noms, courts):
            # une donnée illisible d'une fiche (f = « abc ») s'écrit telle quelle (DP._nombre) : le sélecteur s'ouvre
            f = OP.resistance_plateau(d, lambda v: f"f = {DP._nombre(v, PF._d)} MPa")
            dims = " × ".join(C.esc(DP._nombre(d.get(k, 0), lambda x: C.saisie(x, 0, 3))) for k in ("A", "Bp", "t"))
            out.append((c if courts.count(c) == 1 else n, f"plateau:{n}", _masse(d),
                        f"{dims} mm · {C.esc(f)} · {C.esc(d.get('origine', ''))}"))
        for f in cas.get("filieres", []):
            d = dispo.get(f["nom"], {})
            out.append((f"Filière {f['id']} · {PS._court(f['nom'])}", f"filiere:{f['id']}", _masse(d) * f["longueur"],
                        f"{C.esc(f['nom'])} · L = {PF._m(f['longueur'])} m · centrée en x = {PF._m(f['x'])}, y = {PF._m(f['y'])} m"))
        return sorted(out, key=lambda o: (o[2], o[0]))
    out = []
    for n, d in dispo.items():
        if d.get("type") == "filiere":
            sec = d.get("section", {})
            prop = (f"I<sub>y</sub> = {C.fr(BIB.profils()[n]['Iy'], 0)} cm⁴ · W<sub>el</sub> = {C.fr(BIB.profils()[n]['Wel'], 1)} cm³"
                    if d.get("origine") == "catalogue" else f"{C.esc(sec.get('profil') or 'rectangle sur champ')} · {C.esc(d.get('materiau', ''))}")
            out.append((n, n, _masse(d), prop))
    return sorted(out, key=lambda o: (o[2], o[0]))


def _masse(d: Dict) -> float:
    """La masse d'une fiche pour trier le sélecteur ; illisible (« abc », un fichier modifié à la main) : 0."""
    try:
        return float(d.get("masse") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _famille_profil(nom: str, d: Dict) -> str:
    if d.get("origine") != "catalogue":
        return "FICHE"
    return next((f for f in FAM_FIL if nom.startswith(f + " ")), "FICHE")


def _essayer(etat: Dict, chemin: List, valeur) -> Tuple[Dict, Dict]:
    """Le moteur sur une COPIE de la note où l'on a fait ce choix : (son résultat ou le refus, le cas copié)."""
    e = copy.deepcopy(etat)
    msg = modifier(e, chemin, valeur)
    if msg:
        return {"statut": "refus", "message": msg}, PS._cas(e)
    r = _calculer(e, PS._cas(e))
    return (r.get("res") or {"statut": "refus", "message": r.get("erreur", "")}), PS._cas(e)


def _taux_cible(res: Dict, cas: Dict, ref: Optional[str] = None, fid: Optional[str] = None) -> Tuple[Optional[float], bool, List[str]]:
    """Ce que le choix d'un répartiteur GOUVERNE (``_cible``) : les éléments chargés, l'effet local, la flexion du plateau ou de la
    filière. Rend (le plus grand taux, une ligne déclarée non conforme sans taux, les éléments)."""
    els, lignes = PR._cible(res, cas, ref, fid)
    ts = [e["taux"] for e in els] + [v["taux"] for v in lignes if v["taux"] is not None and v["statut"] in PF.CHIFFRES]
    return (max(ts) if ts else None), any(v["statut"] == "nok" for v in lignes), [e["nom"] for e in els]


def selecteur(etat: Dict, role: str, familles=None, froid: bool = True) -> str:
    """Le sélecteur du répartiteur d'un appui (« rep-<k> ») ou du profilé d'une filière (« fil-<i> ») : chaque ligne
    est CALCULÉE (le moteur sur une copie de la note), triée par masse ; le retenu (✓) et le plus léger qui ramène le
    système entier sous 100 % (★) sont marqués."""
    cas = PS._cas(etat)
    sorte, _, k = role.partition("-")
    k = int(k)
    dispo, noms = ET.repartiteurs_disponibles(etat), _noms_fiches(etat)
    if sorte == "rep":
        ref = _refs(etat, cas)[k]
        cur = PS._choix_repartiteur(cas, ref)
        chemin = ["appuis", k, "repartiteur"]
        a_lui = lambda objet: objet.endswith(f" sous {ref}")  # noqa: E731
        opts = _options_selecteur(etat, cas, role)
        titre, sous, filtres, unite = (f"Répartiteur sous {C.esc(ref)}", "triés par masse · taux des éléments chargés et de l'effet local sous l'appui",
                                       "", "kg")
    else:
        f = cas["filieres"][k]
        cur = f["nom"]
        chemin = ["filieres", k, "nom"]
        a_lui = lambda objet: objet.startswith(f"{f['id']} · ")  # noqa: E731
        fams = tuple(familles) if familles else FAM_FIL
        opts = [o for o in _options_selecteur(etat, cas, role) if _famille_profil(o[0], dispo.get(o[0], {})) in fams]
        titre, unite = f"Filière {C.esc(f['id'])} · profilé", "kg/m"
        sous = f"L = {PF._m(f['longueur'])} m · triés par masse · taux de la filière et des éléments qu'elle charge"
        filtres = "".join(f'<button type="button" class="fchip{" on" if x in fams else ""}" data-famille="{x}">{LIB_FAM_FIL[x]}</button>' for x in FAM_FIL)
    lignes, textes = [], []
    for nom, val, masse, prop in opts:
        r, c2 = _essayer(etat, chemin, val)
        ok = r.get("statut") in PF.CHIFFRES and r.get("taux_max") is not None
        t, nok, els = _taux_cible(r, c2, ref=ref) if sorte == "rep" and ok else (_taux_cible(r, c2, fid=cas["filieres"][k]["id"]) if ok else (None, False, []))
        ok = ok and t is not None
        # un choix qui laisse « à vérifier » l'élément qu'il charge (ou lui-même) ne « tient » pas : jamais l'étoile (24/12/2026)
        reserve = ok and any(v["objet"] in els or a_lui(v["objet"]) for v in r["a_verifier"])
        niv = ("r" if nok else "v" if reserve and C.niveau(t) != "r" else C.niveau(t)) if ok else "c"
        if not ok:
            textes.append("refusé" if r.get("statut") == "refus" else "—")
        g = r.get("gouverne") or {}
        prop2 = prop + (f" · charge {C.esc(', '.join(els))}" if els else "") + (
            f" · plancher entier {C.pc(C.pct(r['taux_max']))} % ({C.esc(g.get('famille', ''))} · {PS._html(g.get('objet', ''), noms)})" if ok and g else
            (f" · {C.esc(r.get('message', ''))}" if r.get("statut") == "refus" else "")) + (" · à vérifier" if reserve else "")
        lignes.append({"nom": nom, "col": C.fr(masse, 1), "taux": C.pct(min(t, 9.99)) if ok else 0, "niveau": niv, "cur": val == cur,
                       "opt": False, "prop": prop2, "_tient": ok and not nok and t <= 1.0 and not reserve})
    opt = next((li for li in lignes if li["_tient"]), None)
    if opt:
        opt["opt"] = True
    i_o = lignes.index(opt) if opt else 0
    i_c = next((i for i, li in enumerate(lignes) if li["cur"]), i_o)
    h = C.selecteur(role, titre, sous, filtres, lignes, max(0, min(i_o, i_c) - 4), unite, etoile="le plus léger qui tient")
    return PF._remplacer_puces(h, textes)


def choisir_section(etat: Dict, role: str, nom: str) -> None:
    """La ligne choisie dans un sélecteur : le répartiteur de l'appui, ou le profilé de la filière."""
    cas = PS._cas(etat)
    sorte, _, k = role.partition("-")
    k = int(k)
    opts = {o[0]: o[1] for o in _options_selecteur(etat, cas, role)}
    if nom not in opts:
        raise ValueError(f"choix inconnu : « {nom} »")
    chemin = ["appuis", k, "repartiteur"] if sorte == "rep" else ["filieres", k, "nom"]
    msg = modifier(etat, chemin, opts[nom])
    if msg:
        raise ValueError(msg)


# ------------------------------------------------------------------ des notes d'exemple (parcours, tests, captures)
def _faire(etat: Dict, *saisies) -> Dict:
    for chemin, valeur in saisies:
        msg = modifier(etat, chemin, valeur)
        if msg:
            raise ValueError(f"exemple : {'/'.join(map(str, chemin))} = {_lu(valeur)} refusé : {msg}")
    return etat


def exemple(sorte: str = "hourdis") -> Dict:
    """Une note complète, construite par les MÊMES saisies que l'écran : « hourdis » (télescopique rotatif sur
    plateaux, étançon sur filière, file d'étais, stock, chape, annexe C), « dalle » (télescopique à roues sur dalle
    coulée en place), « predalle » (prédalle sans chape durcie : refus nommé P-7)."""
    e = nouvel_etat()
    gabs = list(ET.gabarits(e))
    if sorte == "hourdis":
        # (la fiche générique d'abord : l'exemple saisit SES résistances, il ne retouche pas un type de catalogue)
        _faire(e, (["nom"], "C1 levage en rive"), (["plancher", "hourdis", "type_cat"], ET.TYPE_HOURDIS_GENERIQUE),
               (["plancher", "hourdis", "M_Rd"], "120"), (["plancher", "hourdis", "V_Rd"], "90"),
               (["plancher", "hourdis", "M_cr"], "60"), (["plancher", "hourdis", "p_loc_adm"], "1,5"),
               (["plancher", "hourdis", "parts_annexe_C"], PS.EXEMPLE_PARTS),
               (["charges", "+engin"], gabs[0]))
        for j in range(4):
            _faire(e, (["charges", 0, "P", j], 45 + 5 * j))
        _faire(e, (["appuis", 0, "repartiteur"], "plateau:" + next(n for n, d in ET.repartiteurs_disponibles(e).items() if d.get("type") == "plateau")),
               (["appuis", 0, "idem"], "1"), (["charges", "+"], "ponctuel"), (["charges", 1, "x"], "6,7"), (["charges", 1, "y"], "4,8"),
               (["charges", 1, "P"], "40"), (["appuis", 4, "repartiteur"], "filiere:nouvelle"),
               (["charges", "+"], "surfacique"), (["charges", 2, "x0"], "0,3"), (["charges", 2, "y0"], "0,3"), (["charges", 2, "lx"], "1,2"),
               (["charges", 2, "ly"], "1,2"), (["charges", 2, "q"], "8"))
    elif sorte == "dalle":
        _faire(e, (["nom"], "C2 dalle"), (["plancher", "type"], "dalle"), (["plancher", "L"], "5"), (["plancher", "dalle", "As_inf"], "1131"),
               (["charges", "+engin"], gabs[1]))
        for j in range(len(ET.gabarits(e)[gabs[1]]["appuis"])):
            _faire(e, (["charges", 0, "P", j], 20))
        _faire(e, (["appuis", 0, "repartiteur"], "plateau:Tôle acier S235 · 800 × 800 × 20"), (["appuis", 0, "idem"], "1"),
               (["charges", "+"], "lineaire"), (["charges", 1, "x"], "1,2"), (["charges", 1, "p"], "4"))
    elif sorte == "predalle":
        _faire(e, (["nom"], "C3 prédalle"), (["plancher", "type"], "predalle"), (["plancher", "predalle", "chape_durcie"], False),
               (["charges", "+"], "ponctuel"))
    else:
        raise ValueError(f"exemple inconnu : {sorte}")
    return e


def _parcours() -> List[Dict]:
    """Les requêtes propres au module (api_web/parcours.py) : les chemins que la note neuve n'ouvre pas — engins,
    plateaux, filières, sélecteurs, proposition, balayage, fiches."""
    h, d, p = exemple("hourdis"), exemple("dalle"), exemple("predalle")
    nok = copy.deepcopy(h)
    _faire(nok, (["appuis", 4, "repartiteur"], "aucun"), (["filieres", 0, "-"], "1"))
    prop = copy.deepcopy(nok)
    _faire(prop, (["proposition", "+"], "1"))
    out = [{"action": "calculer", "etat": x} for x in (h, d, p, nok, prop)]
    out += [{"action": "selecteur", "etat": h, "role": r} for r in ("rep-0", "rep-4", "fil-0")]
    out += [{"action": "selecteur", "etat": d, "role": "rep-0"}, {"action": "selecteur", "etat": h, "role": "fil-0", "familles": ["IPE"]}]
    out += [{"action": "choisir", "etat": h, "role": "rep-0", "nom": PS.SANS}, {"action": "choisir", "etat": h, "role": "fil-0", "nom": "HEB 160"},
            {"action": "choisir", "etat": d, "role": "rep-1", "nom": "Tôle 800 × 800 × 20"}]
    out += [{"action": "modifier", "etat": prop, "chemin": ["proposition", "appliquer"], "valeur": "1"},
            {"action": "modifier", "etat": h, "chemin": ["charges", 0, "dupliquer"], "valeur": "1"},
            {"action": "modifier", "etat": h, "chemin": ["charges", 0, "angle"], "valeur": "90"},
            {"action": "modifier", "etat": h, "chemin": ["selection"], "valeur": "rep:T1"},
            {"action": "modifier", "etat": d, "chemin": ["plancher", "type"], "valeur": "predalle"},
            {"action": "modifier", "etat": h, "chemin": ["plancher", "hourdis", "nature"], "valeur": "service"},
            {"action": "modifier", "etat": h, "chemin": ["plancher", "sens"], "valeur": "2"}]
    return out


def __getattr__(nom: str):
    """PARCOURS se construit à la demande (il calcule des notes d'exemple) : l'établi du navigateur n'en paie pas le prix
    à l'ouverture."""
    if nom == "PARCOURS":
        return _parcours()
    raise AttributeError(nom)
