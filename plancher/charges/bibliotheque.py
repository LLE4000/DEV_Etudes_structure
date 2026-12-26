# -*- coding: utf-8 -*-
"""Bibliothèques du module « Charges sur plancher » : gabarits d'engins,
types de hourdis, plateaux, filières. Sources uniques :

- ``plancher/donnees/engins.json``, ``hourdis.json``, ``plateaux.json`` :
  fiches livrées, GÉNÉRIQUES et nommées comme telles (P-13) ; chaque fiche
  porte ``source`` ; une charge par appui absente vaut 0 et bloque le calcul ;
- les types de hourdis des fabricants viennent des catalogues de
  l'application (``beton/donnees/hourdis``, lus par ``beton.hourdis.catalogue``) ;
- les profilés de filière viennent du catalogue ``acier/donnees/profiles.json`` de
  l'application (Iy en cm⁴, Wel en cm³, masse en kg/m), lu directement ;
- les nuances d'acier viennent de ``acier/donnees/bibliotheques.json``.

Les ajouts d'une étude vivent dans le fichier du cas (P-12) : ce module ne
réécrit jamais ses fichiers.
"""
import json
import os
from typing import Dict, List, Optional, Tuple

from acier import materiaux as MA
from acier.formats import F
from beton.hourdis import catalogue as KH
from bois.poutre import donnees as BD
from . import resistances as RS
from .modele import AppuiGabarit, Gabarit, Plateau, Filiere, Hourdis, Chape, RD, EN_TRAVERS, TOLERANCE_LARGEUR

_ICI = os.path.dirname(os.path.abspath(__file__))
_RACINE = os.path.dirname(os.path.dirname(_ICI))
_DONNEES = os.path.join(os.path.dirname(_ICI), "donnees")


def _lire(nom):
    with open(os.path.join(_DONNEES, nom), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _lire_racine(nom):
    with open(os.path.join(_RACINE, nom), "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------- engins
def gabarits(extra: Optional[List[Dict]] = None) -> Dict[str, Gabarit]:
    """Gabarits livrés + gabarits du cas (``extra`` : même forme JSON)."""
    out = {}
    for d in _lire("engins.json") + list(extra or []):
        out[d["nom"]] = gabarit_depuis(d)
    return out


def gabarit_depuis(d: Dict) -> Gabarit:
    appuis = [AppuiGabarit(a["nom"], a["dx"], a["dy"], a["a"], a["b"], a.get("P", 0.0), a.get("phi", 1.0))
              for a in d.get("appuis", [])]
    return Gabarit(d["nom"], d.get("type_appuis", "pieds"), appuis, d.get("source", ""),
                   bool(d.get("generique", True)), d.get("notes", ""))


# ---------------------------------------------------------------- hourdis
def types_hourdis(extra: Optional[List[Dict]] = None) -> Dict[str, Dict]:
    """Les types de hourdis, dans l'ordre d'un menu : la fiche GÉNÉRIQUE livrée (``hourdis.json``, à renseigner), les
    variantes des catalogues de fabricants (``beton/donnees/hourdis``, lus par ``beton.hourdis.catalogue`` — Ergon
    2018 : 53 variantes, valeurs de calcul par élément), puis les fiches du cas (``extra``) ; un nom repris remplace
    le précédent (une fiche du cas peut reprendre le nom d'un type du catalogue)."""
    out = {}
    for d in _lire("hourdis.json") + KH.fiches_plancher() + list(extra or []):
        out[d["nom"]] = d
    return out


def groupes_types_hourdis(extra: Optional[List[Dict]] = None) -> List[Tuple[Optional[str], List[str]]]:
    """Les noms de ``types_hourdis`` groupés pour un menu : la fiche générique (sans groupe), un groupe par profil de
    catalogue (« Ergon 2018 · SP 200 »), puis les fiches du cas (« Fiches de ce fichier ») ; un nom repris par une
    fiche du cas n'est montré qu'une fois, parmi les fiches du cas."""
    du_cas = list(dict.fromkeys(d["nom"] for d in (extra or [])))
    pris = set(du_cas)
    out = [(None, [d["nom"] for d in _lire("hourdis.json") if d["nom"] not in pris])]
    for titre, noms in KH.groupes_plancher():
        n = [x for x in noms if x not in pris]
        if n:
            out.append((titre, n))
    if du_cas:
        out.append(("Fiches de ce fichier", du_cas))
    return out


TRANSCRIT_DANS = "la bibliothèque Béton du site"   # où le lire : jamais le chemin du fichier (lot DH, étape 5)


def resume_catalogues(types: Dict[str, Dict]) -> List[Dict]:
    """Une ligne par catalogue de fabricant présent dans ``types`` (les variantes qui portent ``catalogue``) : titre,
    profils, nombre de variantes, plus petite et plus grande M_Rd et V_Rd (des valeurs du fabricant, choisies parmi
    celles qu'il nomme), nature, document et où il est transcrit — ce que les onglets Méthode montrent au lieu d'une
    ligne par variante."""
    par = {}
    for d in types.values():
        if d.get("catalogue"):
            par.setdefault(d["catalogue"], []).append(d)
    out = []
    for cle, ds in par.items():
        cat = KH.catalogue(cle)
        out.append({"cle": cle, "titre": f"Hourdis {KH.titre(cat)}", "profils": list(dict.fromkeys(d["profil"] for d in ds)),
                    "variantes": len(ds), "M_min": min(d["M_Rd"] for d in ds), "M_max": max(d["M_Rd"] for d in ds),
                    "V_min": min(d["V_Rd"] for d in ds), "V_max": max(d["V_Rd"] for d in ds), "nature": ds[0]["nature"],
                    "document": cat["meta"]["document"], "fichier": TRANSCRIT_DANS})
    return out


def hourdis_depuis(d: Dict, **surcharges) -> Hourdis:
    """Construit un ``Hourdis`` depuis une fiche de catalogue ; les champs de
    cas (portée, nombre d'éléments, état, chape, parts…) passent en
    ``surcharges``."""
    champs = {
        "b_element": d.get("b_element", 1.2), "h": d["h"], "g": d["g"], "E": d.get("E", 36000.0),
        "I": d.get("I"), "M_Rd": d.get("M_Rd", 0.0), "V_Rd": d.get("V_Rd", 0.0), "nature": d.get("nature", RD),
        "M_Rd_chape": d.get("M_Rd_chape"), "V_Rd_chape": d.get("V_Rd_chape"), "e_chape": d.get("e_chape"),
        "M_cr": d.get("M_cr"),
        "p_loc_adm": d.get("p_loc_adm"), "source": d.get("source", ""), "nom": d["nom"],
    }
    champs.update(surcharges)
    return selon_la_fiche(Hourdis(**champs), d)


def selon_la_fiche(h: Hourdis, fiche: Optional[Dict]) -> Hourdis:
    """Le hourdis, avec ce que la fiche de son type sait de lui et que ses champs ne disent pas (24/12/2026) :

    - ``ames`` : les âmes à l'axe neutre d'un type de catalogue (``beton.hourdis.catalogue.ames``), tant que la hauteur et la
      largeur sont celles de la fiche — une autre section, une fiche libre ou générique : None (BOIS-08) ;
    - ``fiche`` : les résistances EMPLOYÉES (avec chape si elle est admise) qui sont encore celles de la fiche, et la largeur
      d'élément pour laquelle elle les donne — le moteur refuse de les lire pour une autre (BOIS-21)."""
    if not fiche or not fiche.get("b_element"):
        return h
    if fiche.get("catalogue") and abs(h.h - fiche["h"]) < 1e-9 and abs(h.b_element - fiche["b_element"]) <= TOLERANCE_LARGEUR:
        h.ames = KH.ames(fiche["catalogue"], fiche["profil"])
    employees = {"M_Rd": "M_Rd_chape" if RS.valeurs_avec_chape(h)[0] else "M_Rd", "V_Rd": "V_Rd_chape" if RS.valeurs_avec_chape(h)[1] else "V_Rd"}
    valeurs = [nom + (" avec chape" if k != nom else "") for nom, k in employees.items() if fiche.get(k) and getattr(h, k) == fiche[k]]
    h.fiche = {"nom": fiche["nom"], "largeur": float(fiche["b_element"]), "valeurs": valeurs} if valeurs else None
    return h


# ---------------------------------------------------------------- plateaux
def plateaux(extra: Optional[List[Dict]] = None) -> Dict[str, Plateau]:
    out = {}
    for d in _lire("plateaux.json") + list(extra or []):
        out[d["nom"]] = Plateau(d["nom"], d.get("f"), d["t"], d["A"], d["Bp"], bool(d.get("rigide_declare", False)),
                                d.get("p_adm_declare"), 0.0, 0.0, d.get("source", ""), d.get("masse", 0.0), d.get("materiau") or "")
    return out


# ---------------------------------------------------------------- filières (profilés de l'application)
def aciers() -> Dict[str, Dict]:
    """Les nuances de la bibliothèque des aciers (leurs NOMS : f_y et f_u se lisent selon l'épaisseur, ``fy_piece``)."""
    return {a["n"]: a for a in _lire_racine(os.path.join("acier", "donnees", "bibliotheques.json"))["aciers"]}


E_ACIER = 210000.0                                    # MPa, EN 1993-1-1 §3.2.6
CLASSES_BOIS = {"Bois C24": "C24", "Azobé": "D70"}    # les bois du menu et leur classe (EN 338:2016)


def module_E(materiau: Optional[str]) -> Optional[float]:
    """E (MPa) d'un élément de répartition selon son MATÉRIAU : un acier, 210 000 ; un bois, E_0,mean de sa classe, lu à sa
    source (``bois/poutre/donnees.py`` : C24 11 000, azobé — D70 — 20 000). None pour l'OSB et « Autre » : il se saisit. La
    raideur d'une filière décide du partage entre les éléments : 210 000 laissé sous un bois la rendait 10 à 19 fois trop raide,
    et l'élément chargé paraissait déchargé (second audit, 24/12/2026, BOIS-07)."""
    if materiau in aciers():
        return E_ACIER
    classe = CLASSES_BOIS.get(materiau)
    return BD.CLASSES[classe]["E0_mean"] if classe else None


def paroi_profil(p: Dict) -> float:
    """L'épaisseur qui fixe f_y d'un profilé en I ou H vu comme un tout : sa paroi la plus épaisse max(t_f, t_w) — la
    plus petite f_y. LA règle du site, ``acier/flambement/section.epaisseur`` (barres, flambement, soudures), sans copie."""
    from acier.flambement import section as SEC
    return SEC.epaisseur(p)


def fy_piece(nuance: str, t: float) -> float:
    """f_y (N/mm²) d'une pièce laminée d'épaisseur nominale t (mm) : la table unique du site (acier/materiaux.py,
    NBN EN 1993-1-1 ANB:2018 3.2.1(1), option a — tableau 3.3 ANB pour S235 et S355). MA.HorsTable au-delà."""
    return MA.fy(nuance, t, "lamine")


# la source d'une filière choisie au catalogue, telle que l'écran et la note l'écrivent : un NOM, jamais un chemin du dépôt (lot
# DH, étape 5, S3 point 12 — reliquat 64 ; avant : le chemin du fichier). La table des anciens états la lit
# (plancher/charges/migration.py).
SOURCE_PROFILS = "catalogue des profilés du site"


def profils(familles=("IPE", "HEA", "HEB")) -> Dict[str, Dict]:
    """Profilés du catalogue de l'application (``acier/donnees/profiles.json``,
    source unique) portant Iy (cm⁴) et Wel (cm³), sous la forme ancienne des
    enregistrements."""
    from acier.profiles import catalogue as CAT
    out = {}
    for nom, p in CAT.legacy(familles).items():
        if p.get("Iy") and p.get("Wel"):
            out[nom] = p
    return out


def filiere_profil(nom: str, longueur: float, x: float, y: float, orientation: str = EN_TRAVERS,
                   nuance: str = "S235", refs=None, E: float = 210000.0, gamma_M0: float = 1.0) -> Filiere:
    """Une filière faite d'un profilé du catalogue : EI (kN·m²) = E·Iy, W_el
    (cm³), fy de la nuance à l'épaisseur de sa paroi la plus épaisse max(t_f, t_w)
    (``fy_piece``), largeur de semelle b (m)."""
    p = profils()[nom]
    fy = fy_piece(nuance, paroi_profil(p))
    EI = E * 1e3 * p["Iy"] * 1e-8                     # MPa → kN/m² ; cm⁴ → m⁴
    return Filiere(f"{nom} · {F(longueur, 2)} m", EI, p["Wel"], fy, longueur, x, y, orientation,
                   p["b"] / 1000.0, list(refs or []), gamma_M0, p.get("masse", 0.0), SOURCE_PROFILS)


def candidats_filieres(longueur: float, familles=("IPE", "HEA", "HEB")) -> List[str]:
    """Noms des profilés candidats, par masse croissante."""
    ps = profils(familles)
    return sorted(ps, key=lambda n: (ps[n].get("masse", 0.0), n))
