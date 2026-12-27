# -*- coding: utf-8 -*-
"""Les catalogues de hourdis alvéolés précontraints des fabricants.

La SOURCE UNIQUE d'un catalogue est son fichier ``beton/donnees/hourdis/<fabricant>_<édition>.json``, transcrit hors
production (``tools/transcrire_hourdis_ergon.py`` pour Ergon : transcription à la main, relecture du texte du PDF et
relevé des coupes, qui s'accordent) et mesuré (``docs/validation/hourdis_ergon_transcription_2026-11-11.md``).
``CATALOGUES`` nomme les fichiers livrés : une autre marque, c'est un fichier de plus et une ligne ici (un test refuse
un fichier du dossier que cette liste ne nomme pas).

Ce module LIT : aucune valeur du fabricant n'y est recalculée. Il en tire, sous des noms, quatre grandeurs dont les
modules de calcul ont besoin :

- l'inertie d'un élément en m⁴ (I_x du fabricant en mm⁴ × 10⁻¹²) ;
- la largeur d'un élément en m (la largeur NOMINALE du module : 1200 mm chez Ergon, joint compris — les valeurs du
  fabricant sont données par élément) ;
- les âmes d'un profil à l'axe neutre, lues sur sa coupe relevée (``ames``) ;
- le module E_cm de la classe de béton du fabricant (EN 1992-1-1 tableau 3.1, ``beton.donnees.ec2.Ecm``), pour la
  raideur relative des éléments sous une filière.
"""
import json
import math
import os
import re
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from beton import refus as RF
from beton.donnees import ec2 as EC

DOSSIER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "donnees", "hourdis")
CATALOGUES = ("ergon_2018.json",)


@lru_cache(maxsize=None)
def _lire(fichier: str) -> Dict:
    with open(os.path.join(DOSSIER, fichier), "r", encoding="utf-8") as fh:
        return json.load(fh)


def cle(fichier: str) -> str:
    """La clé d'un catalogue : le nom de son fichier sans extension (« ergon_2018 »)."""
    return os.path.splitext(fichier)[0]


def catalogues() -> List[Tuple[str, Dict]]:
    """Les catalogues livrés, dans l'ordre de ``CATALOGUES`` : (clé, contenu)."""
    return [(cle(f), _lire(f)) for f in CATALOGUES]


def catalogue(c: str) -> Dict:
    for k, d in catalogues():
        if k == c:
            return d
    raise KeyError(f"catalogue de hourdis inconnu : {RF.repete(c)}")


def titre(cat: Dict) -> str:
    """« Ergon 2018 »."""
    return f"{cat['meta']['fabricant']} {cat['meta']['edition']}"


def profil(cat: Dict, nom: str) -> Dict:
    for p in cat["profils"]:
        if p["nom"] == nom:
            return p
    raise KeyError(f"profil inconnu dans {titre(cat)} : {RF.repete(nom)}")


def variante(cat: Dict, nom: str) -> Tuple[Dict, Dict]:
    """(profil, variante) d'une désignation du fabricant (« SP 200-4-2X »)."""
    for p in cat["profils"]:
        for v in p["variantes"]:
            if v["nom"] == nom:
                return p, v
    raise KeyError(f"variante inconnue dans {titre(cat)} : {RF.repete(nom)}")


# ------------------------------------------------------------------ grandeurs tirées, nommées
def torons(cat: Dict, nom: str) -> List[Tuple[int, float]]:
    """Les torons d'une désignation, lus selon la notation du fabricant (``meta.notation.torons`` : indice → Ø en mm) :
    « SP 200-4-2X » → [(4, 12,5), (2, 9,3)] ; « SP 320-5 » → [(5, 12,5)]. L'indice est lu sans casse (« 6x »)."""
    notation = {k.upper(): float(v) for k, v in cat["meta"]["notation"]["torons"].items()}
    p, _ = variante(cat, nom)
    reste = nom[len(p["nom"]):]
    if not reste.startswith("-"):
        raise ValueError(f"désignation illisible : {RF.repete(nom)}")
    out = []
    for morceau in reste[1:].split("-"):
        m = re.fullmatch(r"(\d+)([A-Za-z]?)", morceau)
        if not m or m.group(2).upper() not in notation:
            raise ValueError(f"désignation illisible : {RF.repete(nom)}")
        out.append((int(m.group(1)), notation[m.group(2).upper()]))
    return out


def inertie_element(p: Dict) -> float:
    """m⁴ par élément : I_x du fabricant (mm⁴) × 10⁻¹²."""
    return p["Ix"] * 1.0e-12


def largeur_element(cat: Dict) -> float:
    """m : la largeur nominale du module (les valeurs du fabricant sont données par élément)."""
    return cat["meta"]["largeur_nominale"]["valeur"] / 1000.0


@lru_cache(maxsize=None)
def ames(c: str, nom: str) -> Dict[str, float]:
    """m : les âmes d'un profil À L'AXE NEUTRE (y_G = I_x / W_inf du fabricant, depuis la sous-face), lues sur sa coupe relevée
    (``dessin``) : ``b`` la largeur de la section, ``b_w`` l'âme EXTRÊME — la plus mince des deux rives, que la clé du joint
    creuse : 34,4 mm sur un SP 200, pour 53,5 à la cote —, ``somme`` la somme des âmes. Le tranchant et la torsion d'un hourdis
    aux joints non remplis en ont besoin (EN 1168 §4.3.3.2.2)."""
    p = profil(catalogue(c), nom)
    y = p["Ix"] / p["W_inf"]

    def bords(poly):
        """Les abscisses extrêmes d'un contour à la hauteur ``y`` ; None s'il n'y passe pas."""
        xs = [x0 + (y - y0) * (x1 - x0) / (y1 - y0) for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]) if (y0 <= y) != (y1 <= y)]
        return (min(xs), max(xs)) if xs else None

    g, d = bords(p["dessin"]["contour"])
    alveoles = sorted(b for b in map(bords, p["dessin"]["alveoles"]) if b)
    return {"b": (d - g) / 1e3, "b_w": min(alveoles[0][0] - g, d - alveoles[-1][1]) / 1e3,
            "somme": (d - g - sum(b - a for a, b in alveoles)) / 1e3}


def E_cm(cat: Dict) -> float:
    """MPa : E_cm de la classe du fabricant, EN 1992-1-1 tableau 3.1 (``ec2.Ecm`` en GPa), arrondi au MPa."""
    return float(round(EC.Ecm(cat["meta"]["beton"]["fck"]) * 1000.0))


def nom_type(cat: Dict, v: Dict) -> str:
    """Le nom d'une variante comme type de hourdis d'un autre module : « SP 200-4-2X · Ergon 2018 » (la désignation du
    fabricant d'abord : elle est ce qui reste quand le nom est coupé au « · »)."""
    return f"{v['nom']} · {titre(cat)}"


def source(cat: Dict, p: Dict) -> str:
    """La provenance d'une variante, page par page."""
    m = cat["meta"]
    return (f"{m['fabricant']} · guide technique {m['edition']}, p. {p['page']} (M_Rd, V_Rd,c par élément ; M_Rd avec "
            f"{m['chape']['epaisseur_min']} mm de couche collaborante {m['chape']['classe']}) et p. "
            f"{m['pages']['caracteristiques']} (poids avec joints, I_x) ; béton {m['beton']['classe']}")


def fiche_plancher(c: str, nom: str) -> Dict:
    """La fiche d'une variante pour le module Charges sur plancher (la forme de ``plancher/donnees/hourdis.json``) :
    valeurs de CALCUL par élément (nature Rd) ; M_Rd avec chape, et les conditions du fabricant pour l'admettre
    (``e_chape`` en m, ``fck_exigee`` en MPa) ; V_Rd avec chape NON publié (``None``) ; poids avec joints ; inertie et
    E_cm pour la raideur. Une nouvelle fiche à chaque appel."""
    cat = catalogue(c)
    p, v = variante(cat, nom)
    m = cat["meta"]
    return {"nom": nom_type(cat, v), "generique": False, "catalogue": c, "profil": p["nom"],
            "b_element": largeur_element(cat), "h": p["h"] / 1000.0, "g": p["poids_kN_m2"], "E": E_cm(cat),
            "I": inertie_element(p), "M_Rd": float(v["M_Rd"]), "V_Rd": float(v["V_Rd"]), "nature": m["valeurs"]["nature"],
            "M_Rd_chape": float(v["M_Rd_chape"]) if v.get("M_Rd_chape") is not None else None,
            "V_Rd_chape": float(v["V_Rd_chape"]) if v.get("V_Rd_chape") is not None else None,
            "e_chape": m["chape"]["epaisseur_min"] / 1000.0, "fck_exigee": float(m["chape"]["fck"]),
            "M_cr": None, "p_loc_adm": None, "source": source(cat, p)}


def fiches_plancher() -> List[Dict]:
    """Toutes les variantes de tous les catalogues, comme fiches du module Charges sur plancher, dans l'ordre des
    catalogues puis du fabricant (profil par profil, chaque tableau dans son ordre)."""
    return [fiche_plancher(k, v["nom"]) for k, cat in catalogues() for p in cat["profils"] for v in p["variantes"]]


def groupes_plancher() -> List[Tuple[str, List[str]]]:
    """Les noms de type groupés pour un menu : (« Ergon 2018 · SP 200 », [« SP 200-4X · Ergon 2018 », …])."""
    return [(f"{titre(cat)} · {p['nom']}", [nom_type(cat, v) for v in p["variantes"]])
            for _, cat in catalogues() for p in cat["profils"]]


def chercher_type(nom_type_: str) -> Optional[Tuple[str, Dict, Dict]]:
    """(clé, profil, variante) d'un nom de type « SP 200-4-2X · Ergon 2018 », ou ``None``."""
    for k, cat in catalogues():
        for p in cat["profils"]:
            for v in p["variantes"]:
                if nom_type(cat, v) == nom_type_:
                    return k, p, v
    return None


# ------------------------------------------------------------------ par élément, par mètre
DECIMALES_PAR_METRE = 1          # une résistance par mètre s'écrit au dixième (la valeur publiée est un entier par élément)


def par_metre(cat: Dict, valeur: Optional[float]) -> Optional[float]:
    """Une résistance publiée PAR ÉLÉMENT ramenée au MÈTRE de largeur de plancher : ÷ la largeur du module (1,2 m chez
    Ergon — la largeur que le plancher occupe par élément, joint compris), ARRONDIE PAR DÉFAUT au dixième : une résistance
    ne s'arrondit jamais vers le haut. ``None`` reste ``None`` (une valeur que le fabricant ne publie pas)."""
    if valeur is None:
        return None
    k = 10 ** DECIMALES_PAR_METRE
    return math.floor(valeur / largeur_element(cat) * k + 1e-9) / k


def par_element(cat: Dict, valeur_par_metre: float) -> float:
    """Un effort donné par mètre de largeur de plancher, ramené à l'élément (× la largeur du module)."""
    return valeur_par_metre * largeur_element(cat)


# ------------------------------------------------------------------ la sélection (bibliothèque)
def verifier(p: Dict, M_Ed: Optional[float] = None, V_Ed: Optional[float] = None, avec_chape: bool = False,
             cat_par_metre: Optional[Dict] = None) -> Dict:
    """Ce qui suffit, variante par variante d'un profil, à des efforts de CALCUL donnés par élément (M_Ed en kN·m, V_Ed
    en kN ; ``None`` : non demandé). M_Rd retenu : avec couche collaborante si ``avec_chape`` et si la valeur est publiée,
    sinon nu ; V_Rd,c : toujours nu (la valeur avec chape n'est pas publiée : la nue est la plus faible). La PREMIÈRE
    variante qui suffit est la moins armée (le tableau du fabricant est rangé par M_Rd croissant). Sans effort demandé,
    rien n'est jugé (``suffit`` vaut ``None``).

    ``cat_par_metre`` (le catalogue du profil) : tout se lit PAR MÈTRE de largeur — les efforts donnés (kN·m/m, kN/m)
    comme les résistances rendues (``par_metre`` : ÷ la largeur du module, arrondies par défaut) ; la comparaison se
    fait sur ces valeurs par mètre, celles que l'écran affiche."""
    demande = M_Ed is not None or V_Ed is not None
    lignes, premiere = [], None

    def r(x):
        return par_metre(cat_par_metre, x) if cat_par_metre is not None else x

    for v in p["variantes"]:
        M_nu, V_nu, M_ch = r(v["M_Rd"]), r(v["V_Rd"]), r(v.get("M_Rd_chape"))
        M_ret = M_ch if (avec_chape and M_ch is not None) else M_nu
        sM = None if M_Ed is None else M_ret >= M_Ed - 1e-9
        sV = None if V_Ed is None else V_nu >= V_Ed - 1e-9
        suffit = None if not demande else (sM is not False and sV is not False)
        lignes.append({"nom": v["nom"], "M_Rd": M_nu, "V_Rd": V_nu, "M_Rd_chape": M_ch, "M_retenu": M_ret,
                       "avec_chape": bool(avec_chape and M_ch is not None), "suffit_M": sM, "suffit_V": sV,
                       "suffit": suffit})
        if suffit and premiere is None:
            premiere = v["nom"]
    return {"lignes": lignes, "premiere": premiere, "demande": demande, "par_metre": cat_par_metre is not None}


def gamme(cat: Dict, M_Ed: Optional[float] = None, V_Ed: Optional[float] = None, avec_chape: bool = False,
          par_metre_: bool = False) -> Dict:
    """Profil par profil : les bornes de M_Rd (retenu, comme ``verifier``) et de V_Rd,c, la première variante qui suffit ;
    puis le profil le plus LÉGER (poids avec joints, kN/m²) qui a une variante qui suffit. Les efforts sont donnés
    poids propre compris : changer de profil change le poids propre, donc M_Ed et V_Ed — le choix est à refaire avec
    le poids du profil retenu. ``par_metre_`` : efforts et résistances par mètre de largeur (voir ``verifier``)."""
    lignes, leger = [], None
    for p in cat["profils"]:
        r = verifier(p, M_Ed, V_Ed, avec_chape, cat if par_metre_ else None)
        Ms = [li["M_retenu"] for li in r["lignes"]]
        Vs = [li["V_Rd"] for li in r["lignes"]]
        lignes.append({"nom": p["nom"], "M_min": min(Ms), "M_max": max(Ms), "V_min": min(Vs), "V_max": max(Vs),
                       "variantes": len(Ms), "premiere": r["premiere"]})
        if r["premiere"] is not None and (leger is None or p["poids_kN_m2"] < profil(cat, leger)["poids_kN_m2"]):
            leger = p["nom"]
    return {"lignes": lignes, "leger": leger, "demande": M_Ed is not None or V_Ed is not None}
