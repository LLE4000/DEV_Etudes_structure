# -*- coding: utf-8 -*-
"""Rigidité du sol (api_web/sol.py) — LES MOTS ET LES NOMBRES que les essais, la saisie et les résultats partagent : la
fondation lue (son assise, son terrain, la nature de ses modules), l'écriture d'un k, d'une plage, d'une valeur.
"""
import re
from typing import Dict, List, Optional
from urllib.parse import quote

from sol import cotes as CO
from sol import rigidite as R

from . import commun as C
from . import dessin_sol as DS
from . import etabli_compact as E

BLOC = E.bloc                    # (« E » est aussi le module de Young, dans la comparaison des théories : le bloc a son nom)

SB, ST = R.SB, R.ST
# (les libellés du menu « Méthode » : _methodes — COURTS, le menu natif coupe sans rien dire ce qui dépasse sa colonne)
COURTS = {"cpt": "Sondage CPT", "profil": "Profil saisi", "rapide": "k = q / w", "theories": "Théories", "abaque": "Abaque des sols",
          "plat": "Plat en béton"}
# (03/12/2026) l'assise saisie en COTE (sol/cotes.py, docs/sol/RIGIDITE_SOL_MOTEUR.md § 11) : sur le premier cas réel, quatre
#  sondages dont les terrains s'étagent sur 38 cm, une dalle à UNE cote — la même profondeur n'y tombait pas au même niveau
COTE_MAX = 10000.0       # m : une cote au-delà n'est pas un niveau de terrain


def _prof(d: float) -> str:
    """Une profondeur qui se déduit de SAISIES sans calcul : l'assise donnée en cote (la différence de deux cotes), la limite d'une
    couche (la somme d'épaisseurs) — écrite comme elles, deux décimales, trois quand l'une a un millimètre
    (« assise à 0,875 m sous ce terrain » se lisait « 0,88 » à côté de « −0,875 » et de « D = 0,875 m » : lot DH, étape 5, point
    10 bis). La profondeur d'influence et le profil sans module sont intégrés tranche par tranche : deux décimales."""
    return C.saisie(d, 2)


def _saisi(v: float) -> str:
    """La valeur tapée qu'un refus répète : telle que tapée (« −20,5 », « 1 234 567,5 »), jamais « 1e+308 »."""
    return C.saisie(v, 0, C.DECIMALES_CHAMP) if abs(float(v)) < 1e12 else "un nombre démesuré"


# (27/12/2026) Quatre messages de sol/ parlaient de l'ancien écran Streamlit, d'un outil absent du navigateur (PyMuPDF) ou du nom
# d'une fonction, et l'écran les redisait ici dans ses mots : l'application est retirée, sol/ les écrit lui-même comme l'écran les
# disait (lot DH, étape 5 — le texte affiché n'a pas changé ; tests/test_reperes_ecrans.py les provoque). Reste la valeur Python
# d'une lecture ratée, qu'on ne montre pas.
def _dit(e) -> str:
    """Un refus de sol/ tel que l'écran l'écrit : sans valeur Python (« identifiant de sondage illisible : 'x' »)."""
    return re.sub(r"( illisible) : [\[{'\d].*$", r"\1", str(e))


# (lot DH, étape 4, P11 — K5.3d/K4.9 ; décision du bureau du 19/12/2026, D9 a) LA NATURE DU MODULE d'une couche, portée
#  jusqu'au dessin : SAISI (tapé dans sa case) il s'écrit tel que gardé, « M = 37,125 MPa » ; CALCULÉ (M = a × qc d'un essai
#  versé au tableau, Robertson, le geste « prudent » ou « organique ») par la règle du dessin (dessin_sol.module). Le moteur
#  (sol/rigidite.py) ne la garde pas : le site la porte, comme ``cotes`` — et seulement quand elle diffère de ce que la
#  couche dit d'elle-même (``_natures_par_defaut``) : une note qui n'a rien changé reste identique.
def _trace_calcul(c: Dict) -> bool:
    """Une couche qui porte la trace d'un CALCUL de son module : une borne haute (un essai versé au tableau, le geste
    « organique ») ou une classe Ic (un essai à frottement)."""
    return c.get("M_haut") is not None or c.get("Ic") is not None


def _natures_par_defaut(s: Dict) -> List[bool]:
    """La nature que chaque couche dit d'elle-même : SAISI sans trace d'un calcul."""
    return [not _trace_calcul(c) for c in s["couches"]]


def _natures(f: Dict, s: Dict) -> List[bool]:
    """Les natures des modules des couches de ``s``."""
    v = (f.get("modules") or {}).get(str(s["id"]))
    return list(v) if isinstance(v, list) and len(v) == len(s["couches"]) else _natures_par_defaut(s)


def _fixer_natures(f: Dict, s: Dict, natures: List[bool]) -> None:
    """Pose les natures des couches de ``s`` (après un geste : la couche ajoutée, retirée, tapée, versée) ; une liste égale
    à la nature par défaut n'est pas gardée."""
    mods = dict(f.get("modules") or {})
    if natures == _natures_par_defaut(s):
        mods.pop(str(s["id"]), None)
    else:
        mods[str(s["id"])] = list(natures)
    if mods:
        f["modules"] = mods
    else:
        f.pop("modules", None)


def _module_saisi(f: Dict, s: Dict, j: int) -> bool:
    """Le module de la couche ``j`` du sondage ``s`` est-il SAISI ?"""
    return _natures(f, s)[j]


def _bornes_natures(f: Dict, s: Dict) -> List:
    """(début, fin, saisi) de chaque couche épaisse de ``s``, en profondeur depuis le terrain du sondage."""
    nat, bornes, z = _natures(f, s), [], 0.0
    for j, c in enumerate(s["couches"]):
        h = R.lire_couche(c)["h"]
        if h > 0:
            bornes.append((z, z + h, nat[j]))
            z += h
    return bornes


def _saisi_a(bornes: List, z: float) -> bool:
    """La nature du module de la couche qui contient la profondeur ``z`` (depuis le terrain) ; hors des couches : calculé."""
    return next((saisi for z0, z1, saisi in bornes if z0 - 1e-9 <= z <= z1 + 1e-9), False)


def _natures_bandes(d: Dict, f: Dict, s: Dict, D: float) -> None:
    """Les bandes de la diffusion (sol/rigidite.donnees_diffusion, sous l'assise : des morceaux des couches) reçoivent la
    nature du module de LEUR couche — celle qui contient leur milieu, à la profondeur absolue z + D."""
    bornes = _bornes_natures(f, s)
    for b in d.get("bandes") or []:
        b["M_saisi"] = _saisi_a(bornes, (b["z0"] + b["z1"]) / 2 + D)


def _M_tranche(M: float, saisi: bool) -> str:
    """Le module d'une tranche du tableau de la fenêtre, selon sa NATURE (D9 a ; lot DH, étape 4, P11) : SAISI tel que
    saisi, au dixième au moins (« 22,0 », « 37,125 ») ; CALCULÉ (a × q_c) au dixième, comme les autres colonnes calculées
    du tableau (« 3,1 » — ``nb`` l'écrivait « 3,145 », trois décimales pour un résultat)."""
    return C.saisie(M, 1) if saisi else C.fr(M, 1)


def _terrain(f: Dict, s: Dict, attente: bool = False) -> Optional[float]:
    """La cote du terrain d'un sondage ; None si elle n'est pas connue (hors du mode cote). ``attente`` : celle de l'essai
    qui ATTEND d'être versé, s'il en porte une — pour SON aperçu ; les couches déjà au tableau gardent la leur."""
    k, i = f["cotes"], str(s["id"])
    if attente and s["import"] is not None and i in k["attente"]:
        return k["attente"][i]
    return k["terrains"].get(i)


def _assise(f: Dict, s: Dict, attente: bool = False) -> float:
    """La profondeur d'assise SOUS ce sondage : celle de la fondation ; en cote, terrain − assise (sol/cotes.profondeur) —
    0 si l'assise est au-dessus de son terrain, ce que ``_hors_sol`` signale. ``attente`` : pour l'essai en attente."""
    k = f["cotes"]
    t = _terrain(f, s, attente)
    if not k["actif"] or t is None:
        return float(f["D"])
    return CO.profondeur(t, k["assise"]) or 0.0


def _c(x: float) -> str:
    """Une COTE SAISIE à l'écran (l'assise, le terrain d'un sondage) : au moins au centimètre (« 78,50 »), et telle que
    saisie au-delà (« 50,405 », « −0,875 ») — ``commun.saisie(x, 2, 3)`` ; elle s'écrivait par ``fr(x, 2)`` : « assise à la
    cote 50,41 » pour 50,405 (lot DH, étape 4, P11 — K5.3d/K4.9 ; décision du bureau du 19/12/2026). Une cote CALCULÉE
    garde deux décimales (``fr(x, 2)``)."""
    return C.saisie(x, 2, DS.SAISIE)


def _f(etat: Dict) -> Dict:
    return etat["fondations"][etat["actif"]]


# ------------------------------------------------------------------ nombres
def _k(x: float) -> str:
    """k en MN/m³, au centième (comme l'écran Streamlit)."""
    return C.fr(x, 2)


def _kn(x: float) -> str:
    """k en kN/m³ (valeur en MN/m³ × 1 000), entier."""
    return C.fr(x * 1000.0, 0)


def _plage(a: float, b: float, nd: int = 2) -> str:
    sa, sb = C.fr(a, nd), C.fr(b, nd)
    return sa if sa == sb else f"{sa} à {sb}"


def _plage_courte(a: float, b: float, nd: int = 2) -> str:
    sa, sb = C.fr(a, nd), C.fr(b, nd)
    return sa if sa == sb else f"{sa}–{sb}"


def _si(calcule: bool, texte: str) -> str:
    """``texte``, ou « — » quand k n'est pas calculé : écrit « 0,00 », il se lisait comme une raideur nulle (second audit du
    23/12/2026)."""
    return texte if calcule else "—"


def _texte_fr(t: str) -> str:
    """Le motif d'arrêt du moteur (texte de sol_theorie, écrit à l'anglaise : « 2.00 m », « 20% ») à la française :
    « 2,00 m », « 20 % ». NON échappé : pour les formules (C.lignes_fx échappe)."""
    t = re.sub(r"(\d)\.(\d)", r"\1,\2", str(t))
    return re.sub(r"(\d)%", "\\1\u202f%", t)


def _conv(t: str) -> str:
    """_texte_fr en HTML, ses symboles indexés (« Δσ ≤ 20 % · σ'v0 ») : pour le HTML posé tel quel."""
    return C.phrase(_texte_fr(t))


def _v(x: float, nd: int = DS.SAISIE) -> str:
    """Une donnée dans une formule : sans zéros inutiles (2 reste 2, 0,25 reste 0,25) ; une SAISIE telle que gardée (trois
    décimales au plus : « 25,125 / (2,25 × 0,91 × 0,88) », elle s'écrivait « 25,12 / (2,25 … ») ; ``nd`` pour une valeur
    CALCULÉE (1 − ν², h_c)."""
    return DS.nombre(x, nd)


# ------------------------------------------------------------------ les briques propres à un module de consultation
_BALISES = re.compile(r"<[^>]+>")


def _sans_balises(h: str) -> str:
    """Le texte d'un fragment HTML du module (des indices <sub>, jamais une saisie) : pour une aide au survol, une ligne
    de l'en-tête d'une vue."""
    return _BALISES.sub("", h)


def _grp(titre: str, aide: str = "") -> str:
    """Un titre de groupe dans une rubrique ; son aide (du TEXTE) au survol de ⓘ, plus en paragraphe."""
    a = f'<span class="aide" title="{C.esc(aide)}">{C.icon("info")}</span>' if aide else ""
    return f'<div class="grp">{titre}{a}</div>'


def _lien_csv(nom_fichier: str, texte: str, libelle: str) -> str:
    """Un export CSV : un lien de téléchargement (le contenu en URL data:, encodé) — le bouton « ⬇️ CSV » de l'écran."""
    return (f'<a class="btn sm sol-dl" download="{C.esc(nom_fichier)}" href="data:text/csv;charset=utf-8,{quote(texte, safe="")}">'
            f'{C.icon("download")}{C.esc(libelle)}</a>')
