# -*- coding: utf-8 -*-
"""Le module « Rigidité du sol » du site : une note de FONDATIONS (chacune avec sa méthode : sondage CPT, profil saisi,
k = q / w, théories comparées, abaque des sols, plat en béton), les champs de saisie, l'import d'un essai (fichier GEF,
CSV, TXT ou tableau collé), le résultat (k encadré et zoné à encoder dans SCIA), les fenêtres de calcul et les dessins —
rendus en fragments HTML.

Le calcul est celui du moteur ``sol`` (sol/rigidite.py, extrait de l'écran Streamlit modules/rigidite_sol.py v5.0 dont
il reproduit chaque nombre — tests/test_sol_moteur.py). Ce fichier MET EN FORME : il ne calcule rien, sinon la
substitution des valeurs dans les formules affichées (contrôlée par tests/test_api_web_sol.py).

Une note : ``{"version": 1, "fondations": [fondation, …], "actif": 0}`` ; une fondation est celle du moteur (voir la
docstring de sol/rigidite.py), plus ``trace`` : l'indice du sondage dessiné (le menu « Sondage » des graphiques de
l'écran Streamlit).

L'écran est l'établi COMPACT (api_web/etabli_compact.py, la mise en forme des poutres — 12/11/2026) : à gauche la ligne
de la fondation ouverte (son nom, la liste, copier, supprimer) et ses rubriques en accordéon — « Fondation » (la méthode
et ce qu'elle demande : la semelle et sa charge, ou les champs du mode), « Sondages » et un sondage par rubrique, puis
les rubriques secondaires (options de calcul, reprise d'un fichier Streamlit, fiche mémo) ; au centre les vues sous leur
en-tête technique ; à droite la tête, le k en grand, puis des blocs — « À encoder dans SCIA », « Zonage de la dalle »,
ou celui de la méthode. k n'est pas VÉRIFIÉ, il est calculé : une ligne dit une valeur, jamais un taux.
"""
import copy
import json
import math
import re
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

from sol import cotes as CO
from sol import frottement as FR
from sol import imports as SI
from sol import lecture as LE
from sol import qc_seul as Q
from sol import rigidite as R

from . import commun as C
from . import dessin_sol as DS
from . import etabli_compact as E

MODULE = "sol"
PAGE = "rigidite-sol"
GENRE = E.Genre("Fondations", "la fondation", "cette fondation", "une fondation")
BLOC = E.bloc                    # (« E » est aussi le module de Young, dans la comparaison des théories : le bloc a son nom)

SB, ST = R.SB, R.ST
# (les libellés du menu « Méthode » : _methodes — COURTS, le menu natif coupe sans rien dire ce qui dépasse sa colonne)
COURTS = {"cpt": "Sondage CPT", "profil": "Profil saisi", "rapide": "k = q / w", "theories": "Théories", "abaque": "Abaque des sols",
          "plat": "Plat en béton"}
AIDES_MODES = {
    "cpt": "Importer un essai (GEF, CSV, TXT, ou un tableau collé) ou saisir les couches : k est calculé par le tassement, "
           "encadré (les corrélations CPT divergent d'un facteur 2 à 4) et zoné, prêt à encoder dans SCIA.",
    "profil": "Saisir les couches depuis le terrain naturel, avec leur module OEDOMÉTRIQUE M. Choisir un type de sol préremplit "
              "les valeurs.",
    "rapide": "Si un tassement a déjà été calculé par le géotechnicien : k = q / w.",
    "theories": "Sol homogène. Sert à situer un ordre de grandeur, jamais à produire la valeur retenue.",
    "abaque": "Les coefficients tabulés sont des valeurs mesurées à la PLAQUE de 0,30 m ; la correction de taille de Terzaghi "
              "est appliquée pour la largeur choisie.",
    "plat": "Contact assimilé à une compression 1D : k = E / h<sub>c</sub>.",
}
MEMO = ("<b>Winkler</b> : q = k·w, donc k = q / w ; q en kPa, w en m, k en kN/m³ (1 MN/m³ = 1 000 kN/m³).<br>"
        "<b>k n'est pas une propriété du sol.</b> Sur un même terrain, il varie d'un facteur 5 à 10 entre une semelle isolée et un "
        "grand radier : il se calcule POUR une fondation donnée — c'est pourquoi la géométrie est demandée.<br>"
        "<b>Méthode</b> : Δσ(z) = q<sub>net</sub>·I(z) (Boussinesq/Newmark), puis w = Σ Δσ<sub>i</sub>·h<sub>i</sub> / M<sub>i</sub>, "
        "puis k = q<sub>net</sub> / w.<br>"
        "<b>M est le module OEDOMÉTRIQUE</b>, pas le module de Young : M = E(1 − ν) / [(1 + ν)(1 − 2ν)] ≈ 1,35·E pour ν = 0,3.<br>"
        "<b>Profondeur d'influence</b> : elle se calcule (Δσ ≤ 20 %·σ'<sub>v0</sub>), elle ne se décrète pas à 2B. Sous un radier de "
        "20 m, 2B = 40 m n'a aucun sens.<br>"
        "<b>Les deux bornes se calculent</b> : un k faible étale la charge, augmente les tassements et, sous une charge "
        "concentrée, les moments de flexion de la dalle ; un k élevé concentre les pressions sous les charges. D'où l'encadrement "
        "systématique, à passer dans les deux bornes.<br>"
        "<b>Rocher</b> : le CPT est en refus de pointe — caractériser par RQD/pressiomètre, jamais par une corrélation sur qc.")
# (25/12/2026, charte E27) l'avertissement de pré-dimensionnement, en TROIS phrases nommées : à l'écran, ce qu'il est et à
# quoi se référer restent lus ; le pourquoi (les corrélations) se replie sous « Hypothèses et limites ». ``PIED`` — la phrase
# entière, celle de la page de résultats que reprend le Générateur SAF — en reste la somme : une seule source.
PIED_QUOI = "Valeurs de pré-dimensionnement."
PIED_POURQUOI = ("Les modules déduits d'un CPT sont des corrélations : elles divergent d'un facteur 2 à 4 selon les auteurs, d'où "
                 "l'encadrement systématique.")
PIED_RENVOI = "Se référer au rapport géotechnique et à l'EN 1997 pour le dimensionnement final."
PIED = f"{PIED_QUOI} {PIED_POURQUOI} {PIED_RENVOI}"
VALEUR_UNIQUE = ("Valeur unique : les modules ont été saisis directement, il n'y a donc pas d'incertitude de corrélation à reporter. Un "
                 "module issu d'un CPT serait encadré : les corrélations divergent d'un facteur 2 à 4. Faire varier M à la main pour "
                 "mesurer la sensibilité de la dalle.")
# (03/12/2026) le texte disait « Les couches seront créées d'après qc seul » : l'écran n'en créait qu'UNE, de tout le
#  sondage, au qc moyen et sans module — sol/qc_seul.py les découpe désormais vraiment, et pose M = a·qc
SANS_FS = "Essai sans frottement (cône mécanique) : le module est tiré de la pointe, M = a × q<sub>c</sub>."
# (03/12/2026) un essai à frottement gardait le découpage de l'écran, sans coupe à l'assise ni contrôle : sol/frottement.py
AVEC_FS = ("Essai avec frottement : le sol est reconnu d'après q<sub>c</sub> et f<sub>s</sub> (Robertson) ; le module M en est "
           "tiré, entre deux bornes.")
ECART_ALERTE = 0.05      # au-delà de 5 % d'écart sur k avec le calcul mesure par mesure, les couches ne résument plus l'essai
RAPPORTS_USUELS = "1,5 à 2,5"      # M / qc des rapports de sondage belges, hors sols organiques (sol/qc_seul.py, en-tête)
AIDE_A = ("Module tiré de la pointe : M = a × qc. Les rapports de sondage belges prennent a = 1,5 pour les sables peu compacts et les "
          "couches faibles, 2,0 pour les sables compacts, 2,5 pour les couches raides surconsolidées, 0,5 à 0,7 pour l'argile "
          "organique et la tourbe. Avec 1,5, le tassement réel vaut environ 2/3 du tassement calculé : d'où la valeur haute 2,25.")
# (03/12/2026) le message disait « un k élevé augmente les moments de pointe » : c'est l'inverse sous une charge — le moment
#  d'une poutre sur sol élastique sous une force P vaut P / (4·β), β = (k·b / 4·E·I)^¼ : il CROÎT quand k baisse
DEUX_BORNES = ("La dalle doit être vérifiée aux DEUX bornes : un k faible augmente les tassements et les moments de flexion sous les "
               "charges ; un k élevé concentre les pressions sous les charges.")
PROPRES = ("trace", "qc_seul", "ouverte", "cotes")     # ce que le SITE ajoute à la fondation du moteur (qui ne les relit pas)
FACULTATIVES = ("modules",)    # (lot DH, D9 a) ce qu'il y ajoute quand il le faut : la nature des modules (``_relire_modules``)
# (03/12/2026) l'assise saisie en COTE (sol/cotes.py, docs/sol/RIGIDITE_SOL_MOTEUR.md § 11) : sur le premier cas réel, quatre
#  sondages dont les terrains s'étagent sur 38 cm, une dalle à UNE cote — la même profondeur n'y tombait pas au même niveau
COTE_MAX = 10000.0       # m : une cote au-delà n'est pas un niveau de terrain
AIDE_COTE = ("En cote : l'assise est à UN niveau, chaque sondage garde la cote de son terrain, et sa profondeur d'assise en découle "
             "(terrain − assise). À préférer dès que les sondages ne partent pas du même niveau. La nappe reste une profondeur sous "
             "chaque terrain.")
NOTE_DIFFUSION = ("Δσ(z) = q<sub>net</sub>·I(z), avec I(z) = 4·I<sub>coin</sub>(B/2 ; L/2 ; z) au centre (Boussinesq intégré par "
                  "Newmark), sommé par tranches de 5 cm sous l'assise.")
AIDE_IMPORT = ("Les valeurs sont lues, jamais estimées. Le plus simple : copier les colonnes dans le classeur du laboratoire, titres "
               "compris, et les coller ici (profondeur ; qc ; fs s'il existe) — le tableau belge « profondeur, cote, qc, effort total » "
               "est reconnu. L'unité écrite est convertie (MPa, kPa, bar, kg/cm²…) ; sans unité, qc est pris en MPa et fs en kPa. "
               "Fichiers : GEF (format d'échange belge/néerlandais), CSV, TXT. Un PDF ne se lit pas ici (un scan ou une photo ne "
               "contient aucune donnée lisible) : en recopier les valeurs.")
AIDE_COUCHES = ("Saisir tout le profil depuis la surface : le niveau d'assise est appliqué par le calcul, il ne faut pas retirer les "
                "couches supérieures à la main. M est le module OEDOMÉTRIQUE (déformation latérale empêchée) : c'est lui qui entre "
                "dans le tassement, pas le module de Young E — M = E(1 − ν) / ((1 + ν)(1 − 2ν)), soit ≈ 1,35·E pour ν = 0,3. "
                "γ sert au poids des terres σ'v0, donc à la profondeur d'influence.")
AIDE_SONDAGES = "Plusieurs sondages sous une même fondation : le résultat les enveloppe et zone la dalle."
WINKLER_RIVE = ("Le centre tasse plus que les bords, donc k y est plus faible. Encoder un k unique concentre artificiellement les "
                "réactions en rive : c'est le défaut connu du modèle de Winkler, pas de ce calcul.")
TABLE_VIDE = ('<table class="vtab"><thead><tr><th>Vérification</th><th class="fo">Formule</th><th class="n">Valeur</th>'
              '<th class="n">Limite</th><th class="n">Taux</th></tr></thead><tbody></tbody></table>')


# ------------------------------------------------------------------ l'état de la note : des fondations
def _fondation(nom: str) -> Dict:
    f = R.nouvelle_fondation(nom)
    f["trace"] = 0
    f["qc_seul"] = {"a_bas": Q.A_BAS, "a_haut": Q.A_HAUT}
    f["ouverte"] = None
    f["cotes"] = _cotes_neuves()
    return f


def _cotes_neuves() -> Dict:
    """L'assise en COTE, telle qu'une note neuve la porte : éteinte. ``assise`` : la cote de l'assise (None tant qu'elle n'a
    jamais été posée) ; ``terrains`` : la cote du terrain de chaque sondage, par son identifiant ; ``attente`` : celle
    qu'un tableau de laboratoire collé a donnée pour un essai qui attend d'être versé."""
    return {"actif": False, "assise": None, "terrains": {}, "attente": {}}


def _prof(d: float) -> str:
    """Une profondeur qui se déduit de SAISIES sans calcul : l'assise donnée en cote (la différence de deux cotes), la limite d'une
    couche (la somme d'épaisseurs) — écrite comme elles, deux décimales, trois quand l'une a un millimètre
    (« assise à 0,875 m sous ce terrain » se lisait « 0,88 » à côté de « −0,875 » et de « D = 0,875 m » : lot DH, étape 5, point
    10 bis). La profondeur d'influence et le profil sans module sont intégrés tranche par tranche : deux décimales."""
    return C.saisie(d, 2)


def _saisi(v: float) -> str:
    """La valeur tapée qu'un refus répète : telle que tapée (« −20,5 », « 1 234 567,5 »), jamais « 1e+308 »."""
    return C.saisie(v, 0, C.DECIMALES_CHAMP) if abs(float(v)) < 1e12 else "un nombre démesuré"


def _refuser_hors_borne(cle: str, v, nom: str = "") -> None:
    """UN champ hors de ses bornes, dit dans l'écriture du site (voir ``_refuser_hors_bornes``) ; ``nom`` : celui d'un champ qui
    emprunte les bornes d'un autre (le module HAUT d'une couche, celles de son module)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        return
    nom, (lo, hi) = nom or R.NOMS_CHAMPS.get(cle, cle), R.BORNES.get(cle, (None, None))
    if abs(v) > R.VRAISEMBLANCE:
        raise ValueError(f"{nom} : hors de toute vraisemblance, au plus {C.saisie(R.VRAISEMBLANCE)} dans l'unité du champ (saisi : {_saisi(v)})")
    if lo is not None and v < lo:
        raise ValueError(f"{nom} : au moins {C.saisie(lo)} (saisi : {_saisi(v)})")
    if hi is not None and v > hi:
        raise ValueError(f"{nom} : au plus {C.saisie(hi)} (saisi : {_saisi(v)})")


def _refuser_hors_bornes(f: Dict) -> None:
    """Les bornes des champs, dites AVANT le moteur (lot DH, étape 5, reliquat 57) : ``sol/rigidite.py`` les refuse lui-même, dans
    l'écriture de Python (« Largeur B : au moins 0,2 (saisi : -20) ») — son fichier ne change pas ; l'écran relit SES bornes, SES
    noms et SON plafond (``R.BORNES``, ``R.NOMS_CHAMPS``, ``R.VRAISEMBLANCE``) dans l'ordre où il les relit, et le dit dans
    l'écriture du site (« saisi : −20,5 »). Ce qui n'est pas un nombre reste au moteur. tests/test_api_web_sol.py lie les deux
    refus, champ par champ."""
    lire = _refuser_hors_borne
    for k in ("B", "L", "D", "q", "nappe", "nu"):
        lire(k, f.get(k))
    for s in f.get("sondages") if isinstance(f.get("sondages"), list) else []:
        s = s if isinstance(s, dict) else {}
        for c in s.get("couches") if isinstance(s.get("couches"), list) else []:
            for k in ("h", "qc", "rf", "M", "gamma"):
                lire(f"couche.{k}", c.get(k) if isinstance(c, dict) else None)
        imp = s.get("import") if isinstance(s.get("import"), dict) else {}
        for k in ("nappe", "seuil", "h_min"):
            lire(f"import.{k}", imp.get(k))
    for bloc in ("rapide", "theories", "abaque", "plat"):
        for k, v in (f.get(bloc) if isinstance(f.get(bloc), dict) else {}).items():
            lire(f"{bloc}.{k}", v)
    a = f.get("qc_seul") if isinstance(f.get("qc_seul"), dict) else {}
    for k, nom in RAPPORTS_QC:
        v = a.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and not Q.A_MIN <= v <= Q.A_MAX:
            raise ValueError(f"{nom} : entre {C.saisie(Q.A_MIN)} et {C.saisie(Q.A_MAX)} (saisi : {_saisi(v)})")


# Les fichiers de sol/ ne changent pas ; quatre de leurs messages parlent de l'ancien écran, d'un outil absent du navigateur ou du nom
# d'une fonction (« L'écran Streamlit s'arrête sur une erreur au même endroit (sol_theorie.profil_depuis_cpt). ») : l'écran les dit
# dans ses mots, le sens gardé (lot DH, étape 5 ; tests/test_reperes_ecrans.py les provoque)
_ANCIEN_ECRAN = re.compile(r" L'écran Streamlit [^.]*\(sol_\w+\.\w+\)\.")


def _dit(e) -> str:
    """Un refus de sol/ tel que l'écran l'écrit : sans l'ancien écran, sans nom de fonction ni valeur Python."""
    t = str(e)
    if t == SI.PDF_REFUSE:
        return "Un rapport PDF ne se lit pas ici : importer le fichier GEF ou CSV du bureau d'essais, ou recopier ses valeurs."
    t = _ANCIEN_ECRAN.sub("", t).replace("un enregistrement de l'écran « Raideur élastique des sols »", "une ancienne fondation enregistrée (raideur_sol.json)")
    return re.sub(r"( illisible(?: dans le fichier)?) : [\[{'\d].*$", r"\1", t)


RAPPORTS_QC = (("a_bas", "Module bas / qc"), ("a_haut", "Module haut / qc"))   # les deux rapports M / qc d'un essai sans frottement


def _lire_cote(v, nom: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{nom} : nombre attendu")
    if abs(float(v)) > COTE_MAX:
        raise ValueError(f"{nom} : entre {C.saisie(-COTE_MAX)} et {C.saisie(COTE_MAX)} m (saisi : {_saisi(v)})")
    return round(float(v), 3)


def _relire_cotes(k, g: Dict) -> Dict:
    """Les cotes relues pour la fondation ``g`` (déjà relue par le moteur) : des nombres, et seulement pour des sondages
    qui existent — un terrain en attente, seulement si son essai attend encore. En cote, CHAQUE sondage a son terrain :
    celui qui n'en a pas reçoit celui du premier qui en a un, sinon la cote qui garde la profondeur de la fondation."""
    k = k if isinstance(k, dict) else {}
    ids = [str(s["id"]) for s in g["sondages"]]
    out = _cotes_neuves()
    out["actif"] = k.get("actif") is True
    if k.get("assise") is not None:
        out["assise"] = _lire_cote(k["assise"], "Cote de l'assise")
    for cle, nom in (("terrains", "Cote du terrain"), ("attente", "Cote du terrain")):
        d = k.get(cle) if isinstance(k.get(cle), dict) else {}
        out[cle] = {i: _lire_cote(d[i], nom) for i in ids if d.get(i) is not None}
    en_attente = {str(s["id"]) for s in g["sondages"] if s["import"] is not None}
    out["attente"] = {i: v for i, v in out["attente"].items() if i in en_attente}
    if out["actif"]:
        if out["assise"] is None:
            connus = [out["terrains"][i] for i in ids if i in out["terrains"]]
            out["assise"] = round((connus[0] if connus else 0.0) - g["D"], 3)
        defaut = next((out["terrains"][i] for i in ids if i in out["terrains"]), round(out["assise"] + g["D"], 3))
        for i in ids:
            out["terrains"].setdefault(i, defaut)
    return out


def nouvel_etat() -> Dict:
    return {"version": 1, "fondations": [_fondation("F1")], "actif": 0}


def _relire(f) -> Dict:
    """Une fondation relue par le moteur (bornes de l'écran, types connus…), puis ce que le site y ajoute : ``trace``
    ramené à un sondage existant ; ``qc_seul``, les deux rapports M / qc d'un essai sans frottement (1,5 et 2,25 pour une
    note d'avant) ; ``ouverte``, la couche dépliée dans la liste — [sondage, couche] si elle existe, sinon aucune."""
    if not isinstance(f, dict):
        raise ValueError("une fondation doit être un objet")
    t = f.get("trace", 0)
    _refuser_hors_bornes(f)
    g = R.normaliser({k: v for k, v in f.items() if k not in PROPRES and k not in FACULTATIVES})
    t = int(t) if isinstance(t, (int, float)) and not isinstance(t, bool) else 0
    g["trace"] = min(max(0, t), len(g["sondages"]) - 1)
    q = f.get("qc_seul") if isinstance(f.get("qc_seul"), dict) else {}
    g["qc_seul"] = {k: Q.lire_a(q.get(k, defaut), nom) for (k, nom), defaut in zip(RAPPORTS_QC, (Q.A_BAS, Q.A_HAUT))}
    o = f.get("ouverte")
    g["ouverte"] = None
    if (isinstance(o, (list, tuple)) and len(o) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in o)
            and 0 <= o[0] < len(g["sondages"]) and 0 <= o[1] < len(g["sondages"][o[0]]["couches"])):
        g["ouverte"] = [o[0], o[1]]
    g["cotes"] = _relire_cotes(f.get("cotes"), g)
    mods = _relire_modules(f.get("modules"), g)
    if mods:
        g["modules"] = mods
    return g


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


def _relire_modules(m, g: Dict) -> Dict:
    """{id du sondage : [True si le module de la couche est SAISI, …]} : les seules listes valides (de la longueur des
    couches) qui diffèrent de la nature par défaut."""
    m = m if isinstance(m, dict) else {}
    out = {}
    for s in g["sondages"]:
        v = m.get(str(s["id"]))
        if (isinstance(v, list) and len(v) == len(s["couches"]) and all(isinstance(x, bool) for x in v)
                and v != _natures_par_defaut(s)):
            out[str(s["id"])] = list(v)
    return out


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


def _hors_sol(f: Dict) -> List[Dict]:
    """Les sondages dont le terrain est SOUS la cote de l'assise : la fondation n'y serait pas dans le sol."""
    k = f["cotes"]
    if not k["actif"]:
        return []
    return [s for s in f["sondages"] if _terrain(f, s) is not None and CO.profondeur(_terrain(f, s), k["assise"]) is None]


def _c(x: float) -> str:
    """Une COTE SAISIE à l'écran (l'assise, le terrain d'un sondage) : au moins au centimètre (« 78,50 »), et telle que
    saisie au-delà (« 50,405 », « −0,875 ») — ``commun.saisie(x, 2, 3)`` ; elle s'écrivait par ``fr(x, 2)`` : « assise à la
    cote 50,41 » pour 50,405 (lot DH, étape 4, P11 — K5.3d/K4.9 ; décision du bureau du 19/12/2026). Une cote CALCULÉE
    garde deux décimales (``fr(x, 2)``)."""
    return C.saisie(x, 2, DS.SAISIE)


LECTURE = 2            # la lecture d'un tableau collé (sol/lecture.py) : à relever quand sa règle change


def _relire_colles(brut: Dict, f: Dict) -> None:
    """Un essai collé et encore EN ATTENTE dans une note enregistrée est gardé avec son texte : s'il a été lu par une version d'avant
    (l'unité écrite y était effacée), il se relit, une fois ; ce que la lecture refuse aujourd'hui ne reste pas en attente — le
    refus s'écrit sous la zone de collage."""
    for avant, s in zip(brut["sondages"], f["sondages"]):
        imp = s["import"]
        if imp is None or imp["origine"] != "colle" or not s["colle"].strip():
            continue
        imp["lecture"] = LECTURE
        if avant["import"].get("lecture") == LECTURE:
            continue
        try:
            neuf = _lire_colle(s["colle"], imp["nom"], imp["nappe"])
        except ValueError:
            s["import"] = None
            f["cotes"]["attente"].pop(str(s["id"]), None)
            continue
        if neuf["points"] != imp["points"]:
            s["import"] = dict(neuf, lecture=LECTURE)
            _terrain_colle(f, s, s["colle"])


def normaliser(etat: Dict) -> Dict:
    """L'état reçu (navigateur, fichier .stab) relu par le moteur ; une fondation illisible lève une erreur claire."""
    fs = etat.get("fondations") if isinstance(etat, dict) else None
    if not fs:
        return nouvel_etat()
    if not isinstance(fs, list):
        raise ValueError("note abîmée : la liste des fondations est illisible")
    out = {"version": 1, "fondations": [_relire(f) for f in fs]}
    for brut, f in zip(fs, out["fondations"]):
        _relire_colles(brut, f)
    a = etat.get("actif", 0)
    a = int(a) if isinstance(a, (int, float)) and not isinstance(a, bool) else 0
    out["actif"] = min(max(0, a), len(out["fondations"]) - 1)
    return out


def _f(etat: Dict) -> Dict:
    return etat["fondations"][etat["actif"]]


def _indice(x) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return 0


def gerer_elements(etat: Dict, action: str, index: Optional[int] = None) -> None:
    """Les fondations de la note : en ouvrir une, en ajouter, en copier une (``index`` ; sans : l'ouverte — la copie
    s'insère juste après), en supprimer une (jamais la dernière)."""
    fs = etat["fondations"]
    if action == "activer":
        etat["actif"] = min(max(0, _indice(index)), len(fs) - 1)
    elif action == "ajouter":
        fs.append(_fondation(f"F{len(fs) + 1}"))
        etat["actif"] = len(fs) - 1
    elif action == "dupliquer":
        i = etat["actif"] if index is None else min(max(0, _indice(index)), len(fs) - 1)
        g = copy.deepcopy(fs[i])
        g["nom"] = f"{g.get('nom') or 'Fondation'} (copie)"
        fs.insert(i + 1, g)
        etat["actif"] = i + 1
    elif action == "supprimer" and len(fs) > 1:
        i = min(max(0, _indice(index)), len(fs) - 1)
        del fs[i]
        if etat["actif"] > i or etat["actif"] >= len(fs):
            etat["actif"] = max(0, etat["actif"] - 1)


# ------------------------------------------------------------------ la saisie
NOMBRES = {"B", "L", "D", "q", "nappe", "nu"}
CASES = {"nappe_active", "q_net"}
BLOCS = {"rapide", "theories", "abaque", "plat"}
CHAMPS_COUCHE = {"h", "qc", "rf", "M", "gamma"}
REGLAGES_IMPORT = {"nappe", "seuil", "h_min"}


def _nombre(valeur) -> float:
    x = C.lire_nombre(valeur)
    if x is None:
        raise ValueError(f"nombre illisible : « {valeur} »")
    return x


def _entier(valeur) -> int:
    x = _nombre(valeur)
    if x != int(x):
        raise ValueError(f"nombre entier attendu : « {valeur} »")
    return int(x)


def _case(valeur) -> bool:
    if isinstance(valeur, bool):
        return valeur
    if valeur in ("true", "1", 1):
        return True
    if valeur in ("false", "0", 0, "", None):
        return False
    raise ValueError("case : vrai ou faux attendu")


def modifier(etat: Dict, chemin: Sequence, valeur) -> Optional[str]:
    """Écrit une saisie dans la fondation ouverte, avec les effets de bord de l'écran Streamlit (le type d'une couche
    préremplit qc, Rf, M et γ ; « Remplir le tableau » reporte la nappe sur la fondation…). Le moteur relit la fondation :
    une valeur hors des bornes de l'écran est REFUSÉE avec un message (Streamlit la ramenait à la borne sans le dire) et la
    fondation reste intacte. Les boutons passent par le même chemin (« sondages/+ », « sondages/0/copie »,
    « sondages/0/import/valider »…)."""
    i = etat["actif"]
    f = etat["fondations"][i]
    avant = copy.deepcopy(f)
    ch = [int(c) if isinstance(c, str) and c.isdigit() else c for c in chemin]
    try:
        msg = _ecrire(f, ch, valeur)
        if msg:
            etat["fondations"][i] = avant
            return msg
        etat["fondations"][i] = _relire(f)
    except ValueError as e:
        etat["fondations"][i] = avant
        return f"Saisie refusée : {e}"
    # (un chemin ou une valeur forgés : le texte Python — « list index out of range », « unhashable type » — n'est pas un
    #  message ; audit du 28/11/2026, SOL-E02)
    except IndexError:
        etat["fondations"][i] = avant
        return "Saisie refusée : sondage ou couche inconnu"
    except KeyError:
        etat["fondations"][i] = avant
        return "Saisie refusée : champ inconnu"
    except TypeError:
        etat["fondations"][i] = avant
        return "Saisie refusée : valeur illisible"
    return None


def _ecrire(f: Dict, ch: List, valeur) -> Optional[str]:
    k0 = ch[0]
    if ch == ["nom"]:
        f["nom"] = str(valeur or "")
    elif ch == ["mode"]:
        if valeur not in R.LIBELLES_MODES:
            return f"Méthode inconnue : « {valeur} »"
        f["mode"] = valeur
    elif ch == ["critere"]:
        f["critere"] = _entier(valeur)
    elif ch == ["position"]:
        f["position"] = str(valeur)
    elif ch == ["trace"]:
        t = _entier(valeur)
        if not 0 <= t < len(f["sondages"]):
            return "Sondage inconnu"
        f["trace"] = t
    elif ch == ["ouverte"]:
        # la couche DÉPLIÉE de la liste (une seule à la fois) : « sondage/couche » ; la même une seconde fois, ou rien : repliée
        texte = str(valeur if valeur is not None else "").strip()
        if not texte:
            f["ouverte"] = None
            return None
        a, _, b = texte.partition("/")
        o = [_entier(a), _entier(b)]
        if not (0 <= o[0] < len(f["sondages"]) and 0 <= o[1] < len(f["sondages"][o[0]]["couches"])):
            return "Couche inconnue"
        f["ouverte"] = None if f.get("ouverte") == o else o
    elif len(ch) == 2 and k0 == "qc_seul" and ch[1] in ("a_bas", "a_haut"):
        f["qc_seul"][ch[1]] = _nombre(valeur)
    elif ch == ["cotes", "mode"]:
        # « sous le terrain » ou « en cote » ; la première fois, _relire pose l'assise à la cote qui GARDE la profondeur saisie
        if valeur not in ("profondeur", "cote"):
            return "Assise : « sous le terrain » ou « en cote »"
        f["cotes"]["actif"] = valeur == "cote"
    elif ch == ["cotes", "assise"]:
        f["cotes"]["assise"] = _nombre(valeur)
    elif len(ch) == 3 and ch[:2] == ["cotes", "terrains"]:
        if str(ch[2]) not in {str(s["id"]) for s in f["sondages"]}:
            return "Sondage inconnu"
        f["cotes"]["terrains"][str(ch[2])] = _nombre(valeur)
    elif len(ch) == 1 and k0 in NOMBRES:
        f[k0] = _nombre(valeur)
    elif len(ch) == 1 and k0 in CASES:
        f[k0] = _case(valeur)
    elif len(ch) == 2 and k0 in BLOCS and ch[1] in f[k0]:
        f[k0][ch[1]] = _case(valeur) if isinstance(f[k0][ch[1]], bool) else _nombre(valeur)
    elif ch == ["streamlit"]:
        return _reprendre_streamlit(f, valeur)
    elif k0 == "sondages":
        return _ecrire_sondage(f, ch[1:], valeur)
    else:
        return f"Champ inconnu : {'/'.join(map(str, ch))}"
    return None


def _reprendre_streamlit(f: Dict, valeur) -> Optional[str]:
    """« 📂 Ouvrir » de l'écran Streamlit : son fichier raideur_sol.json remplace la fondation ouverte (son nom gardé)."""
    if not isinstance(valeur, dict) or "texte" not in valeur:
        return "Fichier illisible"
    try:
        payload = json.loads(valeur["texte"])
    except (ValueError, TypeError):
        return "Fichier refusé : ce n'est pas un fichier JSON"          # (le message de json est en anglais)
    try:
        g = R.depuis_payload(payload, f.get("nom") or "F1")
    except ValueError as e:
        return f"Fichier refusé : {_dit(e)}"
    except (KeyError, TypeError):
        return "Fichier refusé : enregistrement incomplet"
    f.clear()
    f.update(g)
    f["trace"] = 0
    return None


def _sans_fs(points) -> bool:
    """Un essai SANS frottement (cône mécanique, qc seul) : aucune de ses mesures ne porte fs."""
    return not any(p[2] is not None for p in points)


def _regler_qc_seul(imp: Dict) -> Dict:
    """Un essai sans frottement se découpe sur qc seul (sol/qc_seul.py) : l'épaisseur minimale de ses couches naturelles
    part à 0,40 m — deux mesures au pas de 20 cm. L'aperçu ne la montre pas : le découpage s'affine de lui-même."""
    if _sans_fs(imp["points"]):
        imp["h_min"] = Q.H_MIN
    return imp


def _avis_laboratoire(pre: Dict) -> str:
    return ("Tableau du laboratoire reconnu (profondeur, cote, qc) : la colonne des cotes est écartée. Surface du sondage à la cote "
            f"{C.fr(pre['surface'], 2)}.")


def _terrain_colle(f: Dict, s: Dict, texte) -> None:
    """La cote du terrain que porte le tableau d'un laboratoire (profondeur + cote = constante : sol/qc_seul.preparer_colle),
    gardée EN ATTENTE pour ce sondage — elle devient la sienne quand l'essai est versé au tableau ; un tableau sans cote
    efface celle d'un collage précédent."""
    pre = Q.preparer_colle(str(texte or ""))
    if pre["reconnu"] and pre["surface"] is not None and abs(pre["surface"]) <= COTE_MAX:
        f["cotes"]["attente"][str(s["id"])] = float(pre["surface"])
    else:
        f["cotes"]["attente"].pop(str(s["id"]), None)


NOMS_LUS = {"z": "profondeur", "qc": "qc", "fs": "fs", "rf": "Rf"}


def _avis_mesures(points) -> List[str]:
    """Des mesures qu'un cône ne fait pas dans un sol (sol/lecture.plausible) : l'unité est à vérifier. Dit à l'aperçu, puis
    avec le résultat tant que l'essai est gardé (``_graves``)."""
    p, out = LE.plausible(points), []
    if p["qc_haut"]:
        out.append(f"La moitié des qc dépasse {C.nb(LE.QC_MAX)} MPa : vérifier l'unité de qc.")
    if p["rf_hors"]:
        out.append(f"Le rapport de frottement médian Rf = {C.nb(p['rf'], 1 if p['rf'] > 1 else 4)} % sort de la plage {C.nb(R.SI.RF_MIN_PLAUSIBLE)} à "
                   f"{C.nb(R.SI.RF_MAX_PLAUSIBLE)} % : vérifier les unités de qc et de fs.")
    return out


def _dit_lecture(lu: Dict, points) -> str:
    """Comment l'essai a été lu, quand cela ne va pas de soi : « qc : colonne « Pression » » (un titre que la lecture ne connaît pas),
    « qc en kg/cm², converti en MPa », « qc pris en MPa, fs en kPa » (aucune unité n'est écrite), « fs = Rf × qc ». '' pour un
    essai écrit dans les unités du module."""
    dits = [f"{NOMS_LUS[g]} : colonne «{C.NBSP}{titre[:40]}{C.NBSP}»" for g, titre in lu["places"]]
    dits += [f"{NOMS_LUS[g]} en {u}, converti{'e' if g == 'z' else ''} en {base}" for g, u, base in lu["converties"]]
    pris = [(g, u) for g, u in lu["supposees"] if g != "fs" or not _sans_fs(points)]
    if pris:
        dits.append(f"{NOMS_LUS[pris[0][0]]} pris en {pris[0][1]}" + "".join(f", {NOMS_LUS[g]} en {u}" for g, u in pris[1:]))
    return " ; ".join(dits + (["fs = Rf × qc"] if lu["rf"] else []))


def _annoncer(imp: Dict, lu: Dict) -> Dict:
    """L'essai lu, prêt pour l'aperçu : sa source dit comment il a été lu (elle reste au sondage une fois l'essai versé), ses
    avertissements ce qui n'est pas plausible."""
    dit = _dit_lecture(lu, imp["points"])
    imp["source"] += f" · {dit}" if dit else ""
    imp["avertissements"] += _avis_mesures(imp["points"])
    return _regler_qc_seul(imp)


def _lire_colle(texte: str, nom: str, nappe: float) -> Dict:
    """Un tableau collé, lu par l'analyseur de l'écran APRÈS sol/lecture.preparer : chaque colonne reconnue à son titre et
    convertie de l'unité écrite ; le tableau d'un laboratoire belge (profondeur, COTE, qc, effort total) collé tel quel
    donnait la cote pour qc et qc pour fs."""
    lu = LE.preparer(texte)
    imp = R.lire_tableau_colle(lu["texte"], nom, nappe)
    if lu["reconnu"]:
        imp["avertissements"].insert(0, _avis_laboratoire(lu))
    return _annoncer(imp, lu)


def _lire_fichier(nom: str, texte: str, nappe: float) -> Dict:
    """Un fichier d'essai, lu par l'analyseur de l'écran APRÈS sol/lecture.py (l'unité de chaque colonne : le titre d'un CSV,
    #COLUMNINFO d'un GEF). Une nappe mesurée à 0,00 m est une MESURE : sol/rigidite._attente la prend pour une absence
    (« nappe_m or nappe_defaut ») et rendait celle de la fondation — on lui donne donc 0 comme nappe par défaut."""
    bas, lu = nom.lower(), dict(LE.RIEN, texte=texte)
    if bas.endswith((".gef", ".csv", ".txt", ".asc")):
        lu = LE.preparer_gef(texte) if bas.endswith(".gef") else LE.preparer(texte, libre=False)
    au_sol = R.SI.importer(lu["texte"].encode("utf-8"), nom)["nappe_m"] == 0
    return _annoncer(R.lire_essai(nom, lu["texte"], 0.0 if au_sol else nappe), lu)


def _profil_essai(points) -> List[Dict]:
    """Le profil de CONVENTION d'un essai, pour y lire la diffusion des contraintes (``_diffusion``) : la profondeur sans
    mesure (sans module, comme elle le sera au tableau), puis le reste d'un bloc."""
    cs = Q.cellules(points)
    if not cs:
        return []
    tete = [{"h": cs[0][0], "gamma": Q.GAMMA_DEFAUT, "M": None, "nom": "—"}] if cs[0][0] > 1e-9 else []
    return tete + [{"h": cs[-1][1] - cs[0][0], "gamma": Q.GAMMA_DEFAUT, "M": 1.0, "nom": "—"}]


def _diffusion(f: Dict, profil: List[Dict], nappe, D: Optional[float] = None) -> List:
    """Ce que chaque profondeur PÈSE dans le tassement de cette fondation : par position de calcul, les tranches du moteur
    (profondeur sous le terrain naturel, Δσ·dz). Elles ne dépendent pas des modules — la diffusion de Boussinesq et le
    critère d'arrêt sur σ'v0 ne lisent que les épaisseurs et les poids — : ``profil`` porte des modules de convention.
    En pression nette nulle (la fondation pèse moins que les terres enlevées), la diffusion se lit en pression brute.
    ``D`` : la profondeur d'assise sous CE sondage (``_assise``) ; à défaut, celle de la fondation."""
    if not profil:
        return []
    p = R.parametres(f)
    D = p["D"] if D is None else float(D)
    out = []
    for pos in ST.POSITIONS:
        tranches = []
        for net in ((True, False) if p["q_net"] else (False,)):
            tranches = ST.tassement(profil, p["B"], p["L"], p["q"], D=D, nappe_m=nappe, critere=p["crit"], position=pos,
                                    q_net=net)["tranches"]
            if tranches:
                break
        out.append([(t["z_sous_tn"], t["delta_sigma"] * t["dz"]) for t in tranches])
    return out


def _apercu_qc(f: Dict, imp: Dict, D: Optional[float] = None) -> Dict:
    """L'aperçu d'un essai SANS frottement : ses couches (sol/qc_seul.decouper — naturelles, coupées à l'ASSISE, puis
    affinées pour CETTE fondation, jusqu'à ce que k tienne à 2 % du calcul mesure par mesure), leurs modules M = a·qc
    aux deux rapports de la fondation, les lignes du tableau des couches (h, qc, M, M haut), et ``ecart`` : ce que k
    sur ces lignes, arrondies comme elles le seront, garde d'écart avec le calcul mesure par mesure (None s'il ne se
    mesure pas : l'assise sous la fin de l'essai)."""
    a = f["qc_seul"]
    D = float(f["D"]) if D is None else float(D)
    pts = [tuple(p) for p in imp["points"]]
    poids = _diffusion(f, _profil_essai(pts), float(imp["nappe"]), D)
    couches = Q.modules(Q.decouper(pts, imp["h_min"], coupes=(D,), poids=poids), a["a_bas"], a["a_haut"])
    lignes = Q.lignes_tableau(couches)
    return {"couches": couches, "lignes": lignes, "ecart": Q.ecart_k(pts, [(x["h"], x["qc"]) for x in lignes], poids)}


ECARTS_MAX = 40
_ECARTS: "OrderedDict[str, Optional[float]]" = OrderedDict()          # les derniers écarts mesurés (``_ecart_tableau``)


def _ecart_tableau(f: Dict, s: Dict) -> Optional[float]:
    """Les couches d'un sondage né d'un essai résument-elles ENCORE ses mesures, pour la fondation du moment ? k sur le
    tableau rapporté à k mesure par mesure, moins un. Le découpage a été fait pour une assise et une taille : si elles
    changent, il peut ne plus tenir. Un essai SANS frottement : sur les épaisseurs et les pointes du tableau
    (sol/qc_seul.ecart_k). Un essai À frottement : sur ses seules LIMITES de couches, chacune prise au module de ses
    mesures (sol/frottement.ecart_limites) — ses modules ont pu être retouchés à la main, ce n'est pas un écart.
    Un essai revenu à l'aperçu (« Redécouper l'essai ») n'y change rien : k reste celui du tableau tant qu'il n'est pas versé.
    None si cela ne se mesure pas : pas d'essai gardé, une couche sans module sous la fondation.
    Gardé d'une requête à l'autre : le niveau de CHAQUE fondation de la note le lit, et il coûte huit fois le calcul du
    sondage pour un essai au pas de 2 cm."""
    if not s["points"]:
        return None
    lus = [lv for lv in (R.lire_couche(c) for c in s["couches"]) if lv["h"] > 0]
    if not lus:
        return None
    cle = json.dumps([R.parametres(f), f["nu"], _assise(f, s), s["nappe"], [[lv["h"], lv["qc"], lv["gamma"]] for lv in lus], s["points"]])
    if cle not in _ECARTS:
        _ECARTS[cle] = _mesurer_ecart(f, s, lus)
        while len(_ECARTS) > ECARTS_MAX:
            _ECARTS.popitem(last=False)
    _ECARTS.move_to_end(cle)
    return _ECARTS[cle]


def _mesurer_ecart(f: Dict, s: Dict, lus: List[Dict]) -> Optional[float]:
    """Le calcul de ``_ecart_tableau`` ; ``lus`` : les couches épaisses du sondage."""
    poids = _diffusion(f, [{"h": lv["h"], "gamma": lv["gamma"], "M": 1.0, "nom": "—"} for lv in lus], R.parametres(f)["nappe"], _assise(f, s))
    pts = [tuple(x) for x in s["points"]]
    if _sans_fs(pts):
        return Q.ecart_k(pts, [(lv["h"], lv["qc"]) for lv in lus], poids)
    ep = [lv["h"] for lv in lus]
    # (les modules de l'essai ont été tirés avec la nappe de SON aperçu, gardée sur le sondage)
    nappe = s["nappe"] if s["nappe"] is not None else R.parametres(f)["nappe"]
    return FR.ecart_limites(FR.cellules_tableau(pts, ep, nappe, float(f["nu"])), ep, poids)


def _valider_qc_seul(f: Dict, i: int) -> None:
    """« Remplir le tableau » d'un essai sans frottement : les couches du sondage remplacées par le découpage sur qc seul
    (type « — », à choisir), puis les mêmes reports que l'import de l'écran (R.valider_import) : les mesures gardées, la
    nappe de l'aperçu sur le sondage ET sur la fondation, le nom et la source de l'essai."""
    s = f["sondages"][i]
    imp = s["import"]
    lignes = [x for x in _apercu_qc(f, imp, _assise(f, s, True))["lignes"]]
    if not any(x["M"] > 0 for x in lignes):
        raise ValueError("Aucune couche exploitable n'a pu être formée.")
    couches = []
    for x in lignes:
        c = R.nouvelle_couche(h=x["h"], type_sol="—", qc=x["qc"], rf=0.0, M=x["M"], gamma=Q.GAMMA_DEFAUT)
        c["M_haut"] = x["M_haut"]
        couches.append(c)
    _verser(f, i, couches)


def _verser(f: Dict, i: int, couches: List[Dict]) -> None:
    """Les reports de « Remplir le tableau » (ceux de R.valider_import) : les couches du sondage remplacées, les mesures
    gardées, la nappe de l'aperçu sur le sondage ET sur la fondation (cochée), le nom et la source de l'essai."""
    s = f["sondages"][i]
    imp = s["import"]
    s["couches"] = couches
    _fixer_natures(f, s, [False] * len(couches))                              # des modules CALCULÉS (D9 a)
    s["nappe"] = float(imp["nappe"])
    f["nappe_active"], f["nappe"] = True, float(imp["nappe"])
    if imp["source"]:
        s["source"] = imp["source"]
    s["points"] = [list(p) for p in imp["points"]]
    s["nom"] = imp["nom"]
    s["import"], s["colle"] = None, ""
    if str(s["id"]) in f["cotes"]["attente"]:
        f["cotes"]["terrains"][str(s["id"])] = f["cotes"]["attente"].pop(str(s["id"]))


def _profil_fs(couches: List[Dict]) -> List[Dict]:
    """Le profil de CONVENTION d'un essai à frottement, pour y lire la diffusion des contraintes (``_diffusion``) : ses
    couches (celles de l'écran, ou les lignes du tableau) à leur poids ; la profondeur sans mesure reste sans module,
    comme elle le sera au tableau."""
    return [{"h": c["h"], "gamma": c["gamma"], "M": 1.0 if c.get("mesure", True) else None, "nom": "—"} for c in couches if c["h"] > 0]


def _apercu_fs(f: Dict, imp: Dict, D: Optional[float] = None) -> Dict:
    """L'aperçu d'un essai AVEC frottement : les couches de l'écran (Robertson, aux réglages de l'aperçu — ``naturelles``),
    coupées à l'ASSISE puis affinées pour CETTE fondation (sol/frottement.decouper : k tient à 2 % du calcul mesure par
    mesure, aux deux bornes du module) ; les lignes du tableau des couches ; ``complet`` (False : une couche entière
    sans module) ; ``ecart`` : ce que k sur ces lignes, arrondies comme elles le seront, garde d'écart avec le calcul
    mesure par mesure (None s'il ne se mesure pas). ValueError si le découpage de l'écran échoue (R.decouper)."""
    D = float(f["D"]) if D is None else float(D)
    pts = [tuple(p) for p in imp["points"]]
    nappe, nu = float(imp["nappe"]), float(f["nu"])
    nat = R.decouper(pts, nappe, imp["seuil"], imp["h_min"], nu)
    r = FR.decouper(pts, nat, nappe, nu, coupes=(D,), poids=_diffusion(f, _profil_fs(nat), nappe, D))
    lignes = FR.lignes_tableau(r["couches"])
    return {"couches": r["couches"], "lignes": lignes, "complet": r["complet"], "naturelles": nat,
            "ecart": FR.ecart_k(r["cellules"], lignes, _diffusion(f, _profil_fs(lignes), nappe, D))}


def _valider_fs(f: Dict, i: int) -> None:
    """« Remplir le tableau » d'un essai à frottement : les couches du sondage remplacées par le découpage VÉRIFIÉ (Rf, les
    deux modules au millième, le poids, Ic et la classe de Robertson — qui nomme la couche, le type de la base restant
    à choisir), puis les reports de l'écran. R.valider_import, lui, verse les couches de l'écran telles quelles : une
    par nature de sol, à cheval sur l'assise, le module bas arrondi au dixième, le type tiré des mots de la classe."""
    lignes = _apercu_fs(f, f["sondages"][i]["import"], _assise(f, f["sondages"][i], True))["lignes"]
    if not lignes:
        raise ValueError("Aucune couche exploitable n'a pu être formée.")
    couches = []
    for x in lignes:
        c = R.nouvelle_couche(h=x["h"], type_sol=x["type"], qc=x["qc"], rf=x["rf"], M=x["M"], gamma=x["gamma"])
        c["M_haut"], c["Ic"], c["sbt"] = x["M_haut"], x["Ic"], x["sbt"]
        couches.append(c)
    _verser(f, i, couches)


def _ecrire_sondage(f: Dict, ch: List, valeur) -> Optional[str]:
    if ch == ["+"]:
        R.ajouter_sondage(f)
        return None
    i = ch[0]
    s = f["sondages"][i]
    reste = ch[1:]
    if reste == ["-"]:
        if not R.supprimer_sondage(f, i):
            return "Il faut au moins un sondage"
        if f["trace"] > i or f["trace"] >= len(f["sondages"]):
            f["trace"] = max(0, f["trace"] - 1)
        f["ouverte"] = None
    elif reste == ["copie"]:
        R.copier_sondage(f, i)
        if str(s["id"]) in f["cotes"]["terrains"]:                # la copie part du même terrain
            f["cotes"]["terrains"][str(f["sondages"][-1]["id"])] = f["cotes"]["terrains"][str(s["id"])]
    elif reste == ["nom"]:
        s["nom"] = str(valeur or "")
    elif reste == ["redecouper"]:
        # l'essai GARDÉ du sondage (ses mesures) revient à l'aperçu : ses réglages se revoient, et « Remplir le tableau »
        # le redécoupe pour la fondation du moment. « Abandonner » laisse les couches telles quelles.
        if not s["points"]:
            return "Ce sondage n'a pas d'essai à redécouper"
        s["import"] = _regler_qc_seul({
            "nom": s["nom"] or "CPT", "source": s["source"], "points": [list(x) for x in s["points"]],
            "avertissements": _avis_mesures(s["points"]),
            "nappe": float(s["nappe"] if s["nappe"] is not None else f["nappe"]), "seuil": R.IMPORT_DEFAUT["seuil"],
            "h_min": R.IMPORT_DEFAUT["h_min"], "origine": "fichier"})
        s["colle"] = ""
    elif reste == ["fichier"]:
        if not isinstance(valeur, dict) or "texte" not in valeur:
            return "Fichier illisible"
        nom_f = str(valeur.get("nom") or "essai")
        try:
            imp = _lire_fichier(nom_f, str(valeur["texte"]), f["nappe"])
        except ValueError as e:
            # le classeur d'un laboratoire enregistré en CSV ou TXT : l'analyseur de l'écran n'en reconnaît pas l'en-tête
            # (« D ; TAW / DNG ; qc ; Qt ») ; sa colonne de cotes le fait reconnaître
            if not Q.preparer_colle(str(valeur["texte"]))["reconnu"]:
                return f"Lecture impossible : {_dit(e)}"
            try:
                imp = _lire_colle(str(valeur["texte"]), re.sub(r"\.[^.]+$", "", nom_f) or "essai", f["nappe"])
            except ValueError as e2:                             # (la raison du tableau reconnu : une unité inconnue…)
                return f"Lecture impossible : {_dit(e2)}"
            imp["origine"] = "fichier"
            imp["source"] = imp["source"].replace("Tableau collé", "Tableau du laboratoire")
        s["import"] = imp
        s["colle"] = ""
        _terrain_colle(f, s, valeur["texte"])
    elif reste == ["colle"]:
        texte = str(valeur or "")
        if texte == s["colle"]:
            return None
        s["colle"] = texte
        en_attente = s["import"] is not None and s["import"].get("origine") == "colle"
        if not texte.strip():
            if en_attente:
                s["import"] = None
                f["cotes"]["attente"].pop(str(s["id"]), None)
            return None
        try:
            s["import"] = dict(_lire_colle(texte, s["nom"] or "Tableau", f["nappe"]), lecture=LECTURE)
            _terrain_colle(f, s, texte)
        except ValueError:
            if en_attente:
                s["import"] = None                       # l'erreur s'affiche sous la zone, le texte est gardé
                f["cotes"]["attente"].pop(str(s["id"]), None)
    elif reste and reste[0] == "import":
        imp = s["import"]
        if imp is None:
            return "Aucun essai en attente"
        if reste[1:] == ["valider"]:
            try:
                (_valider_qc_seul if _sans_fs(imp["points"]) else _valider_fs)(f, i)
            except ValueError as e:
                return f"Import impossible : {_dit(e)}"
            f["trace"] = i
            f["ouverte"] = None
        elif reste[1:] == ["annuler"]:
            if imp.get("origine") == "colle":
                s["colle"] = ""
            s["import"] = None
            f["cotes"]["attente"].pop(str(s["id"]), None)
        elif len(reste) == 2 and reste[1] in REGLAGES_IMPORT:
            imp[reste[1]] = _nombre(valeur)
        else:
            return "Réglage d'import inconnu"
    elif reste and reste[0] == "couches":
        if reste[1:] == ["+"]:
            nat = _natures(f, s)
            R.ajouter_couche(s)
            _fixer_natures(f, s, nat + [True])                   # son module sera tapé
            f["ouverte"] = [i, len(s["couches"]) - 1]            # la couche neuve s'ouvre : elle est à remplir
            return None
        j = reste[1]
        c = s["couches"][j]
        if reste[2:] == ["-"]:
            nat = _natures(f, s)
            if not R.supprimer_couche(s, j):
                return "Il faut au moins une couche"
            _fixer_natures(f, s, nat[:j] + nat[j + 1:])
            f["ouverte"] = None
        elif reste[2:] == ["type"]:
            if valeur not in R.TYPES:
                return f"Type de sol inconnu : « {valeur} »"
            R.appliquer_type(c, valeur)
        elif reste[2:] == ["prudent"]:
            # « M = 1,5 × qc » d'un geste : la valeur prudente des rapports de sondage belges (sol/qc_seul.A_BAS)
            m = Q.module_prudent(c.get("qc"))
            if m is None:
                return "Module prudent : saisir d'abord la pointe qc de la couche"
            c["M"] = round(m, 3)
            _fixer_natures(f, s, [x if k != j else False for k, x in enumerate(_natures(f, s))])   # M = 1,5 × qc : CALCULÉ
        elif reste[2:] == ["organique"]:
            # « M = 0,5 à 0,7 × qc » d'un geste : l'argile organique et la tourbe des rapports de sondage belges
            # (sol/qc_seul.A_ORGANIQUE) — la corrélation d'un essai à frottement y rend plusieurs fois plus
            q = float(c.get("qc") or 0.0)
            if q <= 0:
                return "Module d'un sol organique : saisir d'abord la pointe qc de la couche"
            nat = _natures(f, s)
            c["M"], c["M_haut"] = round(Q.A_ORGANIQUE[0] * q, 3), round(Q.A_ORGANIQUE[1] * q, 3)
            _fixer_natures(f, s, [x if k != j else False for k, x in enumerate(nat)])
        elif reste[2:] == ["M_haut"]:
            # la borne haute du module, saisie à la main (vide : pas d'encadrement) — jusque-là elle ne venait que d'un import
            # (27/12/2026, réunion de l'étape 5 — règles du signe et de la façon de Python) ses bornes sont celles du module, dites
            # ici d'abord : le moteur les redisait « saisi : -20,5 », « saisi : 1,23457e+06 »
            v = C.lire_auto(valeur)
            _refuser_hors_borne("couche.M", v, "Module haut")
            c["M_haut"] = None if v is None else R.lire_nombre(v, "couche.M", "Module haut")
        elif len(reste) == 3 and reste[2] in CHAMPS_COUCHE:
            c[reste[2]] = _nombre(valeur)
            if reste[2] == "M":
                _fixer_natures(f, s, [x if k != j else True for k, x in enumerate(_natures(f, s))])     # tapé : SAISI
        else:
            return "Champ de couche inconnu"
    else:
        return "Champ de sondage inconnu"
    return None


def choisir_section(etat: Dict, role: str, nom: str) -> None:
    """Pas de sélecteur dans ce module (aucun choix dans un catalogue à dimensionner) : sans effet."""
    return None


def selecteur(etat: Dict, role: str, familles=None, froid: bool = True) -> str:
    """Pas de sélecteur dans ce module : une liste vide, au format de la brique commune."""
    return C.selecteur(role, "Sans objet", "aucun choix dans un catalogue", "", [], 0, "")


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


_INDICE = re.compile(r"<sub>(.*?)</sub>")


def _sans_balises(h: str) -> str:
    """Le texte d'un fragment HTML du module (des indices <sub>, jamais une saisie) : pour une aide au survol, une ligne
    de l'en-tête d'une vue."""
    return _BALISES.sub("", h)


def _ligne(nom: str, quoi: str, valeur: str, calcul: str = "", gov: bool = False, niv: str = "c", noms=()) -> str:
    """Une ligne du résultat SANS taux (k n'est pas vérifié, il est calculé) : le nom et la valeur (``valeur``, du
    texte), puis ce qu'elle est (``quoi``, du HTML du module). La ligne de l'établi compact (C.ligne_verif), sa valeur
    dite en mots à la place du taux — comme les quantités du taux d'armature. ``noms`` : le nom TAPÉ que la ligne porte (un
    sondage), lu tel quel."""
    return C.ligne_verif(nom, quoi, None, niv, calcul=calcul, gov=gov, etat_txt=valeur, noms=noms)


def _grp(titre: str, aide: str = "") -> str:
    """Un titre de groupe dans une rubrique ; son aide (du TEXTE) au survol de ⓘ, plus en paragraphe."""
    a = f'<span class="aide" title="{C.esc(aide)}">{C.icon("info")}</span>' if aide else ""
    return f'<div class="grp">{titre}{a}</div>'


def _verdict(valeur: str, titre: str, texte: str, niv: str = "", unite: str = "MN/m³", lettre: str = "k") -> str:
    """L'en-tête du résultat : la valeur de k en grand (pas un taux), ce qu'elle est, d'où elle vient."""
    u = f'<small class="u">{unite}</small>' if unite else ""
    lt = f"<small>{lettre}</small>" if lettre else ""
    return (f'<div class="verdict sol-v"><span class="chip xl sol-k {niv}">{lt}{valeur}{u}</span>'
            f'<div class="gov"><b>{titre}</b>{texte}</div></div>')


def _fenetre(ident: str, titre: str, sous: str, hyps: List[str], table: str, detail: str, pied: str = "") -> str:
    """La fenêtre de calcul commune (C.fenetre_calcul : hypothèses, tableau, détail des formules), son tableau remplacé
    par celui du module : des grandeurs calculées, pas des vérifications à un taux."""
    h = C.fenetre_calcul(ident, titre, sous, hyps, [], detail, pied)
    if TABLE_VIDE not in h:                                     # pragma: no cover — la brique commune a changé
        raise RuntimeError("fenetre_calcul : le tableau vide attendu n'y est plus")
    return h.replace(TABLE_VIDE, table)


def _vtab(entetes: List[Tuple[str, bool]], lignes: List[List[str]], gov: int = -1) -> str:
    # (lot DH, étape 4, Traitement — vu sur la capture du téléphone) l'en-tête d'une colonne de TEXTE (« Formule », « Nature »…)
    # porte la classe de ses cases, comme la fenêtre commune (``commun.colonne_texte``) : au téléphone, la charte cache une
    # FORMULE (« .vtab .fo:not(.inf) ») — sans elle, les cases disparaissaient sous un en-tête resté et chaque valeur se lisait
    # sous le titre de sa voisine (« 15,71 », des MN/m³, sous « k [kN/m³] »)
    def attributs(k, valeur=False, derniere=False):
        t, n = entetes[k]
        return (f'class="{"n v" if derniere else "n"}"' if n else f'class="{"nm" if valeur else ""}"' if k == 0 else C.colonne_texte(t))
    th = "".join(f"<th {attributs(k)}>{t}</th>" for k, (t, _n) in enumerate(entetes))
    tr = "".join(f'<tr class="{"gov" if r == gov else ""}">' + "".join(
        f"<td {attributs(k, True, k == len(li) - 1)}>{c}</td>"
        for k, c in enumerate(li)) + "</tr>" for r, li in enumerate(lignes))
    return f'<table class="vtab sol-vtab"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def _groupe(titre: str, lignes: List[Dict], note: str = "") -> str:
    n = f'<div class="sol-note">{note}</div>' if note else ""
    return f'<div class="ck-g"><div class="ck-t">{titre}</div>{n}{C.lignes_fx(lignes)}</div>'


def _fx(parts: List[str], res: str) -> Dict:
    return {"parts": parts, "res": res, "niveau": ""}


def _lien_csv(nom_fichier: str, texte: str, libelle: str) -> str:
    """Un export CSV : un lien de téléchargement (le contenu en URL data:, encodé) — le bouton « ⬇️ CSV » de l'écran."""
    return (f'<a class="btn sm sol-dl" download="{C.esc(nom_fichier)}" href="data:text/csv;charset=utf-8,{quote(texte, safe="")}">'
            f'{C.icon("download")}{C.esc(libelle)}</a>')


# ------------------------------------------------------------------ les calculs de la note (le moteur)
def _k_lus(res: Dict, pos: str) -> List[Dict]:
    """Les sondages dont k est CALCULÉ à la position ``pos`` : son zéro dit « non calculé », jamais une raideur nulle."""
    return [r for r in res["resultats"] if r["zones"][pos]["k_haut_MNm3"] > 0]


def _sur_k_calcules(res: Dict) -> Dict:
    """Le résultat du moteur, l'enveloppe et le zonage lus sur les seuls k calculés (second audit du 23/12/2026). Le moteur ne
    compte à part que les couches sans module : un sondage qui s'arrête au-dessus de l'assise, ou dont la pression nette est
    nulle, sortait de l'« Enveloppe tous sondages » sans être nommé, et son zéro ouvrait chaque zone (« 0,00–22,64 »).
    Un k dont seule la borne HAUTE se calcule — le module M d'une couche effacé, son « module haut » resté — n'est pas calculé :
    ses deux bornes valent zéro (« 0,00–2,83 » se lisait comme une raideur, et ouvrait l'enveloppe)."""
    def deux(d, bas, haut):
        return d if d[bas] > 0 else dict(d, **{haut: 0.0})

    res = dict(res, scia=[deux(x, "k_bas", "k_haut") for x in res["scia"]],
               resultats=[dict(deux(r, "k_bas", "k_haut"), zones={p: deux(z, "k_bas_MNm3", "k_haut_MNm3") for p, z in r["zones"].items()}) for r in res["resultats"]])
    lus, m, env = _k_lus(res, res["position"]), len(res["resultats"]) + len(res["ecartes"]), None
    if lus:
        ks = [r["zones"][res["position"]][b] for b in ("k_bas_MNm3", "k_haut_MNm3") for r in lus]
        unique = max(ks) - min(ks) <= 1e-6
        env = {"libelle": "Enveloppe tous sondages" if len(lus) == m else f"Enveloppe des {len(lus)} sondages calculés sur {m}",
               "unique": unique, "k_min": ks[0] if unique else min(ks), "k_max": ks[0] if unique else max(ks)}
    zones = []
    for z in res["zonage"]:
        ks = [r["zones"][z["position"]] for r in _k_lus(res, z["position"])]
        zones.append(dict(z, k_bas=min((k["k_bas_MNm3"] for k in ks), default=0.0), k_haut=max((k["k_haut_MNm3"] for k in ks), default=0.0)))
    return dict(res, enveloppe=env, zonage=zones)


def _graves(f: Dict, res: Dict) -> List[Dict]:
    """LES messages graves d'un calcul de profil — ce qui met ses k en doute — en UNE liste, que lisent le niveau de la note,
    la colonne des résultats et ce qu'un autre module reprend (second audit du 23/12/2026 : chaque lecteur avait la sienne, et
    quatre causes sur huit y manquaient). Chacun : ``messages`` [(HTML, grave)] de l'écran ; ``reserve``, la même chose en une
    phrase de texte simple ; ``annexe`` : à redire dans la page reprise, dont aucune ligne ne le montre ; ``a_completer`` : la
    note l'est."""
    rs = res["resultats"]
    lus = _k_lus(res, f["position"])
    calcules = {r["index"] for r in lus}
    out = []

    def grave(messages, reserve="", annexe=True, a_completer=True):
        out.append({"messages": messages, "reserve": reserve, "annexe": annexe, "a_completer": a_completer})

    couvre = f" Les valeurs ci-dessous ne couvrent que {len(lus)} sondage(s) sur {len(rs) + len(res['ecartes'])}." if lus else ""
    for s in _hors_sol(f):
        grave([(f"{C.esc(s['nom'])} : son terrain (cote {_c(_terrain(f, s))}) est SOUS l'assise (cote {_c(f['cotes']['assise'])}). "
                "Vérifier les deux cotes dans « Fondation » : ce sondage est calculé comme une fondation posée en surface.", True)],
              f"{s['nom']} : terrain sous l'assise.")
    if res["ecartes"]:
        noms = ", ".join(res["ecartes"])
        grave([(f"{C.esc(noms)} n'entre pas dans les résultats : aucune couche ne porte de module M.{couvre}", True)],
              f"{noms} n'entre pas dans les résultats : aucune couche ne porte de module M.")
    # (le moteur juge une couche sans module au CENTRE ; à l'angle, la diffusion descend moins bas : k peut y être calculé)
    for ou, noms in ((" au centre", {True}), ("", {False})):
        sans_module = [r for r in rs if "incomplet" in r["convergence"] and (r["index"] in calcules) in noms]
        if sans_module:
            grave([(f"{C.esc(r['nom'])} : k non calculable{ou}. {_conv(r['convergence'])}. Une couche sans module ne peut pas être "
                    "traitée comme incompressible — ce serait l'hypothèse la plus favorable possible, et elle surestime k. "
                    "Compléter la colonne M de cette couche.", True) for r in sans_module],
                  f"k non calculable{ou} pour {', '.join(r['nom'] for r in sans_module)} (une couche sans module M sous l'assise).", annexe=False)
    for r in rs:
        if lus and r["index"] not in calcules and "incomplet" not in r["convergence"]:
            grave([(f"{C.esc(r['nom'])} : k non calculable, {_conv(r['convergence'])}.{couvre}", True)],
                  f"k non calculable pour {r['nom']} : {_texte_fr(r['convergence'])}.", annexe=False)
    if not lus and f["q_net"] and rs and all("pression nette nulle" in str(r["convergence"]) for r in rs):
        grave([("La fondation pèse moins que les terres enlevées. Dans « Fondation », choisir « Calculer en pression "
                "brute » : k sort alors en valeur basse.", True)], a_completer=False)
    if res["courts"]:
        grave(_messages_courts(res), f"Profil trop court pour {', '.join(res['courts']['noms'])} : k est surestimé.",
              a_completer=any("épuisé" in r["convergence"] for r in rs))
    for r in lus:
        s = f["sondages"][r["index"]]
        e = _ecart_tableau(f, s)
        if e is not None and abs(e) > ECART_ALERTE:
            grave([(f"{C.esc(r['nom'])} : ces couches ne résument plus l'essai pour cette fondation, k y sort {_signe(e)}. "
                    "« Redécouper l'essai » les refait.", True)],
                  f"Les couches de {r['nom']} ne résument plus l'essai pour cette fondation : k y sort {_signe(e)}.")
        for avis in _avis_mesures(s["points"]):
            grave([(f"{C.esc(r['nom'])} : {avis[0].lower()}{avis[1:]}", True)], f"{r['nom']} : {avis[0].lower()}{avis[1:]}")
    return out


def _messages_courts(res: Dict) -> List[Tuple[str, bool]]:
    """Les messages d'un profil trop court (HTML, grave) : celui de l'écran Streamlit, puis les deux précisions du site."""
    co = res["courts"]
    out = [(f"Profil trop court — k surestimé. Pour {C.esc(', '.join(co['noms']))}, l'intégration s'est arrêtée à "
            f"{_prof(co['manque'])} m sous l'assise parce que les couches saisies s'arrêtent là, et non parce que la "
            "contrainte était devenue négligeable. Le tassement est donc tronqué et le k affiché est trop élevé — c'est "
            "un écart du mauvais côté pour les moments de la dalle. Prolonger le profil : sous une fondation de "
            f"{C.fr(co['B'], 1)} m, il faut typiquement descendre à {C.fr(co['profondeur_conseillee'], 0)} m.", True)]
    if co["profondeur_conseillee_tn"] > co["profondeur_conseillee"] + 1e-9:
        out.append((f"Précision du site : ces {C.fr(co['profondeur_conseillee'], 0)} m (2,5·B) se comptent sous l'assise ; le "
                    "profil, saisi depuis le terrain naturel, doit donc descendre à au moins D + 2,5·B = "
                    f"{C.fr(co['profondeur_conseillee_tn'], 1)} m sous le TN.", False))
    plaf = [r["nom"] for r in res["resultats"] if "plafond" in r["convergence"]]
    if plaf:
        out.append((f"Précision du site : pour {C.esc(', '.join(plaf))}, l'arrêt vient du plafond de calcul 6·B, pas de la fin "
                    "du profil saisi ; le message repris ci-dessus le dit mal.", False))
    return out


def calculer(f: Dict) -> Dict:
    """Le moteur sur une fondation, selon sa méthode ; rend ``{"mode", "res" | "x", "niveau", "k"}`` — ``k`` : (bas, haut) du
    résumé, ou None — et, pour un profil, ``graves`` (``_graves``)."""
    m = f["mode"]
    if m in ("cpt", "profil"):
        # (sol/cotes.resultats : rigidite.resultats_profil, chaque sondage à SA profondeur d'assise — à profondeurs
        #  égales, le même dictionnaire, clé pour clé : tests/test_sol_cotes.py)
        res = _sur_k_calcules(CO.resultats(f, [_assise(f, s) for s in f["sondages"]]))
        env, graves = res["enveloppe"], _graves(f, res)
        if not res["resultats"] or any(g["a_completer"] for g in graves):
            niv = "c"                                            # à compléter (un profil épuisé : k surestimé)
        elif env is None:
            niv = "x"
        else:
            niv = "i"
        return {"mode": m, "res": res, "graves": graves, "niveau": niv, "k": (env["k_min"], env["k_max"]) if env else None}
    if m == "rapide":
        x = R.calcul_rapide(f["rapide"]["q"], f["rapide"]["w"])
        return {"mode": m, "x": x, "niveau": "i" if x["etat"] == "ok" else "x", "k": (x["k_MNm3"], x["k_MNm3"]) if x["k_MNm3"] > 0 else None}
    if m == "theories":
        x = R.theories(**f["theories"])
        if x["L"] != x["B"]:
            # (les deux formules élastiques gardent le coefficient de forme du CARRÉ, 0,88 et 1,12, quelle que soit la longueur :
            #  dit partout où leur domaine s'écrit — docs/sol/RIGIDITE_SOL_MOTEUR.md § 5, point 9)
            x["methodes"] = [dict(y, domaine=y["domaine"] + " · semelle carrée") if y["cle"] in ("rigide", "souple") else y for y in x["methodes"]]
        return {"mode": m, "x": x, "niveau": "i" if x["etat"] == "ok" else "x", "k": (x["k_retenu"], x["k_retenu"]) if x["k_retenu"] > 0 else None}
    if m == "abaque":
        x = R.abaque(**f["abaque"])
        return {"mode": m, "x": x, "niveau": "i", "k": None}
    x = R.plat(**f["plat"])
    return {"mode": m, "x": x, "niveau": "i" if x["etat"] == "ok" else "x", "k": (x["keq"] / 1000.0, x["keq"] / 1000.0) if x["keq"] > 0 else None}


def _resume_k(f: Dict, c: Dict) -> str:
    if c["mode"] == "abaque":
        return f"abaque · B = {C.nb(f['abaque']['B'])} m"
    if not c["k"]:
        return "k non calculé"
    kb, kh = c["k"]
    nd = 0 if c["mode"] == "plat" else 2
    return f"k = {_plage(kb, kh, nd)} MN/m³"


def resume_note(etat: Dict, calculs: List[Dict]) -> Dict:
    """Le résumé de la NOTE : une consultation (pas de taux) ; « à compléter » ou « calcul impossible » dès qu'une
    fondation l'est, la fondation nommée."""
    niv = C.pire_niveau(x["niveau"] for x in calculs)
    i = min(range(len(calculs)), key=lambda j: (calculs[j]["niveau"] != niv, j != etat["actif"]))
    f, c = etat["fondations"][i], calculs[i]
    pos = ""
    if c["mode"] in ("cpt", "profil") and c["k"]:
        pos = f" ({ST.POSITIONS[f['position']].lower()})"
    return {"taux": None, "niveau": c["niveau"], "statut": C.STATUTS[c["niveau"]][1],
            "gouvernant": f"{f.get('nom') or 'Fondation'} · {_resume_k(f, c)}{pos}"}


def elements(etat: Dict, calculs: List[Dict]) -> str:
    """Rien : les fondations de la note sont la LIGNE de l'élément, en tête de la colonne de gauche (``arbre``)."""
    return ""


# ------------------------------------------------------------------ le cadre Données
def _bornes(cle: str) -> Dict:
    lo, hi = R.BORNES.get(cle, (None, None))
    return {"mini": lo, "maxi": hi}


def _n(chemin: List, valeur, unite: str, cle: str, dec: int = 3) -> str:
    return C.num(chemin, valeur, unite, dec=dec, **_bornes(cle))


def _champs_mode(f: Dict) -> Tuple[str, str]:
    """Les champs des modes 3 à 6 (ceux de l'écran Streamlit) et leur résumé."""
    m, L = f["mode"], C.ligne
    if m == "rapide":
        x = f["rapide"]
        return (L("pression", _n(["rapide", "q"], x["q"], "kPa", "rapide.q"), "q")
                + L("tassement", _n(["rapide", "w"], x["w"], "mm", "rapide.w"), "w",
                    "Valable si w provient d'un vrai calcul de tassement, pour cette fondation et cette charge."),
                f"q {C.nb(x['q'])} kPa · w {C.nb(x['w'])} mm")
    if m == "theories":
        x = f["theories"]
        return (L("module de Young", _n(["theories", "E"], x["E"], "MPa", "theories.E"), "E",
                  "Sol homogène de 60 m, q = 150 kPa (pression brute), assise au terrain naturel, critère 20 %.")
                + L("largeur", _n(["theories", "B"], x["B"], "m", "theories.B"), "B")
                + L("longueur", _n(["theories", "L"], x["L"], "m", "theories.L"), "L")
                + L("coefficient de Poisson", _n(["theories", "nu"], x["nu"], "", "theories.nu"), "ν"),
                f"E {C.nb(x['E'])} MPa · {C.nb(x['B'])} × {C.nb(x['L'])} m · ν {C.nb(x['nu'])}")
    if m == "abaque":
        x = f["abaque"]
        return (L("largeur de fondation", _n(["abaque", "B"], x["B"], "m", "abaque.B"), "B")
                + L("tassement de référence", _n(["abaque", "w_ref"], x["w_ref"], "mm", "abaque.w_ref"), "w<sub>réf</sub>",
                    "La dernière colonne de l'abaque donne la pression qui produit ce tassement."),
                f"B {C.nb(x['B'])} m · w<sub>réf</sub> {C.nb(x['w_ref'])} mm")
    x = f["plat"]
    corps = (L("largeur", _n(["plat", "B"], x["B"], "mm", "plat.B"), "B")
             + L("longueur", _n(["plat", "L"], x["L"], "mm", "plat.L"), "L")
             + L("hauteur mobilisée", _n(["plat", "alpha"], x["alpha"], "", "plat.alpha"), "α", "h_c = α·min(B, L)")
             + L("module du béton", _n(["plat", "E"], x["E"], "GPa", "plat.E"), "E<sub>c</sub>")
             + C.case(["plat", "mortier"], x["mortier"], "Lit de mortier"))
    if x["mortier"]:
        corps += (L("épaisseur du mortier", _n(["plat", "tg"], x["tg"], "mm", "plat.tg"), "t<sub>g</sub>")
                  + L("module du mortier", _n(["plat", "Eg"], x["Eg"], "GPa", "plat.Eg"), "E<sub>g</sub>"))
    return corps, f"{C.nb(x['B'])} × {C.nb(x['L'])} mm · α {C.nb(x['alpha'])}" + (" · mortier" if x["mortier"] else "")


def _methodes(f: Dict) -> List[Tuple[str, str]]:
    """Le menu « Méthode », TRIÉ (03/12/2026) : le calcul sur le terrain d'abord, sous UN libellé — « sondage CPT » et
    « profil saisi » demandent les mêmes données (le second ne se propose plus ; une note qui le porte le garde, et le
    lit) —, puis les quatre outils d'appoint, dits tels. Des libellés COURTS : le menu natif coupe sans rien dire ce qui
    dépasse sa colonne (184 px sur PC ; le harnais, filtre « sol », mesure chaque libellé aux trois formats)."""
    out = [("cpt", "Sondage CPT ou couches")]
    if f["mode"] == "profil":
        out.append(("profil", "Profil saisi à la main"))
    return out + [("rapide", "Outil · k = q / w"), ("theories", "Outil · comparer les théories"),
                  ("abaque", "Outil · abaque des sols"), ("plat", "Outil · plat en béton")]


def _avis_nette(f: Dict, res: Dict) -> str:
    """La fondation pèse MOINS que les terres enlevées — une dalle au fond d'un terrassement : en pression nette il ne
    reste rien à calculer, et le résultat dit « Calcul impossible ». Le dire là où l'on saisit, avec le geste qui en
    sort : la pression brute, qui rend une valeur BASSE de k (le sol, seulement rechargé, est plus raide qu'au premier
    chargement). '' hors de ce cas."""
    rs = res["resultats"]
    if not f["q_net"] or not rs or not all("pression nette nulle" in str(r["convergence"]) for r in rs):
        return ""
    p = res["parametres"]
    sv = max(ST.contraintes_en_place(r["bas"], r["D"], p["nappe"])[0] for r in rs)
    return (C.message(f"La fondation pèse moins que les terres enlevées : q = {C.nb(p['q'])} kPa pour {C.fr(sv, 0)} kPa de terres à l'assise. "
                      "En pression nette, il ne reste rien à calculer : le sol est seulement rechargé. La pression brute donne une "
                      "valeur basse de k.", True)
            + '<button type="button" class="btn sm primary sol-brute" data-chemin="q_net" data-valeur="false">'
              f'{C.icon("check")}Calculer en pression brute</button>')


def _section_fondation(f: Dict, p: Optional[Dict], avis: str = "") -> str:
    """La rubrique 1 : la méthode (ce qu'elle fait : au survol de ⓘ), puis ce qu'elle demande — la semelle et sa charge
    (sondage, profil ; ``p`` : les paramètres relus par le moteur) ou les champs du mode (``p`` None). ``avis`` : ce qui
    empêche le calcul et se règle ici (``_avis_nette``)."""
    L = C.ligne
    corps = L("Méthode", C.choix(["mode"], f["mode"], _methodes(f)), aide=_sans_balises(AIDES_MODES[f["mode"]]), full=True)
    if p is None:
        champs, resume = _champs_mode(f)
        return C.section(1, "Fondation", f"{C.esc(COURTS[f['mode']])} · {resume}", corps + champs, True, "fo")
    corps += avis
    corps += (L("largeur", _n(["B"], f["B"], "m", "B"), "B",
                "Petit côté de la zone chargée (B et L sont échangés si L < B). k dépend de la fondation : sans elle, le calcul n'a pas de sens.")
              + L("longueur", _n(["L"], f["L"], "m", "L"), "L")
              + _champs_assise(f)
              + L("pression ELS", _n(["q"], f["q"], "kPa", "q"), "q", "Pression de contact à l'ELS sous la fondation.")
              + C.case(["nappe_active"], f["nappe_active"], "Nappe"))
    if f["nappe_active"]:
        corps += L("nappe sous le TN", _n(["nappe"], f["nappe"], "m", "nappe"), "z<sub>w</sub>")
    if p["echange"]:
        corps += C.aide("B est le petit côté par convention : B et L ont été échangés pour le calcul.")
    # la position de référence SCIA : dans l'écran Streamlit, elle se choisit DANS le panneau des résultats (toujours
    # visible) ; le cadre Résultat du site n'a pas de champ, elle vient donc ici, dans la rubrique ouverte, et non dans les
    # options repliées
    corps += L("k SCIA", C.choix(["position"], f["position"], list(ST.POSITIONS.items())), "",
               "La position de référence des valeurs à encoder dans SCIA (paramètres de sol C1z) : centre, milieu d'un côté ou angle. "
               "Le zonage de la dalle donne les quatre.", full=True)
    assise = f"assise {_c(f['cotes']['assise'])}" if f["cotes"]["actif"] else f"D {C.nb(f['D'])} m"
    resume = (f"{C.esc(COURTS[f['mode']])} · {C.nb(f['B'])} × {C.nb(f['L'])} m · {assise} · q {C.nb(f['q'])} kPa"
              + (f" · nappe {C.nb(f['nappe'])} m" if f["nappe_active"] else ""))
    return C.section(1, "Fondation", resume, corps, True, "fo")


def _champs_assise(f: Dict) -> str:
    """L'assise de la fondation : sa PROFONDEUR sous le terrain naturel (celle de l'écran, commune à tous les sondages), ou sa
    COTE — avec alors, pour chaque sondage, la cote de son terrain et la profondeur d'assise qui en découle."""
    L, k = C.ligne, f["cotes"]
    out = L("Assise", C.segments(["cotes", "mode"], "cote" if k["actif"] else "profondeur", [("profondeur", "sous le terrain"), ("cote", "en cote")]),
            aide=AIDE_COTE, full=True)
    if not k["actif"]:
        return out + L("assise sous le TN", _n(["D"], f["D"], "m", "D"), "D",
                       "Profondeur du dessous de fondation sous le terrain naturel. Les couches au-dessus sont automatiquement écartées "
                       "du calcul.")
    out += L("cote de l'assise", C.num(["cotes", "assise"], k["assise"], "m", mini=-COTE_MAX, maxi=COTE_MAX), "",
             "Le niveau du dessous de fondation, dans le repère des cotes des sondages (TAW, DNG, ou le zéro du chantier).")
    for s in f["sondages"]:
        t = k["terrains"][str(s["id"])]
        d = CO.profondeur(t, k["assise"])
        suite = (f'<span class="hint sol-cote">assise à {_prof(d)} m sous ce terrain</span>' if d is not None
                 else f'<span class="hint sol-cote att">{C.icon("triangle-alert")}terrain sous l\'assise</span>')
        out += (L(f"terrain · {C.esc(s['nom'] or 'sondage')}", C.num(["cotes", "terrains", str(s["id"])], t, "m", mini=-COTE_MAX, maxi=COTE_MAX))
                + suite)
    return out


def _carte_sondage(f: Dict, i: int, s: Dict, r: Optional[Dict]) -> str:
    """La carte d'un sondage dans la liste : nom, couches, profondeur, son k au centre."""
    H = sum(c["h"] for c in s["couches"])
    if r is None:
        etat_, txt = "c", "écarté : aucun M"
    elif r["k_bas"] > 0:
        etat_, txt = "", f"{_plage_courte(r['k_bas'], r['k_haut'])} MN/m³"
    else:
        etat_, txt = "r", "k non calculé"
    trace = ' <span class="sol-trace" title="Sondage dessiné">dessiné</span>' if i == f["trace"] and len(f["sondages"]) > 1 else ""
    return (f'<div class="secard sol-carte{" on" if i == f["trace"] else ""}"><div class="sh2"><span class="indice">{i + 1}</span>'
            f'<span class="nm">{C.esc(s["nom"] or f"Sondage {i + 1}")}</span>{trace}<span class="pct {etat_}">{txt}</span></div>'
            f'<div class="hint">{len(s["couches"])} couche{"s" if len(s["couches"]) > 1 else ""} · {_prof(H)} m depuis le TN'
            + (f" · {len(s['points'])} mesures CPT" if s["points"] else "") + (" · essai en attente" if s["import"] else "") + "</div></div>")


def _section_sondages(n: int, f: Dict, res: Dict) -> str:
    par_index = {r["index"]: r for r in res["resultats"]}
    cartes = "".join(_carte_sondage(f, i, s, par_index.get(i)) for i, s in enumerate(f["sondages"]))
    corps = (f'<div class="secards">{cartes}</div>'
             f'<button type="button" class="addrow" data-chemin="sondages/+" data-valeur="1" title="{C.esc(AIDE_SONDAGES)}">'
             f'{C.icon("plus")}Ajouter un sondage</button>')
    if len(f["sondages"]) > 1:
        corps += C.ligne("Dessiné", C.choix(["trace"], f["trace"], [(i, s["nom"] or f"Sondage {i + 1}") for i, s in enumerate(f["sondages"])]),
                         full=True)
    titre = "Profil" if f["mode"] == "profil" else "Sondages"
    return C.section(n, titre, f"{len(f['sondages'])} sondage{'s' if len(f['sondages']) > 1 else ''}", corps, False, "so")


RAPPORT_USUEL = 2.5      # au-delà de 2,5 × qc (la valeur des rapports belges pour une couche raide), le module est dit élevé
_A_ORGANIQUE = f"{C.nb(Q.A_ORGANIQUE[0], 1)} à {C.nb(Q.A_ORGANIQUE[1], 1)}"      # « 0,5 à 0,7 » : argile organique, tourbe


def _rapport(c: Dict) -> Optional[float]:
    """M / qc d'une couche qui porte les deux, sinon None : le choix qui décide de k, dit en clair."""
    lv = R.lire_couche(c)
    return lv["M"] / lv["qc"] if lv["qc"] > 0 and lv["M"] > 0 else None


def _legende_couche(i: int, j: int, c: Dict) -> str:
    """Ce qu'on lit sous une couche dépliée (03/12/2026 : le rapport M / qc d'abord). L'écran écrivait « M suggéré (qc) »,
    la valeur de la base des sols (E = α·qc, puis × 1,35) : 4 à 5 fois celle des rapports de sondage belges (1,5·qc) —
    elle reste dite, comme valeur HAUTE de la littérature, et la valeur prudente s'applique d'un geste."""
    inf = R.infos_couche(c)
    lv = R.lire_couche(c)
    out = [f'<span class="ok">{C.icon("check")}prise en compte</span>' if inf["prise_en_compte"]
           else f'<span class="att">{C.icon("triangle-alert")}ignorée (h ou M manquant)</span>']
    r = _rapport(c)
    if r is not None:
        txt = f"M = {C.nb(r, 2)} × q<sub>c</sub>"
        out.append(f'<span class="att">{txt} : élevé (rapports de sondage : 1,5 à 2,5)</span>' if r > RAPPORT_USUEL * 1.02 else txt)
    if inf["Ic"] is not None:
        out.append(f"I<sub>c</sub> = {C.fr(inf['Ic'], 2)}")
    if inf["sbt"]:
        out.append(f"CPT : {C.esc(inf['sbt'])}")
    if inf["M_suggere"]:
        out.append(f"littérature, valeur haute : {C.fr(inf['M_suggere'], 0)} MPa")
    elif inf["roche"]:
        out.append("roche : refus de pointe probable, qc sans objet")
    organique = inf["Ic"] is not None and inf["Ic"] >= FR.IC_ORGANIQUE
    if organique:
        out.append(f'<span class="att">sol organique d\'après Robertson (rapports de sondage : {_A_ORGANIQUE} × q<sub>c</sub>)</span>')
    elif 0 < lv["qc"] < Q.QC_TRES_MOU:
        out.append(f'<span class="att">q<sub>c</sub> &lt; {C.nb(Q.QC_TRES_MOU, 1)} MPa : très mou, peut-être organique (alors 0,5 à 0,7 × q<sub>c</sub>)</span>')
    prudent = Q.module_prudent(lv["qc"])
    geste = ""
    # (le module d'un essai découpé vaut 1,5 × la pointe NON arrondie : à 0,5 % près, il EST la valeur prudente ; sur un sol
    #  que Robertson dit organique, 1,5 × qc n'est PAS prudent : le geste offert est celui des sols organiques)
    if prudent is not None and not organique and abs(prudent - lv["M"]) > 0.005 * prudent + 5e-4:
        geste = (f'<button type="button" class="btn sm sol-prudent" data-chemin="{C._attr_chemin(["sondages", i, "couches", j, "prudent"])}" '
                 f'data-valeur="1" title="{C.esc(AIDE_A)}"><span>Prudent : M = 1,5 × q<sub>c</sub> = {C.nb(prudent, 2)} MPa</span></button>')
    m0, m1 = Q.A_ORGANIQUE[0] * lv["qc"], Q.A_ORGANIQUE[1] * lv["qc"]
    if (organique or 0 < lv["qc"] < Q.QC_TRES_MOU) and lv["qc"] > 0 and abs(m0 - lv["M"]) > 0.005 * m0 + 5e-4:
        geste += (f'<button type="button" class="btn sm sol-organique" data-chemin="{C._attr_chemin(["sondages", i, "couches", j, "organique"])}" '
                  f'data-valeur="1" title="{C.esc(AIDE_A)}"><span>{"Organique" if organique else "Si organique"} : M = {_A_ORGANIQUE} × q<sub>c</sub> = '
                  f'{C.nb(m0, 2)} à {C.nb(m1, 2)} MPa</span></button>')
    return f'<div class="sol-leg">{" · ".join(out)}</div>{geste}'


def _nom_couche(c: Dict) -> str:
    """Le nom d'une couche dans un DESSIN : son type ; sans type (« — »), sa classe de Robertson si un essai à frottement
    la lui a donnée, sinon sa pointe — une couche née d'un essai sans frottement n'a qu'elle pour se reconnaître, et un
    tiret ne dit rien."""
    lv = R.lire_couche(c)
    if lv["type"] not in R.SANS_TYPE:
        return lv["type"]
    if c.get("sbt"):
        return c["sbt"]
    return f"qc {C.nb(lv['qc'], 2)} MPa" if lv["qc"] > 0 else lv["type"]


def _resume_couche(c: Dict) -> str:
    """Ce qu'une couche REPLIÉE dit sur sa ligne : son sol s'il est précisé, sa pointe, son module (ou qu'il manque)."""
    lv = R.lire_couche(c)
    out = []
    if lv["type"] not in R.SANS_TYPE:
        out.append(C.esc(lv["type"]))
    elif c.get("sbt"):
        out.append(C.esc(c["sbt"]))              # (un essai à frottement : la classe de Robertson, le type restant à choisir)
    if lv["qc"] > 0:
        out.append(f"q<sub>c</sub> {C.nb(lv['qc'], 2)}")
    if lv["M"] > 0 and lv["h"] > 0:
        mh = c.get("M_haut")
        out.append(f"M {C.nb(lv['M'], 2)}" + (f"–{C.nb(mh, 2)}" if mh and mh > lv["M"] else "") + " MPa")
    else:
        out.append('<span class="att">sans module</span>')
    return " · ".join(out)


def _rang_couche(i: int, j: int, c: Dict, z0: float) -> str:
    """Une couche REPLIÉE : une ligne (profondeurs, sol, qc, M) ; un clic la déplie pour la modifier."""
    return (f'<button type="button" class="sol-rang" data-chemin="ouverte" data-valeur="{i}/{j}" title="Modifier cette couche">'
            f'<span class="indice">{j + 1}</span><span class="sol-z">{_prof(z0)} → {_prof(z0 + c["h"])} m</span>{C.icon("chevron-down")}'
            f'<span class="sol-rs">{_resume_couche(c)}</span></button>')


def _couche(i: int, j: int, c: Dict, z0: float, n: int, avec_rf: bool = True) -> str:
    """Une couche DÉPLIÉE : son sol, puis ce qui compte dans l'ordre où on le lit — l'épaisseur, la pointe mesurée, le
    module qu'on en tire —, puis le module haut (facultatif), le poids et, si l'essai en porte, le frottement."""
    base = ["sondages", i, "couches", j]
    retirer = (f'<button type="button" class="moins" data-chemin="{C._attr_chemin(base + ["-"])}" data-valeur="1" title="Retirer la couche">'
               f'{C.icon("x")}</button>') if n > 1 else ""
    desc = (SB.SOIL_DB.get(c["type"]) or {}).get("desc", "")
    aide = f'<span class="aide" title="{C.esc(desc)}">{C.icon("info")}</span>' if desc else ""
    replier = (f'<button type="button" class="moins sol-replier" data-chemin="ouverte" data-valeur="{i}/{j}" title="Replier la couche">'
               f'{C.icon("chevron-down")}</button>')
    rf = (f'<label><span>frottement R<sub>f</sub></span>{_n(base + ["rf"], c["rf"], "%", "couche.rf")}</label>' if avec_rf
          else '<label class="sol-vide"></label>')
    return (f'<div class="secard sol-couche on"><div class="sh2"><span class="indice">{j + 1}</span>'
            f'<span class="sol-z">{_prof(z0)} → {_prof(z0 + c["h"])} m</span>{aide}{retirer}{replier}</div>'
            f'{C.choix(base + ["type"], c["type"], [(t, t) for t in R.TYPES])}'
            f'<div class="trio"><label><span>épaisseur h</span>{_n(base + ["h"], c["h"], "m", "couche.h")}</label>'
            f'<label><span>pointe q<sub>c</sub></span>{_n(base + ["qc"], c["qc"], "MPa", "couche.qc")}</label>'
            f'<label><span>module M</span>{_n(base + ["M"], c["M"], "MPa", "couche.M")}</label></div>'
            f'<div class="trio"><label><span>module haut</span>{C.num(base + ["M_haut"], c.get("M_haut") or None, "MPa", auto="aucun")}</label>'
            f'<label><span>poids γ</span>{_n(base + ["gamma"], c["gamma"], "kN/m³", "couche.gamma")}</label>{rf}</div>'
            f'{_legende_couche(i, j, c)}</div>')


def _csv_couches_qc(nom: str, lignes: List[Dict]) -> str:
    """Le CSV des couches d'un essai sans frottement (R.csv_couches écrit Ic et la classe de Robertson, qu'il n'a pas)."""
    out, z = ["sondage;de_m;a_m;h_m;qc_MPa;M_bas_MPa;M_haut_MPa"], 0.0
    for x in lignes:
        out.append(f"{nom};{z:.2f};{z + x['h']:.2f};{x['h']:.2f};{x['qc']:.3f};{x['M']:.3f};{(x['M_haut'] or x['M']):.3f}")
        z += x["h"]
    return "\n".join(out) + "\n"


def _csv_couches_fs(nom: str, lignes: List[Dict]) -> str:
    """Le CSV des couches VÉRIFIÉES d'un essai à frottement, telles qu'elles iront au tableau (R.csv_couches écrit celles de
    l'écran, le module au dixième)."""
    out, z = ["sondage;de_m;a_m;h_m;sol;Ic;qc_MPa;Rf_pct;M_bas_MPa;M_haut_MPa;gamma_kNm3"], 0.0
    for x in lignes:
        ic = "" if x["Ic"] is None else f"{x['Ic']:.2f}"
        out.append(f"{nom};{z:.2f};{z + x['h']:.2f};{x['h']:.2f};{x['sbt'] or ''};{ic};{x['qc']:.3f};{x['rf']:.2f};{x['M']:.3f};"
                   f"{(x['M_haut'] or x['M']):.3f};{x['gamma']:.1f}")
        z += x["h"]
    return "\n".join(out) + "\n"


def _marque_assise(D: float) -> str:
    """La ligne qui marque l'ASSISE dans une liste de couches (``D`` : sa profondeur sous CE sondage) : au-dessus d'elle,
    rien n'entre dans le calcul."""
    return f'<div class="sol-assise">assise de la fondation · {C.metres(D)} m</div>'


def _sous_assise(D: float, z0: float, z1: float, deja: bool) -> bool:
    """La couche [z0, z1] est-elle la PREMIÈRE à descendre sous l'assise ? (au centimètre, comme le tableau)"""
    return not deja and z1 > D + 0.005


def _apercu_sans_fs(f: Dict, imp: Dict, b: List) -> Tuple[str, Optional[Dict]]:
    """L'aperçu d'un essai SANS frottement : ses deux rapports M / qc (le choix qui décide de k), puis ses couches, une
    par ligne — profondeurs, pointe, module bas à haut —, l'assise marquée, et ce que ces couches gardent d'écart avec
    le calcul mesure par mesure. Rend (HTML, aperçu ou None)."""
    a = f["qc_seul"]
    out = (C.message(SANS_FS)
           + C.ligne("nappe sous le TN", _n(b + ["nappe"], imp["nappe"], "m", "import.nappe"), "z<sub>w</sub>")
           + C.ligne("module bas", C.num(["qc_seul", "a_bas"], a["a_bas"], "× q<sub>c</sub>", mini=Q.A_MIN, maxi=Q.A_MAX), "M", AIDE_A)
           + C.ligne("module haut", C.num(["qc_seul", "a_haut"], a["a_haut"], "× q<sub>c</sub>", mini=Q.A_MIN, maxi=Q.A_MAX), "M"))
    D = _assise(f, f["sondages"][b[1]], True)
    ap = _apercu_qc(f, imp, D)
    if not any(x["M"] > 0 for x in ap["lignes"]):
        return out + C.message("Aucune couche exploitable n'a pu être formée.", True), None
    lignes, z, marque = "", 0.0, False
    for x in ap["lignes"]:
        de, z = z, z + x["h"]
        if _sous_assise(D, de, z, marque):
            lignes += f'<tr class="sol-dq-assise"><td colspan="3">{_marque_assise(D)}</td></tr>'
            marque = True
        if x["M"] > 0:
            lignes += (f'<tr class="sol-dq"><td>{C.metres(de)} – {C.metres(z)}</td><td>{C.fr(x["qc"], 2)}</td>'
                       f'<td>{C.nb(x["M"], 2)}{" – " + C.nb(x["M_haut"], 2) if x["M_haut"] else ""}</td></tr>')
        else:
            lignes += f'<tr class="sol-dq sans"><td>{C.metres(de)} – {C.metres(z)}</td><td colspan="2">pas de mesure (préforage)</td></tr>'
    out += ('<div class="sol-decs"><table class="sol-dqt"><thead><tr><th>profondeur (m)</th><th>q<sub>c</sub> (MPa)</th><th>M (MPa)</th></tr></thead>'
            f'<tbody>{lignes}</tbody></table></div>')
    return out + _phrase_ecart(ap["ecart"], len(imp["points"])), ap


def _signe(e: float) -> str:
    """« 12 % trop grand » / « 12 % trop petit » : l'écart d'un k avec le calcul mesure par mesure."""
    return f"{C.nb(100 * abs(e), 0)} % trop {'grand' if e > 0 else 'petit'}"


def _phrase_ecart(e: Optional[float], n: int) -> str:
    """Ce que les couches d'un aperçu gardent d'écart avec le calcul mesure par mesure, pour la fondation du moment : un avis
    au-delà de la tolérance du découpage, sinon une ligne qui le chiffre ; rien s'il ne se mesure pas."""
    if e is None:
        return ""
    if abs(e) > Q.TOLERANCE + 0.005:
        return C.message(f"Ces couches s'écartent du calcul mesure par mesure : k y sort {_signe(e)} pour cette fondation.", True)
    pres = (f"k s'y écarte de {C.nb(100 * abs(e), 1)} % du calcul mesure par mesure" if abs(e) >= 0.0005
            else "k y est celui du calcul mesure par mesure")
    return C.aide(f"Ces couches résument les {n} mesures : pour cette fondation, {pres}.")


def _avis_organique(lignes: List[Dict]) -> str:
    """Les couches que Robertson classe « sol organique » (Ic ≥ 3,6) : la corrélation y donne un module bien plus grand que
    celui des rapports de sondage belges (0,5 à 0,7 × qc pour l'argile organique et la tourbe) — dit avec les deux
    chiffres, le choix reste à l'ingénieur. '' s'il n'y en a pas."""
    zones, rapports, z = [], [], 0.0
    for x in lignes:
        de, z = z, z + x["h"]
        if x.get("organique") and x["M"] > 0 and x["qc"] > 0:
            if zones and abs(zones[-1][1] - de) < 1e-9:
                zones[-1][1] = z
            else:
                zones.append([de, z])
            rapports += [x["M"] / x["qc"], (x["M_haut"] or x["M"]) / x["qc"]]
    if not zones:
        return ""
    ou = " et ".join(f"de {_prof(a)} à {_prof(b)} m" for a, b in zones)
    return C.message(f"Sol organique d'après Robertson (I<sub>c</sub> ≥ {C.nb(FR.IC_ORGANIQUE, 1)}) {ou} : la corrélation y donne M = "
                     f"{C.nb(min(rapports), 1)} à {C.nb(max(rapports), 1)} × q<sub>c</sub>, quand les rapports de sondage prennent "
                     f"{_A_ORGANIQUE} × q<sub>c</sub> pour l'argile organique et la tourbe. Corriger le module de ces couches si le sol "
                     "est bien organique.", True)


def _apercu_avec_fs(f: Dict, imp: Dict, b: List) -> Tuple[str, Optional[Dict]]:
    """L'aperçu d'un essai AVEC frottement : la nappe et les réglages du découpage de l'écran (finesse, épaisseur minimale),
    puis ses couches VÉRIFIÉES pour la fondation, une par ligne — profondeurs, pointe, module bas à haut —, rangées sous le
    nom de leur sol (la classe de Robertson), l'assise marquée, et ce qu'elles gardent d'écart avec le calcul mesure par
    mesure. Rend (HTML, aperçu ou None)."""
    out = (C.message(AVEC_FS)
           + C.ligne("nappe sous le TN", _n(b + ["nappe"], imp["nappe"], "m", "import.nappe"), "z<sub>w</sub>")
           + C.ligne("Finesse", C.choix(b + ["seuil"], imp["seuil"], [(x, C.fr(x, 2)) for x in R.SEUILS_IC]), full=True,
                     aide="Écart d'indice Ic au-delà duquel on ouvre une nouvelle couche. Plus petit = plus de couches.")
           + C.ligne("épaisseur mini", _n(b + ["h_min"], imp["h_min"], "m", "import.h_min"), "h<sub>min</sub>",
                     "Épaisseur minimale d'une couche de sol : une couche plus mince est fusionnée avec sa voisine la plus proche en Ic. "
                     "Le découpage est ensuite affiné pour la fondation, sans cette limite."))
    D = _assise(f, f["sondages"][b[1]], True)
    try:
        ap = _apercu_fs(f, imp, D)
    except ValueError as e:
        return out + C.message(C.esc(_dit(e)), True), None
    if not ap["lignes"]:
        return out + C.message("Aucune couche exploitable n'a pu être formée.", True), None
    lignes, z, marque, classe, tete = "", 0.0, False, None, 0.0
    for x in ap["lignes"]:
        de, z = z, z + x["h"]
        if _sous_assise(D, de, z, marque):
            lignes += f'<tr class="sol-dq-assise"><td colspan="3">{_marque_assise(D)}</td></tr>'
            marque = True
        if not x["mesure"]:
            tete = z
            lignes += f'<tr class="sol-dq sans"><td>{C.metres(de)} – {C.metres(z)}</td><td colspan="2">pas de mesure (préforage)</td></tr>'
            continue
        if x["sbt"] != classe:
            classe = x["sbt"]
            lignes += f'<tr class="sol-dq-nat{" org" if x["organique"] else ""}"><td colspan="3">{C.esc(classe or "—")}</td></tr>'
        if x["M"] > 0:
            lignes += (f'<tr class="sol-dq"><td>{C.metres(de)} – {C.metres(z)}</td><td>{C.fr(x["qc"], 2)}</td>'
                       f'<td>{C.nb(x["M"], 2)}{" – " + C.nb(x["M_haut"], 2) if x["M_haut"] else ""}</td></tr>')
        else:
            lignes += (f'<tr class="sol-dq sans"><td>{C.metres(de)} – {C.metres(z)}</td>'
                       '<td colspan="2">sans module (frottement nul ou absent)</td></tr>')
    out += ('<div class="sol-decs"><table class="sol-dqt"><thead><tr><th>profondeur (m)</th><th>q<sub>c</sub> (MPa)</th><th>M (MPa)</th></tr></thead>'
            f'<tbody>{lignes}</tbody></table></div>')
    out += _phrase_ecart(ap["ecart"], len(imp["points"]))
    if tete > D + 0.005:
        out += C.message(f"L'assise ({C.metres(D)} m) est au-dessus de la première mesure ({C.metres(tete)} m) : k ne sera calculé "
                         "qu'avec un module saisi au tableau pour cette profondeur.", True)
    if not ap["complet"]:
        out += C.message("Une couche n'a pas de module : le frottement y est nul ou absent sur toute son épaisseur. Son module sera à "
                         "saisir au tableau.", True)
    out += _avis_organique(ap["lignes"])
    return out + C.aide("Le détail (I<sub>c</sub>, classe de sol, modules) est dans les vues « Import » et « Découpage » de la toile."), ap


def _bloc_import(f: Dict, i: int, s: Dict) -> str:
    """L'essai d'un sondage : un tableau COLLÉ d'abord (le geste courant — copier les colonnes du classeur du laboratoire),
    ou un fichier ; puis l'aperçu (réglages du découpage, couches découpées) et « Remplir le tableau » — l'expander
    « 📥 Importer un sondage » de l'écran. Chaque famille d'essais a son aperçu (``_apercu_sans_fs``, ``_apercu_avec_fs``) ;
    dans les deux, les couches sont coupées à l'assise et vérifiées pour la fondation."""
    base = ["sondages", i]
    out = (_grp("Essai de sol", AIDE_IMPORT)
           + C.zone_texte(base + ["colle"], s["colle"], 3, "Coller l'essai : profondeur ; qc ; fs s'il existe — le tableau du laboratoire convient",
                          coller=True)
           + f'<div class="sol-import">{C.fichier(base + ["fichier"], "ou un fichier GEF, CSV, TXT", ".gef,.csv,.txt,.asc")}</div>')
    imp = s["import"]
    if s["colle"].strip() and (imp is None or imp.get("origine") != "colle"):
        try:
            _lire_colle(s["colle"], s["nom"] or "Tableau", f["nappe"])
        except ValueError as e:
            out += C.message(f"Tableau collé illisible : {C.esc(_dit(e))}", True)
    if imp is None:
        return out
    pts = imp["points"]
    sans_fs = _sans_fs(pts)
    # (la source d'un tableau collé dit déjà « — 87 points » : le compte ne s'écrit qu'une fois ; ce qu'elle dit de la lecture
    #  — les unités converties ou supposées, ``_dit_lecture`` — vient après lui)
    source, _, dit = imp["source"].partition(" · ")
    source = re.sub(rf"\s*—\s*{len(pts)} points?$", "", source)
    out += (f'<div class="secard sol-attente"><div class="sh2">{C.icon("file-text")}<span><b>{C.esc(imp["nom"])}</b> — {C.esc(source)} · '
            f'{len(pts)} points de {_prof(pts[0][0])} à {_prof(pts[-1][0])} m{" · " + C.esc(dit) if dit else ""}</span></div>')
    a_verifier = _avis_mesures(pts)                          # (en rouge : une unité fausse rend k dix à mille fois trop grand)
    out += "".join(C.message(C.esc(a), a in a_verifier) for a in imp["avertissements"])
    b = base + ["import"]
    corps, ap = (_apercu_sans_fs if sans_fs else _apercu_avec_fs)(f, imp, b)
    out += corps
    actions = ""
    if ap:
        actions += (f'<button type="button" class="btn sm primary" data-chemin="{C._attr_chemin(b + ["valider"])}" data-valeur="1">'
                    f'{C.icon("check")}Remplir le tableau</button>')
    actions += (f'<button type="button" class="btn sm" data-chemin="{C._attr_chemin(b + ["annuler"])}" data-valeur="1">'
                f'{C.icon("x")}Abandonner</button>')
    liens = _lien_csv(f"{imp['nom']}_mesures.csv", R.csv_mesures(imp["nom"], pts), "CSV des mesures")
    if ap and sans_fs:
        liens += _lien_csv(f"{imp['nom']}_couches.csv", _csv_couches_qc(imp["nom"], ap["lignes"]), "CSV des couches")
    elif ap:
        liens += _lien_csv(f"{imp['nom']}_couches.csv", _csv_couches_fs(imp["nom"], ap["lignes"]), "CSV des couches")
    out += f'<div class="sol-actions">{actions}</div><div class="sol-actions">{liens}</div></div>'
    return out


def _section_sondage(n: int, f: Dict, i: int, s: Dict, r: Optional[Dict]) -> str:
    """La rubrique d'un sondage : son nom, son essai (coller, ou un fichier), puis ses couches — une LIGNE chacune, celle
    qu'on modifie dépliée (``ouverte``) : douze couches d'un essai tiennent sur un écran de téléphone."""
    base = ["sondages", i]
    corps = C.ligne("Nom", C.texte(base + ["nom"], s["nom"], "ex. CPT01"), full=True)
    if s["source"]:
        corps += C.aide(f"Source : {C.esc(s['source'])}")
    D_s = _assise(f, s)
    if f["cotes"]["actif"]:
        # en cote : où est ce sondage, et à quelle profondeur l'assise y tombe (les cotes se saisissent dans « Fondation »)
        t_s = _terrain(f, s)
        corps += C.aide(f"Terrain à la cote {_c(t_s)} · assise à {_prof(D_s)} m sous ce terrain" if CO.profondeur(t_s, f["cotes"]["assise"]) is not None
                        else f"Terrain à la cote {_c(t_s)}, SOUS l'assise ({_c(f['cotes']['assise'])}) : vérifier les cotes")
    corps += _bloc_import(f, i, s)
    corps += _grp("Couches, depuis le terrain naturel", AIDE_COUCHES)
    redecouper = (f'<button type="button" class="addrow" data-chemin="{C._attr_chemin(base + ["redecouper"])}" data-valeur="1" '
                  f'title="Revoir le découpage de l’essai gardé (ses mesures), pour la fondation du moment">'
                  f'{C.icon("layers")}Redécouper l’essai</button>') if s["points"] and s["import"] is None else ""
    # la fondation a changé depuis le découpage (ou les couches ont été retouchées) : elles ne résument plus l'essai
    e = _ecart_tableau(f, s) if s["import"] is None else None              # (à l'aperçu, le geste est déjà fait : la réserve reste au résultat)
    if e is not None and abs(e) > ECART_ALERTE:
        corps += (C.message(f"Ces couches ne résument plus l'essai pour cette fondation : k y sort {_signe(e)} par rapport au calcul "
                            "mesure par mesure. Le découpage a été fait pour une autre assise ou une autre taille.", True)
                  + f'<div class="sol-actions">{redecouper}</div>')
    z = 0.0
    cartes, marque = "", False
    # le frottement Rf ne se montre que s'il existe : un essai qui le mesure, ou une couche qui le porte
    avec_rf = any(p[2] is not None for p in s["points"]) or any(float(c.get("rf") or 0) > 0 for c in s["couches"])
    for j, c in enumerate(s["couches"]):
        if _sous_assise(D_s, z, z + c["h"], marque):
            cartes += _marque_assise(D_s)
            marque = True
        cartes += (_couche(i, j, c, z, len(s["couches"]), avec_rf) if f.get("ouverte") == [i, j] else _rang_couche(i, j, c, z))
        z += c["h"]
    corps += (f'<div class="secards sol-couches">{cartes}</div>'
              f'<button type="button" class="addrow" data-chemin="{C._attr_chemin(base + ["couches", "+"])}" data-valeur="1">'
              f'{C.icon("plus")}Ajouter une couche</button>')
    pied = (f'<button type="button" class="addrow" data-chemin="{C._attr_chemin(base + ["copie"])}" data-valeur="1">'
            f'{C.icon("copy")}Copier ce sondage</button>'
            f'<button type="button" class="addrow" data-chemin="sondages/+" data-valeur="1" title="{C.esc(AIDE_SONDAGES)}">'
            f'{C.icon("plus")}Ajouter un sondage</button>')
    if s["points"]:
        pied += redecouper + _lien_csv(f"{s['nom']}_mesures.csv", R.csv_mesures(s["nom"], s["points"]), "Exporter les mesures brutes (CSV)")
    if len(f["sondages"]) > 1:
        pied += (f'<button type="button" class="btn sm sol-suppr" data-chemin="{C._attr_chemin(base + ["-"])}" data-valeur="1">'
                 f'{C.icon("x")}Supprimer ce sondage</button>')
    corps += f'<div class="sol-actions">{pied}</div>'
    if r is None:
        resume = "écarté : aucun module M"
    elif r["k_bas"] > 0:
        resume = f"k {_plage_courte(r['k_bas'], r['k_haut'])} MN/m³"
    else:
        resume = "k non calculé"
    titre = f"Sondage {C.esc(s['nom'] or str(i + 1))}"
    # ouverte d'elle-même tant qu'un essai attend d'être versé dans le tableau (c'est ce qu'on est en train de faire), et
    # quand le sondage est SEUL : c'est là qu'on colle l'essai, il ne se cherche pas
    return C.section(n, titre, f"{len(s['couches'])} couche{'s' if len(s['couches']) > 1 else ''} · {resume}", corps,
                     s["import"] is not None or len(f["sondages"]) == 1, f"s{s['id']}")


def _section_options(n: int, f: Dict) -> str:
    L = C.ligne
    corps = (L("Critère", C.choix(["critere"], f["critere"], [(v, f"Δσ ≤ {v} % · σ'v0") for v in R.CRITERES]), full=True,
               aide="Critère de profondeur d'influence : 20 % est l'usage courant ; 10 % est plus strict et descend plus profond "
                    "(k plus faible).")
             + L("coefficient de Poisson", _n(["nu"], f["nu"], "", "nu"), "ν",
                 "Sert à convertir le module de Young en module oedométrique dans le découpage d'un essai CPT.")
             + C.case(["q_net"], f["q_net"], "Utiliser la pression NETTE (q − poids des terres excavées)")
             + C.aide("Usage normal en fondation : le sol a déjà supporté le poids des terres retirées."))
    resume = f"Δσ ≤ {f['critere']} % · ν {C.nb(f['nu'])} · pression {'nette' if f['q_net'] else 'brute'}"
    return C.section(n, "Options de calcul", resume, corps, False, "op", secondaire=True)


def _section_reprise(n: int) -> str:
    """Reprendre le fichier « Enregistrer » de l'écran Streamlit : une rubrique secondaire (on n'y vient qu'une fois)."""
    corps = (f'<div class="sol-reprise">{C.fichier(["streamlit"], "Reprendre un ancien fichier", ".json")}'
             f'<span class="hint">Un fichier raideur_sol.json enregistré avant le site : il remplace cette fondation.</span></div>')
    return C.section(n, "Reprendre un ancien fichier (raideur_sol.json)", "", corps, False, "rs", secondaire=True)


def _section_memo(n: int) -> str:
    return C.section(n, "Fiche mémo", "ce que k est, et ce qu'il n'est pas", f'<div class="sol-memo">{MEMO}</div>', False, "me", secondaire=True)


def formulaire(f: Dict, c: Dict) -> str:
    """Les rubriques de la fondation ouverte : 1 « Fondation » (la méthode et ce qu'elle demande, seule ouverte), puis —
    sondage, profil — 2 « Sondages » et un sondage par rubrique ; enfin les rubriques secondaires : options de calcul,
    reprise d'un fichier Streamlit, fiche mémo. Le nom de la fondation se modifie sur sa ligne, en tête de la colonne."""
    if f["mode"] in ("cpt", "profil"):
        res = c["res"]
        par_index = {r["index"]: r for r in res["resultats"]}
        out = _section_fondation(f, res["parametres"], _avis_nette(f, res))
        n = 2
        # la liste des sondages (leur k, lequel est dessiné) ne se montre qu'à partir de DEUX : seul, le sondage est sa rubrique
        if len(f["sondages"]) > 1:
            out += _section_sondages(n, f, res)
            n += 1
        for i, s in enumerate(f["sondages"]):
            out += _section_sondage(n + i, f, i, s, par_index.get(i))
        n += len(f["sondages"])
        return out + _section_options(n, f) + _section_reprise(n + 1) + _section_memo(n + 2)
    return _section_fondation(f, None) + _section_reprise(2) + _section_memo(3)


def _dims(f: Dict, c: Dict) -> str:
    """« · Sondage CPT · k 12,3–24,7 MN/m³ » : ce qu'on lit d'une fondation dans la liste de la note (HTML)."""
    if c["k"]:
        kb, kh = c["k"]
        k = f" · k {_plage_courte(kb, kh, 0 if c['mode'] == 'plat' else 1)}{C.NBSP}MN/m³"
    else:
        k = "" if c["mode"] == "abaque" else " · k non calculé"
    return f"· {C.esc(COURTS[f['mode']])}{k}"


def arbre(etat: Dict, c: Dict, calculs: List[Dict]) -> str:
    """La colonne de gauche COMPACTE (api_web/etabli_compact.arbre_compact, la même que la poutre) : la ligne de la
    fondation ouverte (son nom, qu'un clic modifie ; la liste des fondations de la note ; copier, supprimer), que l'écran
    pose dans l'en-tête du panneau, puis ses rubriques."""
    noms = [(g.get("nom") or f"F{i + 1}", _dims(g, x), False) for i, (g, x) in enumerate(zip(etat["fondations"], calculs))]
    return E.arbre(GENRE, noms, etat["actif"], formulaire(_f(etat), c), "fondationsol", compact=True)


# ------------------------------------------------------------------ modes 1 et 2 : le résultat
def _sigma_d(couches: List[Dict], D: float) -> Tuple[List[str], float]:
    """Les termes γ·h de σ_v0 à l'assise, dans l'ordre de contraintes_en_place (au-delà du profil : le γ de la dernière
    couche) — pour ÉCRIRE la substitution ; la valeur reste celle du moteur."""
    termes, reste, s = [], D, 0.0
    for c in couches:
        if reste <= 0:
            break
        h = min(c["h"], reste)
        if h <= 0:
            continue
        termes.append(f"{_v(c['gamma'])} × {_v(h)}")
        s += c["gamma"] * h
        reste -= h
    if reste > 0 and couches:
        termes.append(f"{_v(couches[-1]['gamma'])} × {_v(reste, 3)}")
        s += couches[-1]["gamma"] * reste
    return termes, s


def _qnet(det: Dict) -> str:
    """La pression nette, comme sur le dessin des contraintes (« 132 kPa », « 104,4 kPa » — la fenêtre écrivait « 132,00 »)."""
    return f"{C.saisie(det['q_net_kPa'], 0, 2)} kPa"


def _groupes_tassement(det: Dict, titre: str, p: Dict) -> str:
    if not det["tranches"]:
        return _groupe(titre, [_fx(["k", "q_net / w"], f"non calculé : {_texte_fr(det['convergence'])}")])
    crit = p["crit"]
    lignes = []
    t = det["tranches"][-1]
    if det["convergence"].startswith("Δσ"):
        lignes.append(_fx(["z_infl", f"première profondeur au-delà de B où Δσ ≤ {_v(crit, 2)}·σ'_v0",
                           f"Δσ = {C.fr(t['delta_sigma'], 2)} ≤ {_v(crit, 2)} × {C.fr(t['sigma_v0_eff'], 2)} = "
                           f"{C.fr(crit * t['sigma_v0_eff'], 2)} kPa"], f"{C.fr(det['z_influence'], 2)} m"))
    else:
        lignes.append(_fx(["z_infl", f"arrêt : {_texte_fr(det['convergence'])}"], f"{C.fr(det['z_influence'], 2)} m"))
    if det.get("h_sans_module", 0) > 1e-9:
        lignes.append(_fx(["w", "Σ Δσ_i·h_i / M_i"], f"non calculé : {C.fr(det['h_sans_module'], 2)} m sans module"))
        return _groupe(titre, lignes, NOTE_DIFFUSION)
    lignes.append(_fx(["w", "Σ Δσ_i·h_i / M_i", f"somme sur {len(det['tranches'])} tranches"], f"{C.fr(det['w_mm'], 2)} mm"))
    if det["w_m"] > 1e-12:
        lignes.append(_fx(["k", "q_net / w", f"{C.fr(det['q_net_kPa'], 1)} / {C.fr(det['w_m'], 5)}"],
                          f"{_kn(det['k_MNm3'])} kN/m³ = {_k(det['k_MNm3'])} MN/m³"))
    return _groupe(titre, lignes, NOTE_DIFFUSION)


def _fenetre_sondage(f: Dict, r: Dict, p: Dict, ident: str) -> str:
    det, deth = r["detail"], r["zones"]["centre"]["detail_haut"]
    k_ = f["cotes"]
    cote = (f" (terrain {_c(_terrain(f, f['sondages'][r['index']]))}, assise {_c(k_['assise'])})" if k_["actif"] else "")
    hyps = [f"Semelle <b>{C.nb(p['B'])} × {C.nb(p['L'])} m</b>" + (" (B et L échangés)" if p["echange"] else "") + f" · assise D = {C.nb(r['D'])} m{cote}",
            f"q = {C.nb(p['q'])} kPa · pression {'nette' if p['q_net'] else 'brute'}",
            f"Nappe à {C.nb(p['nappe'])} m" if p["nappe"] is not None else "Sans nappe",
            f"Arrêt : Δσ ≤ {p['critere_pct']} % · σ'<sub>v0</sub>, au-delà de B, plafond 6·B"]
    lignes = []
    for pos, lab in ST.POSITIONS.items():
        z = r["zones"][pos]
        ok = z["k_haut_MNm3"] > 0
        lignes.append([C.esc(lab), "k = q<sub>net</sub> / w", _si(ok, f"{_plage(z['w_bas_mm'], z['w_haut_mm'], 1)} mm"),
                       _si(ok, _plage(z["k_bas_MNm3"] * 1000, z["k_haut_MNm3"] * 1000, 0)), _si(ok, _plage(z["k_bas_MNm3"], z["k_haut_MNm3"]))])
    table = _vtab([("Position", False), ("Formule", False), ("w", True), ("k [kN/m³]", True), ("k [MN/m³]", True)], lignes,
                  gov=list(ST.POSITIONS).index(f["position"]))
    termes, _ = _sigma_d(r["bas"], r["D"])
    if "sigma_v0_assise" not in det:                           # le moteur s'est arrêté avant (pression nette nulle…)
        g1 = [_fx(["q_net", "max(q − σ_v0(D) ; 0)" if p["q_net"] else "q"], f"{_qnet(det)} — {_texte_fr(det['convergence'])}")]
    else:
        g1 = [_fx(["σ_v0(D)", "Σ γ·h au-dessus de l'assise", " + ".join(termes) or "0"], f"{C.saisie(det['sigma_v0_assise'], 0, 2)} kPa")]
    if "sigma_v0_assise" not in det:
        pass
    elif p["q_net"]:
        g1.append(_fx(["q_net", "max(q − σ_v0(D) ; 0)", f"{_v(p['q'])} − {C.saisie(det['sigma_v0_assise'], 0, 2)}"], _qnet(det)))
    else:
        g1.append(_fx(["q_net", "q (pression brute)"], _qnet(det)))
    detail = _groupe("Pression sous la semelle", g1) + _groupes_tassement(det, "Tassement au centre · borne basse des modules", p)
    if any(c.get("M_haut") and c["M_haut"] != c.get("M") for c in r["couches"]):
        detail += _groupes_tassement(deth, "Tassement au centre · borne haute des modules (M haut de l'import)", p)
    ok = r["k_haut"] > 0
    detail += _groupe("Encadrement", [_fx(["k_centre", "[min ; max] des deux bornes"], _si(ok, f"{_plage(r['k_bas'], r['k_haut'])} MN/m³")),
                                      _fx(["w_centre", "[min ; max] des deux bornes"], _si(ok, f"{_plage(r['w_bas'], r['w_haut'], 1)} mm"))])
    tr, pas = r["tranches_affichees"], r["pas_tranches"]
    n = len(det.get("tranches") or [])
    pied = f'<div class="sol-note">Arrêt de l\'intégration : {_conv(r["convergence"])}.</div>'
    if tr:
        bornes = _bornes_natures(f, f["sondages"][r["index"]])
        rows = [[C.fr(t["z_sous_assise"], 2), C.fr(t["delta_sigma"], 1), C.fr(t["sigma_v0_eff"], 1),
                 "—" if not t["ratio"] else C.fr(t["ratio"], 2), _M_tranche(t["M"], _saisi_a(bornes, t["z_sous_assise"] + r["D"])),
                 C.fr(t["dw_mm"], 3), C.esc(t["couche"] or "—")] for t in tr]
        pied += (f'<div class="ck-sub">Les tranches (centre, borne basse des modules)</div>'
                 + DS.tableau("sol-tr", "", ["z sous assise [m]", "Δσ [kPa]", "σ'<sub>v0</sub> [kPa]", "Δσ/σ'<sub>v0</sub>", "M [MPa]",
                                             "Δw [mm]", "couche"], rows, f"Une ligne sur {pas} — {n} tranches au total.", "ddddddg"))
    if det.get("h_sans_module", 0) > 0:
        pied += C.message(f"{C.fr(det['h_sans_module'], 2)} m de profil sans module M n'ont pas été comptés : compléter ces couches.", True)
    sous = (f"k au centre = {_plage(r['k_bas'], r['k_haut'])} MN/m³" if ok else "k non calculé") + " · Boussinesq/Newmark, module oedométrique"
    return _fenetre(ident, f"{C.esc(f.get('nom') or 'Fondation')} · sondage {C.esc(r['nom'])}", sous, hyps, table, detail, pied)


def _fenetre_zonage(f: Dict, res: Dict) -> str:
    p = res["parametres"]
    lignes = []
    for z in res["zonage"]:
        ks = [(r["nom"], r["zones"][z["position"]]) for r in res["resultats"]]
        vals = [f"{C.esc(nm)} {_si(k['k_haut_MNm3'] > 0, _plage(k['k_bas_MNm3'], k['k_haut_MNm3']))}" for nm, k in ks]
        lignes.append([C.esc(z["libelle"]), " · ".join(vals), _si(z["k_haut"] > 0, _plage(z["k_bas"], z["k_haut"]))])
    table = _vtab([("Zone", False), ("Sondages [MN/m³]", False), ("k [MN/m³]", True)], lignes)
    detail = _groupe("Zonage", [_fx(["k_zone", "[min des k bas ; max des k haut] sur les sondages calculés"], "par position")])
    detail += _groupe("Pourquoi zoner", [_fx(["centre", "tasse plus que les bords"], "k plus faible au centre")])
    pied = f'<div class="sol-note">{WINKLER_RIVE}</div>'
    hyps = [f"Semelle <b>{C.nb(p['B'])} × {C.nb(p['L'])} m</b> · q = {C.nb(p['q'])} kPa", f"{len(_k_lus(res, res['position']))} sondage(s) calculé(s)"]
    return _fenetre("s1", f"{C.esc(f.get('nom') or 'Fondation')} · zonage de la dalle", "sans module itératif sol-structure, la façon "
                    "d'approcher la raideur variable", hyps, table, detail, pied)


def _hypothese_modules(f: Dict, rs: List[Dict]) -> str:
    """D'où viennent les modules, dit avec le résultat. « M = 1,5 × qc (bas) à 2,25 × qc (haut) » quand toutes les couches à
    module des sondages calculés portent leur pointe et le MÊME rapport M / qc (à 2 % près) — ce que rend un essai sans
    frottement. Quand elles portent toutes un indice Ic — un essai À frottement — : la corrélation de Robertson, et la
    plage de M / qc qu'elle a rendue, en face de celle des rapports de sondage. '' sinon (des modules saisis un à un).
    C'est le choix qui décide de k : il se lit avec le résultat, pas sous une couche."""
    bas, haut = [], []
    for r in rs:
        for c in f["sondages"][r["index"]]["couches"]:
            lv = R.lire_couche(c)
            if lv["h"] <= 0 or lv["M"] <= 0:
                continue
            if lv["qc"] <= 0:
                return ""
            mh = c.get("M_haut")
            bas.append(lv["M"] / lv["qc"])
            haut.append((mh if mh and mh > lv["M"] else lv["M"]) / lv["qc"])
    if bas and all(c.get("Ic") is not None for r in rs for c in f["sondages"][r["index"]]["couches"]
                   if R.lire_couche(c)["h"] > 0 and R.lire_couche(c)["M"] > 0):
        # un essai À frottement : le module vient de la corrélation, son rapport à la pointe change d'une couche à l'autre
        return C.message(f"<b>Module tiré de q<sub>c</sub> et f<sub>s</sub></b> (Robertson) : M = {C.nb(min(bas), 1)} à {C.nb(max(bas), 1)} × "
                         f"q<sub>c</sub> selon les couches, à sa borne basse. Les rapports de sondage belges prennent {RAPPORTS_USUELS} × "
                         "q<sub>c</sub> : c'est ce rapport qui décide de k.")
    if not bas or max(bas) > 1.02 * min(bas) or max(haut) > 1.02 * min(haut):
        return ""
    a, b = sum(bas) / len(bas), sum(haut) / len(haut)
    plage = (f"M = {C.nb(a)} × q<sub>c</sub> (bas) à {C.nb(b)} × q<sub>c</sub> (haut)" if b > 1.02 * a
             else f"M = {C.nb(a)} × q<sub>c</sub>")
    return C.message(f"<b>Module tiré de la pointe</b> : {plage}. C'est ce rapport qui décide de k ; 1,5 est la valeur prudente des "
                     "rapports de sondage belges.")


def _lecture_tassement(res: Dict, pos: str) -> str:
    """Où se fait le tassement, pour le sondage qui GOUVERNE (le plus petit k bas à la position de référence) : les deux
    couches qui pèsent le plus, avec leur part (sol/qc_seul.parts_tassement, sur les tranches du moteur). '' si le sondage
    n'a qu'une couche chargée."""
    rs = [r for r in res["resultats"] if r["zones"][pos]["k_bas_MNm3"] > 0]
    if not rs:
        return ""
    r = min(rs, key=lambda x: x["zones"][pos]["k_bas_MNm3"])
    parts = Q.parts_tassement(r["zones"][pos]["detail"].get("tranches") or [], [c["h"] for c in r["bas"]])
    if len(parts) < 2:
        return ""
    dits = [f"{C.fr(100 * x['part'], 0)} % dans la couche de {_prof(x['z0'])} à {_prof(x['z1'])} m" for x in parts[:2] if x["part"] >= 0.10]
    if not dits:
        return ""
    return C.message(f"<b>Où se fait le tassement</b> ({C.esc(r['nom'])}, {C.esc(ST.POSITIONS[pos].lower())}) : {', '.join(dits)} sous le "
                     "terrain naturel.")


SANS_K = "k non calculable"


def _k_zone(z: Dict) -> Tuple[str, str]:
    """Une zone de la dalle : k en kN/m³ (le détail de sa ligne) et en MN/m³ (sa valeur) ; « — » quand aucun sondage n'y a de k —
    « 0,00 » se lisait comme une raideur nulle. La même ligne à l'écran et dans la page que reprend le Générateur SAF."""
    if z["k_haut"] <= 0:
        return SANS_K, "—"
    return f"{_plage(z['k_bas'] * 1000, z['k_haut'] * 1000, 0)} kN/m³", f"{_plage_courte(z['k_bas'], z['k_haut'])} MN/m³"


def _detail_w(f: Dict, x: Dict, r: Dict) -> str:
    """Le détail d'une ligne « À encoder dans SCIA » (l'écran, et la page que reprend le Générateur SAF) : le tassement ;
    en COTE, aussi la profondeur d'assise de CE sondage — elle change de l'un à l'autre, et son k avec elle."""
    w = f"w = {_plage(x['w_bas'], x['w_haut'], 1)} mm"
    return w + (f" · assise à {_prof(r['D'])} m" if f["cotes"]["actif"] else "")


def _resultat_profil(f: Dict, c: Dict) -> Dict:
    res = c["res"]
    p = res["parametres"]
    pos = f["position"]
    lab = ST.POSITIONS[pos]
    # deux familles de messages : les GRAVES (``_graves`` : ce qui met k en doute) se lisent sous le verdict, avant les lignes,
    # sans défiler ; les autres viennent après les lignes. Ce qui EXPLIQUE sans rien demander (``replis`` : pourquoi une valeur
    # unique, pourquoi zoner) se replie au pied, sous « Hypothèses et limites » (commun.hypotheses, charte E27).
    msgs, replis = [], []
    if p["echange"]:
        msgs.append(C.message("B est le petit côté par convention : B et L ont été échangés."))
    rs = res["resultats"]
    if not rs:
        verdict = _verdict("—", "À compléter", "Renseigner au moins une couche avec une épaisseur et un module M, ou importer un sondage.",
                           "c", "")
        corps = verdict + "".join(msgs)
        return {"html": corps, "volets": "", "niveau": c["niveau"]}
    env = res["enveloppe"]
    if env and not env["unique"]:
        verdict = _verdict(_plage_courte(env["k_min"], env["k_max"]), f"{C.esc(env['libelle'])} · {C.esc(lab.lower())}",
                           f"k = {_plage(env['k_min'], env['k_max'])} MN/m³ = {_plage(env['k_min'] * 1000, env['k_max'] * 1000, 0)} kN/m³ · "
                           "à encoder dans SCIA (C1z)")
        msgs.append(C.message(DEUX_BORNES))
    elif env:
        verdict = _verdict(_k(env["k_min"]), f"{C.esc(env['libelle'])} · {C.esc(lab.lower())}",
                           f"k = {_k(env['k_min'])} MN/m³ = {_kn(env['k_min'])} kN/m³ · valeur unique, à encoder dans SCIA (C1z)")
        replis.append(VALEUR_UNIQUE)
    else:
        conv = rs[0]["convergence"]
        verdict = _verdict("—", "Calcul impossible", f"k nul : {_conv(conv)}", "c", "")
    # ce qui fait comprendre le résultat, lu juste après les blocs : le rapport M / qc retenu, et où se fait le tassement
    lecture = (_hypothese_modules(f, rs) + _lecture_tassement(res, pos)) if env else ""
    graves = "".join(C.message(t, g) for x in c["graves"] for t, g in x["messages"])
    for r in rs:
        h0 = r["detail"].get("h_sans_module", 0)
        if h0 > 0 and r["nom"] not in res["incalculables"]:
            msgs.append(C.message(f"{C.esc(r['nom'])} : {C.fr(h0, 2)} m de profil sans module M n'ont pas été comptés : compléter ces couches."))
    # deux blocs : ce qui s'encode dans SCIA (un k par sondage, à la position de référence), puis le zonage de la dalle.
    # La fenêtre du PREMIER sondage calculé s'appelle « s0 » (celle du bouton « tout le calcul » du bloc 0), les autres
    # « sd<indice> » ; celle du zonage « s1 » (le bloc 1)
    idents = {r["index"]: ("s0" if n_ == 0 else f"sd{r['index']}") for n_, r in enumerate(rs)}
    rows = ""
    k_bas = min((y["k_bas"] for y in res["scia"] if y["k_haut"] > 0), default=None)
    for x, r in zip(res["scia"], rs):
        if x["k_haut"] <= 0:
            rows += _ligne(x["nom"], SANS_K if "incomplet" in r["convergence"] else _conv(r["convergence"]), "—", idents[r["index"]], niv="r",
                           noms=(x["nom"],))
            continue
        rows += _ligne(x["nom"], _detail_w(f, x, r), f"{_plage_courte(x['k_bas'], x['k_haut'])} MN/m³",
                       idents[r["index"]], gov=(len(rs) > 1 and x["k_bas"] == k_bas), noms=(x["nom"],))
    blocs = BLOC(0, "À encoder dans SCIA", "inc", lab, "k = q<sub>net</sub> / w · paramètre de sol C1z", rows, theme=True)
    rows_z = "".join(_ligne(z["libelle"], *_k_zone(z), "s1", gov=z["position"] == pos) for z in res["zonage"])
    blocs += BLOC(1, "Zonage de la dalle", "inc", f"{len(res['zonage'])} zones",
                    "par position : le plus petit k bas et le plus grand k haut des sondages", rows_z, theme=True)
    # (pourquoi zoner : replié — la fenêtre de calcul du zonage le dit aussi, à son pied)
    replis.append(WINKLER_RIVE)
    volets = "".join(_fenetre_sondage(f, r, p, idents[r["index"]]) for r in rs) + _fenetre_zonage(f, res)
    return {"html": verdict + graves + f'<div class="et-blocs">{blocs}</div>' + lecture + "".join(msgs), "volets": volets, "niveau": c["niveau"],
            "replis": replis}


def _vues_profil(f: Dict, c: Dict) -> List[Dict]:
    res = c["res"]
    p = res["parametres"]
    rs = res["resultats"]
    vues = []
    # l'essai en attente d'import (le premier) : ses courbes et son découpage, EN TÊTE (c'est ce qu'on est en train de faire)
    for i, s in enumerate(f["sondages"]):
        imp = s["import"]
        if imp is None:
            continue
        sans_fs = _sans_fs(imp["points"])
        apq = _apercu_qc(f, imp, _assise(f, s, True)) if sans_fs else None
        try:
            ap = None if sans_fs else _apercu_fs(f, imp, _assise(f, s, True))
        except ValueError:
            ap = None
        d = R.donnees_cpt(imp["points"], imp["nappe"])
        vues.append({"cle": "import", "titre": f"Import · {imp['nom']}", "court": "Import",
                     "svg": DS.ecran(DS.cpt, f"sol_imp_{i}", d, f"{imp['nom']} — essai lu, en attente (découpage de l'aperçu en tirets)",
                                   apq["couches"] if apq else (ap["couches"] if ap else None)),
                     "legende": f"{len(imp['points'])} points · {imp['source']}"})
        if apq and apq["lignes"]:
            # un essai sans frottement : son découpage sur qc seul, les deux modules M = a·qc
            rows, z = [], 0.0
            for x in apq["lignes"]:
                de, z = z, z + x["h"]
                # (les limites du découpage : des mesures, et l'ASSISE saisie où il coupe — « 2,005 », jamais « 2,00 » : la
                #  règle des longueurs en mètres, commun.metres, telle que saisie sur le millimètre)
                rows.append([C.metres(de), C.metres(z), C.metres(x["h"]), C.fr(x["qc"], 2) if x["M"] > 0 else "—",
                             C.fr(x["M"], 2) if x["M"] > 0 else "—", C.fr(x["M_haut"] or x["M"], 2) if x["M"] > 0 else "—"])
            a = f["qc_seul"]
            vues.append({"cle": "import_tab", "titre": f"Découpage · {imp['nom']}", "court": "Découpage",
                         "svg": DS.vue_tableaux(DS.tableau("sol-dec-t", f"Découpage sur q<sub>c</sub> seul · {C.esc(imp['nom'])}",
                                                           ["de [m]", "à [m]", "h [m]", "q<sub>c</sub> [MPa]", "M bas [MPa]", "M haut [MPa]"], rows,
                                                           f"Essai sans frottement : q<sub>c</sub> est la moyenne harmonique des mesures de la "
                                                           f"couche ; M = {C.nb(a['a_bas'])} × q<sub>c</sub> (bas) et {C.nb(a['a_haut'])} × "
                                                           "q<sub>c</sub> (haut). Une ligne sans mesure (préforage) n'a pas de module.",
                                                           "dddddd")),
                         "legende": f"{len(rows)} couches découpées"})
        if ap and ap["lignes"]:
            # un essai à frottement : ses couches vérifiées, telles qu'elles iront au tableau
            rows, z = [], 0.0
            for x in ap["lignes"]:
                de, z = z, z + x["h"]
                rows.append([C.fr(de, 2), C.fr(z, 2), C.fr(x["h"], 2), "—" if x["Ic"] is None else C.fr(x["Ic"], 2),
                             C.esc(x["sbt"] or "—") if x["mesure"] else "pas de mesure", C.fr(x["qc"], 2) if x["mesure"] else "—",
                             C.fr(x["M"], 2) if x["M"] > 0 else "—", C.fr(x["M_haut"] or x["M"], 2) if x["M"] > 0 else "—"])
            vues.append({"cle": "import_tab", "titre": f"Découpage · {imp['nom']}", "court": "Découpage",
                         "svg": DS.vue_tableaux(DS.tableau("sol-dec-t", f"Découpage automatique · {C.esc(imp['nom'])}",
                                                           ["de [m]", "à [m]", "h [m]", "I<sub>c</sub>", "Type reconnu", "q<sub>c</sub> moy [MPa]",
                                                            "M bas [MPa]", "M haut [MPa]"], rows,
                                                           "Le type de sol est déduit de q<sub>c</sub> et f<sub>s</sub> par l'indice de comportement I<sub>c</sub> (Robertson). "
                                                           "M est encadré : les corrélations CPT divergent d'un facteur 2 à 4. "
                                                           "Les couches sont coupées à l'assise, puis affinées pour la fondation : k y tient à "
                                                           f"{C.nb(100 * Q.TOLERANCE, 0)} % du calcul mesure par mesure.",
                                                           "ddddgddd")),
                         "legende": f"{len(rows)} couches découpées"})
        break
    s_t = f["sondages"][f["trace"]]
    r_t = next((r for r in rs if r["index"] == f["trace"]), rs[0] if rs else None)
    if r_t is not None:
        noms = [_nom_couche(x) for x in f["sondages"][r_t["index"]]["couches"] if R.lire_couche(x)["h"] > 0]
        d = R.donnees_diffusion(dict(r_t, couches=[dict(x, nom=nm) for x, nm in zip(r_t["couches"], noms)]), r_t["D"], p["nappe"])
        _natures_bandes(d, f, f["sondages"][r_t["index"]], r_t["D"])
        vues.append({"cle": "diffusion", "titre": f"Diffusion · {r_t['nom']}", "court": "Diffusion",
                     "svg": DS.ecran(DS.diffusion, "sol_dif", d, f"{r_t['nom']} — {ST.POSITIONS['centre'].lower()}"),
                     "legende": "Δσ décroît avec la profondeur ; le calcul s'arrête où Δσ croise le critère"})
    couches = [{"h": c_["h"], "nom": _nom_couche(c_), "M": c_["M"], "M_haut": c_.get("M_haut"), "M_saisi": _module_saisi(f, s_t, j)}
               for j, c_ in enumerate(s_t["couches"]) if c_["h"] > 0]
    r_s = r_t if (r_t is not None and r_t["index"] == f["trace"]) else None
    vues.append({"cle": "coupe", "titre": f"Coupe · {s_t['nom']}", "court": "Coupe",
                 "svg": DS.ecran(DS.coupe, "sol_coupe", {"B": p["B"], "L": p["L"], "D": res["assises"][f["trace"]], "q": p["q"],
                                               "q_net": r_s["q_net"] if r_s else None, "nappe": p["nappe"], "couches": couches,
                                               "z_infl": r_s["z_infl"] if r_s else None, "tronque": r_s["tronque"] if r_s else False,
                                               "nom": s_t["nom"]}),
                 "legende": "à l'échelle · profondeurs sous le terrain naturel"})
    if r_t is not None:
        kb = R.k_fonction_B(r_t["bas"], r_t["haut"], p["B"], p["L"], p["q"], r_t["D"], p["nappe"], p["crit"])
        vues.append({"cle": "kb", "titre": "k selon la largeur de fondation", "court": "k(B)",
                     "svg": DS.ecran(DS.k_largeur, "sol_kb", kb), "legende": "à sol identique, k varie avec la taille de la fondation"})
    if r_t is not None:
        pts = f["sondages"][r_t["index"]]["points"]
        if pts:
            vues.append({"cle": "cpt", "titre": f"Courbes CPT · {r_t['nom']}", "court": "CPT",
                         "svg": DS.ecran(DS.cpt, "sol_cpt", R.donnees_cpt(pts, p["nappe"]), f"{r_t['nom']} — courbes CPT et classification"),
                         "legende": "qc, fs et Ic (Robertson) ; découpage par défaut (finesse 0,25, épaisseur 0,50 m)"})
    if len(f["sondages"]) > 1:
        par_index = {r["index"]: r for r in rs}
        cols = [{"nom": s["nom"], "couches": [{"h": x["h"], "nom": _nom_couche(x), "M": x["M"], "M_saisi": _module_saisi(f, s, j)}
                                              for j, x in enumerate(s["couches"]) if x["h"] > 0],
                 "k": (par_index[i]["k_bas"], par_index[i]["k_haut"]) if i in par_index and par_index[i]["k_haut"] > 0 else None,
                 "z_infl": par_index[i]["z_infl"] if i in par_index else None} for i, s in enumerate(f["sondages"])]
        k_ = f["cotes"]
        if k_["actif"]:
            # en cote : les colonnes calées sur le terrain de chacune, l'assise en UN trait
            cols = [dict(c_, terrain=_terrain(f, s), D=res["assises"][i]) for i, (c_, s) in enumerate(zip(cols, f["sondages"]))]
        vues.append({"cle": "sondages", "titre": "Les sondages", "court": "Sondages",
                     "svg": DS.ecran(DS.sondages, "sol_snd", cols, p["D"], p["nappe"], cote=k_["assise"] if k_["actif"] else None),
                     "legende": "calés sur leur cote · l'assise à un seul niveau" if k_["actif"] else "même échelle des profondeurs"})
    if rs:
        lignes = [[C.nom_tape(x["nom"])] + [_si(x["k_haut"] > 0, t) for t in (_k(x["k_bas"]), _k(x["k_haut"]), _kn(x["k_bas"]), _kn(x["k_haut"]),
                                                                       f"{C.fr(x['w_bas'], 0)} – {C.fr(x['w_haut'], 0)}")] for x in res["scia"]]
        zon = [[C.esc(z["libelle"]), _si(z["k_haut"] > 0, _k(z["k_bas"])), _si(z["k_haut"] > 0, _k(z["k_haut"]))] for z in res["zonage"]]
        env = res["enveloppe"]
        pied_env = (f"{C.esc(env['libelle'])} : k = {_plage(env['k_min'], env['k_max'])} MN/m³." if env else "")
        vues.append({"cle": "scia", "titre": f"À encoder dans SCIA · {ST.POSITIONS[f['position']]}", "court": "Tableau",
                     "svg": DS.vue_tableaux(
                         DS.tableau("sol-scia", f"À encoder dans SCIA (paramètres de sol C1z) · {C.esc(ST.POSITIONS[f['position']].lower())}",
                                    ["Sondage", "k bas [MN/m³]", "k haut [MN/m³]", "k bas [kN/m³]", "k haut [kN/m³]", "w [mm]"], lignes, pied_env),
                         DS.tableau("sol-zon", "Zonage de la dalle", ["Zone", "k bas [MN/m³]", "k haut [MN/m³]"], zon,
                                    "Le centre tasse plus que les bords, donc k y est plus faible.")),
                     "legende": "k bas et k haut de chaque sondage, en MN/m³ et en kN/m³, et le tassement w"})
    return vues


# ------------------------------------------------------------------ modes 3 à 6 : le résultat
def _resultat_rapide(f: Dict, c: Dict) -> Tuple[str, str, List[Dict], str]:
    x = c["x"]
    q, w, k = x["q"], x["w"], x["k_kNm3"]
    if x["etat"] == "ok":
        verdict = _verdict(_k(x["k_MNm3"]), "Coefficient de réaction", f"k = q / w = {_v(q)} / {_v(w / 1000.0, DS.SAISIE + 3)} = {C.fr(k, 0)} kN/m³")
    else:
        verdict = _verdict("—", "Calcul impossible", "k nul : la pression q est nulle.", "c", "")
    rows = (_ligne("k", f"q / w = {_v(q)} / {_v(w / 1000.0, DS.SAISIE + 3)} = {C.fr(k, 0)} kN/m³", f"{_k(x['k_MNm3'])} MN/m³", "s0", True)
            + _ligne("Tassement", f"sous q = {C.nb(q)} kPa", f"{C.nb(w)} mm", "s0"))
    bloc = BLOC(0, "Loi de Winkler", "inc", "k = q / w", f"q = {C.nb(q)} kPa · w = {C.nb(w)} mm", rows, theme=True)
    html = verdict + f'<div class="et-blocs">{bloc}</div>' + C.message("Valable si w provient d'un vrai calcul de tassement, pour cette "
                                                                       "fondation et cette charge.")
    detail = _groupe("Loi de Winkler", [_fx(["k", "q / w", f"{_v(q)} / {_v(w / 1000.0, DS.SAISIE + 3)}"], f"{C.fr(k, 0)} kN/m³ = {_k(x['k_MNm3'])} MN/m³")])
    table = _vtab([("Grandeur", False), ("Formule", False), ("Valeur", True)],
                  [["k", "q / w", f"{C.fr(k, 0)} kN/m³"], ["k", "k / 1 000", f"{_k(x['k_MNm3'])} MN/m³"]], gov=1)
    volet = _fenetre("s0", f"{C.esc(f.get('nom') or 'Fondation')} · k = q / w", "un tassement déjà calculé", [f"q = {C.nb(q)} kPa",
                     f"w = {C.nb(w)} mm"], table, detail)
    vues = [{"cle": "winkler", "titre": "Loi de Winkler", "court": "q = k·w", "svg": DS.ecran(DS.droite_qw, "sol_qw", x), "legende": "q = k·w"}]
    return html, volet, vues, f"q = {C.nb(q)} kPa · w = {C.nb(w)} mm"


def _resultat_theories(f: Dict, c: Dict) -> Tuple[str, str, List[Dict], str]:
    t = c["x"]
    E, B, L, nu, M = t["E"], t["B"], t["L"], t["nu"], t["M"]
    tas = t["tassement"]
    if t["etat"] == "ok":
        verdict = _verdict(_k(t["k_retenu"]), "Valeur retenue · tassement calculé",
                           f"Tassement {C.fr(tas['w_mm'], 1)} mm, profondeur d'influence {C.fr(tas['z_influence'], 2)} m.")
    else:
        verdict = _verdict("—", "Calcul impossible", _conv(tas["convergence"]), "c", "")
    # (le domaine de l'ancienne formule finit déjà par « — biaisée » : « · biaisée » le redisait — audit du 28/11/2026, SOL-E01)
    pieces = {"tassement": " · retenue"}
    rows = "".join(_ligne(m["nom"].replace(" (retenue)", ""), C.esc(m["domaine"]) + pieces.get(m["cle"], ""), f"{_k(m['k'])} MN/m³", "s0",
                          gov=m["cle"] == "tassement", niv="v" if m["cle"] == "ancienne" else "c") for m in t["methodes"])
    bloc = BLOC(0, "Théories comparées", "inc", f"{len(t['methodes'])} méthodes",
                  "sol homogène de 60 m · q = 150 kPa brute · assise au TN · critère 20 %", rows, theme=True)
    html = (verdict + f'<div class="et-blocs">{bloc}</div>'
            + C.message(f"Sol homogène E = {C.saisie(E, 0)} MPa (soit M = {C.fr(M, 0)} MPa pour ν = {C.nb(nu)}), "
                        f"semelle {C.saisie(B, 1)}×{C.saisie(L, 1)} m, "
                        f"q = {C.fr(t['q'], 0)} kPa. La dernière ligne est la formule de la version 4 : elle donne exactement E/(2B), donc un "
                        "résultat piloté par la règle des 2B et non par le sol — d'où le facteur 2 à 2,5 d'écart."))
    a = 1 - nu * nu
    g = [_fx(["M", "E·(1 − ν) / ((1 + ν)·(1 − 2ν))", f"{_v(E)} × (1 − {_v(nu)}) / ((1 + {_v(nu)}) × (1 − 2 × {_v(nu)}))"], f"{C.fr(M, 2)} MPa")]
    g2 = [_fx(["w", "Σ Δσ_i·h_i / M", f"sol homogène de 60 m, q = 150 kPa brute, {len(tas['tranches'])} tranches"], f"{C.fr(tas['w_mm'], 2)} mm")]
    if tas["w_m"] > 1e-12:
        g2.append(_fx(["k", "q / w", f"150 / {C.fr(tas['w_m'], 5)}"], f"{_k(tas['k_MNm3'])} MN/m³"))
    g3 = [_fx(["k_rigide", "E / (B·(1 − ν²)·0,88)", f"{_v(E)} / ({_v(B)} × {_v(a, 4)} × 0,88)"], f"{_k(t['methodes'][1]['k'])} MN/m³"),
          _fx(["k_souple", "E / (B·(1 − ν²)·1,12)", f"{_v(E)} / ({_v(B)} × {_v(a, 4)} × 1,12)"], f"{_k(t['methodes'][2]['k'])} MN/m³"),
          _fx(["k_Vesić", "E / (B·(1 − ν²))", f"{_v(E)} / ({_v(B)} × {_v(a, 4)})"], f"{_k(t['methodes'][3]['k'])} MN/m³"),
          _fx(["k_v4", "E / (2B)", f"{_v(E)} / (2 × {_v(B)})"], f"{_k(t['methodes'][4]['k'])} MN/m³")]
    detail = (_groupe("Module oedométrique", g) + _groupe("Tassement calculé (retenu)", g2)
              + _groupe("Formules élastiques (massif homogène semi-infini)", g3))
    table = _vtab([("Méthode", False), ("Domaine", False), ("k [MN/m³]", True)],
                  [[C.esc(m["nom"]), C.esc(m["domaine"]), _k(m["k"])] for m in t["methodes"]], gov=0)
    volet = _fenetre("s0", f"{C.esc(f.get('nom') or 'Fondation')} · théories comparées", "un ordre de grandeur, jamais la valeur retenue",
                     [f"E = {C.nb(E)} MPa", f"ν = {C.nb(nu)}", f"B × L = {C.nb(B)} × {C.nb(L)} m", "q = 150 kPa (brute)",
                      "critère 20 %, assise au TN"], table, detail)
    vues = [{"cle": "theories", "titre": "Théories comparées", "court": "Comparaison", "svg": DS.ecran(DS.theories, "sol_th", t),
             "legende": "k en MN/m³"}]
    d = R.donnees_diffusion({"detail": dict(tas, critere_pct=20), "couches": [{"h": 60.0, "gamma": 19.0, "M": M, "nom": "sol homogène"}]},
                            0.0, None)
    vues.append({"cle": "diffusion", "titre": "Diffusion · sol homogène", "court": "Diffusion",
                 "svg": DS.ecran(DS.diffusion, "sol_th_dif", d, "sol homogène — centre"),
                 "legende": "Δσ décroît avec la profondeur ; le calcul s'arrête où Δσ croise le critère"})
    return html, volet, vues, f"E = {C.nb(E)} MPa · {C.nb(B)} × {C.nb(L)} m · ν = {C.nb(nu)}"


def _resultat_abaque(f: Dict, c: Dict) -> Tuple[str, str, List[Dict], str]:
    a = c["x"]
    B, w = a["B"], a["w_ref"]
    verdict = _verdict(C.nb(B), "Abaque des sols · correction de Terzaghi",
                       f"{len(a['lignes'])} sols de la base : k de plaque 0,30 m corrigé pour la largeur B ; q pour w<sub>réf</sub> = {C.nb(w)} mm",
                       "", "m", "B")
    rows, cat = "", None
    for x in a["lignes"]:
        if x["categorie"] != cat:
            cat = x["categorie"]
            rows += f'<div class="elgrp">{C.esc(cat)}</div>'
        rows += _ligne(x["type"], f"plaque de 0,30 m : {DS.nombre(x['kp_min'], 0)} – {DS.nombre(x['kp_max'], 0)}",
                       f"{_plage_courte(x['k_bas'], x['k_haut'], 1)} MN/m³", "s0")
    bloc = BLOC(0, "Abaque des sols", "inc", f"B = {C.nb(B)} m",
                  f"k de plaque corrigé pour la largeur B (Terzaghi), en MN/m³ · q pour w<sub>réf</sub> = {C.nb(w)} mm", rows, theme=True)
    html = (verdict + C.message("Les deux colonnes de k ne sont pas interchangeables. Celle de la plaque est la valeur mesurée sur une "
                                "plaque de 0,30 m (tables de Terzaghi 1955) ; l'autre lui applique la correction de taille pour la largeur "
                                "choisie. Utiliser la valeur de plaque pour une fondation réelle surestime k d'un facteur 3 à 30.")
            + f'<div class="et-blocs">{bloc}</div>'
            + C.message("Un abaque reste un ordre de grandeur : la méthode « Sondage CPT » calcule la valeur pour le sol et la fondation."))
    fs, fa = ((B + 0.30) / (2.0 * B)) ** 2, 0.30 / B
    detail = (_groupe("Correction de taille (Terzaghi 1955)",
                      [_fx(["k_sable", "k_plaque·((B + 0,30) / (2B))²", f"k_plaque × (({_v(B)} + 0,30) / (2 × {_v(B)}))²"], f"k_plaque × {C.fr(fs, 4)}"),
                       _fx(["k_argile", "k_plaque·0,30 / B", f"k_plaque × 0,30 / {_v(B)}"], f"k_plaque × {C.fr(fa, 4)}")])
              + _groupe("Pression pour le tassement de référence", [_fx(["q", "k·w_réf", f"k × 1 000 × {_v(w)} / 1 000"], "kPa")]))
    lignes = [[C.esc(x["type"]), C.esc(x["nature"]), f"{DS.nombre(x['kp_min'], 0)} – {DS.nombre(x['kp_max'], 0)}", f"{C.fr(x['k_bas'], 1)} – {C.fr(x['k_haut'], 1)}",
               f"{C.fr(x['q_bas'], 0)} – {C.fr(x['q_haut'], 0)}"] for x in a["lignes"]]
    table = _vtab([("Type de sol", False), ("Nature", False), ("k plaque", True), (f"k pour B = {C.fr(B, 1)} m", True), ("q pour w réf [kPa]", True)], lignes)
    volet = _fenetre("s0", f"{C.esc(f.get('nom') or 'Fondation')} · abaque des sols", "correction de taille sans correction de forme (L "
                     "n'entre pas dans la correction)", [f"B = {C.nb(B)} m", f"w<sub>réf</sub> = {C.nb(w)} mm"], table, detail)
    rows_t = [[C.esc(x["categorie"]), C.esc(x["type"]), C.fr(x["gamma"], 1), f"{C.fr(x['M_min'], 0)} – {C.fr(x['M_max'], 0)}" if x["M_min"] else "—",
               f"{DS.nombre(x['kp_min'], 0)} – {DS.nombre(x['kp_max'], 0)}", f"{C.fr(x['k_bas'], 1)} – {C.fr(x['k_haut'], 1)}",
               f"{C.fr(x['q_bas'], 0)} – {C.fr(x['q_haut'], 0)}"] for x in a["lignes"]]
    vues = [{"cle": "abaque", "titre": "Abaque des sols", "court": "Graphique", "svg": DS.ecran(DS.abaque, "sol_ab", a), "legende": "échelle logarithmique"},
            {"cle": "abaque_tab", "titre": "Abaque des sols · tableau", "court": "Tableau",
             "svg": DS.vue_tableaux(DS.tableau("sol-ab", f"Abaque des sols · B = {C.esc(C.nb(B))} m · w<sub>réf</sub> = {C.esc(C.nb(w))} mm",
                                               ["Catégorie", "Type de sol", "γ [kN/m³]", "M [MPa]", "k plaque 0,30 m", f"k pour B = {C.fr(B, 1)} m",
                                                "q pour w réf [kPa]"], rows_t,
                                               "k en MN/m³. Les tables de plaque surestiment k pour une fondation réelle : utiliser la colonne corrigée.",
                                               "ggddddd")),
             "legende": "les catégories de sol, leur M et le k de plaque, corrigé pour la largeur B"}]
    return html, volet, vues, f"B = {C.nb(B)} m · w<sub>réf</sub> = {C.nb(w)} mm"


def _resultat_plat(f: Dict, c: Dict) -> Tuple[str, str, List[Dict], str]:
    p = c["x"]
    keq = p["keq"]
    if p["etat"] == "ok":
        verdict = _verdict(C.fr(keq / 1000.0, 0), "Raideur du contact", f"k = {C.fr(keq / 1000.0, 0)} MN/m³ = {C.fr(keq, 0)} kN/m³"
                           + (" · plat sur lit de mortier" if p["mortier"] else ""))
    else:
        verdict = _verdict("—", "Calcul impossible", "k nul", "c", "")
    rows = _ligne("Béton", f"k<sub>c</sub> = E<sub>c</sub> / h<sub>c</sub> · h<sub>c</sub> = {C.fr(p['hc_m'] * 1000, 1)} mm",
                  f"{C.fr(p['kc'] / 1000.0, 0)} MN/m³", "s0")
    if p["mortier"]:
        rows += _ligne("Mortier", f"k<sub>g</sub> = E<sub>g</sub> / t<sub>g</sub> · t<sub>g</sub> = {C.nb(p['tg'])} mm",
                       f"{C.fr(p['kg'] / 1000.0, 0)} MN/m³", "s0")
    rows += _ligne("Contact", "béton et mortier en série" if p["mortier"] else "béton seul", f"{C.fr(keq / 1000.0, 0)} MN/m³", "s0", True)
    bloc = BLOC(0, "Raideur du contact", "inc", "k = E / h", "compression 1D du contact", rows, theme=True)
    html = verdict + f'<div class="et-blocs">{bloc}</div>'
    g = [_fx(["h_c", "α·min(B ; L)", f"{_v(p['alpha'])} × min({_v(p['B'])} ; {_v(p['L'])})"], f"{C.fr(p['hc_m'] * 1000, 1)} mm"),
         _fx(["k_c", "E_c / h_c", f"{_v(p['E'])} × 10⁶ / {_v(p['hc_m'], 5)}"], f"{C.fr(p['kc'] / 1000.0, 0)} MN/m³")]
    if p["mortier"]:
        g.append(_fx(["k_g", "E_g / t_g", f"{_v(p['Eg'])} × 10⁶ / {_v(p['tg_m'], DS.SAISIE + 3)}"], f"{C.fr(p['kg'] / 1000.0, 0)} MN/m³"))
        g.append(_fx(["k_eq", "1 / (1/k_c + 1/k_g)", f"1 / (1/{C.fr(p['kc'] / 1000.0, 0)} + 1/{C.fr(p['kg'] / 1000.0, 0)})"],
                     f"{C.fr(keq / 1000.0, 0)} MN/m³"))
    detail = _groupe("Compression 1D du contact", g)
    lignes = [["k<sub>c</sub>", "E<sub>c</sub> / h<sub>c</sub>", f"{C.fr(p['kc'] / 1000.0, 0)}"]]
    if p["mortier"]:
        lignes += [["k<sub>g</sub>", "E<sub>g</sub> / t<sub>g</sub>", f"{C.fr(p['kg'] / 1000.0, 0)}"],
                   ["k<sub>eq</sub>", "1/k<sub>eq</sub> = 1/k<sub>c</sub> + 1/k<sub>g</sub>", f"{C.fr(keq / 1000.0, 0)}"]]
    table = _vtab([("Raideur", False), ("Formule", False), ("k [MN/m³]", True)], lignes, gov=len(lignes) - 1)
    hyps = [f"Plat {C.nb(p['B'])} × {C.nb(p['L'])} mm", f"α = {C.nb(p['alpha'])}", f"E<sub>c</sub> = {C.nb(p['E'])} GPa"]
    if p["mortier"]:
        hyps.append(f"mortier t<sub>g</sub> = {C.nb(p['tg'])} mm · E<sub>g</sub> = {C.nb(p['Eg'])} GPa")
    volet = _fenetre("s0", f"{C.esc(f.get('nom') or 'Fondation')} · plat en béton", "contact assimilé à une compression 1D : k = E / h<sub>c</sub>",
                     hyps, table, detail)
    vues = [{"cle": "plat", "titre": "Plat en béton", "court": "Coupe", "svg": DS.ecran(DS.plat, "sol_plat", p), "legende": "à l'échelle · mm"}]
    return html, volet, vues, f"plat {C.nb(p['B'])} × {C.nb(p['L'])} mm · α = {C.nb(p['alpha'])} · E<sub>c</sub> = {C.nb(p['E'])} GPa"


# ------------------------------------------------------------------ resultat
def _entete(f: Dict, c: Dict, v: Dict, phrase: str) -> str:
    """L'en-tête technique d'une vue : son titre et ce qu'elle dessine (le sondage, le sol ; sinon la fondation) ; la
    méthode et les données de la fondation ; k quand il est calculé ; ce qu'on lit sur le dessin."""
    titre, _, quoi = v["titre"].partition(" · ")
    lignes = [f"{COURTS[f['mode']]} · {_sans_balises(_INDICE.sub(r'_\1', phrase))}"]       # (« E_c » : l'en-tête abaisse l'indice)
    if c["k"]:
        kb, kh = c["k"]
        pos = f" ({ST.POSITIONS[f['position']].lower()})" if c["mode"] in ("cpt", "profil") else ""
        lignes.append(f"k = {_plage(kb, kh, 0 if c['mode'] == 'plat' else 2)} MN/m³{pos}")
    return E.entete(titre, C.esc(quoi or f.get("nom") or "Fondation"), lignes, None, v.get("legende", ""))


def _phrase(f: Dict, p: Dict) -> str:
    """Les données de la fondation en une ligne (la tête du résultat, l'en-tête des vues, ce que reprend le Générateur SAF) :
    sa profondeur d'assise, ou sa cote quand elle est saisie ainsi."""
    assise = f"assise à la cote {_c(f['cotes']['assise'])}" if f["cotes"]["actif"] else f"à D = {C.nb(p['D'])} m"
    return (f"semelle {C.nb(p['B'])} × {C.nb(p['L'])} m {assise} · q = {C.nb(p['q'])} kPa"
            + (f" · nappe {C.nb(p['nappe'])} m" if p["nappe"] is not None else ""))


def resultat(etat: Dict) -> Dict:
    """Le calcul de la fondation ouverte et sa mise en forme : la tête (le nom ; la méthode et ses données), le k en grand,
    les messages graves, les blocs, les autres messages, l'avertissement de pré-dimensionnement ; les fenêtres de calcul,
    les vues sous leur en-tête technique, la colonne de gauche, le résumé de la note."""
    f = _f(etat)
    calculs = [calculer(g) for g in etat["fondations"]]
    c = calculs[etat["actif"]]
    replis = []
    if f["mode"] in ("cpt", "profil"):
        r = _resultat_profil(f, c)
        html, volets, vues = r["html"], r["volets"], _vues_profil(f, c)
        replis = r.get("replis", [])
        phrase = _phrase(f, c["res"]["parametres"])
    else:
        fn = {"rapide": _resultat_rapide, "theories": _resultat_theories, "abaque": _resultat_abaque, "plat": _resultat_plat}[f["mode"]]
        html, volets, vues, phrase = fn(f, c)
    for v in vues:
        v["entete"] = _entete(f, c, v, phrase)
    tete = E.tete_resultats(C.esc(f.get("nom") or "Fondation"), f"{C.esc(COURTS[f['mode']])} · {phrase}")
    # (25/11/2026 : plus de cadre au pied du résultat — ``commun.infos`` ; l'avertissement de pré-dimensionnement reste le
    #  dernier message du résultat, une seule fois. 25/12/2026, charte E27 : ce qu'il est et à quoi se référer restent lus ;
    #  son pourquoi et les explications du calcul se replient dessous, sous UNE ligne — commun.hypotheses)
    pied = ""
    avis = C.message(f"<b>{PIED_QUOI}</b> {PIED_RENVOI}")
    # le statut de la NOTE (dès deux fondations) : le moins bon de ses éléments ; seule, le résultat le dit déjà
    statut = C.statut(C.pire_niveau(x["niveau"] for x in calculs)) if len(calculs) > 1 else ""
    return {"resultat": f'<div class="pbody">{tete}{html}{avis}{C.hypotheses(replis + [PIED_POURQUOI])}</div>{pied}', "volets": volets,
            "vues": vues, "phrase": "",
            "statut_html": statut, "resume": resume_note(etat, calculs), "donnees": arbre(etat, c, calculs),
            "elements": elements(etat, calculs)}


# ------------------------------------------------------------------ ce qu'un autre module REPREND d'une note (le Générateur SAF)
def page_resultats(etat: Dict) -> Dict:
    """Ce qu'un AUTRE module reprend de la fondation OUVERTE d'une note de raideur du sol — le « Générateur SAF »
    (api_web/saf.py, bloc Sol, bouton « Reprendre » : cahier des charges de la fondation de grue, § 9) : ses valeurs de k
    et sa page de résultats, en TEXTE, jointe en annexe de la note de calcul de la fondation.

        {"fondation" (son nom), "methode", "mode", "phrase" (ses données, en une ligne), "k": [bas, haut] en MN/m³ ([] : k
         n'est pas calculé — l'abaque, une couche sans module ; un profil ÉPUISÉ, lui, donne un k, surestimé), "resume"
         (« k = 8,50 à 21,30 MN/m³ »), "niveau" et "statut" (ceux de la note : « c », « À compléter »…),
         "B", "L" (le petit et le grand côté de la semelle, m), "D" (sa profondeur d'assise, m ; None en cote quand elle change
         d'un sondage à l'autre), "q" (kPa), "position" (une clé de sol.theorie.POSITIONS) : ce POUR quoi ses k sont calculés,
         en nombres (None quand la méthode n'en dit rien) — un k ne vaut que pour sa semelle,
         "blocs": [{"titre", "sous", "lignes": [[nom, détail, valeur]]}], "messages": [texte…], "reserves" (ce qui met ses k en
         doute : la phrase de chaque message grave (``_graves``), un ordre de grandeur : le Générateur SAF les dit là où l'on
         décide, audit du 28/11/2026, SAF-E10 et SAFSOL-02), "moteur" (sa version)}

    Les nombres sont ceux de la colonne des résultats, écrits par les mêmes fonctions (``_plage``, ``_k``…) ; ce sont les
    lignes de ses blocs, sans leur habillage — tests/test_api_web_saf.py lie les deux (chaque valeur de la page se lit
    dans le résultat de l'écran)."""
    etat = normaliser(etat)
    f = _f(etat)
    c = calculer(f)
    mode = f["mode"]
    blocs, messages, reserves = [], [], []
    semelle = dict.fromkeys(("B", "L", "D", "q", "position"))
    if mode in ("cpt", "profil"):
        res = c["res"]
        p = res["parametres"]
        phrase = _phrase(f, p)
        semelle.update(B=p["B"], L=p["L"], D=res["assises"][0] if len(set(res["assises"])) == 1 else None, q=p["q"], position=f["position"])
        lab = ST.POSITIONS[f["position"]]
        lignes = []
        for x, r in zip(res["scia"], res["resultats"]):
            if x["k_haut"] <= 0:
                lignes.append([x["nom"], SANS_K, "—"])
            else:
                lignes.append([x["nom"], _detail_w(f, x, r), f"{_plage_courte(x['k_bas'], x['k_haut'])} MN/m³"])
        if lignes:
            blocs.append({"titre": "À encoder dans SCIA", "sous": f"{lab} · k = q_net / w · paramètre de sol C_1z", "lignes": lignes})
            blocs.append({"titre": "Zonage de la dalle", "sous": "par position : le plus petit k bas et le plus grand k haut des sondages",
                          "lignes": [[z["libelle"], *_k_zone(z)] for z in res["zonage"]]})
        env = res["enveloppe"]
        if env and not env["unique"]:
            messages.append(DEUX_BORNES)
        messages += [g["reserve"] for g in c["graves"] if g["reserve"] and g["annexe"]]
        reserves += [g["reserve"] for g in c["graves"] if g["reserve"]]
        nd = 2
    elif mode == "rapide":
        x = c["x"]
        semelle.update(q=x["q"])                       # (le tassement vient d'un autre calcul : sa semelle n'est pas saisie)
        phrase = f"q = {C.nb(x['q'])} kPa · w = {C.nb(x['w'])} mm"
        blocs.append({"titre": "Loi de Winkler", "sous": "k = q / w", "lignes": [
            ["k", f"q / w = {_v(x['q'])} / {_v(x['w'] / 1000.0, DS.SAISIE + 3)} = {C.fr(x['k_kNm3'], 0)} kN/m³", f"{_k(x['k_MNm3'])} MN/m³"],
            ["Tassement", f"sous q = {C.nb(x['q'])} kPa", f"{C.nb(x['w'])} mm"]]})
        messages.append("Valable si w provient d'un vrai calcul de tassement, pour cette fondation et cette charge.")
        nd = 2
    elif mode == "theories":
        t = c["x"]
        phrase = f"E = {C.nb(t['E'])} MPa · {C.nb(t['B'])} × {C.nb(t['L'])} m · ν = {C.nb(t['nu'])}"
        semelle.update(B=min(t["B"], t["L"]), L=max(t["B"], t["L"]), D=0.0, q=t["q"], position="centre")
        if c["k"]:
            blocs.append({"titre": "Valeur retenue", "sous": "tassement calculé", "lignes": [
                ["k", f"tassement {C.fr(t['tassement']['w_mm'], 1)} mm, profondeur d'influence {C.fr(t['tassement']['z_influence'], 2)} m",
                 f"{_k(t['k_retenu'])} MN/m³"]]})
        messages.append("Sol homogène : un ordre de grandeur, jamais la valeur retenue d'un projet.")
        reserves.append(messages[-1])
        nd = 2
    elif mode == "abaque":
        phrase = f"B = {C.nb(f['abaque']['B'])} m"
        messages.append("L'abaque des sols ne donne pas une valeur de k à reprendre.")
        nd = 2
    else:
        x = c["x"]
        phrase = f"plat {C.nb(x['B'])} × {C.nb(x['L'])} mm · α = {C.nb(x['alpha'])} · E_c = {C.nb(x['E'])} GPa"
        if c["k"]:
            blocs.append({"titre": "Raideur du contact", "sous": "compression 1D du contact : k = E / h",
                          "lignes": [["Contact", "béton et mortier en série" if x["mortier"] else "béton seul", f"{C.fr(x['keq'] / 1000.0, 0)} MN/m³"]]})
        nd = 0
    k = [round(v, nd) for v in c["k"]] if c["k"] and mode != "abaque" else []
    return {"fondation": f.get("nom") or "Fondation", "methode": COURTS[mode], "mode": mode, "phrase": phrase, "k": k,
            "resume": f"k = {_plage(k[0], k[1], nd)} MN/m³" if k else "k non calculé", "niveau": c["niveau"],
            "statut": C.STATUTS[c["niveau"]][1], **semelle, "blocs": blocs, "messages": messages + [PIED], "reserves": reserves,
            "moteur": R.VERSION}


# ------------------------------------------------------------------ le parcours propre (api_web/parcours.py)
def _essai_demo() -> str:
    """Un essai GEF de démonstration (limon puis sable dense, nappe à 2,4 m) : le parcours l'importe."""
    lignes = []
    for k in range(1, 121):
        z = k * 0.05
        qc = 1.6 + 0.2 * (k % 3) if z < 2.5 else (9.0 + 0.6 * (k % 4) if z < 4.5 else 3.0 + 0.2 * (k % 2))
        fs = qc * (32.0 if z < 2.5 else (6.0 if z < 4.5 else 40.0))
        lignes.append(f"{z:.3f};{qc:.3f};{fs / 1000:.5f}!")
    return ("#GEFID= 1,1,0\n#COLUMN= 3\n#COLUMNINFO= 1, m, Sondeerlengte, 1\n#COLUMNINFO= 2, MPa, Conusweerstand, 2\n"
            "#COLUMNINFO= 3, MPa, Wrijvingsweerstand, 3\n#COLUMNSEPARATOR= ;\n#RECORDSEPARATOR= !\n#TESTID= CPT-DEMO\n"
            "#MEASUREMENTVAR= 14, 2.40, m, grondwaterstand\n#EOH=\n" + "\n".join(lignes) + "\n")


ESSAI_DEMO = _essai_demo()


def _essai_qc_demo(laboratoire: bool = False) -> str:
    """Un essai SANS frottement de démonstration (cône mécanique, une mesure tous les 20 cm : préforage, limon, une couche
    molle de 3,8 à 7,2 m, sable dont la pointe croît) ; ``laboratoire`` : au format du classeur d'un laboratoire belge —
    profondeur, COTE, qc, effort total, séparés par des tabulations, deux lignes d'en-tête."""
    lignes = []
    for i in range(70):
        z = 1.21 + 0.2 * i
        qc = 0.01 if i == 0 else (2.0 + 0.1 * (i % 3) if z <= 3.8 else (0.6 if z <= 7.2 else 6.0 * 1.03 ** (i - 30)))
        lignes.append(f"{z:.2f}\t{52.40 - z:.2f}\t{qc:.2f}\t{2.7 * qc:.2f}" if laboratoire else f"{z:.2f};{qc:.2f}")
    return ("D\tTAW / DNG\tqc\tQt\nm\tm\tMPa\tKN\n" if laboratoire else "") + "\n".join(lignes).replace(".", ",") + "\n"


def _essai_fs_demo(variante: str = "croit") -> str:
    """Des essais À FROTTEMENT de démonstration, collés « profondeur ; qc ; fs » au pas de 20 cm, 10 m : ``croit``, une argile
    dont la pointe croît avec la profondeur (l'écran en fait UNE couche) ; ``prefore``, une première mesure à 1,20 m ;
    ``tourbe``, 1,4 m de sol organique sous 2 m de limon, puis un sable."""
    lignes = []
    for i in range(1, 51):
        z = round(0.2 * i, 2)
        if variante == "croit":
            qc, rf = 0.6 + 0.25 * z, 4.0
        elif variante == "prefore":
            z = round(z + 1.0, 2)
            qc, rf = (2.0, 3.0) if z <= 3.0 else (9.0, 0.7)
        else:
            qc, rf = (2.5, 2.5) if z <= 2.0 else ((0.25, 9.0) if z <= 3.4 else (8.0, 0.6))
        lignes.append(f"{z:.2f};{qc:.3f};{qc * 10.0 * rf:.1f}")
    return "Profondeur (m);qc (MPa);fs (kPa)\n" + "\n".join(lignes).replace(".", ",") + "\n"


def _etat_fs(variante: str = "croit", rempli: bool = False, **fondation) -> Dict:
    """Une note où un essai à frottement de démonstration est collé (en attente), ou déjà versé au tableau (``rempli``) ;
    ``fondation`` : des champs de la fondation posés ENSUITE (une taille changée après le découpage)."""
    e = nouvel_etat()
    modifier(e, ["sondages", "0", "colle"], _essai_fs_demo(variante))
    if rempli:
        modifier(e, ["sondages", "0", "import", "valider"], 1)
    for k, v in fondation.items():
        modifier(e, [k], v)
    return e


def _etat_avec_import() -> Dict:
    e = nouvel_etat()
    modifier(e, ["sondages", "0", "fichier"], {"nom": "CPT-DEMO.gef", "texte": ESSAI_DEMO})
    return e


def _etat_qc_seul(rempli: bool = False, **fondation) -> Dict:
    """Une note où l'essai sans frottement de démonstration est collé (en attente) sous une fondation assise à 2 m (sous
    le préforage), ou déjà versé au tableau (``rempli``) ; ``fondation`` : des champs de la fondation posés ENSUITE (une
    assise déplacée après le découpage, une charge plus légère que les terres enlevées)."""
    e = nouvel_etat()
    modifier(e, ["D"], "2")
    modifier(e, ["sondages", "0", "colle"], _essai_qc_demo())
    if rempli:
        modifier(e, ["sondages", "0", "import", "valider"], 1)
    for k, v in fondation.items():
        modifier(e, [k], v)
    return e


def _etat_cote() -> Dict:
    """Une note où le tableau du laboratoire de démonstration (terrain à la cote 52,40) est versé sous une fondation assise
    à 2 m, puis l'assise passée EN COTE : elle part de 50,40."""
    e = nouvel_etat()
    modifier(e, ["D"], "2")
    modifier(e, ["sondages", "0", "colle"], _essai_qc_demo(laboratoire=True))
    modifier(e, ["sondages", "0", "import", "valider"], 1)
    modifier(e, ["cotes", "mode"], "cote")
    return e


def _etat_deux_sondages() -> Dict:
    e = nouvel_etat()
    modifier(e, ["sondages", "+"], 1)
    modifier(e, ["sondages", "1", "couches", "2", "M"], 0)
    return e


PARCOURS = [
    {"action": "modifier", "chemin": ["sondages", "0", "fichier"], "valeur": {"nom": "CPT-DEMO.gef", "texte": ESSAI_DEMO}},
    {"action": "modifier", "chemin": ["sondages", "0", "fichier"], "valeur": {"nom": "faux.gef", "texte": "pas un essai"}},
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": "0,5;2,1;30\n1,0;2,4;35\n1,5;3,0;40\n2,0;5,2;41\n2,5;6,0;44\n3,0;8,0;50\n"},
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": "rien de lisible"},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "valider"], "valeur": 1, "etat": _etat_avec_import()},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "annuler"], "valeur": 1, "etat": _etat_avec_import()},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "seuil"], "valeur": "0.1", "etat": _etat_avec_import()},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "h_min"], "valeur": "2", "etat": _etat_avec_import()},
    {"action": "modifier", "chemin": ["trace"], "valeur": "1", "etat": _etat_deux_sondages()},
    {"action": "modifier", "chemin": ["sondages", "1", "-"], "valeur": 1, "etat": _etat_deux_sondages()},
    {"action": "modifier", "chemin": ["streamlit"], "valeur": {"nom": "raideur_sol.json", "texte": json.dumps(
        {"version": "v5.0", "soundings": [{"id": 1, "nom": "CPT01"}], "orders": {"1": [1]},
         "values": {"rs_mode": "2. Profil de sol saisi à la main", "rs_B": 3.0, "snd1_nom": "CPT01", "snd1_layer_1_h": 12.0,
                    "snd1_layer_1_type": "Sable dense", "snd1_layer_1_M": 60.0, "snd1_layer_1_gamma": 20.0}})}},
    {"action": "modifier", "chemin": ["B"], "valeur": "0,1"},
    # (03/12/2026) l'essai sans frottement, le découpage vérifié, les couches en lignes, la pression brute
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": _essai_qc_demo()},
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": _essai_qc_demo(laboratoire=True)},
    {"action": "modifier", "chemin": ["sondages", "0", "fichier"], "valeur": {"nom": "S01.csv", "texte": _essai_qc_demo(laboratoire=True).replace("\t", ";")}},
    {"action": "modifier", "chemin": ["qc_seul", "a_bas"], "valeur": "2", "etat": _etat_qc_seul()},
    {"action": "modifier", "chemin": ["qc_seul", "a_haut"], "valeur": "12", "etat": _etat_qc_seul()},
    {"action": "modifier", "chemin": ["D"], "valeur": "3,9", "etat": _etat_qc_seul()},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "valider"], "valeur": 1, "etat": _etat_qc_seul()},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "annuler"], "valeur": 1, "etat": _etat_qc_seul()},
    {"action": "modifier", "chemin": ["ouverte"], "valeur": "0/2", "etat": _etat_qc_seul(rempli=True)},
    {"action": "modifier", "chemin": ["sondages", "0", "couches", "2", "prudent"], "valeur": 1, "etat": _etat_qc_seul(rempli=True)},
    {"action": "modifier", "chemin": ["sondages", "0", "couches", "2", "M_haut"], "valeur": "", "etat": _etat_qc_seul(rempli=True)},
    {"action": "modifier", "chemin": ["sondages", "0", "redecouper"], "valeur": 1, "etat": _etat_qc_seul(rempli=True)},
    {"action": "modifier", "chemin": ["sondages", "0", "redecouper"], "valeur": 1, "etat": _etat_qc_seul(rempli=True, B="0,6", L="0,6", D="7")},
    {"action": "modifier", "chemin": ["sondages", "0", "redecouper"], "valeur": 1},
    {"action": "modifier", "chemin": ["ouverte"], "valeur": "0/1"},
    {"action": "modifier", "chemin": ["sondages", "0", "couches", "1", "prudent"], "valeur": 1},
    {"action": "modifier", "chemin": ["q_net"], "valeur": "false", "etat": _etat_qc_seul(rempli=True, q="10")},
    # (03/12/2026) l'essai À frottement vérifié pour la fondation : la coupe à l'assise et l'affinage, la fondation qui
    # change, le préforage, le sol organique et son geste
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": _essai_fs_demo("croit")},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "valider"], "valeur": 1, "etat": _etat_fs("croit")},
    {"action": "modifier", "chemin": ["sondages", "0", "redecouper"], "valeur": 1, "etat": _etat_fs("croit", rempli=True, B="6", L="17")},
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": _essai_fs_demo("prefore")},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "valider"], "valeur": 1, "etat": _etat_fs("prefore", D="0,8")},
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": _essai_fs_demo("tourbe")},
    {"action": "modifier", "chemin": ["ouverte"], "valeur": "0/2", "etat": _etat_fs("tourbe", rempli=True)},
    {"action": "modifier", "chemin": ["sondages", "0", "couches", "2", "organique"], "valeur": 1, "etat": _etat_fs("tourbe", rempli=True)},
    # (03/12/2026) l'assise saisie en COTE : le choix, la cote de l'assise, celle d'un terrain (jusque sous l'assise), le retour
    {"action": "modifier", "chemin": ["cotes", "mode"], "valeur": "cote"},
    {"action": "modifier", "chemin": ["cotes", "assise"], "valeur": "50", "etat": _etat_cote()},
    {"action": "modifier", "chemin": ["cotes", "terrains", "1"], "valeur": "49", "etat": _etat_cote()},
    {"action": "modifier", "chemin": ["cotes", "assise"], "valeur": "20000", "etat": _etat_cote()},
    {"action": "modifier", "chemin": ["sondages", "0", "redecouper"], "valeur": 1, "etat": _etat_cote()},
    {"action": "modifier", "chemin": ["sondages", "0", "copie"], "valeur": 1, "etat": _etat_cote()},
    {"action": "modifier", "chemin": ["cotes", "mode"], "valeur": "profondeur", "etat": _etat_cote()},
]
