# -*- coding: utf-8 -*-
"""Le module « Soudures » du site : l'état d'une note (des CAS, celui du moteur ``acier/soudures/etat``), les champs de
saisie, le résultat cordon par cordon, les fenêtres de calcul (les formules de la méthode choisie, substituées), les
quatre lectures d'une même soudure (Eurocode directionnelle et simplifiée, méthode ELS du bureau, k Eurocode), les
sélecteurs (la gorge, le profilé) et les dessins de dessinateur — rendus en fragments HTML.

Le calcul est celui du moteur ``acier/soudures`` (sans Streamlit), le MÊME que l'écran Streamlit modules/soudures.py
appelle : ``etat.verifier(cas)``. Ce fichier ne calcule rien ; il reprend seulement les quelques effets de saisie que
l'écran Streamlit porte dans son code d'écran, à l'identique (tests/test_api_web_soudures.py les rejoue contre lui, avec un
faux « st » qui exécute l'écran réel) :

- la case « par tronçons » : cochée, n = max(1, n) ; décochée, n = 0 (``_troncons``) ;
- le tableau des cordons libres (C8) relu ligne par ligne (``elements_depuis_lignes``) : noms complétés, valeurs
  manquantes prises aux défauts du type, côté ±1, retours d'angle remis à « non » ;
- « Prendre la valeur Eurocode » : k = round(k équivalent, 1) ; « Revenir à 100 » ; « ＋ Cas » : une console C3 qui
  garde la méthode du cas ouvert ; le changement de configuration (``etat.changer_config``) ;
- les minimums des champs (une valeur sous le minimum, que Streamlit n'accepte pas, est REFUSÉE avec un message) ;
- une note venue d'un fichier ne porte que ce que l'écran laisse saisir (``controler_cas``) : là où l'écran Streamlit
  afficherait autre chose que ce qu'il calcule (valeur hors d'un menu, côté ±2 ramené à +1…), le site refuse et le dit.

La méthode, la preuve de parité, ce qui est couvert et les défauts trouvés dans l'écran Streamlit :
docs/acier/SOUDURES_SITE.md.

Les copies de l'écran Streamlit (textes d'aide, minimums, libellés) sont NOMMÉES ici et un test les lie à l'écran.

Des retouches d'ÉCRITURE seulement (jamais de calcul), l'écran Streamlit et la note gardent celle du moteur (défauts
écrits dans docs/acier/SOUDURES_SITE.md) :

- un nombre négatif élevé au carré s'imprime « −157,9² » (qui se lit −(157,9²)) ; le site écrit « (−157,9)² » (la
  règle a UNE écriture, ``acier.substitution.parentheses``, que suit la forme numérique de chaque substitution — la
  note PDF aussi ; l'écran Streamlit garde l'ancienne) ;
- les symboles des dessins et des messages prennent leur indice (« h_p » → h avec p en indice : ``indices_svg``,
  ``_texte_indices``) ; le signe moins est « − » (``_fr``) ;
- dans la fenêtre de calcul et le verdict, valeurs et limites arrondies comme la formule voisine du moteur
  (``_fr_moteur`` : F_adm = 490,5 s'écrit « 491 » partout) ;
- sous les efforts réduits, la correspondance entre les efforts saisis et le repère du joint, LUE au moteur
  (``correspondance_axes`` : en C5, V_z saisi est le V_y des dessins et des formules).

L'écran est l'établi COMPACT (api_web/etabli_compact.py, la mise en forme des poutres — 12/11/2026) : à gauche la ligne
du cas ouvert (son nom, la liste, copier, supprimer) et ses rubriques en accordéon — Assemblage, Géométrie, Soudure,
Efforts, Aciers, puis deux rubriques secondaires (Hypothèses ; Note PDF et reprise) ; au centre les vues sous leur
en-tête technique (la configuration, la méthode ; les efforts saisis dans la bande) ; à droite la tête, le verdict et
deux blocs : « Cordons » (une ligne par cordon : ce qu'il compare à son point le plus chargé, sa gorge qui se choisit)
et « Les quatre lectures ». Un cas neuf s'appelle court (« S1 ») : le nom du moteur, « C3 · Console fléchie », ne tient
pas dans la ligne de l'élément d'une tablette — la configuration se lit dans la liste et en tête des résultats.
"""
import copy
import html
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from acier.assemblages.poutre_poutre.doubles_cornieres import formules as KF
from acier import formats as AF
from acier.profiles import catalogue as CAT
from acier.profiles import familles as FA
from acier.profiles.designation import ecrite
from acier.profiles import geometrie as _GEO  # noqa: F401 — chargé à la demande par le moteur (pourtour d'un tube) : dans le paquet du site
from acier import materiaux as MA
from acier.soudures import configurations as CF
from acier.soudures import controles as CT
from acier.soudures import deux_plats as DP
from acier.soudures import libres as LB
from acier.soudures import referentiel as RF
from acier.soudures import criteres as K
from acier.soudures import dessin as DS
from acier.soudures import etat as ET
from acier.soudures import formules as FO
from acier.soudures import methode as MT
from acier.soudures import schemas as SC
from acier.soudures import affichage as AFF
from acier.soudures.affichage import taux_texte

from . import commun as C
from . import etabli_compact as E
from . import note_cas as NC

MODULE = "soudures"
PAGE = "soudures"
GENRE = E.Genre("Cas", "le cas", "ce cas", "un cas")
NOM_DEFAUT = "S1"                # le nom d'un cas neuf : court (il tient dans la ligne de l'élément, tablette et téléphone)
CLASSES_BLOC = {"p": "ok", "f": "warn", "r": "nok", "v": "warn", "c": "inc"}

# ------------------------------------------------------------------ les copies NOMMÉES de l'écran Streamlit
# (tests/test_api_web_soudures.py, section A, les relit dans le source de modules/soudures.py)
MODES = {K.EUROCODE: "Eurocode (ELU)", K.ELS: "Méthode ELS (bureau)"}
CRITERES = {K.DIRECTIONNELLE: "directionnelle (§4.5.3.2)", K.SIMPLIFIEE: "simplifiée (§4.5.3.3)"}
COTES_C4 = ("gauche", "droite", "bas", "haut")
FRONTAUX = {0: "aucun", 1: "un (bout du plat B)", 2: "deux (bouts de B et de A)"}
SEMELLES = {"deux faces": "deux faces (ext. + int.)", "extérieur": "face extérieure seule"}
PENETRATIONS = {"pleine": "pleine (la pièce gouverne)", "partielle": "partielle (gorge = pénétration p)"}
G_OPTIONS = {9.81: "9,81 N/kg", 10.0: "10 N/kg"}
JONCTION_AIDE = ("Cordons d'angle : gorge a sur chaque face. Pénétration partielle (EN 1993-1-8 §4.7.2) : pénétration p par face ; "
                 "avec un cordon de renfort a_r, cordon à pénétration profonde de gorge p + a_r (§4.5.2(3)) ; deux faces avec 2p ≥ t et "
                 "t − 2p ≤ min(t/5 ; 3 mm) : traitée comme pleine (§4.7.3). Pleine pénétration (§4.7.1) : la soudure vaut la pièce, "
                 "sa section t × l est vérifiée au métal de base (fy/γM0) — le cas d'une cornière reconstituée de deux plats épais.")
TRONCONS_AIDE = ("Au lieu d'un cordon continu : n tronçons de l mm, aux deux bouts et régulièrement entre (pourtour : "
                 "régulièrement, le premier en haut). EN 1993-1-8 §4.3.2.2 : espacement ≤ min(200 mm ; 12 t en compression ; 16 t en traction).")
C8_AIDE = ("Chaque ligne est un **segment** (P1 → P2) ou un **arc** (centre, rayon, angles en degrés, sens trigonométrique ; "
           "0 → 360 = cercle). Côté : la pièce rapportée est à gauche (+1) ou à droite (−1) du sens de parcours — "
           "pour un cercle, +1 = la pièce est à l'intérieur. Tronçons n = 0 : élément continu.")
# les minimums des champs numériques de l'écran Streamlit (min_value), par chemin ; absent : pas de minimum
MINIMUMS: Dict[Tuple, float] = {
    ("params", "b"): 10.0, ("params", "tB"): 1.0, ("params", "L_rec"): 10.0, ("params", "tA"): 1.0, ("params", "a"): 1.0,
    ("params", "l"): 10.0, ("params", "h"): 10.0, ("params", "t"): 1.0, ("params", "e"): 0.0, ("params", "bx"): 10.0,
    ("params", "by"): 10.0, ("params", "tp"): 1.0, ("params", "p"): 1.0, ("params", "renfort"): 0.0,
    ("params", "a_f"): 1.0, ("params", "p_f"): 1.0, ("params", "renfort_f"): 0.0,
    ("params", "a_w"): 1.0, ("params", "p_w"): 1.0, ("params", "renfort_w"): 0.0,
    ("methode", "gamma_M2"): 1.0, ("methode", "k"): 1.0, ("methode", "gamma_F"): 1.0,
    ("troncons", "n"): 1, ("troncons", "l"): 1.0,
    ("element", "a"): 1.0, ("element", "n"): 0, ("element", "l"): 1.0,
}
NUMERIQUES = {"C1": ("b", "tB", "L_rec", "tA", "a"), "C2": ("l", "tB", "tA", "a", "p", "renfort"),
              "C3": ("h", "t", "e", "a", "p", "renfort"), "C4": ("bx", "by", "t", "a", "xV", "yV"),
              "C5": ("tp", "a_f", "p_f", "renfort_f", "a_w", "p_w", "renfort_w"), "C6": ("tp", "a", "p", "renfort"),
              "C7": ("b", "t", "p"), "C8": ("xR", "yR", "zR")}
BOOLEENS = {"C1": ("retours", "lateraux"), "C2": ("deux_cordons", "retours"), "C3": ("deux_cordons", "retours"), "C4": ("retours",),
            "C5": ("ame", "retours"), "C6": (), "C7": ("deux_faces",), "C8": ()}
TRONCONS = {"C1": ("troncons",), "C2": ("troncons",), "C3": ("troncons",), "C4": ("troncons",),
            "C5": ("troncons_semelles", "troncons_ame"), "C6": ("troncons",), "C7": (), "C8": ()}
COORDS_SEGMENT = ("x1", "y1", "x2", "y2")
COORDS_ARC = ("xc", "yc", "r", "ang1", "ang2")
# la portée d'un nombre saisi (mm, kN, kN·m, coefficients) : au-delà, le moteur déborde (1e300 mm → NaN, puis une
# erreur Python au lieu d'un résultat) ; l'écran Streamlit l'accepte et s'arrête sur une trace. Le site refuse et le dit.
BORNE = 1e6
# le nombre de tronçons d'un cordon : au-delà, une ligne de résultat et une fenêtre de calcul PAR tronçon rendent l'écran
# illisible et le navigateur lent (200 tronçons : 400 lignes, 2,5 Mo de fenêtres) — écart voulu, l'écran Streamlit n'a
# pas de maximum
N_TRONCONS_MAX = 100
# les gorges proposées par le sélecteur (mm) ; la valeur saisie s'y ajoute toujours
GORGES = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 14.0, 15.0, 16.0, 18.0, 20.0)
PENETRATIONS_P = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 15.0, 16.0, 18.0, 20.0)
# les libellés courts des efforts (le texte complet, le sens, est l'aide du moteur : CF.EFFORTS)
EFFORTS_COURTS = {      # courts : ils tiennent à côté du champ sur une tablette (le sens complet est l'aide du moteur)
    "C1": {"N": "traction", "V": "transversal"},
    "C2": {"N": "arrachement", "Va": "le long", "Vp": "en travers", "M": "flexion"},
    "C3": {"V": "verticale", "N": "horizontale"},
    "C4": {"V": "verticale", "H": "horizontale", "N": "arrachement"},
    "C5": {"N": "normal", "Vz": "selon l'âme", "Vy": "selon les ailes", "My": "axe fort", "Mz": "axe faible", "T": "torsion"},
    "C6": {"N": "normal", "Vz": "vertical", "Vy": "horizontal", "My": "axe horizontal", "Mz": "axe vertical", "T": "torsion"},
    "C7": {"N": "traction", "V": "cisaillement", "M": "flexion"},
    "C8": {"N": "hors plan", "Vx": "selon x", "Vy": "selon y", "Mx": "flexion x", "My": "flexion y", "Mz": "torsion"},
}
VUES_COURTES = {"Vue en plan": "Plan", "Coupe A-A": "Coupe A-A", "Élévation": "Élévation", "Coupe horizontale": "Coupe",
                "Vue de face": "Face", "Vue du plan de joint": "Plan de joint"}
GROUPES_PROFIL = {"C5": "I/H", "C6": "creux"}


# ------------------------------------------------------------------ l'état de la note : des cas
def nouvel_etat() -> Dict:
    """La note NEUVE (04/12/2026, l'écran « phrase », décision § 18.2) : un cas « S1 » sans pièce ni cordon ni charge — la
    feuille des préréglages s'ouvre (``cas_neuf``). Avant : la console C3 de l'écran Streamlit, ses efforts par défaut
    (écart voulu, nommé dans tests/test_api_web_soudures.py)."""
    e = ET.nouvel_etat()
    e["cas"] = [cas_neuf(NOM_DEFAUT)]
    return e


def normaliser(etat: Dict) -> Dict:
    """L'état reçu (navigateur, fichier .stab, JSON de l'écran Streamlit) relu par le moteur (``etat.depuis_json`` :
    clés manquantes complétées, configuration contrôlée), puis le tableau des cordons libres relu comme l'écran
    Streamlit le relit à chaque affichage. Une note abîmée lève une erreur claire."""
    if not isinstance(etat, dict) or not isinstance(etat.get("cas"), list) or not etat["cas"]:
        raise ValueError("note de soudures illisible : aucun cas")
    if not all(isinstance(c, dict) for c in etat["cas"]):
        raise ValueError("note de soudures abîmée : un cas illisible")
    actif = etat.get("actif", 0)
    if not (isinstance(actif, int) and not isinstance(actif, bool)) and not (isinstance(actif, str) and re.fullmatch(r"-?\d+", actif)):
        raise ValueError(f"note de soudures abîmée : cas ouvert illisible (« {_lu(actif)} »)")
    for c in etat["cas"]:
        for k in ("params", "efforts", "methode"):
            if k in c and not isinstance(c[k], dict):
                raise ValueError(f"note de soudures abîmée : {k} illisible")
    try:
        import json
        out = ET.depuis_json(json.dumps(etat))
        for cas in out["cas"]:
            if not isinstance(cas.get("params"), dict) or not isinstance(cas.get("efforts"), dict) or not isinstance(cas.get("methode"), dict):
                raise ValueError("cas incomplet")
            cas["nom"] = str(cas.get("nom") or "")
            controler_cas(cas)
            controler_ecran(cas)
            _ecran_coherent(cas)
            _normaliser_c8(cas)
        _lire_deux_plats(out)
    except (ValueError, TypeError, AttributeError, KeyError) as e:
        raise ValueError(f"note de soudures abîmée : {e}") from None
    if "toile" in etat:            # (l'écran « phrase ») la taille de la toile, que ``resultat`` lit et RETIRE (``_toile``)
        out["toile"] = etat["toile"]
    return out


def _est_nombre(x) -> bool:
    """Un nombre fini, dans la portée du moteur (``BORNE``)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and abs(x) <= BORNE


def _lu(v) -> str:
    """Une valeur lue dans une note, telle qu'un refus la répète : un nombre à la française, tel que tapé (la règle du
    moteur des soudures, ``affichage.saisie`` : « 9,8 », « 0,95 », « −20 ») ; des tronçons ou des efforts par leurs
    composantes (« n = 1,5 ; l = 37,5 ») ; un autre texte tel quel. Avant (lot DH, étape 3, P7), le refus écrivait la
    valeur Python (« 9.8 », « {'n': 1.5, 'l': 37.5} »)."""
    if isinstance(v, dict):
        return " ; ".join(f"{k} = {_lu(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return "(" + " ; ".join(_lu(x) for x in v) + ")"
    return AFF.saisie(float(v)) if _est_nombre(v) else str(v)


def controler_cas(cas: Dict) -> None:
    """Une note venue d'un fichier ne porte que ce que l'écran laisse saisir. L'écran Streamlit, lui, AFFICHE la
    première option d'un menu dont la valeur n'est pas dans la liste (g = 9,8 N/kg se lit « 9,81 ») tout en calculant
    avec la valeur du fichier, ramène en silence un côté ±2 à +1, et s'arrête sur une valeur sous le minimum d'un
    champ : le site refuse la note et dit pourquoi (ValueError)."""
    cfg, p, m = cas["config"], cas["params"], cas["methode"]
    nom = cas.get("nom") or cfg

    def refus(quoi: str):
        raise ValueError(f"{nom} : {quoi}")
    if m.get("mode") not in MODES:
        refus(f"méthode inconnue « {m.get('mode')} »")
    if m.get("ec") not in CRITERES:
        refus(f"critère inconnu « {m.get('ec')} »")
    if not _est_nombre(m.get("g")) or float(m["g"]) not in G_OPTIONS:
        refus(f"g = {_lu(m.get('g'))} N/kg : l'écran ne propose que 9,81 ou 10")
    if not isinstance(m.get("plafond_compression", False), bool):
        refus(f"plafond en compression : « {_lu(m.get('plafond_compression'))} » (oui ou non)")
    for k in ("gamma_M2", "k", "gamma_F"):
        if not _est_nombre(m.get(k)) or m[k] < MINIMUMS[("methode", k)]:
            refus(f"{k} = {_lu(m.get(k))} : au moins {C.nb(MINIMUMS[('methode', k)])}")
    for k in NUMERIQUES[cfg]:
        if not _est_nombre(p.get(k)):
            refus(f"{k} = « {_lu(p.get(k))} » : un nombre entre −{C.fr(BORNE, 0)} et {C.fr(BORNE, 0)} attendu")
        mini = MINIMUMS.get(("params", k))
        if mini is not None and p[k] < mini:
            refus(f"{k} = {C.nb(p[k])} mm : au moins {C.nb(mini)} mm")

    def troncons_lisibles(tr) -> bool:
        n, lt = tr.get("n", 0), tr.get("l", 60.0)
        return (_est_nombre(n) and 0 <= n <= N_TRONCONS_MAX and n == int(n) and _est_nombre(lt)
                and lt >= MINIMUMS[("troncons", "l")])
    for k in TRONCONS[cfg]:
        tr = p.get(k) or {}
        if not isinstance(tr, dict) or not troncons_lisibles(tr):
            refus(f"tronçons {_lu(tr)} : n entier de 0 à {N_TRONCONS_MAX} et l ≥ 1 mm")
    for k in ("nuance_A", "nuance_B"):
        if p.get(k, "S235") not in ET.nuances():
            refus(f"nuance inconnue « {p.get(k)} »")
    for k in ("jonction", "jonction_semelles", "jonction_ame"):
        if k in CF.PARAMS_DEFAUT[cfg] and p.get(k) not in CF.JONCTIONS:
            refus(f"jonction inconnue « {p.get(k)} »")
    if cfg == "C1" and p.get("frontaux") not in FRONTAUX:
        refus(f"cordons frontaux : {_lu(p.get('frontaux'))} (0, 1 ou 2)")
    if cfg == "C5" and p.get("semelles") not in SEMELLES:
        refus(f"semelles : « {p.get('semelles')} »")
    if cfg == "C7" and p.get("penetration") not in PENETRATIONS:
        refus(f"pénétration : « {p.get('penetration')} »")
    if cfg in ("C3", "C4") and p.get("poteau", "plat") != "plat" and p.get("poteau") not in _profils("I/H"):
        refus(f"poteau inconnu au catalogue : « {p.get('poteau')} »")
    if cfg in GROUPES_PROFIL and p.get("profil") not in _profils(GROUPES_PROFIL[cfg]):
        refus(f"profilé inconnu au catalogue : « {p.get('profil')} »")
    if cfg == "C4" and any(c not in COTES_C4 for c in p.get("cotes", [])):
        refus(f"côtés : {p.get('cotes')}")
    for k, _, _, _ in CF.EFFORTS[cfg]:
        if not _est_nombre(cas["efforts"].get(k, 0.0)):
            refus(f"effort {k} = « {_lu(cas['efforts'].get(k))} » : un nombre entre −{C.fr(BORNE, 0)} et {C.fr(BORNE, 0)} attendu")
    if cfg == "C8":
        els = p.get("elements") if "elements" in p else p.get("cordons")
        if not isinstance(els, list):
            refus("cordons libres illisibles")
        for el in els:
            if not isinstance(el, dict):
                refus("cordon libre illisible")
            nom = str(el.get("nom", ""))
            if el.get("cote", 1) not in (1, -1):
                refus(f"cordon « {nom} » : côté {_lu(el.get('cote'))} (+1 ou −1)")
            for k in COORDS_SEGMENT + COORDS_ARC + ("a",):
                if el.get(k) is not None and not _est_nombre(el[k]):
                    refus(f"cordon « {nom} » : {k} = « {_lu(el[k])} » n'est pas un nombre lisible")
            if _est_nombre(el.get("a")) and el["a"] < MINIMUMS[("element", "a")]:
                refus(f"cordon « {nom} » : gorge {C.nb(el['a'])} mm (au moins 1 mm)")
            tr = el.get("troncons") or {}
            if not isinstance(tr, dict) or not troncons_lisibles(tr):
                refus(f"cordon « {nom} » : tronçons {_lu(tr)} (n entier de 0 à {N_TRONCONS_MAX}, l ≥ 1 mm)")
            controler_v2(el, refus, nom)
        for lab, reg in (p.get("passes") or {}).items():
            tr = (reg or {}).get("troncons") or {}
            if not isinstance(reg, dict) or not isinstance(tr, dict) or not troncons_lisibles(tr):
                refus(f"passe « {lab} » : tronçons {_lu(tr)} (n entier de 0 à {N_TRONCONS_MAX}, l ≥ 1 mm)")
        for k in ("tA", "tB", "t_min"):
            if p.get(k) is not None and not (_est_nombre(p[k]) and p[k] >= 0):
                refus(f"{k} = « {_lu(p[k])} » : une épaisseur positive (mm) attendue")
        for k in ("produit_A", "produit_B"):
            if p.get(k) is not None and p[k] not in MA.PRODUITS:
                refus(f"{k} : « {p[k]} » ({', '.join(MA.PRODUITS)})")
        # (07/12/2026, D8 de la relecture ; 24/12/2026, SOUD-05) « recouvrement » : la réponse que la carte écrit, oui ou non —
        # jamais une longueur ni une gorge ; une note d'avant portait {L_j, a}, relus « oui » (``_normaliser_c8``)
        rec = p.get("recouvrement")
        if rec is not None and not isinstance(rec, (bool, dict)):
            refus(f"recouvrement {_lu(rec)} : oui ou non")
    dp = p.get("deux_plats")
    if dp is not None:
        if not isinstance(dp, dict) or dp.get("mode") not in DP.MODES:
            refus(f"deux plats : {_lu(dp)} (mode {' ou '.join(DP.MODES)})")
        if not isinstance(dp.get("symetrie_etablie", False), bool):
            refus("deux plats : symétrie établie oui ou non")
        for pl in dp.get("plats") or []:
            if not isinstance(pl, dict) or not isinstance(pl.get("efforts"), dict) or not all(_est_nombre(v) for v in pl["efforts"].values()):
                refus(f"deux plats : efforts d'un plat illisibles ({_lu(pl)})")
    try:
        RF.du_cas(cas)
    except ValueError as x:
        refus(str(x))


def controler_v2(el: Dict, refus, nom: str) -> None:
    """Les clés de la version 2 d'un élément des cordons libres (``libres.CLES_V2``) : des valeurs que l'écran saurait
    écrire — une case (actif, retours), une étiquette courte (passe, pièce, face, paire, id), un type de soudure connu, des
    nombres (t, longueur, balayage)."""
    for k in ("actif", "retours", "frontal", "t_propre", "dessous"):
        if k in el and not isinstance(el[k], bool):
            refus(f"cordon « {nom} » : {k} = « {_lu(el[k])} » (oui ou non)")
    for k in LB.TEXTES_V2:
        if el.get(k) is not None and not (isinstance(el[k], str) and len(el[k]) <= 80):
            refus(f"cordon « {nom} » : {k} = « {_lu(el[k])} » (un texte court)")
    if el.get("soudure") is not None and el["soudure"] not in LB.SOUDURES:
        refus(f"cordon « {nom} » : soudure « {el['soudure']} » ({', '.join(LB.SOUDURES)})")
    for k in ("t", "p", "longueur", "balayage"):
        if el.get(k) is not None and not _est_nombre(el[k]):
            refus(f"cordon « {nom} » : {k} = « {_lu(el[k])} » n'est pas un nombre lisible")
    # (04/12/2026) un bord soudé sur une partie (``prereglages.porter``) : sa portion (longueur > 0, début et début effectif
    # ≥ 0) et l'arête entière (quatre coordonnées) — ce que l'écran écrit, rien d'autre
    po = el.get("portion")
    if po is not None:
        if not isinstance(po, dict) or set(po) - {"longueur", "debut", "debut_effectif"} or not _est_nombre(po.get("longueur")) or po["longueur"] <= 0 \
                or any(po.get(k) is not None and (not _est_nombre(po[k]) or po[k] < 0) for k in ("debut", "debut_effectif")):
            refus(f"cordon « {nom} » : portion soudée illisible (« {_lu(po)} »)")
    ar = el.get("arete")
    if ar is not None and (not isinstance(ar, dict) or set(ar) != {"x1", "y1", "x2", "y2"} or not all(_est_nombre(ar[k]) for k in ar)):
        refus(f"cordon « {nom} » : arête illisible (« {_lu(ar)} »)")


def _cas(etat: Dict) -> Dict:
    return ET.cas_actif(etat)


def _nom_libre(cas: List[Dict]) -> str:
    """Le nom d'un cas ajouté : « S<n> », le premier que la note ne porte pas."""
    pris = {c.get("nom") for c in cas}
    k = len(cas) + 1
    while f"S{k}" in pris:
        k += 1
    return f"S{k}"


def gerer_elements(etat: Dict, action: str, index: Optional[int] = None) -> None:
    """Les cas de la note, comme la barre d'outils de l'écran Streamlit : ouvrir un cas, « ＋ Cas » (une console C3 qui
    garde la méthode du cas ouvert ; le site la nomme court, « S<n> »), copier un cas (``index`` ; sans : le cas ouvert —
    la copie s'insère juste après, l'écran Streamlit la posait en fin de note), en supprimer un (jamais le dernier)."""
    cas = etat["cas"]
    if index is not None and not (isinstance(index, int) and not isinstance(index, bool)) \
            and not (isinstance(index, str) and re.fullmatch(r"-?\d+", index)):
        raise ValueError(f"cas inconnu : « {_lu(index)} »")
    if action == "activer":
        etat["actif"] = min(max(0, int(index or 0)), len(cas) - 1)
    elif action == "ajouter":
        # (04/12/2026, l'écran « phrase ») un cas NEUF : la feuille des préréglages, la méthode du cas ouvert gardée ; avant,
        # une console C3 (l'écran Streamlit) — écart voulu, nommé dans tests/test_api_web_soudures.py
        cas.append(cas_neuf(_nom_libre(cas), _cas(etat)["methode"]))
        etat["actif"] = len(cas) - 1
    elif action == "dupliquer":
        i = etat["actif"] if index is None else int(index)
        if not 0 <= i < len(cas):
            raise ValueError(f"cas inconnu : « {_lu(index)} »")
        d = copy.deepcopy(cas[i])
        d["nom"] = f"{d['nom']} (copie)"
        cas.insert(i + 1, d)
        etat["actif"] = i + 1
    elif action == "supprimer" and len(cas) > 1:
        i = int(index or 0)
        if not 0 <= i < len(cas):                       # ramené dans la liste, « 99 » supprimerait le dernier cas
            raise ValueError(f"cas inconnu : « {_lu(index)} »")
        del cas[i]
        if i == etat["actif"]:
            etat["actif"] = max(0, etat["actif"] - 1)          # comme l'écran Streamlit : le cas d'avant
        elif i < etat["actif"]:
            etat["actif"] -= 1
        etat["actif"] = min(etat["actif"], len(cas) - 1)


# ------------------------------------------------------------------ le tableau des cordons libres (C8)
def lignes_c8(params: Dict) -> List[Dict]:
    """Les lignes du tableau des cordons libres, telles que l'écran Streamlit les pose (``_elements_libres``)."""
    lignes = []
    for el in CF.elements_c8(params):
        tr = el.get("troncons") or {}
        lignes.append({"type": el["type"], "nom": el["nom"], "x1": el.get("x1"), "y1": el.get("y1"), "x2": el.get("x2"), "y2": el.get("y2"),
                       "xc": el.get("xc"), "yc": el.get("yc"), "r": el.get("r"), "ang1": el.get("ang1"), "ang2": el.get("ang2"),
                       "a": el.get("a", 5.0), "cote": int(el.get("cote", 1)), "n": int(tr.get("n", 0) or 0), "l": float(tr.get("l", 60.0) or 60.0)})
    return lignes


def element_depuis_ligne(row: Dict) -> Dict:
    """Une ligne du tableau → un élément, comme ``elements_depuis_lignes`` de l'écran Streamlit : une cellule vide
    (None) prend le défaut du type ; côté ±1, sinon +1 ; retours d'angle « non »."""
    def vide(v):
        return v is None or v != v
    typ = row.get("type") if row.get("type") in ("segment", "arc") else "segment"
    base = dict(CF.ELEMENT_ARC if typ == "arc" else CF.ELEMENT_SEGMENT)
    el = {"type": typ, "nom": (row.get("nom") if isinstance(row.get("nom"), str) else "") or ""}
    for k in COORDS_SEGMENT + COORDS_ARC + ("a",):
        v = row.get(k)
        el[k] = float(v) if not vide(v) else float(base.get(k, 0.0))
    el["cote"] = int(row.get("cote")) if row.get("cote") in (1, -1, 1.0, -1.0) else 1
    el["retours"] = False
    n, lt = row.get("n"), row.get("l")
    el["troncons"] = {"n": int(n) if not vide(n) else 0, "l": float(lt) if not vide(lt) else 60.0}
    return el


def garder_v2(source: Dict, el: Dict) -> Dict:
    """L'élément relu (``element_depuis_ligne``, les colonnes du tableau Streamlit) complété par les clés de la version 2
    de la note que l'élément d'origine porte (``libres.CLES_V2`` : actif, passe, pièce, face, paire, longueur développée,
    balayage, type de soudure, t, id, retours) — avant le 04/12/2026, la relecture les jetait."""
    for k in LB.CLES_V2:
        if k in source:
            el[k] = copy.deepcopy(source[k])
    return el


def _normaliser_c8(cas: Dict) -> None:
    """Le tableau relu comme l'écran Streamlit le relit à chaque affichage (C8 seulement), les clés v2 gardées."""
    if cas.get("config") != "C8":
        return
    p = cas["params"]
    p["elements"] = [garder_v2(src, element_depuis_ligne(r)) for src, r in zip(CF.elements_c8(p), lignes_c8(p))]
    p.pop("cordons", None)
    PS.completer(p)                                    # (une note d'avant : sa réponse au recouvrement, l'épaisseur de ses pièces)
    pr = p.get("prereglage") or {}
    dims = pr.get("dims") or {}
    doubles = [ar for ar in dims.get("arcs") or [] if isinstance(ar, dict) and ar.get("longueur") is not None and ar.get("balayage") is not None]
    # (une note d'avant : l'âme d'un contour de profilé n'y porte pas son épaisseur, ``prereglages._profil``)
    sans_ame = pr.get("nom") == "profil" and dims.get("profil") != "plat" and not any(el.get("t_propre") for el in p["elements"])
    if doubles or sans_ame:                            # (SOUD-15 : un arc dit deux fois — sa longueur, celle que la phrase écrit)
        for ar in doubles:
            ar.pop("balayage")
        try:
            _regenerer(cas)
        except (ValueError, KeyError):
            pass


def _question_recouvrement(avant: Dict, cas: Dict) -> None:
    """« Pas de recouvrement » (§4.11) répond pour les cordons longs que l'on voyait : un geste qui en AJOUTE ou en ALLONGE un
    efface la réponse, et la question se repose (SOUD-20). « Recouvrement » reste : βLw se relit à chaque calcul."""
    p0, p = avant.get("params") or {}, cas.get("params") or {}
    if cas.get("config") != "C8" or p.get("recouvrement") is not False or p0.get("recouvrement") is not False:
        return
    (t0, l0), (t1, l1) = LB.soude(p0), LB.soude(p)
    if t1 > t0 + 1e-9 and l1 != l0:
        p["recouvrement"] = None


# ------------------------------------------------------------------ la saisie
def _nombre(valeur, mini=None, entier=False, unite="", maxi=None) -> float:
    x = C.lire_nombre(valeur)
    if x is None or not math.isfinite(x):          # un NaN brut du JSON est illisible, comme « NaN » en texte (SDR-19)
        raise _Refus(f"Nombre illisible : « {valeur} »")
    if abs(x) > BORNE:
        raise _Refus(f"Hors de portée : « {valeur} » (au plus {C.fr(BORNE, 0)} en valeur absolue)")
    if entier and abs(x - round(x)) > 1e-9:
        raise _Refus(f"Nombre entier attendu : « {valeur} »")
    if mini is not None and x < mini - 1e-12:
        raise _Refus(f"Au moins {C.nb(mini)}{(' ' + unite) if unite else ''} : « {valeur} » est refusé")
    if maxi is not None and x > maxi + 1e-12:
        raise _Refus(f"Au plus {C.nb(maxi)}{(' ' + unite) if unite else ''} : « {valeur} » est refusé")
    return int(round(x)) if entier else float(x)


class _Refus(Exception):
    """Une saisie refusée : le message part à l'écran, la note reste intacte."""


def modifier(etat: Dict, chemin: Sequence, valeur) -> Optional[str]:
    """Écrit une saisie dans le cas ouvert, avec les effets de l'écran Streamlit. ``chemin`` : les clés de l'état
    (« params », « a »), un indice pour un élément libre ; « + » ajoute un élément libre, « <i>/- » le retire.
    Rend un message si la saisie est refusée (la note reste alors intacte), None sinon."""
    chemin = [int(c) if isinstance(c, str) and re.fullmatch(r"-?\d+", c) else c for c in chemin]
    avant = copy.deepcopy(etat)
    try:
        info = _ecrire(etat, chemin, valeur)
        if chemin and chemin[0] in NOUVEAUX_CHEMINS:
            # (07/12/2026) l'état rendu par une saisie de l'écran « phrase » est déjà RELU (le tableau des cordons libres,
            # comme ``normaliser``) : sa relecture suivante ne le change plus. Avant, une tuile posée rendait des éléments
            # sans les colonnes d'arc que la relecture ajoute — réécrire un champ tel qu'il est affiché changeait la note
            # (tests/test_api_web_modules.py, le contrôle commun des établis)
            _normaliser_c8(_cas(etat))
        if chemin and chemin[0] != "import":
            _question_recouvrement(_cas(avant), _cas(etat))
    except _Refus as e:
        etat.clear()
        etat.update(avant)
        return str(e)
    except (ValueError, KeyError, IndexError, TypeError) as e:
        etat.clear()
        etat.update(avant)
        return f"Saisie refusée : {e}"
    return info if isinstance(info, C.Info) else None


def _ecrire(etat: Dict, chemin: List, valeur):
    if not chemin:
        raise _Refus("Saisie sans destination")
    tete = chemin[0]
    if tete in NOUVEAUX_CHEMINS:                 # l'écran « phrase » (04/12/2026)
        return _ecrire_phrase(etat, [str(c) for c in chemin], valeur)
    if tete == "identification":
        if len(chemin) != 2 or chemin[1] not in ("projet", "partie", "indice"):
            raise _Refus("Champ d'identification inconnu")
        etat.setdefault("identification", {"projet": "", "partie": "", "indice": "0"})[chemin[1]] = str(valeur or "")
        return
    if tete == "import":
        _importer(etat, valeur)
        return
    cas = _cas(etat)
    neuf = SP.sorte(cas) == "neuf"
    if neuf and tete in ("efforts", "params"):
        raise _Refus("Choisir d'abord où sont les cordons")
    if chemin == ["nom"]:
        cas["nom"] = str(valeur or "")
    elif chemin == ["config"]:
        v = str(valeur)
        if v not in CF.CONFIGS:
            raise _Refus(f"Configuration inconnue : « {v} »")
        if v != cas["config"] or neuf:
            ecran = cas.get("ecran")                   # (lu AVANT : ``changer_config`` pose les paramètres et la charge d'exemple du gabarit)
            ET.changer_config(cas, v)
            if ecran is not None:
                # (24/12/2026, CROI-07) sans cas par défaut : un gabarit attend SA charge, comme une tuile. Avant, il gardait la charge
                # d'exemple du moteur : « Conforme » au clic suivant sous une charge que personne n'avait saisie — ou à la place de
                # celle qui l'était (V_y −250 kN, « Non conforme » 113 %, puis C2 : « Conforme » 49,6 %). Un cas d'origine (sans
                # ``ecran``, la parité avec l'écran Streamlit) la garde
                cas["efforts"] = {k: 0.0 for k in cas["efforts"]}
                cas["ecran"] = {"charge_absente": True, "vue": copy.deepcopy(ecran.get("vue") or {})}
            _normaliser_c8(cas)
    elif tete == "methode" and len(chemin) == 2:
        _methode(cas, chemin[1], valeur)
    elif tete == "efforts" and len(chemin) == 2:
        cles = [c[0] for c in CF.EFFORTS[cas["config"]]]
        if cas["config"] == "C8" and cas["params"].get("repere") == "chantier":
            cles = list(EFFORTS_CHANTIER)          # (un montant posé : les efforts dans les axes du chantier)
        if chemin[1] not in cles:
            raise _Refus(f"Effort inconnu pour {cas['config']} : {chemin[1]}")
        # (l'écran « phrase ») un champ vidé vaut 0 ; la charge est posée dès qu'une composante est saisie. (07/12/2026) Un
        # champ VIDE d'une charge pas encore posée la laisse absente : il n'a rien saisi (réécrire un champ tel qu'il est
        # affiché ne change rien — le contrôle commun des établis, tests/test_api_web_modules.py)
        if valeur in (None, "") and cas.get("ecran") is not None and cas["ecran"].get("charge_absente"):
            return
        cas["efforts"][chemin[1]] = 0.0 if valeur in (None, "") and cas.get("ecran") is not None else _nombre(valeur)
        if cas.get("ecran") is not None:
            cas["ecran"]["charge_absente"] = False
    elif tete == "params" and len(chemin) >= 2:
        _params(cas, chemin[1:], valeur)
    else:
        raise _Refus(f"Champ inconnu : {'/'.join(str(c) for c in chemin)}")


def _methode(cas: Dict, k: str, valeur) -> None:
    m = cas["methode"]
    if k == "mode":
        if valeur not in MODES:
            raise _Refus(f"Méthode inconnue : « {valeur} »")
        m["mode"] = valeur
    elif k == "ec":
        if valeur not in CRITERES:
            raise _Refus(f"Critère inconnu : « {valeur} »")
        m["ec"] = valeur
    elif k == "g":
        x = _nombre(valeur)
        if x not in G_OPTIONS:
            raise _Refus("g vaut 9,81 ou 10 N/kg")
        m["g"] = float(x)
    elif k in ("gamma_M2", "k", "gamma_F"):
        m[k] = _nombre(valeur, MINIMUMS[("methode", k)])
    elif k == "k_eurocode":                      # le bouton « Prendre la valeur Eurocode »
        ac, pourquoi = acier_du_cas(cas)
        if ac is None:
            raise _Refus(f"Acier de référence impossible : {pourquoi}")
        kq = K.k_equivalent_eurocode(ac["fu"], ac["bw"], m["gamma_M2"], m["gamma_F"], m["g"])
        m["k"] = round(kq["k_kg_mm_cm"], 1)
    elif k == "k_bureau":                        # le bouton « Revenir à 100 »
        m["k"] = K.K_BUREAU
    elif k == "plafond_compression":
        # (07/12/2026) la case « plafond σ⊥ aussi en compression (convention interne) » du mot méthode : elle était rendue,
        # mais sa saisie refusée — une case morte (trouvée par le contrôle commun des établis, tests/test_api_web_modules.py)
        on = C.lire_bool(valeur)
        if on is None:
            raise _Refus("Plafond σ⊥ en compression : oui ou non")
        m["plafond_compression"] = bool(on)
    else:
        raise _Refus(f"Champ de méthode inconnu : {k}")


def _profils(groupe: str) -> List[str]:
    """Les profilés d'un groupe du catalogue, dans l'ordre du catalogue (la liste de l'écran Streamlit)."""
    return [n for n, r in CAT.par_nom().items() if FA.FAMILLES.get(r["famille"], {}).get("groupe") == groupe]


def _familles(groupe: str) -> List[str]:
    pres = {r["famille"] for r in CAT.par_nom().values()}
    return [f for f, d in FA.FAMILLES.items() if d.get("groupe") == groupe and f in pres]


def _taille(rec: Dict) -> float:
    return float(rec.get("d") or max(rec.get("h") or 0.0, rec.get("b") or 0.0))


def _voisin(famille: str, ref: Optional[Dict]) -> str:
    """Dans une autre famille, le profilé de taille la plus proche (de masse la plus proche à taille égale)."""
    cands = [r for r in CAT.par_nom().values() if r["famille"] == famille]
    if not cands:
        raise _Refus(f"Famille inconnue : « {famille} »")
    if ref is None:
        ref = CAT.par_nom()[CF.POTEAU_DEFAUT]
    return min(cands, key=lambda r: (abs(_taille(r) - _taille(ref)), abs(r["masse"] - ref["masse"])))["nom"]


def _params(cas: Dict, ch: List, valeur) -> None:
    p = cas["params"]
    cfg = cas["config"]
    k = ch[0]
    if k in TRONCONS[cfg] and len(ch) == 2:
        tr = p.setdefault(k, dict(CF.CONTINU))
        if ch[1] == "on":                        # la case de l'écran Streamlit (_troncons)
            tr["n"] = max(1, int(tr.get("n") or 0)) if bool(valeur) else 0
        elif ch[1] in ("n", "l"):
            tr[ch[1]] = _nombre(valeur, MINIMUMS[("troncons", ch[1])], entier=ch[1] == "n", unite="mm" if ch[1] == "l" else "",
                                maxi=N_TRONCONS_MAX if ch[1] == "n" else None)
        else:
            raise _Refus(f"Champ de tronçons inconnu : {ch[1]}")
        return
    if k == "cotes" and cfg == "C4" and len(ch) == 2:
        if ch[1] not in COTES_C4:
            raise _Refus(f"Côté inconnu : {ch[1]}")
        cur = [c for c in p.get("cotes", []) if c in COTES_C4]
        if bool(valeur) and ch[1] not in cur:
            cur.append(ch[1])
        elif not bool(valeur) and ch[1] in cur:
            cur.remove(ch[1])
        p["cotes"] = cur
        return
    if k == "elements" and cfg == "C8":
        _elements(p, ch[1:], valeur)
        return
    if len(ch) != 1:
        raise _Refus(f"Champ inconnu : {'/'.join(str(c) for c in ch)}")
    if cfg == "C8" and k in ("tA", "tB") and cas.get("ecran") is not None:
        # (l'écran « phrase ») les épaisseurs des pièces : la borne de bonne pratique de la gorge, f_y d'une pleine pénétration
        PS.changer_epaisseur(p, k, None if valeur in (None, "") else _nombre(valeur, 1.0, unite="mm"))
    elif k in NUMERIQUES[cfg]:
        p[k] = _nombre(valeur, MINIMUMS.get(("params", k)), unite="mm")
    elif k in BOOLEENS[cfg]:
        p[k] = bool(valeur)
    elif k in ("nuance_A", "nuance_B"):
        if valeur not in ET.nuances():
            raise _Refus(f"Nuance inconnue : « {valeur} »")
        p[k] = valeur
    elif k in ("jonction", "jonction_semelles", "jonction_ame") and k in CF.PARAMS_DEFAUT[cfg]:
        if valeur not in CF.JONCTIONS:
            raise _Refus(f"Jonction inconnue : « {valeur} »")
        p[k] = valeur
    elif k == "frontaux" and cfg == "C1":
        x = _nombre(valeur, entier=True)
        if x not in FRONTAUX:
            raise _Refus("Cordons frontaux : 0, 1 ou 2")
        p[k] = x
    elif k == "semelles" and cfg == "C5":
        if valeur not in SEMELLES:
            raise _Refus(f"Semelles : « {valeur} » inconnu")
        p[k] = valeur
    elif k == "penetration" and cfg == "C7":
        if valeur not in PENETRATIONS:
            raise _Refus(f"Pénétration : « {valeur} » inconnue")
        p[k] = valeur
    elif k == "poteau" and cfg in ("C3", "C4"):
        if valeur != "plat" and valeur not in _profils("I/H"):
            raise _Refus(f"Poteau inconnu au catalogue : « {valeur} »")
        p[k] = valeur
    elif k == "poteau_famille" and cfg in ("C3", "C4"):    # le premier menu du support : plat, ou une famille I/H
        cur = p.get("poteau") or "plat"
        rec = CAT.par_nom().get(cur)
        if valeur == "plat":
            p["poteau"] = "plat"
        elif valeur not in _familles("I/H"):
            raise _Refus(f"Famille inconnue : « {valeur} »")
        elif rec is None or rec["famille"] != valeur:
            p["poteau"] = _voisin(valeur, rec)
    elif k == "profil" and cfg in GROUPES_PROFIL:
        if valeur not in _profils(GROUPES_PROFIL[cfg]):
            raise _Refus(f"Profilé inconnu au catalogue : « {valeur} »")
        p[k] = valeur
    elif k == "profil_famille" and cfg in GROUPES_PROFIL:
        rec = CAT.par_nom().get(p.get("profil") or "")
        if valeur not in _familles(GROUPES_PROFIL[cfg]):
            raise _Refus(f"Famille inconnue : « {valeur} »")
        if rec is None or rec["famille"] != valeur:
            p["profil"] = _voisin(valeur, rec)
    else:
        raise _Refus(f"Champ inconnu pour {cfg} : {k}")


def _elements(p: Dict, ch: List, valeur) -> None:
    """Les cordons libres : une ligne du tableau de l'écran Streamlit à la fois ; les clés de la version 2 de chaque ligne
    (``libres.CLES_V2``) la suivent, et se saisissent aussi (actif, passe, pièce, face, paire, type de soudure, t)."""
    lignes = lignes_c8(p)
    extras = [{k: copy.deepcopy(el[k]) for k in LB.CLES_V2 if k in el} for el in CF.elements_c8(p)]
    if ch == ["+"]:
        lignes.append({"type": valeur if valeur in ("segment", "arc") else "segment"})   # une ligne neuve, cellules vides
        extras.append({})
    elif len(ch) == 2 and ch[1] == "dupliquer":
        if not isinstance(ch[0], int) or not 0 <= ch[0] < len(lignes):
            raise _Refus("Cordon inconnu")
        copie = copy.deepcopy(lignes[ch[0]])
        noms = {r.get("nom") for r in lignes}
        base, n = str(copie.get("nom") or "cordon"), 2
        while f"{base} ({n})" in noms:
            n += 1
        copie["nom"] = f"{base} ({n})"
        lignes.insert(ch[0] + 1, copie)
        ex = {k: copy.deepcopy(v) for k, v in extras[ch[0]].items() if k not in ("id", "paire")}
        extras.insert(ch[0] + 1, ex)
    elif len(ch) == 2 and ch[1] == "-":
        if len(lignes) <= 1:
            raise _Refus("Il faut au moins un cordon")
        if not isinstance(ch[0], int) or not 0 <= ch[0] < len(lignes):      # « -1 » retirerait le dernier en silence
            raise _Refus("Cordon inconnu")
        del lignes[ch[0]]
        del extras[ch[0]]
    elif len(ch) >= 2 and isinstance(ch[0], int):
        if not 0 <= ch[0] < len(lignes):
            raise _Refus("Cordon inconnu")
        row = lignes[ch[0]]
        k = ch[1] if len(ch) == 2 else "/".join(ch[1:])
        ex = extras[ch[0]]
        if k == "type":
            if valeur not in ("segment", "arc"):
                raise _Refus(f"Type inconnu : « {valeur} »")
            if valeur != row["type"]:
                for c in ("longueur", "balayage", "portion", "arete", "frontal"):
                    ex.pop(c, None)
                row["type"] = valeur
                # amélioration du site : le nouveau type prend ses valeurs par défaut quand celles de la ligne le rendraient
                # dégénéré (un segment devenu arc a r = 0 dans l'écran Streamlit, qui le refuse ensuite)
                if valeur == "arc" and not (row.get("r") or 0) > 0:
                    row.update({c: CF.ELEMENT_ARC[c] for c in COORDS_ARC})
                if valeur == "segment" and (row.get("x1"), row.get("y1")) == (row.get("x2"), row.get("y2")):
                    row.update({c: CF.ELEMENT_SEGMENT[c] for c in COORDS_SEGMENT})
        elif k == "nom":
            nom = str(valeur or "").strip()
            if nom and any(r["nom"] == nom for i, r in enumerate(lignes) if i != ch[0]):
                raise _Refus(f"Un autre cordon s'appelle déjà « {nom} » : leurs résultats se mêleraient")
            row["nom"] = nom
        elif k == "cote":
            x = _nombre(valeur, entier=True)
            if x not in (1, -1):
                raise _Refus("Côté : +1 ou −1")
            row["cote"] = x
        elif k == "a":
            if LB.soudure_de(dict(row, **ex)) in LB.ENTIERES:
                raise _Refus(SANS_GORGE)
            row["a"] = _nombre(valeur, MINIMUMS[("element", "a")], unite="mm")
        elif k in ("troncons/n", "troncons/l"):
            c = k.split("/")[1]
            row[c] = _nombre(valeur, MINIMUMS[("element", c)], entier=c == "n", unite="mm" if c == "l" else "",
                             maxi=N_TRONCONS_MAX if c == "n" else None)
        elif k in COORDS_SEGMENT + COORDS_ARC:
            row[k] = _nombre(valeur)
            ex.pop("portion", None)                         # (une coordonnée saisie : ce n'est plus la partie soudée d'une
            ex.pop("arete", None)                           #  arête de préréglage, l'arête d'avant ne se dessine plus)
            ex.pop("frontal", None)                         # (ni le cordon frontal du recouvrement C1 dont il venait, §4.11)
            if k in ("ang1", "ang2"):                       # des angles saisis : ils décident du balayage
                ex.pop("longueur", None)
                ex.pop("balayage", None)
        elif k in ("actif", "retours"):
            ex[k] = bool(valeur)
        elif k in LB.TEXTES_V2:
            v = str(valeur or "").strip()[:80]
            if v:
                ex[k] = v
            else:
                ex.pop(k, None)
        elif k == "soudure":
            if valeur not in LB.SOUDURES:
                raise _Refus(f"Type de soudure inconnu : « {valeur} »")
            ex[k] = valeur
            ex.pop("p", None)                               # (la pénétration du gabarit dont il venait n'est plus la sienne)
        elif k == "t":
            # l'épaisseur de SA pièce (l'âme d'un C5 n'a pas celle de sa semelle) : au plus t_B — la plus mince des deux pièces
            # d'un bout à bout ; une pleine pénétration n'a pas d'autre gorge (24/12/2026, SOUD-06)
            ex.pop(k, None)
            t = LB.epaisseur_soudee(dict(row, **ex), p)
            x = _nombre(valeur, 1.0, unite="mm", maxi=t)
            ex.update(t=x, t_propre=x != t)
            if LB.soudure_de(dict(row, **ex)) in LB.ENTIERES:
                row["a"] = x
        elif k in ("longueur", "balayage"):
            if valeur in (None, ""):
                ex.pop(k, None)
            else:
                ex[k] = _nombre(valeur, unite="mm" if k != "balayage" else "")
        else:
            raise _Refus(f"Champ de cordon inconnu : {k}")
    else:
        raise _Refus("Saisie de cordon illisible")
    p["elements"] = [dict(element_depuis_ligne(r), **ex) for r, ex in zip(lignes, extras)]
    p.pop("cordons", None)
    # les noms complétés, comme au rendu suivant (les clés v2 gardées)
    p["elements"] = [garder_v2(src, element_depuis_ligne(r)) for src, r in zip(CF.elements_c8(p), lignes_c8(p))]


SANS_GORGE = "Pleine pénétration : sans gorge, la pièce gouverne (son épaisseur t)"


def _a_gorge(p: Dict) -> List[Dict]:
    """Les cordons libres qui ont une gorge ou une pénétration : une PLEINE pénétration n'en a pas, elle vaut la pièce."""
    return [el for el in p.get("elements") or [] if LB.soudure_de(el) not in LB.ENTIERES]


def _importer(etat: Dict, valeur) -> None:
    """Le bouton « Ouvrir » de l'écran Streamlit : un fichier JSON du module (tous ses cas) remplace la note."""
    if not isinstance(valeur, dict) or not isinstance(valeur.get("texte"), str):
        raise _Refus("Fichier illisible")
    try:
        neuf = normaliser(ET.depuis_json(valeur["texte"].lstrip("﻿")))
    except (ValueError, TypeError, KeyError) as e:
        raise _Refus(f"Fichier invalide : {e}") from None
    etat.clear()
    etat.update(neuf)


# ------------------------------------------------------------------ nombres et symboles
def _fr(x: Optional[float], nd: int = 1) -> str:
    """Un résultat à la française (C.fr) avec le signe moins typographique « − », celui des substitutions du moteur
    (« −105,8 » dans la même fenêtre que « (−157,9)² ») ; le trait d'union « - » ne s'y lit pas comme un signe."""
    return C.fr(x, nd).replace("-", "−")


def _relu(x: Optional[float], nd: int = 1) -> str:
    """Une valeur RELUE d'une saisie (une longueur, une gorge, un effort) : telle que saisie (``C.saisie``, au moins ``nd``
    décimales) quand elle tombe sur le millième — la saisie, ou ce qui s'en déduit exactement (« 80,125 kN », « 100,5 mm ») ;
    à ``nd`` décimales sinon, un résultat (un effort tourné dans le repère du joint, la longueur d'un arc). La règle du
    moteur (``affichage.est_saisie``) ; le signe « − » comme ``_fr`` (lot DH, étape 3, P7 : 80,125 s'écrivait « 80,13 »)."""
    if x is None or not AFF.est_saisie(x):
        return _fr(x, nd)
    return C.saisie(x, nd, 3).replace("-", "−")


_INDICE_TEXTE = re.compile(r"(?<![A-Za-zÀ-ÿ])([A-Za-zσητγαμβ])_([A-Za-z0-9]+(?:,[A-Za-z0-9]+)*)")


def _texte_indices(texte: str) -> str:
    """Un message du moteur en HTML : échappé, puis ses symboles écrits avec leur indice (« M_x » → M<sub>x</sub>,
    « f_vw,d » → f<sub>vw,d</sub>). Un symbole d'une lettre seulement : un nom saisi (« plat_A ») reste tel quel."""
    return _INDICE_TEXTE.sub(r"\1<sub>\2</sub>", C.esc(texte))


def _fr_moteur(x: float, nd: int) -> str:
    """Un nombre qui côtoie une formule du moteur (tableau et verdict de la fenêtre de calcul) arrondi COMME le moteur
    l'imprime (``acier.formats.F`` : demi vers l'extérieur sur la valeur exacte) : F_adm = 98,1 × 5 = 490,5 N/mm s'écrit
    « 491 » dans la formule ; C.fr (arrondi au pair de Python) l'écrirait « 490 » dans le tableau voisin. Un nombre non fini
    (NaN, ∞) s'écrit « — » (audit du 28/11/2026, SDR-02 : avant, ``int("—")`` arrêtait l'écran)."""
    if x is None or not math.isfinite(x):
        return "—"
    s = AF.F(x, nd)
    ent, _, dec = s.partition(",")
    signe = "−" if ent.startswith("-") else ""
    ent = f"{int(ent.lstrip('-')):,}".replace(",", " ")
    return signe + ent + ("," + dec if dec else "")


_TEXTE_SVG = re.compile(r"(<text\b[^>]*>)([^<]*)(</text>)")
_TAILLE_SVG = re.compile(r'font-size="([\d.]+)"')
_INDICE_SVG = re.compile(r"(?<![A-Za-zÀ-ÿ])([A-Za-zσητγαμβ])_([A-Za-z0-9]+(?:,[A-Za-z0-9]+)*)")


def indices_svg(svg: str) -> str:
    """Les symboles des dessins du moteur écrits avec leur indice : « h_p = 200 » → h<tspan>p</tspan> = 200, comme
    les dessins de la poutre (M<sub>inf</sub>) — le moteur, partagé avec l'écran Streamlit et la note, écrit « h_p ».
    Seuls les TEXTES des dessins changent (un symbole d'une lettre suivi de « _ ») : ni un trait, ni une cote, ni un
    nombre ; un nom saisi (« plat_A ») n'est pas touché. Le décalage est en unités du dessin (la taille du texte)."""
    def texte(m):
        corps = m.group(2)
        if "_" not in corps:
            return m.group(0)
        t = _TAILLE_SVG.search(m.group(1))
        fs = float(t.group(1)) if t else 11.0
        dy, petit = round(0.3 * fs, 2), round(0.72 * fs, 2)
        morceaux, pos, decale = [], 0, False
        for mi in _INDICE_SVG.finditer(corps):
            avant = corps[pos:mi.start()] + mi.group(1)
            morceaux.append(f'<tspan dy="{-dy}">{avant}</tspan>' if decale else avant)
            morceaux.append(f'<tspan dy="{dy}" font-size="{petit}">{mi.group(2)}</tspan>')
            decale, pos = True, mi.end()
        reste = corps[pos:]
        if decale and reste:
            morceaux.append(f'<tspan dy="{-dy}">{reste}</tspan>')
        else:
            morceaux.append(reste)
        return m.group(1) + "".join(morceaux) + m.group(3)
    return _TEXTE_SVG.sub(texte, svg)


_SYMBOLES_COLLES = ((re.compile(r"(?<![A-Za-zÀ-ÿ])f([uy])(?![A-Za-zÀ-ÿ])"), r"f_\1"), (re.compile(r"βw"), "β_w"),
                    (re.compile(r"γM([02])"), r"γ_M\1"))


def _encart(svg: str) -> str:
    """L'encart de la gorge (dessin.encart_gorge) : son critère s'écrit « σ_c ≤ fu/(βw·γM2) » ; les symboles collés y
    prennent leur indice comme dans la fenêtre de calcul (f<sub>u</sub>, β<sub>w</sub>, γ<sub>M2</sub>)."""
    def texte(m):
        corps = m.group(2)
        for motif, rempl in _SYMBOLES_COLLES:
            corps = motif.sub(rempl, corps)
        return m.group(1) + corps + m.group(3)
    return indices_svg(_TEXTE_SVG.sub(texte, svg))


def _sym(s: str) -> str:
    """Un symbole du moteur écrit comme dans la note (C.symb_math), β_w et lim_⊥ compris."""
    return C.symb_math(s).replace("β_w", "β<sub>w</sub>").replace("_⊥", "<sub>⊥</sub>")


def _fx(lignes: List[Dict]) -> str:
    """Les lignes « symbole = formule = valeurs = résultat » (C.lignes_fx), les indices grecs du moteur compris."""
    return C.lignes_fx(lignes).replace("β_w", "β<sub>w</sub>").replace("_⊥", "<sub>⊥</sub>")


def _ligne_fx(s) -> Dict:
    # (les termes d'un « max(η_c, η⊥) » restent des fractions, comme l'écran Streamlit : la parité des nombres avec lui —
    # tests/test_api_web_soudures.py, section B — l'exige ; la note PDF les écrit en pourcentage, formules.ecrire)
    parts, r = KF.morceaux(s)
    if s.nom.startswith("η") and s.nd == -1:
        return {"parts": parts, "res": taux_texte(s.res), "niveau": C.niveau(s.res)}
    return {"parts": parts, "res": r, "niveau": ""}


def _maj(s: str) -> str:
    return s[:1].upper() + s[1:]


def _pct(t: Optional[float]) -> str:
    """LE taux écrit (``affichage.taux_texte`` : une décimale, deux si l'arrondi cachait le franchissement de 100 %) — la
    règle unique du module, celle du ◉ et de la note ; avant, l'entier maintenu dans sa bande de couleur (``C.pct``)."""
    return taux_texte(t, nbsp=True)


_TEXTE_PUCE = re.compile(r'(<span class="chip[^"]*"[^>]*>(?:<small>η</small>)?)[^<]*(</span>)')
_TEXTE_PCT = re.compile(r'(<span class="pct [^"]*"[^>]*>)[^<]*(</span>)')


def _puce(t: Optional[float], niv: str, xl: bool = False) -> str:
    """La pastille d'un taux (``C.chip``, le composant partagé) avec le taux écrit par la règle du module (``_pct``) :
    le composant garde sa forme et sa couleur, seul son texte change."""
    return _TEXTE_PUCE.sub(lambda m: m.group(1) + C.esc(_pct(t)) + m.group(2), C.chip(C.pct(t), niv, xl), count=1)


def _ligne(nom: str, comparaison: str, t: Optional[float], niv: str, **kw) -> str:
    """Une ligne de résultat (``C.ligne_verif``, le composant partagé : sa jauge, sa couleur) dont le taux est écrit par
    la règle du module (``_pct``)."""
    h = C.ligne_verif(nom, comparaison, C.pct(t), niv, **kw)
    return _TEXTE_PCT.sub(lambda m: m.group(1) + C.esc(_pct(t)) + m.group(2), h, count=1)


# ------------------------------------------------------------------ les lectures de l'écran Streamlit
def acier_du_cas(cas: Dict) -> Tuple[Optional[Dict], str]:
    """L'acier de référence du cas, chaque pièce à SON épaisseur (``etat.acier_cordon`` avec la configuration : f_y et
    f_u selon l'épaisseur, option a de l'ANB) — ou (None, la raison) quand le moteur refuse (épaisseur au-delà des
    tableaux de l'ANB, profilé inconnu) : l'écran le dit au lieu de s'arrêter."""
    try:
        return ET.acier_cordon(cas["params"], cas["config"]), ""
    except ValueError as e:
        return None, str(e)


def texte_aciers(ac: Optional[Dict], pourquoi: str = "") -> str:
    """L'aide de la rubrique Aciers : l'acier de référence du cordon, la valeur RETENUE de f_u et de f_y et d'où elle vient
    (la pièce, sa nuance, son épaisseur, la bande et le tableau de l'ANB : ``etat.texte_fu`` / ``texte_fy``)."""
    if ac is None:
        return f"Acier de référence impossible : {C.esc(pourquoi)}."
    fy = (f"f<sub>y</sub> = {C.nb(ac['fy_min'])} N/mm² (pleine pénétration ; {C.esc(ET.texte_fy(ac))})" if ac["fy_min"] is not None
          else "f<sub>y</sub> : sans objet (épaisseurs non saisies : aucune pleine pénétration)")
    hyp = ET.texte_hypothese(ac)            # une épaisseur non saisie que le calcul suppose (support « plat » de C3, C4)
    return (f"Acier de référence <b>{C.esc(ac['nuance_ref'])}</b> (la pièce la plus faible) : f<sub>u</sub> = {C.nb(ac['fu'])} N/mm² "
            f"({C.esc(ET.texte_fu(ac))}), β<sub>w</sub> = {C.nb(ac['bw'])} ; {fy}. NBN EN 1993-1-1 ANB, 3.2.1(1) : f<sub>y</sub> et f<sub>u</sub> "
            f"selon l'épaisseur de chaque pièce." + (f" Hypothèse — {C.esc(hyp)}." if hyp else ""))


def phrase_methode(cas: Dict) -> str:
    """La ligne sous le switch de méthode (``_switch`` de l'écran Streamlit) : ce que la position choisie change."""
    m = cas["methode"]
    ac, _ = acier_du_cas(cas)
    if m["mode"] == K.ELS and ac is None:
        return (f"<b>Efforts de service</b>, sans coefficient : résultante par mm de cordon ≤ k·a avec <b>k = {C.nb(m['k'], 3)} kg/(mm·cm)</b> "
                f"= {C.fr(K.tau_adm_bureau(m['k'], m['g']), 1)} N/mm² sur la gorge.")
    if m["mode"] == K.ELS:
        kq = K.k_equivalent_eurocode(ac["fu"], ac["bw"], m["gamma_M2"], m["gamma_F"], m["g"])
        return (f"<b>Efforts de service</b>, sans coefficient : résultante par mm de cordon ≤ k·a avec <b>k = {C.nb(m['k'], 3)} kg/(mm·cm)</b> "
                f"= {C.fr(K.tau_adm_bureau(m['k'], m['g']), 1)} N/mm² sur la gorge — l'Eurocode donnerait f<sub>vw,d</sub>/γ<sub>F</sub> = "
                f"{C.fr(kq['tau_N_mm2'], 1)} N/mm² ({C.fr(kq['k_kg_mm_cm'], 0)} kg/(mm·cm)) pour le {C.esc(ac['nuance_ref'])} (section Méthode).")
    return (f"<b>Efforts de calcul (ELU)</b> : EN 1993-1-8 §4.5.3, méthode {CRITERES[m['ec']].split(' (')[0]}, f<sub>u</sub> et β<sub>w</sub> "
            f"de l'acier de référence, γ<sub>M2</sub> = {C.nb(m['gamma_M2'])}. Le taux selon la méthode ELS du bureau est donné à côté, "
            f"avec les mêmes efforts, à titre indicatif.")


def texte_pleine(cas: Dict, t: Optional[float]) -> str:
    """Le texte de la jonction à pleine pénétration (``_jonction`` de l'écran Streamlit) : la soudure vaut la pièce, et
    la gorge de deux cordons d'angle qui donnerait la même résistance en traction (``criteres.gorge_pleine_resistance``)."""
    if not t:
        return "La soudure vaut la pièce : sa section est vérifiée au métal de base, f<sub>y</sub>/γ<sub>M0</sub> (§4.7.1)."
    ac, _ = acier_du_cas(cas)
    if ac is None or ac["fy_min"] is None:
        return f"La soudure vaut la pièce (t = {C.nb(t)} mm) : sa section t × l est vérifiée au métal de base, f<sub>y</sub>/γ<sub>M0</sub> (§4.7.1)."
    # la gorge de pleine résistance : la f_y de LA paroi rapportée à SON épaisseur (etat.gorge_pleine), pas la plus faible
    gp = ET.gorge_pleine(ac, float(t), float(cas["methode"].get("gamma_M2", K.GAMMA_M2)))
    fy_gorge = (f" (f<sub>y</sub> = {C.nb(gp['fy'])} N/mm² de la paroi rapportée, {C.esc(gp['nuance'])} de {C.nb(t)} mm : "
                f"{C.esc(ET._bande(gp['domaine_fy']))}, {C.esc(gp['domaine_fy'].split(' (')[0])})" if gp["fy"] != ac["fy_min"] else "")
    return (f"La soudure vaut la pièce (t = {C.nb(t)} mm) : sa section t × l est vérifiée au métal de base, f<sub>y</sub>/γ<sub>M0</sub> (§4.7.1), "
            f"f<sub>y</sub> = {C.nb(ac['fy_min'])} N/mm² ({C.esc(ET.texte_fy(ac))}). "
            f"Pour la même résistance en traction avec deux cordons d'angle{fy_gorge}, il faudrait a ≥ {C.fr(gp['ratio_dir'], 2)}·t = "
            f"<b>{C.fr(gp['directionnelle'], 1)} mm</b> (directionnelle) ou {C.fr(gp['ratio_simp'], 2)}·t = <b>{C.fr(gp['simplifiee'], 1)} mm</b> "
            f"(simplifiée) de chaque côté.")


def epaisseurs_profil(nom: str) -> Tuple[Optional[float], Optional[float]]:
    """(t_f, t_w) d'un profilé du catalogue — t pour un tube —, comme ``_epaisseurs_profil`` de l'écran Streamlit."""
    try:
        rec = CF._profil(nom)
    except ValueError:
        return None, None
    return float(rec.get("tf", 0) or 0) or None, float(rec.get("tw", rec.get("t", 0)) or 0) or None


def comparaison(res: Dict) -> List[Dict]:
    """Les quatre lectures de la même soudure, mêmes efforts (la carte RÉSULTAT de l'écran Streamlit) : clé, libellé,
    taux, choisie. Vide quand tout le groupe est à pleine pénétration (la pièce gouverne, une seule lecture)."""
    comp = res.get("comparaison") or {}
    if not comp or res.get("pleine"):
        return []
    m = res["methode"]
    kq = res.get("k_equivalent") or {}
    lignes = [("directionnelle", "EC3 directionnelle", m.mode == K.EUROCODE and m.ec == K.DIRECTIONNELLE),
              ("simplifiee", "EC3 simplifiée", m.mode == K.EUROCODE and m.ec == K.SIMPLIFIEE),
              ("bureau", f"ELS bureau k = {C.nb(m.k)}", m.mode == K.ELS),
              ("bureau_equiv", f"ELS k Eurocode = {C.fr(kq.get('k_kg_mm_cm', 0), 0)}", False)]
    return [{"cle": c, "libelle": lib, "taux": comp[c], "choisie": sel} for c, lib, sel in lignes if comp.get(c) is not None]


def nature_chaine(c: Dict) -> str:
    """La colonne « longueur efficace » du tableau des cordons de l'écran Streamlit."""
    return ("pleine pénétration : gorge = t, la pièce" if c.get("pleine") else "pénétration partielle" if c["bout_a_bout"] else
            ("pourtour" if c["ferme"] else ("chaîne (l − 2a)" if c["continu"] else ("retours (l entière)" if c["retours"] else "l − 2a"))))


def message_grave(msg: str) -> bool:
    """Un avertissement (en couleur) plutôt qu'une note, comme l'écran Streamlit les trie."""
    return msg.startswith("Refus") or "DÉPASSÉ" in msg or "ne compte pas" in msg or "ne tiennent pas" in msg


# ------------------------------------------------------------------ les efforts saisis dans le repère du plan de joint
_COMPOSANTES = (("Vx", "V_x"), ("Vy", "V_y"), ("N", "N"), ("Mx", "M_x"), ("My", "M_y"), ("Mz", "M_z"))


def correspondance_axes(cfg: str, params: Optional[Dict] = None) -> List[Tuple[str, str, int]]:
    """Chaque effort saisi et la composante du plan de joint que le moteur en fait (``configurations.construire``,
    effort par effort) : (symbole saisi, symbole du plan de joint, signe). Le cadre Efforts nomme les efforts dans le
    repère de la pièce (C5 : V_z le long de l'âme, M_y d'axe fort) ; la vue du plan de joint, les efforts réduits et les
    formules, dans celui du joint (V_y, M_x) — le même effort sous deux noms, que l'écran Streamlit ne relie pas.
    Rien n'est recopié : la correspondance est LUE au moteur, sur les paramètres du cas (``params`` ; à défaut ceux du
    gabarit neuf : un bout à bout C7 soudé d'une seule face n'a pas le repère d'un C7 à deux faces)."""
    out = []
    cles = [c[0] for c in CF.EFFORTS[cfg]]
    for cle, lib, _, _ in CF.EFFORTS[cfg]:
        try:
            e = CF.construire(cfg, copy.deepcopy(params or CF.PARAMS_DEFAUT[cfg]), {k: (1.0 if k == cle else 0.0) for k in cles})["efforts"]
        except (ValueError, KeyError, TypeError):      # pragma: no cover — les défauts du moteur se construisent
            return []
        comp = [(nom, getattr(e, attr)) for attr, nom in _COMPOSANTES if abs(getattr(e, attr)) > 1e-12]
        if len(comp) == 1:
            out.append((lib.split(" (")[0], comp[0][0], 1 if comp[0][1] > 0 else -1))
    return out


def phrase_axes(cfg: str, params: Optional[Dict] = None) -> str:
    """« Dans le plan de joint : V_z saisi devient V_y, … » — seulement les efforts dont le nom ou le signe change."""
    morceaux = [f"{C.symb_math(s)} devient {'−' if signe < 0 else ''}{C.symb_math(j)}" for s, j, signe in correspondance_axes(cfg, params)
                if s != j or signe < 0]
    if not morceaux:
        return ""
    return " Dans le repère du joint, celui des dessins et des formules : " + ", ".join(morceaux) + "."


# ------------------------------------------------------------------ les gorges : quel paramètre nourrit quel cordon
def _param_gorge(cas: Dict, chaine: Dict) -> Optional[Dict]:
    """Le paramètre de saisie qui fixe la gorge d'un cordon (le sélecteur de gorge le change) ; None pour une pleine
    pénétration (la gorge est l'épaisseur de la pièce)."""
    if chaine.get("pleine"):
        return None
    cfg, p = cas["config"], cas["params"]
    nom = chaine["nom"]
    if cfg in ("C1", "C4"):
        return {"role": "gorge-a", "chemin": ["params", "a"], "sym": "a", "valeur": p["a"], "renfort": 0.0}
    if cfg in ("C2", "C3", "C6"):
        jon = p.get("jonction", "angle")
        if jon == "partielle":
            return {"role": "gorge-p", "chemin": ["params", "p"], "sym": "p", "valeur": p["p"], "renfort": float(p.get("renfort") or 0)}
        if jon == "angle":
            return {"role": "gorge-a", "chemin": ["params", "a"], "sym": "a", "valeur": p["a"], "renfort": 0.0}
        return None
    if cfg == "C5":
        sem = nom.startswith("semelle")
        jon = p.get("jonction_semelles" if sem else "jonction_ame", "angle")
        suf = "f" if sem else "w"
        if jon == "partielle":
            return {"role": f"gorge-p_{suf}", "chemin": ["params", f"p_{suf}"], "sym": f"p_{suf}", "valeur": p[f"p_{suf}"],
                    "renfort": float(p.get(f"renfort_{suf}") or 0)}
        if jon == "angle":
            return {"role": f"gorge-a_{suf}", "chemin": ["params", f"a_{suf}"], "sym": f"a_{suf}", "valeur": p[f"a_{suf}"], "renfort": 0.0}
        return None
    if cfg == "C7":
        return {"role": "gorge-p", "chemin": ["params", "p"], "sym": "p", "valeur": p["p"], "renfort": 0.0} if p.get("penetration") == "partielle" else None
    if cfg == "C8":
        for i, el in enumerate(CF.elements_c8(p)):
            if nom == el["nom"] or nom.startswith(el["nom"] + " · tronçon "):
                return {"role": f"gorge-el{i}", "chemin": ["params", "elements", i, "a"], "sym": "a", "valeur": el["a"], "renfort": 0.0}
    return None


def _info_role(cas: Dict, res: Dict, role: str) -> Optional[Dict]:
    """Le paramètre d'un sélecteur de gorge et les cordons qu'il nourrit."""
    out = None
    for ch in res.get("chaines", []):
        info = _param_gorge(cas, ch)
        if info and info["role"] == role:
            out = out or dict(info, chaines=[])
            out["chaines"].append(ch["nom"])
    if out is None and role.startswith("gorge-"):           # le paramètre existe même si ses cordons ne comptent plus
        cle = role[len("gorge-"):]
        if cle.startswith("el") and cas["config"] == "C8":
            i = int(cle[2:])
            el = CF.elements_c8(cas["params"])[i]
            return {"role": role, "chemin": ["params", "elements", i, "a"], "sym": "a", "valeur": el["a"], "renfort": 0.0, "chaines": [], "el": el["nom"]}
        if cle in cas["params"]:
            return {"role": role, "chemin": ["params", cle], "sym": cle, "valeur": cas["params"][cle], "renfort": 0.0, "chaines": []}
    return out


def _ecrire_gorge(cas: Dict, chemin: List, v: float) -> Dict:
    c = copy.deepcopy(cas)
    if chemin[1] == "elements":
        c["params"]["elements"][chemin[2]]["a"] = v                # (l'élément garde son type de soudure, sa passe, sa pièce)
    else:
        c["params"][chemin[1]] = v
    return c


def _taux_de(res: Dict, chaines: Sequence[str], el: Optional[str] = None) -> Optional[float]:
    """Le taux des cordons d'un paramètre (le plus chargé), None si le calcul est impossible."""
    if res["statut"] == ET.REFUS:
        return None
    ts = [c["taux"] for c in res["chaines"] if c["nom"] in chaines or (el and (c["nom"] == el or c["nom"].startswith(el + " · tronçon ")))]
    return max(ts) if ts else res["taux_max"]


def gorge_max(cas: Dict, info: Dict, res: Optional[Dict] = None) -> Optional[float]:
    """La plus grande gorge que le sélecteur PROPOSE pour ce paramètre : 0,7·t_min, t_min la plus mince des pièces que
    ses cordons assemblent (``controles.BORNE_GORGE`` : une borne de bonne pratique, pas une clause de l'EC3) — jamais
    une gorge irréalisable sur les épaisseurs saisies. None : une pénétration (p ≤ t est déjà exigé par le moteur), ou
    une épaisseur inconnue (cordons libres sans t_A ni t_B)."""
    if info["sym"].startswith("p"):
        return None
    res = res if res is not None else ET.verifier(cas)
    profil = None
    if cas["config"] == "C5":
        try:
            profil = CF._profil(cas["params"]["profil"])
        except (ValueError, KeyError):
            profil = None
    chaines = list(info.get("chaines") or []) or [info.get("el") or ""]
    ts = [CT.epaisseur_jointe(cas["config"], cas["params"], res.get("pieces") or {}, ch, profil) for ch in chaines]
    ts = [t for t in ts if t]
    return CT.gorge_max(min(ts)) if ts else None


def candidats_gorge(cas: Dict, info: Dict, jusqu_au_premier: bool = False) -> List[Dict]:
    """Chaque gorge proposée, recalculée par le moteur : taux des cordons qu'elle nourrit, aire des gorges A_w, cordons
    exclus. Jamais au-delà de la borne de bonne pratique (``gorge_max``) — la valeur saisie reste listée, même au-delà.
    ``jusqu_au_premier`` : on s'arrête à la plus petite qui tient (l'étoile)."""
    base = PENETRATIONS_P if info["sym"].startswith("p") else GORGES
    amax = gorge_max(cas, info)
    vals = sorted({v for v in base if amax is None or v <= amax + 1e-9} | {float(info["valeur"])})
    out = []
    for v in vals:
        r = ET.verifier(_ecrire_gorge(cas, info["chemin"], v))
        t = _taux_de(r, info["chaines"], info.get("el"))
        tient = t is not None and t <= 1.0 and not r.get("cordons_exclus")
        tient = tient and (amax is None or v <= amax + 1e-9)
        out.append({"valeur": v, "taux": t, "A_w": (r.get("proprietes") or {}).get("A_w"), "exclus": bool(r.get("cordons_exclus")), "tient": tient,
                    "gouvernant": r.get("gouvernant"), "au_dela": amax is not None and v > amax + 1e-9})
        if jusqu_au_premier and tient:
            break
    return out


def gorge_optimale(cas: Dict, info: Dict) -> Optional[Dict]:
    """La plus petite gorge proposée qui tient, tous les cordons comptant (l'étoile ★)."""
    return next((c for c in candidats_gorge(cas, info, True) if c["tient"]), None)


# ------------------------------------------------------------------ le cadre Données
_BALISES = re.compile(r"<[^>]+>")


def _texte(h: str) -> str:
    """Le TEXTE d'un fragment HTML du module (une phrase de l'écran, des indices <sub>) : pour une aide au survol, une
    ligne de l'en-tête d'une vue."""
    return html.unescape(_BALISES.sub("", h))


def _grp(titre: str, aide: str = "") -> str:
    """Un titre de groupe dans une rubrique ; son aide (du TEXTE) au survol de ⓘ, plus en paragraphe."""
    a = f'<span class="aide" title="{C.esc(aide)}">{C.icon("info")}</span>' if aide else ""
    return f'<div class="grp">{titre}{a}</div>'


def _troncons_html(cas: Dict, cle: str, titre: str) -> str:
    tr = cas["params"].get(cle) or dict(CF.CONTINU)
    on = int(tr.get("n") or 0) >= 1
    out = C.case(["params", cle, "on"], on, titre)
    if on:
        out += (f'<div class="sdr-deux">{C.ligne("tronçons", C.num(["params", cle, "n"], tr["n"], "", entier=True, mini=1, maxi=N_TRONCONS_MAX), "n", TRONCONS_AIDE)}'
                f'{C.ligne("longueur", C.num(["params", cle, "l"], tr["l"], "mm", mini=1), "l<sub>t</sub>")}</div>')
    return out


def _jonction_html(cas: Dict, cle: str, cle_a: str, cle_p: str, cle_r: str, t: Optional[float], indice: str = "") -> str:
    p = cas["params"]
    jon = p.get(cle, "angle")
    sub = f"<sub>{indice}</sub>" if indice else ""
    out = C.ligne("Jonction", C.segments(["params", cle], jon, [("angle", "Angle"), ("partielle", "Partielle"), ("pleine", "Pleine")]),
                  full=True, aide=JONCTION_AIDE)
    if jon == "angle":
        out += C.ligne("gorge", C.num(["params", cle_a], p.get(cle_a), "mm", mini=MINIMUMS[("params", cle_a)]), f"a{sub}")
    elif jon == "partielle":
        out += (C.ligne("pénétration", C.num(["params", cle_p], p.get(cle_p), "mm", mini=MINIMUMS[("params", cle_p)]), f"p{sub}")
                + C.ligne("renfort", C.num(["params", cle_r], p.get(cle_r), "mm", mini=0), f"a<sub>r{(',' + indice) if indice else ''}</sub>",
                          "Pénétration par face p ; cordon de renfort a_r, 0 : sans renfort. Cordon d'angle de renfort sur la pénétration : cordon à pénétration profonde de gorge p + a_r (§4.5.2(3))."))
    else:
        out += C.aide(texte_pleine(cas, t))
    return out


def _support_html(cas: Dict) -> str:
    """Le support : un plat, ou l'aile d'un poteau du catalogue (deux menus : la famille, puis la taille)."""
    cur = cas["params"].get("poteau") or "plat"
    rec = CAT.par_nom().get(cur)
    fam = rec["famille"] if rec else "plat"
    out = C.ligne("Support", C.choix(["params", "poteau_famille"], fam, [("plat", "plat (face d'appui plane)")]
                                     + [(f, FA.FAMILLES[f]["libelle"]) for f in _familles("I/H")]), full=True,
                  aide="L'aile d'un poteau du catalogue (dessin, épaisseur t_f pour l'espacement des tronçons) ou un simple plat.")
    if rec:
        out += C.ligne("Poteau", C.choix(["params", "poteau"], cur, [(n, ecrite(n)) for n, r in CAT.par_nom().items() if r["famille"] == fam]),
                       full=True)
    return out


def _profil_html(cas: Dict, titre: str) -> str:
    cfg = cas["config"]
    cur = cas["params"].get("profil")
    rec = CAT.par_nom().get(cur)
    fam = rec["famille"] if rec else None
    out = C.ligne("Famille", C.choix(["params", "profil_famille"], fam, [(f, FA.FAMILLES[f]["libelle"]) for f in _familles(GROUPES_PROFIL[cfg])]),
                  full=True)
    out += C.ligne(titre, C.choix(["params", "profil"], cur, [(n, ecrite(n)) for n, r in CAT.par_nom().items() if r["famille"] == fam]
                                  or [(cur, ecrite(cur) if cur else cur)]), full=True)
    if rec:
        dims = (f"d × t = {C.nb(rec['d'])} × {C.nb(rec['t'])} mm" if rec.get("d") else
                f"h × b = {C.nb(rec['h'])} × {C.nb(rec['b'])} mm · " + (f"t = {C.nb(rec['t'])} mm" if rec.get("t") else
                                                                   f"t<sub>w</sub> = {C.nb(rec['tw'])} · t<sub>f</sub> = {C.nb(rec['tf'])} mm"))
        out += C.aide(f"{dims} · {C.fr(rec['masse'], 1)} kg/m · {C.esc(FA.FAMILLES[rec['famille']].get('norme', ''))}")
    return out


def _num(cas: Dict, k: str, unite: str = "mm") -> str:
    return C.num(["params", k], cas["params"].get(k), unite, mini=MINIMUMS.get(("params", k)))


def _geometrie_et_soudure(cas: Dict) -> Tuple[str, str, str, str]:
    """Les sections Géométrie et Soudure de la configuration ouverte, avec leurs résumés."""
    cfg, p = cas["config"], cas["params"]
    L = C.ligne
    retours = C.case(["params", "retours"], bool(p.get("retours")), "Retours d'angle exécutés")
    aide_ret = C.aide("Sans retours d'angle : longueur efficace l − 2a (§4.5.1).")
    if cfg == "C1":
        geo = (L("largeur plat B", _num(cas, "b"), "b") + L("recouvrement", _num(cas, "L_rec"), "L")
               + L("épaisseur plat B", _num(cas, "tB"), "t<sub>B</sub>") + L("épaisseur plat A", _num(cas, "tA"), "t<sub>A</sub>"))
        so = (L("gorge", _num(cas, "a"), "a") + retours + aide_ret
              + C.case(["params", "lateraux"], bool(p.get("lateraux", True)), "Cordons latéraux (le long de N)")
              + L("Frontaux", C.choix(["params", "frontaux"], int(p.get("frontaux", 1)), list(FRONTAUX.items())), full=True,
                  aide="Cordons frontaux (en travers de N)")
              + _troncons_html(cas, "troncons", "Cordons latéraux par tronçons"))
        rg = f"b {C.nb(p['b'])} · L {C.nb(p['L_rec'])} · t {C.nb(p['tB'])} / {C.nb(p['tA'])}"
        rs = f"a {C.nb(p['a'])} · frontaux {int(p.get('frontaux', 1))}"
    elif cfg in ("C2", "C3"):
        if cfg == "C2":
            t = float(p.get("tB", 0) or 0)
            geo = (L("longueur", _num(cas, "l"), "l", "Longueur de la jonction") + L("pièce debout", _num(cas, "tB"), "t<sub>B</sub>", "Épaisseur de la pièce debout B")
                   + L("support", _num(cas, "tA"), "t<sub>A</sub>", "Épaisseur du support A"))
            rg = f"l {C.nb(p['l'])} · t {C.nb(p['tB'])} / {C.nb(p['tA'])}"
        else:
            t = float(p.get("t", 0) or 0)
            geo = (L("hauteur du plat", _num(cas, "h"), "h") + L("épaisseur", _num(cas, "t"), "t")
                   + L("excentricité", _num(cas, "e"), "e", "Excentricité de V : distance de la face du poteau au point d'application de V.")
                   + _support_html(cas))
            rg = f"h {C.nb(p['h'])} × t {C.nb(p['t'])} · e {C.nb(p['e'])} · {C.esc(ecrite(p['poteau']) if p.get('poteau') else 'plat')}"
        jon = p.get("jonction", "angle")
        so = (C.case(["params", "deux_cordons"], bool(p.get("deux_cordons", True)), "Soudée des deux faces") + retours
              + _jonction_html(cas, "jonction", "a", "p", "renfort", t))
        if jon != "pleine":
            so += _troncons_html(cas, "troncons", "Soudure discontinue (par tronçons)")
        rs = _resume_jonction(p, "jonction", "a", "p", "renfort") + (" · deux faces" if p.get("deux_cordons", True) else " · une face")
    elif cfg == "C4":
        geo = (L("longueur", _num(cas, "bx"), "b<sub>x</sub>") + L("hauteur", _num(cas, "by"), "b<sub>y</sub>")
               + L("épaisseur", _num(cas, "t"), "t")
               + L("abscisse de V", _num(cas, "xV"), "x<sub>V</sub>", "Point d'application de V, depuis le coin bas-gauche du plat.")
               + L("ordonnée de V", _num(cas, "yV"), "y<sub>V</sub>") + _support_html(cas))
        cotes = [c for c in p.get("cotes", []) if c in COTES_C4]
        so = (L("gorge", _num(cas, "a"), "a") + '<div class="grp">Côtés soudés</div>'
              + '<div class="sdr-cotes">' + "".join(C.case(["params", "cotes", c], c in cotes, _maj(c)) for c in COTES_C4) + "</div>"
              + retours + aide_ret + _troncons_html(cas, "troncons", "Soudure discontinue (par tronçons)"))
        rg = f"{C.nb(p['bx'])} × {C.nb(p['by'])} × {C.nb(p['t'])} · V en ({C.nb(p['xV'])} ; {C.nb(p['yV'])})".replace("-", "−")
        rs = f"a {C.nb(p['a'])} · " + (", ".join(cotes) or "aucun côté")
    elif cfg == "C5":
        tf, tw = epaisseurs_profil(p.get("profil", ""))
        geo = _profil_html(cas, "Profilé") + L("épaisseur platine", _num(cas, "tp"), "t<sub>p</sub>")
        so = (L("Semelles", C.segments(["params", "semelles"], p.get("semelles"), [("deux faces", "Deux faces"), ("extérieur", "Extérieur seul")]),
                full=True, aide="Semelles soudées : deux faces (extérieure et intérieure) ou la face extérieure seule.")
              + C.case(["params", "ame"], bool(p.get("ame", True)), "Âme soudée (les deux faces)") + retours
              + '<div class="grp">Semelles</div>' + _jonction_html(cas, "jonction_semelles", "a_f", "p_f", "renfort_f", tf, "f"))
        if p.get("jonction_semelles", "angle") != "pleine":
            so += _troncons_html(cas, "troncons_semelles", "Semelles par tronçons")
        if p.get("ame", True):
            so += '<div class="grp">Âme</div>' + _jonction_html(cas, "jonction_ame", "a_w", "p_w", "renfort_w", tw, "w")
            if p.get("jonction_ame", "angle") != "pleine":
                so += _troncons_html(cas, "troncons_ame", "Âme par tronçons")
        rg = f"{C.esc(ecrite(p.get('profil', '')))} · platine {C.nb(p['tp'])} mm"
        rs = ("semelles " + _resume_jonction(p, "jonction_semelles", "a_f", "p_f", "renfort_f")
              + (" · âme " + _resume_jonction(p, "jonction_ame", "a_w", "p_w", "renfort_w") if p.get("ame", True) else " · âme non soudée"))
    elif cfg == "C6":
        _, tt = epaisseurs_profil(p.get("profil", ""))
        geo = _profil_html(cas, "Tube") + L("épaisseur platine", _num(cas, "tp"), "t<sub>p</sub>")
        so = _jonction_html(cas, "jonction", "a", "p", "renfort", tt)
        if p.get("jonction", "angle") != "pleine":
            so += _troncons_html(cas, "troncons", "Pourtour par tronçons (pas de cordon partout)")
        rg = f"{C.esc(ecrite(p.get('profil', '')))} · platine {C.nb(p['tp'])} mm"
        rs = "pourtour · " + _resume_jonction(p, "jonction", "a", "p", "renfort")
    elif cfg == "C7":
        geo = L("largeur", _num(cas, "b"), "b") + L("épaisseur", _num(cas, "t"), "t")
        pen = p.get("penetration", "pleine")
        so = L("Type", C.segments(["params", "penetration"], pen, [("pleine", "Pleine"), ("partielle", "Partielle")]), full=True,
               aide="Pénétration pleine : la pièce gouverne ; partielle : cordon de gorge égale à la pénétration p.")
        if pen == "partielle":
            so += (L("pénétration", _num(cas, "p"), "p", "Pénétration par face")
                   + C.case(["params", "deux_faces"], bool(p.get("deux_faces", True)), "Soudée des deux faces"))
        else:
            so += C.aide("Pleine pénétration : la soudure vaut le plat, sa section b × t est vérifiée au métal de base, f<sub>y</sub>/γ<sub>M0</sub> (§4.7.1).")
        rg = f"b {C.nb(p['b'])} × t {C.nb(p['t'])}"
        rs = "pleine pénétration" if pen == "pleine" else f"partielle p {C.nb(p['p'])}" + (" · deux faces" if p.get("deux_faces", True) else "")
    else:
        geo, so = _elements_html(cas), ""
        els = CF.elements_c8(p)
        rg = f"{len(els)} cordon(s) · R ({C.nb(p.get('xR'))} ; {C.nb(p.get('yR'))} ; {C.nb(p.get('zR'))})".replace("-", "−")
        rs = ""
    return geo, rg, so, rs


def _resume_jonction(p: Dict, cle: str, cle_a: str, cle_p: str, cle_r: str) -> str:
    jon = p.get(cle, "angle")
    if jon == "angle":
        return f"angle a {C.nb(p.get(cle_a))}"
    if jon == "partielle":
        return f"partielle p {C.nb(p.get(cle_p))}" + (f" + a<sub>r</sub> {C.nb(p.get(cle_r))}" if float(p.get(cle_r) or 0) > 0 else "")
    return "pleine pénétration"


def _elements_html(cas: Dict, res: Optional[Dict] = None) -> str:
    """Les cordons libres (C8) : une carte par ligne du tableau de l'écran Streamlit, puis le point de référence."""
    p = cas["params"]
    els = CF.elements_c8(p)
    out = _grp("Segments et arcs", C8_AIDE.replace("**", ""))
    cartes = ""
    for i, el in enumerate(els):
        tr = el.get("troncons") or {}
        sd = LB.soudure_de(el)
        sorte = {"partielle": " · pénétration partielle", "bout": " · pénétration partielle", "pleine": " · pleine pénétration",
                 "bout_pleine": " · pleine pénétration"}.get(sd, "")
        pen = LB.profondeur(el) if sd == "angle" else None
        if pen is not None:                                  # (un cordon qui renforce une pénétration : sa gorge est p + a_r)
            renfort = float(el["a"]) - pen
            sorte = f" · pénétration p {C.saisie(pen)}" + (f" + cordon a {C.saisie(renfort)}" if renfort > 1e-9 else "")
        retirer = (f'<button type="button" class="moins" data-chemin="{C._attr_chemin(["params", "elements", i, "-"])}" data-valeur="1" '
                   f'title="Retirer ce cordon">{C.icon("x")}</button>') if len(els) > 1 else ""
        # (04/12/2026, l'écran « phrase ») dupliquer une ligne : la copie se pose à la suite, sous un nom libre (cahier § 11 :
        # le doublon qu'elle crée est détecté par le moteur, « Garder un » le corrige)
        retirer = (f'<button type="button" class="moins sdr-dup" data-chemin="{C._attr_chemin(["params", "elements", i, "dupliquer"])}" data-valeur="1" '
                   f'data-sd-dupliquer="{C.esc(str(el.get("id") or el.get("nom") or i))}" title="Dupliquer ce cordon">{C.icon("copy")}</button>') + retirer
        ch = ["params", "elements", i]
        tete = (f'<div class="secard sdr-el"><div class="sh2"><span class="indice">{i + 1}</span>{C.esc(el["nom"])}'
                f'<span class="muted">· {"arc" if el["type"] == "arc" else "segment"}{sorte if LB.est_actif(el) else " · non soudé"}</span>{retirer}</div>')
        if not LB.est_actif(el):                             # (une note d'avant : « Personnaliser » y gardait les bords non soudés d'une tuile)
            cartes += tete + C.case(ch + ["actif"], False, "Soudé") + "</div>"
            continue

        def champ(k, lab, unite="mm", mini=None, entier=False, chemin=None, maxi=None):
            return (f'<label><span>{lab}</span>{C.num(chemin or ch + [k], (tr.get(k.split("/")[-1]) if "/" in k else el.get(k)), unite, mini=mini, entier=entier, maxi=maxi)}</label>')
        if el["type"] == "arc":
            coords = (champ("xc", "x<sub>c</sub>") + champ("yc", "y<sub>c</sub>") + champ("r", "rayon r")
                      + champ("ang1", "angle de départ", "°") + champ("ang2", "angle d'arrivée", "°"))
        else:
            coords = champ("x1", "x<sub>1</sub>") + champ("y1", "y<sub>1</sub>") + champ("x2", "x<sub>2</sub>") + champ("y2", "y<sub>2</sub>")
        cartes += (tete
                   + C.ligne("Type", C.segments(ch + ["type"], el["type"], [("segment", "Segment"), ("arc", "Arc")]), full=True)
                   + C.ligne("Nom", C.texte(ch + ["nom"], el["nom"], "ex. cordon 1"), full=True)
                   + f'<div class="sdr-grille">{coords}'
                   + (champ("t", "épaisseur t", mini=1.0, maxi=LB.epaisseur_soudee({"soudure": sd}, p)) if sd in LB.ENTIERES else
                      champ("a", "pénétration p" if sd in LB.PENETREES else "gorge a", mini=MINIMUMS[("element", "a")]))
                   # (une soudure bout à bout ne se pose pas par tronçons, §4.3.4 : seule une note d'avant en porte, que l'on ôte ici)
                   + ("" if sd == "bout" or (sd in LB.ENTIERES and LB._tr(el)["n"] < 1) else
                      champ("troncons/n", "tronçons n", "", mini=0, entier=True, chemin=ch + ["troncons", "n"], maxi=N_TRONCONS_MAX)
                      + champ("troncons/l", "longueur tronçon", "mm", mini=1, chemin=ch + ["troncons", "l"])) + "</div>"
                   + C.ligne("Côté", C.segments(ch + ["cote"], int(el.get("cote", 1)), [(1, "+1 · pièce à gauche"), (-1, "−1 · à droite")]), full=True)
                   + "</div>")
    out += (f'<div class="secards">{cartes}</div><div class="sdr-ajouts">'
            f'<button type="button" class="addrow" data-chemin="params/elements/+" data-valeur="segment">{C.icon("plus")}Ajouter un segment</button>'
            f'<button type="button" class="addrow" data-chemin="params/elements/+" data-valeur="arc">{C.icon("plus")}Ajouter un arc</button></div>'
            '<div class="grp">Point de référence R</div>'
            + C.ligne("x de R", _num(cas, "xR"), "x<sub>R</sub>") + C.ligne("y de R", _num(cas, "yR"), "y<sub>R</sub>")
            + C.ligne("z de R", _num(cas, "zR"), "z<sub>R</sub>",
                      "Hors du plan. Une force dans le plan appliquée à z ≠ 0 crée un moment de flexion (transport en G)."))
    return out


# ------------------------------------------------------------------ le résultat
def _chaine_de(res: Dict) -> Dict[str, str]:
    return {c["nom"]: c["chaine"] for c in res.get("cordons", [])}


def _pire_point(res: Dict, nom_chaine: str) -> Optional[Dict]:
    ch = _chaine_de(res)
    pts = [p for p in res.get("points", []) if ch.get(p["cordon"], p["cordon"]) == nom_chaine]
    return max(pts, key=lambda p: p["taux"]) if pts else None


def _piece(ch: Dict, info: Optional[Dict]) -> str:
    """Ce que la ligne d'un cordon dit de lui : sa gorge (ou sa pénétration) — ce que son sélecteur change. La longueur
    efficace est dans la fenêtre de calcul et le tableau des cordons (sur la ligne, elle coupait les noms longs)."""
    if ch.get("pleine"):
        return f"pleine · t = {C.nb(ch['a'])} mm"
    if info and info.get("renfort"):
        return f"p + a<sub>r</sub> = {C.nb(ch['a'])} mm"
    if ch.get("bout_a_bout"):
        return f"p = {C.nb(ch['a'])} mm"
    return f"a = {C.nb(ch['a'])} mm"


def _longueur(ch: Dict) -> str:
    """La longueur efficace d'un cordon, écrite dans le sous-titre de sa fenêtre de calcul (relue : ``_relu``)."""
    return f"l<sub>eff</sub> = {_relu(ch['l_eff'], 0)} mm"


# (les renvois aux articles §x.y, aux tableaux « Tab. 4.1 » et « tableau 3.3 ANB » de l'acier, aux figures ne bougent pas)
_DECIMALE = re.compile(r"(?<![§\d.,])(?<!Tab\. )(?<!tableau )(?<!fig\. )(\d+)\.(\d+)(?![\d.])")


def texte_fr(msg: str) -> str:
    """Un message du moteur écrit à la française : « 98.1 N/mm² » → « 98,1 N/mm² » (le moteur formate ses nombres
    à l'anglaise, ``:g`` et ``:.1f``) ; les renvois aux articles (§4.5.3.2) ne bougent pas."""
    return _DECIMALE.sub(r"\1,\2", msg)


def _lignes_critere(res: Dict, pt: Dict) -> List[Dict]:
    """Les lignes du tableau d'une fenêtre de calcul : la vérification de la méthode choisie au point, ses deux termes."""
    subs = {s.nom: s for s in FO.critere(res, pt)}
    cle = FO.methode_du_point(res, pt)
    if cle == "directionnelle":
        lig = [{"nom": "Contrainte de comparaison", "formule": "σ<sub>c</sub> = √(σ<sub>⊥</sub>² + 3(τ<sub>⊥</sub>² + τ<sub>∥</sub>²)) ≤ f<sub>u</sub>/(β<sub>w</sub>·γ<sub>M2</sub>)",
                "valeur": f"{_fr_moteur(subs['σ_c'].res, 1)} N/mm²", "limite": f"{_fr_moteur(subs['lim_c'].res, 1)} N/mm²", "t": subs["η_c"].res},
               _ligne_plafond(res, pt, subs)]
    elif cle == "simplifiee":
        lig = [{"nom": "Résistance du cordon", "formule": "|f| ≤ F<sub>w,Rd</sub> = f<sub>vw,d</sub>·a",
                "valeur": f"{_fr_moteur(pt['f'], 0)} N/mm", "limite": f"{_fr_moteur(subs['F_w,Rd'].res, 0)} N/mm", "t": subs["η"].res}]
    elif cle == "els":
        lig = [{"nom": "Résultante de service", "formule": "|f| ≤ F<sub>adm</sub> = τ<sub>adm</sub>·a",
                "valeur": f"{_fr_moteur(pt['f'], 0)} N/mm", "limite": f"{_fr_moteur(subs['F_adm'].res, 0)} N/mm", "t": subs["η"].res}]
    else:
        g = "γ<sub>M0</sub>" if cle == "pleine" else "γ<sub>F</sub>"
        lig = [{"nom": "Métal de base", "formule": f"√(σ² + 3τ²) ≤ f<sub>y</sub>/{g}",
                "valeur": f"{_fr_moteur(subs['σ_c'].res, 1)} N/mm²", "limite": f"{_fr_moteur(subs['lim'].res, 1)} N/mm²", "t": subs["η"].res}]
    tmax = max(li["t"] for li in lig)
    for li in lig:
        # la pastille dit le taux écrit par la règle du module (``_case_taux`` du composant : un texte dans sa couleur)
        li.update(taux=C.pct(li["t"], 1), etat_txt=_pct(li["t"]), niveau=C.niveau(li["t"]), gov=li["t"] == tmax and len(lig) > 1)
    return lig


def _ligne_plafond(res: Dict, pt: Dict, subs: Dict) -> Dict:
    """La ligne du plafond de la contrainte normale, SIGNÉ (EN 1993-1-8 §4.5.3.2(6), σ⊥ > 0 en traction : il ne borne que
    la traction — en compression, la valeur s'écrit signée et le taux est nul) ; la convention interne |σ⊥|
    (``criteres.PLAFOND_COMPRESSION``), quand elle est choisie, est nommée. Avant : « |σ⊥| ≤ 0,9·fu/γM2 » pour tous."""
    if res["methode"].plafond_compression:
        return {"nom": "Contrainte normale (convention interne)", "formule": "|σ<sub>⊥</sub>| ≤ 0,9·f<sub>u</sub>/γ<sub>M2</sub>",
                "valeur": f"{_fr_moteur(abs(pt['sigma_perp']), 1)} N/mm²", "limite": f"{_fr_moteur(subs['lim_⊥'].res, 1)} N/mm²", "t": subs["η⊥"].res}
    return {"nom": "Contrainte normale (traction)", "formule": "σ<sub>⊥</sub> ≤ 0,9·f<sub>u</sub>/γ<sub>M2</sub>, σ<sub>⊥</sub> &gt; 0 : traction",
            "valeur": f"{_fr_moteur(pt['sigma_perp'], 1)} N/mm²", "limite": f"{_fr_moteur(subs['lim_⊥'].res, 1)} N/mm²", "t": subs["η⊥"].res}


def _verdict_comparaison(res: Dict, g: Dict) -> str:
    """« valeur ≤ limite » de la vérification d'un point (le gouvernant dans le verdict ; le plus chargé d'un cordon sur
    sa ligne), nommée par le moteur (formules.critere) — court : la formule de la limite est dans la fenêtre de calcul."""
    subs = {s.nom: s for s in FO.critere(res, g)}
    cle = FO.methode_du_point(res, g)
    op = "≤" if g["taux"] <= 1 else "&gt;"
    if cle == "directionnelle":
        if subs["η_c"].res >= subs["η⊥"].res:
            return f"σ<sub>c</sub> = {_fr_moteur(subs['σ_c'].res, 1)} {op} {_fr_moteur(subs['lim_c'].res, 1)} N/mm²"
        if res["methode"].plafond_compression:       # la convention interne, nommée
            return f"|σ<sub>⊥</sub>| = {_fr_moteur(abs(g['sigma_perp']), 1)} {op} {_fr_moteur(subs['lim_⊥'].res, 1)} N/mm² (convention interne)"
        return f"σ<sub>⊥</sub> = {_fr_moteur(g['sigma_perp'], 1)} {op} {_fr_moteur(subs['lim_⊥'].res, 1)} N/mm²"
    if cle == "simplifiee":
        return f"|f| = {_fr_moteur(g['f'], 0)} {op} F<sub>w,Rd</sub> = {_fr_moteur(subs['F_w,Rd'].res, 0)} N/mm"
    if cle == "els":
        return f"|f| = {_fr_moteur(g['f'], 0)} {op} F<sub>adm</sub> = {_fr_moteur(subs['F_adm'].res, 0)} N/mm"
    return f"σ<sub>c</sub> = {_fr_moteur(subs['σ_c'].res, 1)} {op} {_fr_moteur(subs['lim'].res, 1)} N/mm²"


def _hypotheses(res: Dict) -> List[str]:
    m = res["methode"]
    ac = res["acier"]
    out = [f"Acier de référence <b>{C.esc(ac['nuance_ref'])}</b> · f<sub>u</sub> = {C.nb(ac['fu'])} N/mm² ({C.esc(ET.texte_fu(ac))}) · "
           f"β<sub>w</sub> = {C.nb(ac['bw'])}"
           + (f" · f<sub>y</sub> = {C.nb(ac['fy_min'])} N/mm² ({C.esc(ET.texte_fy(ac))})" if ac["fy_min"] is not None else "")]
    if ET.texte_hypothese(ac):
        out.append(f"Hypothèse — {C.esc(ET.texte_hypothese(ac))}")
    if m.mode == K.ELS:
        out.append(f"Méthode <b>ELS du bureau</b> · k = {C.nb(m.k, 3)} kg/(mm·cm) · g = {C.nb(m.g)} N/kg · γ<sub>F</sub> = {C.nb(m.gamma_F)}")
        out.append("Efforts <b>de service</b>")
    else:
        out.append(f"Méthode <b>Eurocode {CRITERES[m.ec].split(' (')[0]}</b> · γ<sub>M2</sub> = {C.nb(m.gamma_M2)} · γ<sub>M0</sub> = {C.nb(K.GAMMA_M0)}")
        out.append("Efforts <b>de calcul (ELU)</b>")
    return out


def _efforts_fx(res: Dict) -> str:
    e = res["efforts"]
    lignes = [{"parts": ["R"], "res": f"({_fr(e.reference[0], 0)} ; {_fr(e.reference[1], 0)} ; {_fr(e.reference[2], 0)}) mm", "niveau": ""}]
    for sym, v, u, nd in (("V_x", e.Vx / 1e3, "kN", 2), ("V_y", e.Vy / 1e3, "kN", 2), ("N", e.N / 1e3, "kN", 2),
                          ("M_x", e.Mx / 1e6, "kN·m", 2), ("M_y", e.My / 1e6, "kN·m", 2), ("M_z", e.Mz / 1e6, "kN·m", 2)):
        lignes.append({"parts": [sym], "res": f"{_relu(v, nd)} {u}", "niveau": ""})
    return _fx(lignes)


def _groupe_fx(res: Dict) -> str:
    pr = res.get("proprietes") or {}
    lignes = [_ligne_fx(s) for s in FO.groupe(res)]
    if pr:
        lignes.insert(1, {"parts": ["G"], "res": f"({_fr(pr['xG'], 1)} ; {_fr(pr['yG'], 1)}) mm", "niveau": ""})
        lignes.append({"parts": ["I_xy"], "res": f"{_fr(pr['Ixy'] / 1e4, 1)} cm⁴", "niveau": ""})
    return _fx(lignes)


def _autres_lectures(res: Dict, pt: Dict) -> str:
    m = res["methode"]
    kq = res.get("k_equivalent") or {}
    if pt.get("pleine"):
        return ""
    vals = [("EC3 directionnelle", pt["taux_directionnelle"]), ("EC3 simplifiée", pt["taux_simplifiee"]),
            (f"ELS bureau k = {C.nb(m.k, 3)}", pt["taux_bureau"]), (f"ELS k Eurocode = {C.fr(kq.get('k_kg_mm_cm', 0), 0)}", pt["taux_bureau_equiv"])]
    return ('<div class="ck-autres">Au même point, avec les mêmes efforts : '
            + " · ".join(f"{t} <b>{_pct(v)}</b>" for t, v in vals) + "</div>")


def _fenetre_chaine(i: int, ch: Dict, res: Dict, info: Optional[Dict], hyps: List[str]) -> str:
    pt = _pire_point(res, ch["nom"])
    if pt is None:
        return ""
    cle = FO.methode_du_point(res, pt)
    detail = (f'<div class="ck-g"><div class="ck-t">Efforts au point de référence</div>{_efforts_fx(res)}</div>'
              f'<div class="ck-g"><div class="ck-t">Groupe de cordons</div>{_groupe_fx(res)}</div>'
              f'<div class="ck-g"><div class="ck-t">Au point le plus chargé · {C.esc(pt["position"])}</div>{_fx([_ligne_fx(s) for s in FO.point(res, pt)])}</div>'
              f'<div class="ck-g"><div class="ck-t">{C.esc(FO.TITRES[cle])}</div>{_fx([_ligne_fx(s) for s in FO.critere(res, pt)])}</div>')
    lignes = _lignes_critere(res, pt)
    for li in lignes:
        li["sous"] = C.esc(f"{ch['nom']} · {pt['position']}")
    sous = f"{_piece(ch, info)} · {_longueur(ch)} · {C.esc(nature_chaine(ch))} · les formules de la méthode choisie, au point le plus chargé"
    return C.fenetre_calcul(f"c{i}", C.esc(_maj(ch["nom"])), sous, hyps, lignes, detail, _autres_lectures(res, pt))


def _res_methode(res: Dict, cle: str) -> Dict:
    """Le même résultat lu avec une autre méthode (pour écrire ses formules : formules.critere)."""
    m = res["methode"]
    kq = res.get("k_equivalent") or {}
    pc_ = m.plafond_compression
    if cle == "directionnelle":
        mm = K.Methode(K.EUROCODE, K.DIRECTIONNELLE, m.gamma_M2, m.k, m.g, m.gamma_F, pc_)
    elif cle == "simplifiee":
        mm = K.Methode(K.EUROCODE, K.SIMPLIFIEE, m.gamma_M2, m.k, m.g, m.gamma_F, pc_)
    elif cle == "bureau":
        mm = K.Methode(K.ELS, m.ec, m.gamma_M2, m.k, m.g, m.gamma_F, pc_)
    else:
        mm = K.Methode(K.ELS, m.ec, m.gamma_M2, kq.get("k_kg_mm_cm", m.k), m.g, m.gamma_F, pc_)
    return dict(res, methode=mm)


def _fenetre_comparaison(res: Dict, hyps: List[str]) -> str:
    lignes, detail = [], ""
    ch = _chaine_de(res)
    for c in comparaison(res):
        pt = max(res["points"], key=lambda p: p[f"taux_{c['cle']}"])
        rm = _res_methode(res, c["cle"])
        lc = _lignes_critere(rm, pt)
        li = max(lc, key=lambda x: x["t"])
        nom = C.esc(ch.get(pt["cordon"], pt["cordon"]))
        lignes.append(dict(li, nom=C.esc(c["libelle"]) + (" ◀" if c["choisie"] else ""), sous=f"{nom} · {C.esc(pt['position'])}", gov=c["choisie"]))
        detail += (f'<div class="ck-g"><div class="ck-t">{C.esc(c["libelle"])} · {nom}, {C.esc(pt["position"])}</div>'
                   f'{_fx([_ligne_fx(s) for s in FO.critere(rm, pt)])}</div>')
    pied = ('<div class="ck-autres">Les quatre lectures appliquent chaque méthode aux MÊMES efforts saisis : la méthode choisie (◀) décide '
            "du statut ; les autres sont indicatives (l'Eurocode attend des efforts de calcul, le bureau des efforts de service).</div>")
    return C.fenetre_calcul("m", "Les quatre lectures de la soudure", "mêmes efforts · chaque méthode à son point le plus chargé", hyps, lignes, detail, pied)


def _beta_Lw(res: Dict) -> str:
    """βLw (§4.11) : « 1,000 », ou celui de chaque gorge d'un recouvrement long (« 0,983 (a 8) · 0,622 (a 3) »)."""
    bs = (res.get("pieces") or {}).get("gorges") or []
    return " · ".join(f"{_fr(b, 3)} (a {C.nb(a)})" for a, b in bs) if len(bs) > 1 else _fr(res.get("beta_Lw", 1.0), 3)


def _tableau_cordons(res: Dict) -> str:
    pr = res.get("proprietes") or {}
    props = ""
    if pr:
        props = ('<div class="sdr-props">'
                 f"<span>A<sub>w</sub> = {_fr(pr.get('A_w', 0), 0)} mm²</span><span>G = ({_fr(pr.get('xG', 0), 1)} ; {_fr(pr.get('yG', 0), 1)}) mm</span>"
                 f"<span>I<sub>x</sub> = {_fr(pr.get('Ix', 0) / 1e4, 1)} cm⁴</span><span>I<sub>y</sub> = {_fr(pr.get('Iy', 0) / 1e4, 1)} cm⁴</span>"
                 f"<span>I<sub>xy</sub> = {_fr(pr.get('Ixy', 0) / 1e4, 1)} cm⁴</span><span>J = {_fr(pr.get('J', 0) / 1e4, 1)} cm⁴</span>"
                 f"<span>{pr.get('n_cordons', 0)} cordon(s) de calcul (segments et arcs exacts)</span><span>β<sub>Lw</sub> = {_beta_Lw(res)}</span></div>")
    g = res.get("gouvernant") or {}
    ch_g = _chaine_de(res).get(g.get("cordon"), g.get("cordon"))
    rows = "".join(
        f'<tr class="{"gov" if c["nom"] == ch_g else ""}"><td class="nm">{C.esc(c["nom"])}<span>{C.esc(nature_chaine(c))} · le plus chargé : {C.esc(c["position"])}</span></td>'
        f'<td class="n">{_relu(c["a"], 1)}</td><td class="n">{_relu(c["l"], 0)}</td><td class="n">{_relu(c["l_eff"], 0)}</td>'
        f'<td class="n">{_fr(c["f_max"], 0)}</td><td class="n">{_puce(c["taux"], C.niveau(c["taux"]))}</td></tr>' for c in res.get("chaines", []))
    exclus = ""
    if res.get("cordons_exclus"):
        noms = sorted({c["chaine"] for c in res["cordons_exclus"]})
        exclus = C.aide("Ne comptent pas (gorge &lt; 3 mm ou l − 2a &lt; max(30 mm ; 6a)) : " + C.esc(", ".join(noms)))
    return (f'<div class="sdr-vue">{props}<div class="sdr-defile"><table class="vtab sdr-tab"><thead><tr><th>Cordon · longueur efficace</th><th class="n">a mm</th>'
            f'<th class="n">l mm</th><th class="n">l<sub>eff</sub> mm</th><th class="n">|f|<sub>max</sub> N/mm</th><th class="n">η</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div>{exclus}</div>')


def _tableau_points(res: Dict) -> str:
    r = res.get("resistances") or {}
    lim = (f"Par cordon et par point (début, milieu, fin de la longueur efficace) : force par unité de longueur |f| (N/mm), composantes sur la gorge (N/mm²), "
           f"σ<sub>c</sub> = √(σ<sub>⊥</sub>² + 3(τ<sub>⊥</sub>² + τ<sub>∥</sub>²)), et le taux selon chaque méthode. Limites : "
           f"f<sub>u</sub>/(β<sub>w</sub>·γ<sub>M2</sub>) = {_fr(r.get('lim_c', 0), 1)}, 0,9·f<sub>u</sub>/γ<sub>M2</sub> = {_fr(r.get('lim_perp', 0), 1)} "
           f"({'aussi en compression : convention interne' if res['methode'].plafond_compression else 'traction'}), "
           f"f<sub>vw,d</sub> = {_fr(r.get('f_vw_d', 0), 1)} N/mm² · bureau {_fr(r.get('tau_adm_bureau', 0), 1)} N/mm²"
           + (f" · pleine pénétration (la pièce) : f<sub>y</sub>/γ<sub>M0</sub> = {_fr(r.get('lim_piece', 0), 0)} N/mm², en service "
              f"f<sub>y</sub>/γ<sub>F</sub> = {_fr(r.get('lim_piece_els', 0), 1)}." if res.get("n_pleine") else "."))
    ch = _chaine_de(res)
    g = res.get("gouvernant")

    def chip(t):
        return _puce(t, C.niveau(t))
    rows = "".join(
        f'<tr class="{"gov" if p is g else ""}"><td class="nm">{C.esc(ch.get(p["cordon"], p["cordon"]))}<span>{C.esc(p["position"])}</span></td>'
        f'<td class="n">{_fr(p["f"], 0)}</td><td class="n">{_fr(p["sigma_perp"], 1)}</td><td class="n">{_fr(p["tau_perp"], 1)}</td>'
        f'<td class="n">{_fr(p["tau_par"], 1)}</td><td class="n">{_fr(p["sigma_c"], 1)}</td><td class="n">{chip(p["taux_directionnelle"])}</td>'
        f'<td class="n">{chip(p["taux_simplifiee"])}</td><td class="n">{chip(p["taux_bureau"])}</td><td class="n">{chip(p["taux"])}</td></tr>'
        for p in res.get("points", []))
    return (f'<div class="sdr-vue"><p class="sdr-note">{lim}</p><div class="sdr-defile"><table class="vtab sdr-tab sdr-pts"><thead><tr><th>Cordon · point</th>'
            f'<th class="n">|f| N/mm</th><th class="n">σ<sub>⊥</sub></th><th class="n">τ<sub>⊥</sub></th><th class="n">τ<sub>∥</sub></th>'
            f'<th class="n">σ<sub>c</sub></th><th class="n">η dir.</th><th class="n">η simpl.</th><th class="n">η ELS</th><th class="n">η choisie</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div></div>')


def _vue_methode() -> str:
    out = ""
    for sec in MT.SECTIONS:
        out += f"<h4>{C.esc(sec['titre'])}</h4>" + "".join(f"<p>{C.esc(p)}</p>" for p in sec["paragraphes"])
    out += "<h4>Références</h4><ul>" + "".join(f"<li>{C.esc(r)}</li>" for r in MT.REFERENCES) + "</ul>"
    out += f"<h4>Lire les dessins</h4><p>{C.esc(DS.legende())}</p>"
    return f'<div class="sdr-vue sdr-texte">{out}</div>'


def _res_echappe(res: Dict) -> Dict:
    """Une copie du résultat dont les noms de cordon sont échappés : l'encart de la gorge (dessin.encart_gorge) les
    écrit tels quels dans son SVG (l'écran Streamlit aussi : défaut écrit dans la doc)."""
    r = dict(res)
    r["cordons"] = [dict(c, chaine=C.esc(c["chaine"]), nom=C.esc(c["nom"])) for c in res.get("cordons", [])]
    if res.get("gouvernant"):
        r["gouvernant"] = dict(res["gouvernant"], cordon=C.esc(res["gouvernant"]["cordon"]))
    return r


def vues(res: Dict) -> List[Dict]:
    """La toile : les vues du moteur (schemas.vues : deux ou trois par configuration), l'encart de la gorge, les
    tableaux des cordons et des points, la méthode."""
    cfg = res["config"]
    lib = f"{cfg} · {CF.CONFIGS[cfg]['libelle']}"
    out = []
    try:
        dessins = SC.vues(res)
    except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError):     # pragma: no cover — un dessin impossible n'arrête pas le calcul
        dessins = []
    for k, titre, d in dessins:
        out.append({"cle": k, "titre": titre, "court": VUES_COURTES.get(titre, titre), "svg": indices_svg(SC.svg(d, f"sdr_{k}")), "legende": lib})
    if res.get("gouvernant"):
        # l'encart se borne à 320 px pour la colonne de l'écran Streamlit ; sur la feuille, il prend la place du dessin
        encart = _encart(DS.encart_gorge(_res_echappe(res)).replace('style="max-width:320px;display:block"', 'style="display:block"', 1))
        out.append({"cle": "gorge", "titre": "La gorge au point gouvernant", "court": "Gorge", "svg": encart,
                    "legende": "EN 1993-1-8 fig. 4.5 · σ⊥, τ⊥, τ∥"})
    if res.get("chaines"):
        out.append({"cle": "cordons", "titre": "Les cordons", "court": "Cordons", "svg": _tableau_cordons(res), "legende": "propriétés du groupe, longueurs efficaces, taux"})
    if res.get("points"):
        out.append({"cle": "points", "titre": "Détail par point", "court": "Points", "svg": _tableau_points(res),
                    "legende": "début, milieu et fin de chaque cordon · les quatre lectures"})
    out.append({"cle": "methode", "titre": "Méthode et sources", "court": "Méthode", "svg": _vue_methode(), "legende": "EN 1993-1-8 §4 · méthode ELS du bureau"})
    return out


def _taux(r: Dict) -> Optional[float]:
    """Le taux d'un cas pour le statut et le résumé de la note ; None (« calcul impossible ») sur un refus ou un taux non
    fini — un NaN n'est jamais lu « conforme » (SDR-02)."""
    t = r["taux_max"] if r.get("statut") != ET.REFUS else None
    return t if t is not None and math.isfinite(t) else None


# le niveau (la couleur) d'un statut du moteur (``controles``) ; un cas conforme prend la couleur de son taux (bande
# 95–100 % : vert foncé, une COULEUR — « ATTENTION » n'est plus un statut)
NIVEAUX_STATUT = {CT.IMPOSSIBLE: "x", CT.A_CORRIGER: "c", CT.NON_CONFORME: "r", CT.A_VERIFIER: "v"}


def niveau_cas(r: Dict) -> str:
    """La couleur du verdict d'un cas : son STATUT (tous les contrôles), jamais son seul taux."""
    return NIVEAUX_STATUT.get(r.get("statut"), C.niveau(r.get("taux_max")))


def resume_note(etat: Dict, resultats: List[Dict]) -> Dict:
    """Le résumé de la NOTE : son cas le plus GRAVE (statut), puis le plus chargé. ``gouvernant`` est du TEXTE BRUT (le
    nom saisi du cas et de son cordon), comme le résumé de tous les modules : il s'échappe là où il s'affiche (audit du
    28/11/2026, SDR-19). ``taux`` : le taux tel que la règle du module l'écrit (``affichage.taux_nombre``, en %) ;
    aucun sur un verdict interrompu (« à corriger »)."""
    # (07/12/2026) un cas IMPOSSIBLE compte aussi : il est le plus grave (``GRAVITE``). Avant, il était écarté — une note
    # dont le cas ouvert est sain et un autre impossible se résumait « Conforme » ; l'écran d'avant le corrigeait par son
    # bandeau de statut, la disposition « phrase » n'a que ce résumé (tests/test_audit_soudures.py, SDR-02)
    vals = [(i, r) for i, r in enumerate(resultats) if _taux(r) is not None or (r.get("statut") in (CT.A_CORRIGER, CT.IMPOSSIBLE) and not r.get("gouvernant"))]
    if not vals:
        return {"taux": None, "niveau": "x", "statut": "Calcul impossible", "gouvernant": ""}
    i, r = max(vals, key=lambda x: (-CT.GRAVITE.index(x[1]["statut"]), x[1]["taux_max"] if x[1]["taux_max"] is not None else -math.inf))
    g = r["gouvernant"]
    if not g:                                     # le cas le plus grave a son verdict interrompu (« à corriger »)
        return {"taux": None, "niveau": niveau_cas(r), "statut": CT.LIBELLES[r["statut"]],
                "gouvernant": f"{etat['cas'][i].get('nom') or f'Cas {i + 1}'}"}
    # (07/12/2026, relecture) le point se nomme comme le moteur le nomme (``critiques[0].nom`` : « haut, gauche, bout
    # libre ») — la bulle, la note PDF et ce résumé (.stab, accueil) disaient chacun autre chose
    crit = (r.get("critiques") or [{}])[0].get("nom")
    nom_pt = crit or f"{_chaine_de(r).get(g['cordon'], g['cordon'])}, {g['position']}"
    return {"taux": None if r["statut"] == CT.A_CORRIGER else AFF.taux_nombre(r["taux_max"]), "niveau": niveau_cas(r),
            "statut": CT.LIBELLES[r["statut"]], "gouvernant": f"{etat['cas'][i].get('nom') or f'Cas {i + 1}'} · {nom_pt}"}


def _pastille_note(resultats: List[Dict]) -> str:
    """La pastille d'état de la NOTE (dès deux cas) : le statut le plus grave de ses cas (``controles.le_plus_grave``),
    écrit par le composant partagé (``C.statut``) avec le libellé du moteur."""
    st = CT.le_plus_grave(r.get("statut", CT.IMPOSSIBLE) for r in resultats)
    niv = NIVEAUX_STATUT.get(st, "p")
    return C.statut(niv).replace(C.STATUTS[niv][1], CT.LIBELLES[st], 1)


def elements(etat: Dict, resultats: List[Dict]) -> str:
    """Rien : les cas de la note sont la LIGNE de l'élément, en tête de la colonne de gauche (``arbre``)."""
    return ""


def _ligne_methode(res: Dict) -> Tuple[str, str]:
    """Le pied du résultat : la méthode et son acier (la ligne grise de la carte RÉSULTAT de l'écran Streamlit)."""
    m = res["methode"]
    ac = res["acier"] or {"nuance_ref": "—"}
    if m.mode == K.ELS:
        return (f"ELS du bureau · k = {C.nb(m.k, 3)}", f"τ<sub>adm</sub>{C.NBSP}={C.NBSP}{C.fr(K.tau_adm_bureau(m.k, m.g), 1)}{C.NBSP}N/mm²")
    return (f"Eurocode {CRITERES[m.ec].split(' (')[0]} · {C.esc(ac['nuance_ref'])}", f"γ<sub>M2</sub>{C.NBSP}={C.NBSP}{C.nb(m.gamma_M2)}")


def _efforts_saisis(cas: Dict) -> List[Tuple[str, float, str]]:
    """Les efforts saisis NON NULS du cas : (symbole du moteur — « V_z » —, valeur, unité), dans l'ordre de l'écran."""
    return [(lib.split(" (")[0], float(cas["efforts"][cle]), unite) for cle, lib, unite, _ in CF.EFFORTS[cas["config"]]
            if cas["efforts"].get(cle)]


def _entete(cas: Dict, res: Dict, v: Dict) -> str:
    """L'en-tête technique d'une vue : son titre ; la configuration ; la méthode et son coefficient ; à droite les efforts
    saisis (non nuls) ; ce qu'on lit sur le dessin quand ce n'est pas la configuration elle-même."""
    cfg = cas["config"]
    lib = f"{cfg} · {CF.CONFIGS[cfg]['libelle']}"
    meth, coef = _ligne_methode(res)
    bande = [(sym.partition("_")[0], sym.partition("_")[2], x, u) for sym, x, u in _efforts_saisis(cas)]
    return E.entete(v["titre"], C.esc(lib), [f"{_texte(meth)} · {_texte(coef)}"], bande or None,
                    "" if v.get("legende") == lib else v.get("legende", ""))


# ------------------------------------------------------------------ la note PDF
# (NA4 4/7, 13/12/2026) la note au gabarit A3 des notes acier (acier/soudures/note.py) : la garde, puis la note de chaque
# cas — son croquis est la scène de l'écran (croquis.py), ses lignes celles du moteur (developpement.py) ; le générateur
# fait lui-même le document entier (``generer_document`` : api_web/note_cas.py). Avant : la note « à la main » du
# 07/12/2026, une feuille A4 et ses annexes par cas. L'identification imprimée est celle de la note du site (celle de
# l'état, « identification », venue de Streamlit, ne s'imprime pas et ne se montre plus)
NOTE = NC.Generateur("acier.soudures.note", "Soudures", None,
                     ("acier/soudures/note.py", "acier/soudures/note_a3_textes.py", "acier/soudures/note_a3_vues.py",
                      "acier/soudures/developpement.py", "acier/soudures/note_calcul.py", "acier/soudures/croquis.py")
                     + NC.KIT_A3)


def telecharger(etat: Dict, quoi: str, infos: Optional[Dict] = None) -> Optional[Dict]:
    """« note_pdf » : la note de calcul PDF de TOUTE la note (la garde, puis chaque cas au gabarit A3), faite par le
    générateur du module (``NOTE``) ; ``infos`` : le nom, le chantier, l'indice et la date de la note du site."""
    if quoi != "note_pdf":
        return None
    return NC.fichier(NOTE, etat, infos)


# ------------------------------------------------------------------ les sélecteurs : la gorge, le profilé
def choisir_section(etat: Dict, role: str, nom: str) -> None:
    """La ligne choisie dans un sélecteur : une gorge (« a = 6 mm ») ou un profilé du catalogue."""
    cas = _cas(etat)
    if role == "profil":
        msg = modifier(etat, ["params", "profil"], nom)
        if msg:
            raise ValueError(msg)
        return
    res = ET.verifier(cas)
    info = _info_role(cas, res, role)
    # la ligne du sélecteur se nomme « a = 6 mm » (``_nom_gorge``) ; un nombre seul est aussi lu
    m = re.fullmatch(r"(?:[A-Za-z]\w*\s*=\s*)?(-?\d+(?:[.,]\d+)?)(?:\s*mm)?", str(nom).strip())
    if info is None or m is None:
        raise ValueError(f"choix inconnu : {role} = {nom}")
    msg = modifier(etat, info["chemin"], m.group(1))
    if msg:
        raise ValueError(msg)


def _nom_gorge(info: Dict, v: float) -> str:
    return f"{info['sym'].split('_')[0]} = {C.nb(v)} mm"


def selecteur(etat: Dict, role: str, familles: Optional[Sequence[str]] = None, froid: bool = True) -> str:
    """Le sélecteur d'une gorge (chaque gorge recalculée, la plus petite qui tient ★) ou du profilé soudé (C5, C6 :
    chaque profilé de la famille recalculé, le plus léger qui tient ★), triés par ordre de grandeur."""
    cas = _cas(etat)
    if role == "profil":
        return _selecteur_profil(cas, familles)
    if role.startswith("gorges:"):
        return gorges_proposees(cas, role.split(":", 1)[1])
    res = ET.verifier(cas)
    info = _info_role(cas, res, role)
    if info is None:
        raise ValueError(f"sélecteur inconnu : {role}")
    cands = candidats_gorge(cas, info)
    amax = gorge_max(cas, info, res)
    opt = next((c for c in cands if c["tient"]), None)
    rows = []
    for c in cands:
        if c["taux"] is None:
            continue
        g = c["gouvernant"] or {}
        # la pastille dit le taux écrit par la règle du module (``_pct``) : un texte dans sa couleur (``etat``)
        rows.append({"nom": _nom_gorge(info, c["valeur"]), "col": C.fr(c["A_w"] or 0, 0), "taux": None, "etat": _pct(c["taux"]),
                     "niveau": C.niveau(c["taux"]), "cur": abs(c["valeur"] - float(info["valeur"])) < 1e-9, "opt": opt is not None and c is opt,
                     "prop": (f"{_nom_gorge(info, c['valeur'])} · A<sub>w</sub> = {C.fr(c['A_w'] or 0, 0)} mm² · η = {_pct(c['taux'])}"
                              + (" · un cordon ne compte pas (gorge &lt; 3 mm ou trop court)" if c["exclus"] else "")
                              + (f" · au-delà de 0,7·t<sub>min</sub> = {C.fr(amax, 1)} mm ({C.esc(CT.BORNE_GORGE)})" if c.get("au_dela") else "")
                              + (f" · {C.esc(_chaine_de_point(cas, info, c['valeur'], g))}" if g else ""))})
    noms = [r["nom"] for r in rows]
    i_c = next((i for i, r in enumerate(rows) if r["cur"]), 0)
    i_o = next((i for i, r in enumerate(rows) if r["opt"]), i_c)
    quoi = "Pénétration" if info["sym"].startswith("p") else "Gorge"
    cibles = ", ".join(info["chaines"]) or info.get("el", "")
    del noms
    borne = (f" · proposées jusqu'à 0,7·t<sub>min</sub> = {C.fr(amax, 1)} mm ({C.esc(CT.BORNE_GORGE)})" if amax is not None else "")
    return C.selecteur(role, f"{quoi} · {C.esc(cibles)}", "triées par épaisseur · chaque ligne recalculée · un clic la retient" + borne, "", rows,
                       max(0, min(i_o, i_c) - 4), "mm² de gorges", etoile=f"la plus petite {quoi.lower()} qui tient")


def _chaine_de_point(cas: Dict, info: Dict, v: float, g: Dict) -> str:
    """Le cordon et le point gouvernants d'une ligne du sélecteur de gorge."""
    return f"gouvernant : {g.get('cordon', '')}, {g.get('position', '')}"


def _selecteur_profil(cas: Dict, familles: Optional[Sequence[str]]) -> str:
    cfg = cas["config"]
    if cfg not in GROUPES_PROFIL:
        raise ValueError("pas de profilé dans cette configuration")
    groupe = GROUPES_PROFIL[cfg]
    cur = cas["params"].get("profil")
    rec = CAT.par_nom().get(cur)
    fams = [f for f in (familles or []) if f in _familles(groupe)] or ([rec["famille"]] if rec else _familles(groupe)[:1])
    cands = []
    for nom, r in CAT.par_nom().items():
        if r["famille"] not in fams:
            continue
        c = copy.deepcopy(cas)
        c["params"]["profil"] = nom
        rr = ET.verifier(c)
        if rr["statut"] == ET.REFUS:
            continue
        cands.append((r["masse"], nom, rr["taux_max"], r))
    cands.sort(key=lambda x: (x[0], x[1]))
    best = next((x for x in cands if x[2] <= 1.0), None)

    def prop(r):
        dims = (f"d × t = {C.nb(r['d'])} × {C.nb(r['t'])} mm" if r.get("d") else
                f"h × b = {C.nb(r['h'])} × {C.nb(r['b'])} mm · " + (f"t = {C.nb(r['t'])} mm" if r.get("t") else
                                                                f"t<sub>w</sub> = {C.nb(r['tw'])} · t<sub>f</sub> = {C.nb(r['tf'])} mm"))
        return f"{C.esc(r['nom'])} · {dims} · {C.fr(r['masse'], 1)} kg/m · {C.esc(FA.FAMILLES[r['famille']].get('norme', ''))}"
    rows = [{"nom": nom, "col": C.fr(masse, 1), "taux": None, "etat": _pct(t), "niveau": C.niveau(t), "cur": nom == cur,
             "opt": best is not None and nom == best[1], "prop": prop(r)} for masse, nom, t, r in cands]
    noms = [x[1] for x in cands]
    i_c = noms.index(cur) if cur in noms else 0
    i_o = noms.index(best[1]) if best else i_c
    filtres = "".join(f'<button type="button" class="fchip{" on" if f in fams else ""}" data-famille="{C.esc(f)}">{C.esc(f)}</button>'
                      for f in _familles(groupe))
    return C.selecteur("profil", "Profilé soudé · même soudure" if cfg == "C5" else "Tube soudé · même soudure",
                       "triés par masse · chaque profilé recalculé avec les mêmes cordons · un clic le retient", filtres, rows,
                       max(0, min(i_o, i_c) - 4), "kg/m")


# ====================================================================== L'ÉCRAN « PHRASE » (04/12/2026, chantier RS5)
# La disposition « phrase » (site/web/js/soudures.js ; spécification de l'écran, docs/acier/SOUDURES_SITE.md) : la phrase et
# ses éditeurs (api_web/soudures_phrase.py), le dessin (api_web/soudures_dessin.py, la scène acier/soudures/scene.py), la
# carte (api_web/soudures_carte.py). L'état reste celui du moteur (des cas) ; l'écran y ajoute, par cas, ``ecran`` :
# {"neuf" (la feuille des préréglages, sans cas par défaut), "charge_absente" (« charge ? » : la charge n'est pas posée —
# distinct d'une charge nulle), "gorge" (« par_cordon »), "vue" (les réglages de la vue Efforts)}. Les gabarits C1 … C7 et
# les cordons libres gardent leurs champs aux chemins de l'écran Streamlit (la parité des champs est gardée).
from acier.soudures import personnaliser as PS  # noqa: E402
from acier.soudures import prereglages as PR  # noqa: E402
from acier.soudures import scene as SCN  # noqa: E402
from acier.soudures import topologie as TP  # noqa: E402

from . import soudures_carte as SCT  # noqa: E402
from . import dessin_formats as DF  # noqa: E402
from . import soudures_dessin as SD  # noqa: E402
from . import soudures_phrase as SP  # noqa: E402

NOUVEAUX_CHEMINS = ("prereglage", "deux_plats", "bords", "dims", "passes", "angles", "a", "gorge", "plats", "position", "R", "profil",
                    "pose", "soudure", "arcs", "vue", "doublons", "referentiel", "charge", "recouvrement")
EFFORTS_CHANTIER = ("FX", "FY", "FZ", "MX", "MY", "MZ")
EFFORTS_ZERO = {"N": 0.0, "Vx": 0.0, "Vy": 0.0, "Mx": 0.0, "My": 0.0, "Mz": 0.0}
DIM_MIN = 20.0                   # mm : la plus petite dimension d'un plat de préréglage
TOILE_MAX = 4000                 # px : une toile plus grande est ramenée (une requête absurde ne dessine pas un SVG géant)


def cas_neuf(nom: str, methode: Optional[Dict] = None) -> Dict:
    """Un cas NEUF : la feuille des préréglages s'ouvre, aucun cordon, aucune charge (décision § 18.2 : sans cas par défaut)."""
    c = ET.nouveau_cas("C8", nom)
    c["params"] = {"elements": [], "xR": 0.0, "yR": 0.0, "zR": 0.0, "nuance_A": "S235", "nuance_B": "S235"}
    c["efforts"] = dict(EFFORTS_ZERO)
    c["ecran"] = {"neuf": True, "charge_absente": True}
    if methode:
        c["methode"] = copy.deepcopy(methode)
    return c


def _ecran(cas: Dict) -> Dict:
    return cas.setdefault("ecran", {})


def controler_ecran(cas: Dict) -> None:
    """Ce que l'écran garde dans un cas (``ecran``) : des cases et des choix connus ; sinon la note est refusée."""
    ec = cas.get("ecran")
    if ec is None:
        return
    if not isinstance(ec, dict):
        raise ValueError(f"{cas.get('nom')} : réglages de l'écran illisibles")
    for k in ("neuf", "charge_absente"):
        if k in ec and not isinstance(ec[k], bool):
            raise ValueError(f"{cas.get('nom')} : {k} = « {_lu(ec[k])} » (oui ou non)")
    v = ec.get("vue")
    if v is not None and (not isinstance(v, dict) or v.get("piece", "ame") not in ("ame", "plat") or v.get("observateur", "+z") not in ("+z", "-z")):
        raise ValueError(f"{cas.get('nom')} : réglages de la vue des efforts illisibles")


def _ecran_coherent(cas: Dict) -> None:
    """(07/12/2026) Les réglages de l'écran rendus cohérents avec le cas : « neuf » ne vaut que pour un cas C8 sans aucun
    cordon (la feuille des préréglages) ; « charge à poser » ne vaut que si toutes les composantes sont nulles. Une note
    venue d'un autre chemin que l'écran (un gabarit posé par le moteur, un fichier retouché) ne reste pas « neuve » avec
    ses cordons, ni « sans charge » avec ses efforts — l'écran disait alors « Pièce à choisir » sur une console calculable."""
    ec = cas.get("ecran")
    if not isinstance(ec, dict):
        return
    if ec.get("charge_absente") and not ec.get("neuf") and cas.get("efforts") == CF.EFFORTS_DEFAUT.get(cas.get("config")):
        # (une note enregistrée avant le 24/12/2026, CROI-07 : une tuile, puis un gabarit, et la charge d'exemple que personne n'a saisie)
        cas["efforts"] = {k: 0.0 for k in cas["efforts"]}
    if ec.get("neuf") and (cas.get("config") != "C8" or (cas.get("params") or {}).get("elements")):
        ec.pop("neuf")
    if ec.get("charge_absente"):
        efforts = [cas.get("efforts") or {}] + [pl.get("efforts") or {} for pl in ((cas.get("params") or {}).get("deux_plats") or {}).get("plats") or []]
        if any(isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0 for e in efforts for v in e.values()):
            ec["charge_absente"] = False


def _regenerer(cas: Dict, dims: Optional[Dict] = None) -> None:
    """Les bords du préréglage refaits (les dimensions ``dims`` changées), l'état de chacun gardé (``prereglages``)."""
    p = cas["params"]
    nv = PR.regenerer(p, dims or {})
    p["elements"], p["prereglage"] = nv["elements"], nv["prereglage"]
    for k in ("tB", "produit_B"):
        if k in nv:
            p[k] = nv[k]


def _en_cordons_libres(cas: Dict) -> Dict:
    """Un cas (un gabarit, un préréglage) en cordons libres, mêmes cordons et même charge (``personnaliser``)."""
    c = PS.personnaliser(cas)
    if (c["params"].get("repere") or "") == "chantier":
        # (un montant posé : ses efforts du chantier ramenés au joint — les cordons libres n'ont pas de pose)
        try:
            eff, ref = PS.efforts_c8(cas)
            c["efforts"] = eff
            c["params"].update(ref)
        except (ValueError, KeyError):
            pass
        for k in ("repere", "pose", "inclinaison", "base"):
            c["params"].pop(k, None)
    c["params"].pop("prereglage", None)
    # (le bord NON SOUDÉ d'une tuile ne devient pas un cordon : relecture du 24/12/2026 — il gardait une carte et une gorge sans effet)
    c["params"]["elements"] = [el for el in c["params"].get("elements") or [] if LB.est_actif(el)]
    for el in c["params"]["elements"]:
        el.pop("arete", None)
        el.pop("portion", None)
    c["ecran"] = {"charge_absente": SP.charge_absente(cas)}
    return c


def _lire_deux_plats(etat: Dict) -> None:
    """Une note d'avant le 24/12/2026 : « Personnaliser » deux plats laissait leur partage CACHÉ dans les cordons libres, la
    charge montrée n'était pas la charge calculée (SOUD-19). Relue, elle dit ce que ses cordons portent (``deux_plats.
    separer``) : même calcul, un cas par plat différent, ouvert sur celui qui gouverne. Un partage refusé reste « à
    corriger » : la carte propose les efforts de chaque plat."""
    for cas in list(etat["cas"]):
        if DP.reglage(cas) and SP.sorte(cas) != "plat":
            try:
                _remplacer(etat, cas, *DP.separer(cas))
            except (ValueError, KeyError):
                continue


def _poser_tuile(etat: Dict, cas: Dict, tuile: str) -> None:
    """Une tuile de « Où sont les cordons » : la pièce et ses cordons, aux valeurs par défaut des générateurs du moteur ;
    la charge (le torseur du joint) et la méthode du cas sont gardées ; une note neuve n'a aucune charge."""
    if tuile == "perso":
        s = SP.sorte(cas)
        if s == "neuf":
            c = ET.nouveau_cas("C8", cas.get("nom"))
            c["methode"] = copy.deepcopy(cas["methode"])
            c["efforts"] = dict(EFFORTS_ZERO)
            c["ecran"] = {"charge_absente": True}
            cs = [c]
        else:
            try:
                cs = [_en_cordons_libres(x) for x in DP.separer(cas)]      # (deux plats : un cas par plat différent)
            except ValueError as e:
                raise _Refus(f"Personnaliser : {e}") from None
        for c in cs:
            c.setdefault("referentiel", copy.deepcopy(cas.get("referentiel") or RF.defaut()))
        _remplacer(etat, cas, *cs)
        return
    if tuile not in SP.TUILE_MOTEUR:
        raise _Refus(f"Préréglage inconnu : « {tuile} »")
    nom = SP.TUILE_MOTEUR[tuile]
    avant = SP.sorte(cas)
    p0 = cas.get("params") or {}
    dims = None
    if nom in PR.PLATS:
        d0 = (p0.get("prereglage") or {}).get("dims") or {}
        dims = {"e": d0.get("e", PR.E_DEFAUT) if avant == "plat" else PR.E_DEFAUT, "dy": d0.get("dy", 0.0) if avant == "plat" else 0.0}
    try:
        c = PR.appliquer(cas if avant != "neuf" else dict(cas, config="C8"), nom, dims)
    except ValueError as e:
        raise _Refus(str(e)) from None
    c["nom"] = cas.get("nom") or c.get("nom")
    p = c["params"]
    absente = SP.charge_absente(cas) or avant == "neuf"
    if nom in PR.PLATS:
        p["xR"], p["yR"] = 0.0, 0.0
        if avant == "plat" and p0.get("deux_plats"):
            p["deux_plats"] = copy.deepcopy(p0["deux_plats"])
        c["efforts"] = dict(EFFORTS_ZERO, **{k: float(v or 0.0) for k, v in (c.get("efforts") or {}).items() if k in EFFORTS_ZERO})
    else:
        p.update({"repere": "chantier", "pose": p0.get("pose", "debout") if avant in ("tube", "profil") else "debout", "xR": 0.0, "yR": 0.0})
        if avant in ("tube", "profil"):
            for k in ("inclinaison", "base", "zR", "efforts_en"):
                if k in p0:
                    p[k] = copy.deepcopy(p0[k])
            c["efforts"] = dict(EFFORTS_ZERO, **{k: float((cas.get("efforts") or {}).get(k, 0.0) or 0.0) for k in EFFORTS_CHANTIER})
        else:
            p["zR"] = 0.0
            p.pop("efforts_en", None)
            c["efforts"] = dict(EFFORTS_ZERO, **{k: 0.0 for k in EFFORTS_CHANTIER})
            absente = True
    for k in ("nuance_A", "nuance_B"):
        p.setdefault(k, p0.get(k, "S235"))
    c["ecran"] = {"charge_absente": bool(absente), "vue": copy.deepcopy(_ecran(cas).get("vue") or {})}
    _remplacer(etat, cas, c)


def _remplacer(etat: Dict, cas: Dict, *neufs: Dict) -> None:
    """Le cas remplacé par un autre, ou par deux (un par plat) : ouvert, c'est alors celui qui gouverne qui s'ouvre."""
    i = next(k for k, c in enumerate(etat["cas"]) if c is cas)
    for neuf in neufs:
        for k in ("origine",):
            if k in cas and k not in neuf:
                neuf[k] = copy.deepcopy(cas[k])
    etat["cas"][i:i + 1] = list(neufs)
    if len(neufs) > 1:
        if etat["actif"] == i:
            etat["actif"] = i + DP.gouvernant([ET.verifier(c, False) for c in neufs])
        elif etat["actif"] > i:
            etat["actif"] += len(neufs) - 1


def _el_par_id(cas: Dict, ident: str) -> Dict:
    for el in cas["params"].get("elements") or []:
        if str(el.get("id")) == str(ident):
            return el
    raise _Refus(f"Bord inconnu : « {ident} »")


def _info_bord(cas: Dict, ident: str, on: bool) -> C.Info:
    """La notice brève d'un bord soudé ou décoché : « Cordon droit décoché (gardé) → dessus et dessous, 22,7 % »."""
    nom = SP.NOMS_BORDS.get(ident, ident)
    forme = SP.nom_forme_plat(cas)
    if SP.charge_absente(cas):
        fin = "charge à poser"
    else:
        r = ET.verifier(cas)
        fin = r.get("taux_texte") or CT.LIBELLES.get(r.get("statut"), "")
    return C.Info(f"Cordon {nom} {'soudé' if on else 'décoché (gardé)'} → {forme}, {fin}")


def _ecrire_phrase(etat: Dict, chemin: List, valeur) -> Optional[C.Info]:
    """Les saisies de l'écran « phrase » (``NOUVEAUX_CHEMINS``) : un chemin, une valeur — le moteur relit, recalcule."""
    cas = _cas(etat)
    t = chemin[0]
    if t == "prereglage":
        avant, plats = None, SP.deux_plats(cas)
        if str(valeur) == "perso" and SP.sorte(cas) not in ("neuf", "libre") and not SP.charge_absente(cas):
            avant = ET.verifier(cas).get("taux_texte")
        _poser_tuile(etat, cas, str(valeur))
        if avant:
            # (spécification § 8.5) la notice de « Personnaliser » : les cordons repris et le taux, celui du moteur avant et
            # après — « identique » se lit sur les deux textes, rien n'est recalculé ici
            neuf = _cas(etat)
            n = sum(1 for el in neuf["params"].get("elements") or [] if LB.est_actif(el))
            apres = ET.verifier(neuf).get("taux_texte")
            return C.Info(f"Personnalisé : {n} cordon{'s' if n > 1 else ''} repris, taux {apres or '—'}"
                          + (" (identique)" if apres == avant else f" (avant {avant})")
                          + {DP.SYMETRIE: ", sous la charge d'un plat", DP.PAR_PLAT: ", un cas par plat"}.get(plats, ""))
        return None
    s = SP.sorte(cas)
    p = cas["params"]
    ec = _ecran(cas)
    if t == "vue" and len(chemin) == 2:
        v = ec.setdefault("vue", {})
        k = chemin[1]
        if k == "piece":
            v["piece"] = "plat" if v.get("piece", "ame") == "ame" else "ame"
        elif k == "observateur":
            v["observateur"] = "-z" if v.get("observateur", "+z") == "+z" else "+z"
        elif k in ("direct", "moment"):
            v[k] = str(valeur) == "1"
        else:
            raise _Refus(f"Réglage de vue inconnu : {k}")
        return None
    if t == "referentiel" and chemin[1:] == ["edition"]:
        if str(valeur) not in RF.EDITIONS:
            raise _Refus(f"Édition inconnue : « {valeur} »")
        cas.setdefault("referentiel", RF.defaut())["edition"] = str(valeur)
        return None
    if t == "doublons" and len(chemin) == 3:
        _corriger_doublon(cas, int(chemin[1]), chemin[2])
        return None
    if t == "recouvrement" and len(chemin) == 1:
        # (D8) la réponse à la question du moteur sur un cordon long (``controles.joint_long``), oui ou non — rien d'autre
        # (24/12/2026, SOUD-05 : la longueur et la gorge du moment y étaient écrites, et βLw ne les quittait plus)
        on = C.lire_bool(valeur)
        if on is None or cas.get("config") != "C8" or s == "neuf":
            raise _Refus("Recouvrement : oui ou non (cordons libres)")
        if on and not (ET.verifier(cas).get("pieces") or {}).get("longs"):
            raise _Refus("Aucun cordon plus long que 150·a : la question du recouvrement ne se pose pas")
        p["recouvrement"] = bool(on)
        return None
    if t == "charge" and chemin[1:] == ["enG"]:
        if s == "neuf":
            raise _Refus("Choisir d'abord où sont les cordons")
        on = C.lire_bool(valeur)
        if on is None:
            raise _Refus("Charge en un point ou réduite en G")
        if on:
            p["efforts_en"] = "G"
        elif p.get("efforts_en") == "G":
            p["efforts_en"] = "R"                  # (absent ou « R » : la charge en un point, le défaut — rien ne change)
        return None
    if t == "a" and len(chemin) == 1:
        a = _nombre(valeur, 3.0, unite="mm")
        ec.pop("gorge", None)
        if s == "tube" or s == "profil":
            d = p["prereglage"]["dims"]
            d["a"] = a
            for ar in d.get("arcs") or []:
                ar["a"] = a
            _regenerer(cas)
        elif s == "plat":
            d = p["prereglage"]["dims"]
            for k in ("a", "a_haut", "a_vert", "a_bas"):
                if k in d:
                    d[k] = a
            for el in p["elements"]:
                el["a"] = a
        else:
            if not p.get("elements"):
                raise _Refus("Aucun cordon")
            if not _a_gorge(p):
                raise _Refus(SANS_GORGE)
            for el in _a_gorge(p):
                el["a"] = a
        return None
    if t == "gorge" and chemin[1:] == ["mode"]:
        if valeur == "par_cordon":
            ec["gorge"] = "par_cordon"
        else:
            ec.pop("gorge", None)
            soudes = [el for el in _a_gorge(p) if LB.est_actif(el)]
            if soudes:
                a = float(soudes[0]["a"])
                if s in ("tube", "profil"):
                    # (07/12/2026) la gorge d'un tube ou d'un profilé est une DIMENSION (``prereglages.ETAT_BORD_TUBE``)
                    d = p["prereglage"]["dims"]
                    d["a"] = a
                    for ar in d.get("arcs") or []:
                        ar["a"] = a
                    _regenerer(cas)
                else:
                    for el in _a_gorge(p):
                        el["a"] = a
        return None
    if s == "plat":
        return _ecrire_plat(cas, chemin, valeur)
    if s in ("tube", "profil"):
        return _ecrire_tube(cas, chemin, valeur)
    if t == "deux_plats" and chemin[1:] == ["mode"] and valeur == DP.PAR_PLAT and DP.reglage(cas):
        # (la carte d'un partage refusé, dans une note d'avant : un cas par plat, sous les efforts que le moteur propose)
        p["deux_plats"] = {"mode": DP.PAR_PLAT, "plats": DP.proposer_par_plat(cas)}
        _remplacer(etat, cas, *DP.separer(cas))
        return C.Info("Un cas par plat : " + " et ".join(DP.NOMS) + ", leurs efforts à compléter")
    if s == "libre" and t == "R":                 # (le point de charge glissé sur le dessin : ses x et y dans le plan du joint)
        try:
            p["xR"], p["yR"] = float(valeur[0]), float(valeur[1])
        except (TypeError, ValueError, IndexError, KeyError):
            raise _Refus("Point de charge illisible") from None
        return None
    if s == "libre" and t == "position":
        raise _Refus("Le point de charge des cordons libres : x, y et z de R")
    raise _Refus(f"Champ inconnu pour ce cas : {'/'.join(str(c) for c in chemin)}")


def _ecrire_plat(cas: Dict, chemin: List, valeur) -> Optional[C.Info]:
    p = cas["params"]
    d = p["prereglage"]["dims"]
    nom = p["prereglage"]["nom"]
    t = chemin[0]
    if t == "bords" and len(chemin) == 3:
        el = _el_par_id(cas, chemin[1])
        k = chemin[2]
        if k == "actif":
            on = C.lire_bool(valeur)
            if on is None:
                raise _Refus("Soudé : oui ou non")
            el["actif"] = bool(on)
            if not on:
                # (un angle avec un bord décoché n'existe plus : la passe de ses voisins est refaite)
                TP.toutes_passes(p, all(a["continu"] for a in TP.angles(p)) and bool(TP.angles(p)))
            _regenerer(cas)
            return _info_bord(cas, chemin[1], bool(on))
        if k == "a":
            el["a"] = _nombre(valeur, 3.0, unite="mm")
            _ecran(cas)["gorge"] = "par_cordon"
            return None
        if k in ("longueur", "debut"):
            if valeur in (None, "") and k == "longueur":
                el.pop("portion", None)
                el.pop("arete", None)
            else:
                ar = el.get("arete") or el
                Lb = math.hypot(float(ar["x2"]) - float(ar["x1"]), float(ar["y2"]) - float(ar["y1"]))
                po = el.setdefault("portion", {})
                v = _nombre(valeur, 0.0 if k == "debut" else 1.0, unite="mm", maxi=round(Lb, 6))      # (au plus l'arête : ce qui est écrit est déposé)
                po[k] = v
                if k == "longueur":
                    po.pop("debut", None)
            _regenerer(cas)
            return None
    if t == "dims" and len(chemin) == 2 and chemin[1] in ("l_haut", "l_bas", "h", "b"):
        if chemin[1] in ("l_haut", "l_bas") and nom not in ("c_gauche", "c_droit") or chemin[1] == "b" and nom in ("c_gauche", "c_droit"):
            raise _Refus(f"Dimension inconnue pour ce plat : {chemin[1]}")
        _regenerer(cas, {chemin[1]: _nombre(valeur, DIM_MIN, unite="mm")})
        return None
    if t == "passes":
        if valeur not in ("separees", "continue"):
            raise _Refus("Passes : séparées ou continue")
        TP.toutes_passes(p, valeur == "continue")
        return None
    if t == "angles" and len(chemin) == 2:
        a = next((x for x in TP.angles(p) if x["id"] == chemin[1]), None)
        if a is None:
            raise _Refus(f"Angle inconnu : « {chemin[1]} »")
        TP.basculer_angle(p, *a["elements"])
        return None
    if t == "position" and len(chemin) == 2:
        if chemin[1] == "e":
            _regenerer(cas, {"e": _nombre(valeur, unite="mm")})
        elif chemin[1] == "dy":
            _regenerer(cas, {"dy": 0.0 if valeur in (None, "") else _nombre(valeur, unite="mm")})
        elif chemin[1] == "z":
            p["zR"] = 0.0 if valeur in (None, "") else _nombre(valeur, unite="mm")
        else:
            raise _Refus(f"Position inconnue : {chemin[1]}")
        return None
    if t == "R":
        try:
            x, y = float(valeur[0]), float(valeur[1])
        except (TypeError, ValueError, IndexError, KeyError):
            raise _Refus("Point de charge illisible") from None
        sg = 1.0 if nom == "c_droit" else -1.0
        _regenerer(cas, {"e": round(float(d.get("e", 0.0)) + sg * x, 4), "dy": round(float(d.get("dy", 0.0) or 0.0) + y, 4)})
        return None
    if t == "deux_plats" and chemin[1:] == ["mode"]:
        if valeur == "un":
            p.pop("deux_plats", None)
        elif valeur == "symetrie":
            p["deux_plats"] = {"mode": DP.SYMETRIE, "symetrie_etablie": True}
        elif valeur == "par_plat":
            base = copy.deepcopy(cas)
            base["params"].pop("deux_plats", None)
            p["deux_plats"] = {"mode": DP.PAR_PLAT, "plats": DP.proposer_par_plat(base)}
            _ecran(cas)["charge_absente"] = False
        else:
            raise _Refus(f"Deux plats : « {valeur} » inconnu")
        return None
    if t == "plats" and len(chemin) == 3:
        dp = p.get("deux_plats") or {}
        plats = dp.get("plats") or []
        i = int(chemin[1])
        if dp.get("mode") != DP.PAR_PLAT or not 0 <= i < len(plats) or chemin[2] not in EFFORTS_ZERO:
            raise _Refus("Efforts d'un plat : inconnu")
        plats[i]["efforts"][chemin[2]] = 0.0 if valeur in (None, "") else _nombre(valeur)
        return None
    raise _Refus(f"Champ inconnu pour un plat : {'/'.join(str(c) for c in chemin)}")


def _ecrire_tube(cas: Dict, chemin: List, valeur) -> Optional[C.Info]:
    p = cas["params"]
    d = p["prereglage"]["dims"]
    nom = p["prereglage"]["nom"]
    t = chemin[0]
    if t == "profil":
        rec = CAT.par_nom().get(str(valeur))
        fams = SP.FAMILLES_TUBE if nom == "tube" else SP.FAMILLES_PROFIL
        if rec is None or rec["famille"] not in fams:
            raise _Refus(f"Profilé inconnu ici : « {valeur} »")
        if d.get("arcs") and not PR.est_rond(str(valeur)):
            _regenerer(cas, {"profil": str(valeur), "arcs": None, "opposes": False})
            return C.Info(f"{SP.nom_profil(str(valeur))} : soudé tout autour (des arcs : un tube rond seulement)")
        _regenerer(cas, {"profil": str(valeur)})
        return None
    if t == "pose":
        if len(chemin) == 1:
            if valeur == "incline":
                p["pose"] = "debout"
                p["inclinaison"] = {"axe": "Y", "angle": float((p.get("inclinaison") or {}).get("angle") or 30.0)}
                p.pop("base", None)
            elif valeur in ("debout", "paroi", "sous_face"):
                p["pose"] = valeur
                p.pop("inclinaison", None)
                p.pop("base", None)
            elif valeur == "perso":
                # (07/12/2026, cahier § 3) l'orientation libre : on part de l'axe de la pose d'avant ; la base est celle que
                # le moteur construit sur l'axe (``configurations.base_depuis_axe``) — l'axe saisi est gardé pour l'écran
                try:
                    axe = [round(x, 6) + 0.0 for x in CF.base_joint(p)["n"]]
                except ValueError:
                    axe = [0.0, 0.0, 1.0]
                p["pose"] = "perso"
                p["base"] = dict(CF.base_depuis_axe(axe), axe=axe)
                p.pop("inclinaison", None)
            else:
                raise _Refus(f"Pose inconnue : « {valeur} »")
            return None
        if chemin[1:] == ["angle"]:
            p["inclinaison"] = {"axe": "Y", "angle": _nombre(valeur, -90.0, maxi=90.0)}
            return None
        if len(chemin) == 3 and chemin[1] == "axe" and chemin[2] in ("X", "Y", "Z"):
            if p.get("pose") != "perso":
                raise _Refus("L'axe se règle en orientation libre")
            axe = [float(x) for x in ((p.get("base") or {}).get("axe") or (p.get("base") or {}).get("n") or [0.0, 0.0, 1.0])]
            axe["XYZ".index(chemin[2])] = 0.0 if valeur in (None, "") else _nombre(valeur)
            try:
                p["base"] = dict(CF.base_depuis_axe(axe), axe=axe)
            except ValueError as e:
                raise _Refus(str(e)) from None
            return None
    if t == "position" and chemin[1:] == ["z"]:
        p["zR"] = _nombre(valeur, 0.0, unite="mm")
        return None
    if t == "soudure" and nom == "tube":
        if valeur == "tout":
            d["arcs"], d["opposes"] = None, False
        elif valeur == "arc":
            a0 = (d.get("arcs") or [{"centre": 90.0, "longueur": 40.0}])[0]
            d["arcs"], d["opposes"] = [dict(a0)], False
        elif valeur == "deux":
            a0 = (d.get("arcs") or [{"centre": 90.0, "longueur": 40.0}])[0]
            d["arcs"], d["opposes"] = [dict(a0)], True
        elif valeur == "repartis":
            # (07/12/2026, cahier § 3 : « n arcs répartis ») trois arcs comme le premier, à 120° ; le nombre se règle ensuite
            a0 = (d.get("arcs") or [{"centre": 90.0, "longueur": 40.0}])[0]
            d["arcs"], d["opposes"] = _repartis(a0, max(3, len(d.get("arcs") or []))), False
        else:
            raise _Refus(f"Soudure : « {valeur} » inconnue")
        _regenerer(cas)
        return None
    if t == "arcs" and nom == "tube":
        arcs = d.get("arcs") or []
        rec = CAT.par_nom().get(str(d.get("profil")))
        r = (rec or {}).get("d", 100.0) / 2.0
        if chemin[1:] == ["+"]:
            # un arc posé au dessin ({debut, fin} en degrés : l'appui long sur le pourtour) ; ou, au clavier (« + arc »),
            # un arc comme le dernier, au milieu de la plus grande partie libre du pourtour
            if isinstance(valeur, dict):
                try:
                    deb, fin = float(valeur["debut"]), float(valeur["fin"])
                except (TypeError, ValueError, KeyError):
                    raise _Refus("Arc illisible") from None
                if fin <= deb:
                    raise _Refus("Arc trop court")
                neuf = {"centre": (((deb + fin) / 2.0) % 360.0 + 360.0) % 360.0, "longueur": round(math.radians(fin - deb) * r, 1)}
            else:
                modele = dict(arcs[-1]) if arcs else {"longueur": 40.0}
                neuf = {k: v for k, v in modele.items() if k in ("longueur", "balayage", "a")}
                neuf["centre"] = _centre_libre(_arcs_poses(d), r) if arcs else 90.0
            arcs = _arcs_poses(d)                     # (l'opposé d'un arc « × 2 » devient un arc à lui : il reste soudé)
            arcs.append(neuf)
            d["arcs"], d["opposes"] = arcs, False
            _regenerer(cas)
            return None
        if chemin[1:] == ["n"]:
            n = int(_nombre(valeur, 1.0, entier=True, maxi=float(N_ARCS_MAX)))
            a0 = arcs[0] if arcs else {"centre": 90.0, "longueur": 40.0}
            d["arcs"], d["opposes"] = _repartis(a0, n), False
            _regenerer(cas)
            return None
        i = int(chemin[1])
        if not 0 <= i < len(arcs):
            raise _Refus("Arc inconnu")
        a = arcs[i]
        k = chemin[2]
        if k == "longueur":
            a["longueur"] = _nombre(valeur, 1.0, unite="mm")
            a.pop("balayage", None)
        elif k in ("balayage", "depart"):
            # (07/12/2026) l'arc dit par son départ et son balayage (le repli de l'éditeur, à 0,1° près) : la valeur
            # affichée, reprise telle quelle, ne change rien — l'arc n'est pas déplacé d'un arrondi
            bal = PR.balayage_arc(a, r)
            dep = (float(a.get("centre", 0.0) or 0.0) - bal / 2.0) % 360.0
            v = _nombre(valeur, 1.0 if k == "balayage" else None, maxi=360.0 if k == "balayage" else None, unite="°")
            if abs(v - round(bal if k == "balayage" else dep, 1)) < 1e-9:
                return None
            if k == "balayage":
                a["balayage"] = v
                a.pop("longueur", None)
                a["centre"] = ((dep + v / 2.0) % 360.0 + 360.0) % 360.0      # (le départ reste où il est)
            else:
                a["centre"] = ((v + bal / 2.0) % 360.0 + 360.0) % 360.0
        elif k == "centre":
            a["centre"] = ((_nombre(valeur) % 360.0) + 360.0) % 360.0
        elif k in ("debut", "fin"):
            demi = PR.balayage_arc(a, r) / 2.0
            c0 = float(a.get("centre", 0.0))
            autre = c0 + demi if k == "debut" else c0 - demi
            v = _nombre(valeur)
            bal = ((autre - v) if k == "debut" else (v - autre)) % 360.0
            if bal < 1.0:
                raise _Refus("Arc trop court")
            a["longueur"] = round(math.radians(bal) * r, 1)
            a.pop("balayage", None)                         # (l'arc se dit d'une seule façon, SOUD-15)
            a["centre"] = (((v + bal / 2.0) if k == "debut" else (autre + bal / 2.0)) % 360.0 + 360.0) % 360.0
        elif k == "a":
            a["a"] = _nombre(valeur, 3.0, unite="mm")
        elif k == "retirer":
            del arcs[i]
            if not arcs:
                d["arcs"], d["opposes"] = None, False
        else:
            raise _Refus(f"Champ d'arc inconnu : {k}")
        _regenerer(cas)
        return None
    raise _Refus(f"Champ inconnu pour un tube : {'/'.join(str(c) for c in chemin)}")


N_ARCS_MAX = 12                  # arcs répartis : au plus (au-delà, « tout autour » ou des tronçons)


def _repartis(a0: Dict, n: int) -> List[Dict]:
    """n arcs comme ``a0`` (sa longueur ou son balayage, sa gorge), répartis à 360/n degrés à partir de son centre."""
    base = {k: v for k, v in a0.items() if k in ("longueur", "balayage", "a")}
    c0 = float(a0.get("centre", 90.0) or 0.0)
    return [dict(base, centre=round((c0 + k * 360.0 / n) % 360.0, 6)) for k in range(n)]


def _arcs_poses(d: Dict) -> List[Dict]:
    """Les arcs d'un tube tels qu'ils sont soudés : « × 2 opposés » donne à chaque arc son opposé, explicite."""
    arcs = [dict(a) for a in d.get("arcs") or []]
    if d.get("opposes"):
        arcs += [dict(a, centre=(float(a.get("centre", 0.0) or 0.0) + 180.0) % 360.0) for a in arcs]
    return arcs


def _centre_libre(arcs: List[Dict], r: float) -> float:
    """Le milieu (degrés) de la plus grande partie LIBRE du pourtour, entre les arcs posés : où poser un arc de plus."""
    bornes = []
    for a in arcs:
        bal = PR.balayage_arc(a, r)
        c = float(a.get("centre", 0.0) or 0.0)
        bornes.append(((c - bal / 2.0) % 360.0, bal))
    bornes.sort()
    meilleur, centre = -1.0, 90.0
    for k, (deb, bal) in enumerate(bornes):
        fin = deb + bal
        suivant = bornes[(k + 1) % len(bornes)][0] + (360.0 if k == len(bornes) - 1 else 0.0)
        libre = suivant - fin
        if libre > meilleur:
            meilleur, centre = libre, (fin + libre / 2.0) % 360.0
    return round(centre, 1)


def _corriger_doublon(cas: Dict, i: int, quoi: str) -> None:
    """« Garder un », « Fusionner », « Oui, deux faces » : la proposition que le MOTEUR a calculée, appliquée."""
    res = ET.verifier(cas)
    ds = [x for x in res.get("doublons") or []]
    if not 0 <= i < len(ds):
        raise _Refus("Doublon inconnu")
    d = ds[i]
    els = cas["params"]["elements"]
    if quoi == "garder":
        j = (d.get("garder_un") or {}).get("retire", d["elements"][1])
        del els[j]
    elif quoi == "fusionner":
        fu = d.get("fusion") or {}
        if not fu.get("possible"):
            raise _Refus(f"Fusion impossible : {fu.get('raison') or 'non proposée'}")
        a, b = d["elements"]
        els[a] = copy.deepcopy(fu["element"])
        del els[b]
    elif quoi == "deux_faces":
        df = d.get("deux_faces") or {}
        if not df:
            raise _Refus("Deux faces : la question n'est pas posée")
        a, b = d["elements"]
        els[a]["paire"] = els[b]["paire"] = df["paire"]
    else:
        raise _Refus(f"Correction inconnue : {quoi}")


# ------------------------------------------------------------------ les fragments de l'écran d'avant (gabarits, cordons libres)
def _champs_gabarit(etat: Dict, cas: Dict, res: Optional[Dict]) -> Dict:
    """Les champs de l'écran Streamlit, à leurs chemins (la parité des champs) : le type, la géométrie, la soudure, les
    efforts (et leur traduction dans le repère du joint), la méthode, les aciers, les cordons libres."""
    cfg, m, p = cas["config"], cas["methode"], cas["params"]
    L = C.ligne
    out = {"type": L("Type", C.choix(["config"], cfg, [(c, f"{c} · {d['libelle']}") for c, d in CF.CONFIGS.items()]), full=True,
                     aide=CF.CONFIGS[cfg]["description"])}
    if cfg != "C8":
        geo, _, so, _ = _geometrie_et_soudure(cas)
        out["geo"], out["so"] = geo, so
    else:
        out["elements"] = _elements_html(cas, res)
    ef = ""
    absente = SP.charge_absente(cas)                   # (« charge à poser » : des champs vides, comme ceux d'un plat ou d'un tube)
    for cle, lib, unite, aide in CF.EFFORTS[cfg]:
        ef += L(EFFORTS_COURTS[cfg].get(cle, cle), C.num(["efforts", cle], None if absente else cas["efforts"].get(cle), unite), C.symb_math(lib.split(" (")[0]), aide)
    e = None if absente else (res or {}).get("efforts")
    if e is not None:
        ef += C.aide(f"Au point de référence ({_fr(e.reference[0], 0)} ; {_fr(e.reference[1], 0)} ; {_fr(e.reference[2], 0)}) mm, dans le plan "
                     f"de joint : V<sub>x</sub> = {_relu(e.Vx / 1e3)} kN, V<sub>y</sub> = {_relu(e.Vy / 1e3)} kN, N = {_relu(e.N / 1e3)} kN, "
                     f"M<sub>x</sub> = {_relu(e.Mx / 1e6, 2)} kN·m, M<sub>y</sub> = {_relu(e.My / 1e6, 2)} kN·m, M<sub>z</sub> = {_relu(e.Mz / 1e6, 2)} kN·m."
                     + phrase_axes(cfg, None if cfg == "C8" else p))          # (cordons libres : leurs efforts sont déjà ceux du joint)
    out["efforts"] = ef
    ac, pourquoi = acier_du_cas(cas)
    nz = list(ET.nuances())
    out["aciers"] = (C.ligne2(("Pièce A", C.choix(["params", "nuance_A"], p.get("nuance_A", "S235"), [(n, n) for n in nz]),
                               "Nuance de la pièce A (support). f_u et β_w de référence : la pièce la plus faible (Tab. 4.1)"),
                              ("Pièce B", C.choix(["params", "nuance_B"], p.get("nuance_B", "S235"), [(n, n) for n in nz]), "Nuance de la pièce B (rapportée)"))
                     + C.aide(texte_aciers(ac, pourquoi)))
    if ac is not None:
        kq = K.k_equivalent_eurocode(ac["fu"], ac["bw"], m["gamma_M2"], m["gamma_F"], m["g"])
        k_eq = C.fr(kq["k_kg_mm_cm"], 0)
    else:
        k_eq = "—"
    # (ce que change la méthode : au survol de ⓘ, comme l'écran d'avant)
    out["methode"] = (_grp("Coefficients de la méthode", _texte(phrase_methode(cas)))
                      + L("cordons", C.num(["methode", "gamma_M2"], m["gamma_M2"], "", mini=1), "γ<sub>M2</sub>", "Coefficient partiel des cordons ; 1,25 : NBN EN 1993-1-8 ANB")
                      + L("kg/(mm·cm)", C.num(["methode", "k"], m["k"], "", mini=1), "k", "Règle du bureau : k kg par mm de gorge et par cm de cordon")
                      + L("Gravité", C.choix(["methode", "g"], float(m["g"]), list(G_OPTIONS.items())), full=True, aide="N par kg")
                      + L("ELU / ELS", C.num(["methode", "gamma_F"], m["gamma_F"], "", mini=1), "γ<sub>F</sub>", "Rapport ELU / ELS, pour l'équivalent Eurocode de la règle du bureau.")
                      + C.case(["methode", "plafond_compression"], bool(m.get("plafond_compression")),
                               "plafond σ⊥ aussi en compression (convention interne, plus sévère que l'EC3)")
                      + '<div class="sdr-ajouts">'
                      f'<button type="button" class="addrow" data-chemin="methode/k_eurocode" data-valeur="1">{C.icon("check")}k Eurocode ({k_eq})</button>'
                      f'<button type="button" class="addrow" data-chemin="methode/k_bureau" data-valeur="1">{C.icon("history")}Revenir à {C.nb(K.K_BUREAU)}</button></div>')
    return out


def _fragments_carte(cas: Dict, res: Dict) -> Dict:
    """Ce que la carte reprend de l'écran d'avant, replié dans ses volets : les quatre lectures, les tableaux des cordons et
    des points, les messages (et leur gravité), le critère et le calcul du point gouvernant écrit comme à la main."""
    f: Dict = {"ecrire": lambda t: _texte_indices(texte_fr(t))}     # (les textes du moteur : décimales françaises, indices)
    msgs = list(res.get("messages") or [])
    if res["statut"] == ET.REFUS:
        raison = next((x for x in msgs if x.startswith("Refus")), msgs[0] if msgs else "données manquantes")
        f["raison"] = _texte_indices(texte_fr(raison))
        if raison in msgs:
            msgs.remove(raison)
    try:                                         # (les hypothèses : l'acier de référence retenu, la méthode, les efforts)
        f["hypotheses"] = "".join(f'<p class="sdr-hyp">{x}</p>' for x in _hypotheses(res))
    except (KeyError, TypeError, AttributeError):
        pass
    rs = [c for c in CT.reserves(res.get("controles", [])) if c["famille"] not in (CT.RESISTANCE, CT.PIECE)]
    msgs = [x for x in msgs if not any(x in c["texte"] for c in rs)]
    f["messages"] = "".join(C.message(_texte_indices(texte_fr(x)), message_grave(x)) for x in msgs)
    if cas.get("config") in GROUPES_PROFIL:
        # le profilé (le tube) n'est PAS vérifié ici (``controles.portee``) : sa ligne ouvre son sélecteur (la même que
        # l'écran d'avant), sans lui prêter le taux des cordons
        f["profil"] = C.ligne_verif("Profilé soudé" if cas["config"] == "C5" else "Tube soudé",
                                    f"sur la platine · t<sub>p</sub> = {C.nb(cas['params'].get('tp'))} mm", None, "c", pk="profil",
                                    piece=C.esc(ecrite(cas["params"].get("profil", ""))), etat_txt="hors de ce calcul")
    g = res.get("gouvernant")
    if not g or res["statut"] == ET.REFUS:
        if res.get("chaines") or res.get("cordons_saisis"):
            f["cordons"] = _tableau_cordons(res) if res.get("chaines") else ""
        return f
    comp = comparaison(res)
    if comp:
        f["lectures"] = "".join(_ligne(c["libelle"], "méthode choisie ◀" if c["choisie"] else "à titre indicatif", c["taux"], C.niveau(c["taux"]), calcul="")
                                for c in comp)
    f["cordons"] = _tableau_cordons(res)
    f["points"] = _tableau_points(res)
    try:
        f["critere"] = _verdict_comparaison(res, g)
        f["detail"] = (f'<div class="ck-g"><div class="ck-t">Efforts au point de référence</div>{_efforts_fx(res)}</div>'
                       f'<div class="ck-g"><div class="ck-t">Groupe de cordons</div>{_groupe_fx(res)}</div>'
                       f'<div class="ck-g"><div class="ck-t">Au point gouvernant · {C.esc(g["position"])}</div>{_fx([_ligne_fx(s) for s in FO.point(res, g)])}</div>'
                       f'<div class="ck-g"><div class="ck-t">{C.esc(FO.TITRES[FO.methode_du_point(res, g)])}</div>{_fx([_ligne_fx(s) for s in FO.critere(res, g)])}</div>')
    except (KeyError, ValueError, ZeroDivisionError, TypeError):      # pragma: no cover — une formule impossible n'arrête pas l'écran
        pass
    return f


def _toile(etat: Dict) -> Optional[Dict]:
    """La taille de la toile que l'écran envoie avec l'état (js/etabli.js, la couture de la disposition « phrase ») : lue
    puis RETIRÉE de l'état (elle n'est pas une donnée de la note)."""
    t = etat.pop("toile", None)
    if not isinstance(t, dict):
        return None
    try:
        w, h = float(t.get("largeur")), float(t.get("hauteur"))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(w) and math.isfinite(h)) or w <= 0 or h <= 0:
        return None
    return {"largeur": min(w, TOILE_MAX), "hauteur": min(h, TOILE_MAX)}


def _resume_phrase(etat: Dict, resultats: List[Optional[Dict]]) -> Dict:
    """Le résumé de la note (son cas le plus grave) : celui de l'écran d'avant, et la PHRASE du cas ouvert (le .stab). Un cas qui
    attend sa pièce ou sa charge (la règle de la carte : ``soudures_carte.statut_carte``) est « à compléter » (``C.pire_niveau``)
    — second audit du 23/12/2026, CROI-02 : il passait sous silence, et la note restait « Conforme »."""
    etats = [SCT.statut_carte(c, r) for c, r in zip(etat["cas"], resultats)]
    juges = [i for i, s in enumerate(etats) if s not in ("neuf", "sans_charge")]
    out = resume_note(dict(etat, cas=[etat["cas"][i] for i in juges]), [resultats[i] for i in juges]) if juges else None
    if out is None or (len(juges) < len(etats) and C.pire_niveau((out["niveau"], "c")) != out["niveau"]):
        i = next(i for i, s in enumerate(etats) if s in ("neuf", "sans_charge"))
        nom = "" if len(etats) == 1 else etat["cas"][i].get("nom") or f"Cas {i + 1}"
        out = {"taux": None, "niveau": "c", "statut": SCT.STATUTS[etats[i]], "gouvernant": nom}
    cas = _cas(etat)
    out["phrase"] = SP.texte(cas, resultats[etat["actif"]], cas.get("nom") or "")
    return out


# ------------------------------------------------------------------ le parcours : ce que le parcours commun n'atteint pas seul
def _etat_demo(cfg: str, **params) -> Dict:
    e = ET.nouvel_etat()
    e["cas"][0]["nom"] = NOM_DEFAUT
    ET.changer_config(e["cas"][0], cfg)
    e["cas"][0]["params"].update(params)
    return normaliser(e)


def etat_bureau(**dims) -> Dict:
    """Le C du bureau (cahier § 6) posé par l'écran : tuile « C ouvert à gauche », 150 / 200 / 150, a 10, Vy −32,5 kN à
    260 du plat — le cas de la recette, joué par les mêmes chemins que l'écran."""
    e = nouvel_etat()
    for ch, v in ((["prereglage"], "c_gauche"), (["dims", "l_haut"], "150"), (["dims", "h"], "200"), (["dims", "l_bas"], "150"), (["a"], "10"),
                  (["efforts", "Vy"], "-32,5"), (["position", "e"], "260")):
        msg = modifier(e, ch, v)
        if msg and not isinstance(msg, C.Info):
            raise ValueError(f"{ch} : {msg}")
    for k, v in dims.items():
        msg = modifier(e, k.split("/"), v)
        if msg and not isinstance(msg, C.Info):
            raise ValueError(f"{k} : {msg}")
    return e


def etat_montant(**saisies) -> Dict:
    """Le montant de garde-corps (cahier § 1, scénario 3) : CHS 88,9 × 4 debout sur platine, a 4, Fx +1 kN à 1 000 mm."""
    e = nouvel_etat()
    for ch, v in ((["prereglage"], "cercle"), (["profil"], "CHS 88.9x4"), (["a"], "4"), (["efforts", "FX"], "1"), (["position", "z"], "1000")):
        msg = modifier(e, ch, v)
        if msg and not isinstance(msg, C.Info):
            raise ValueError(f"{ch} : {msg}")
    for k, v in saisies.items():
        msg = modifier(e, k.split("/"), v)
        if msg and not isinstance(msg, C.Info):
            raise ValueError(f"{k} : {msg}")
    return e


def _etat_doublon() -> Dict:
    e = nouvel_etat()
    modifier(e, ["prereglage"], "perso")
    p = _cas(e)["params"]
    p["elements"] = [dict(CF.ELEMENT_SEGMENT, nom="c1", x1=0.0, y1=-100.0, x2=0.0, y2=100.0, a=5.0, cote=1),
                     dict(CF.ELEMENT_SEGMENT, nom="c2", x1=0.0, y1=-100.0, x2=0.0, y2=100.0, a=5.0, cote=1)]
    modifier(e, ["efforts", "Vy"], "-250")
    return e


PARCOURS = [
    {"action": "selecteur", "role": "profil", "etat": _etat_demo("C5")},
    {"action": "choisir", "role": "profil", "nom": "IPE 300", "etat": _etat_demo("C5")},
    {"action": "selecteur", "role": "profil", "familles": ["CHS", "RHS"], "etat": _etat_demo("C6")},
    {"action": "selecteur", "role": "gorge-a_w", "etat": _etat_demo("C5")},
    {"action": "selecteur", "role": "gorge-el1", "etat": _etat_demo("C8")},
    {"action": "choisir", "role": "gorge-el0", "nom": "a = 8 mm", "etat": _etat_demo("C8")},
    {"action": "modifier", "chemin": ["params", "elements", "+"], "valeur": "arc", "etat": _etat_demo("C8")},
    {"action": "modifier", "chemin": ["params", "elements", "0", "type"], "valeur": "arc", "etat": _etat_demo("C8")},
    {"action": "modifier", "chemin": ["params", "elements", "1", "-"], "valeur": 1, "etat": _etat_demo("C8")},
    {"action": "modifier", "chemin": ["params", "jonction"], "valeur": "partielle", "etat": _etat_demo("C6", troncons={"n": 4, "l": 40.0})},
    {"action": "modifier", "chemin": ["params", "jonction_semelles"], "valeur": "pleine", "etat": _etat_demo("C5")},
    {"action": "modifier", "chemin": ["params", "penetration"], "valeur": "partielle", "etat": _etat_demo("C7", p=6.0)},
    {"action": "modifier", "chemin": ["methode", "mode"], "valeur": K.ELS, "etat": _etat_demo("C2", jonction="pleine")},
    {"action": "modifier", "chemin": ["params", "poteau_famille"], "valeur": "HEA", "etat": _etat_demo("C4")},
    {"action": "modifier", "chemin": ["params", "profil_famille"], "valeur": "RHS-F", "etat": _etat_demo("C6")},
    {"action": "modifier", "chemin": ["import"], "valeur": {"nom": "soudures_cas.json", "texte": ET.vers_json(_etat_demo("C1"))}},
    # (04/12/2026, l'écran « phrase ») les tuiles, les bords, les passes, deux plats, le montant posé, les arcs, les doublons
    {"action": "modifier", "chemin": ["prereglage"], "valeur": "c_gauche"},
    {"action": "modifier", "chemin": ["prereglage"], "valeur": "cercle"},
    {"action": "modifier", "chemin": ["prereglage"], "valeur": "profile"},
    {"action": "modifier", "chemin": ["prereglage"], "valeur": "perso"},
    {"action": "modifier", "chemin": ["prereglage"], "valeur": "rectangle"},
    {"action": "modifier", "chemin": ["config"], "valeur": "C3"},
    {"action": "modifier", "chemin": ["bords", "droite", "actif"], "valeur": "0", "etat": etat_bureau()},
    {"action": "modifier", "chemin": ["passes"], "valeur": "continue", "etat": etat_bureau()},
    {"action": "modifier", "chemin": ["angles", "haut-droite"], "valeur": "1", "etat": etat_bureau()},
    {"action": "modifier", "chemin": ["bords", "bas", "longueur"], "valeur": "40", "etat": etat_bureau()},
    {"action": "modifier", "chemin": ["R"], "valeur": [10, 5], "etat": etat_bureau()},
    {"action": "modifier", "chemin": ["R"], "valeur": [40, -20], "etat": _etat_doublon()},
    {"action": "modifier", "chemin": ["deux_plats", "mode"], "valeur": "symetrie", "etat": etat_bureau()},
    {"action": "modifier", "chemin": ["deux_plats", "mode"], "valeur": "par_plat", "etat": etat_bureau(**{"efforts/N": "5"})},
    {"action": "modifier", "chemin": ["efforts", "N"], "valeur": "5", "etat": etat_bureau(**{"deux_plats/mode": "symetrie"})},
    {"action": "modifier", "chemin": ["vue", "piece"], "valeur": "1", "etat": etat_bureau()},
    {"action": "modifier", "chemin": ["methode", "mode"], "valeur": K.ELS, "etat": etat_bureau()},
    {"action": "selecteur", "role": "gorges:12", "etat": etat_bureau()},
    {"action": "modifier", "chemin": ["soudure"], "valeur": "arc", "etat": etat_montant()},
    {"action": "modifier", "chemin": ["soudure"], "valeur": "deux", "etat": etat_montant(soudure="arc")},
    {"action": "modifier", "chemin": ["arcs", "0", "centre"], "valeur": "180", "etat": etat_montant(soudure="arc")},
    {"action": "modifier", "chemin": ["arcs", "+"], "valeur": {"debut": 0, "fin": 45}, "etat": etat_montant(soudure="arc")},
    {"action": "modifier", "chemin": ["pose"], "valeur": "incline", "etat": etat_montant()},
    {"action": "modifier", "chemin": ["pose"], "valeur": "paroi", "etat": etat_montant()},
    {"action": "modifier", "chemin": ["charge", "enG"], "valeur": "1", "etat": etat_montant()},
    {"action": "modifier", "chemin": ["profil"], "valeur": "SHS 100x100x5", "etat": etat_montant()},
    {"action": "modifier", "chemin": ["doublons", "0", "garder"], "valeur": "1", "etat": _etat_doublon()},
    {"action": "modifier", "chemin": ["doublons", "0", "fusionner"], "valeur": "1", "etat": _etat_doublon()},
]


# ------------------------------------------------------------------ le résultat : la phrase, le dessin, la carte
def gorges_proposees(cas: Dict, jusque: str) -> str:
    """Les gorges proposées (le mot gorge, spécification § 4.4) : chacune RECALCULÉE en entier par le moteur (nouvelles
    longueurs efficaces, nouveaux G et J), son taux en couleur, ★ la plus petite qui tient ; au-delà de 0,7·t_min (les
    épaisseurs saisies), grisée, avec le texte nommé du moteur (``controles.BORNE_GORGE``). Un gabarit : le sélecteur de
    l'écran d'avant (``candidats_gorge``) sur le paramètre de ses cordons."""
    try:
        lim = float(str(jusque).replace(",", "."))
    except ValueError:
        raise ValueError(f"gorges : étape illisible « {jusque} »") from None
    s = SP.sorte(cas)
    vals = [float(a) for a in SP.GORGES_PROPOSEES if float(a) <= lim + 1e-9]
    p = cas.get("params") or {}
    t_min = min((float(p[k]) for k in ("tA", "tB") if p.get(k)), default=None) if s != "gabarit" else None
    amax, lettre = CT.gorge_max(t_min) if t_min else None, "a"
    rows = []
    if s == "gabarit":
        res = ET.verifier(cas)
        info = next((x for x in (_param_gorge(cas, ch) for ch in res.get("chaines", [])) if x), None)
        if info is None:
            return '<p class="sdr-note">gorge : sans objet (pleine pénétration)</p>'
        full = _info_role(cas, res, info["role"]) or info
        for c in candidats_gorge(cas, full):
            if c["valeur"] in vals or abs(c["valeur"] - float(full["valeur"])) < 1e-9:
                rows.append((c["valeur"], c["taux"], c.get("au_dela"), "/".join(str(x) for x in full["chemin"])))
        cur = float(full["valeur"])
    else:
        soudes = [el for el in _a_gorge(p) if LB.est_actif(el)]
        if p.get("elements") and not soudes:
            return '<p class="sdr-note">gorge : sans objet (pleine pénétration)</p>'
        cur = float(soudes[0]["a"]) if soudes else 0.0
        if soudes and all(LB.soudure_de(el) in LB.PENETREES for el in soudes):
            amax, lettre = None, "p"                # (une pénétration : bornée par l'épaisseur de sa pièce, que le moteur refuse de dépasser)
        for a in vals:
            c = copy.deepcopy(cas)
            e = {"cas": [c], "actif": 0}
            try:
                _ecrire_phrase(e, ["a"], str(a))
                r = ET.verifier(e["cas"][0])
                t = r.get("taux_max")
            except (_Refus, ValueError, KeyError):
                t = None
            rows.append((a, t, amax is not None and a > amax + 1e-9, "a"))
    if SP.charge_absente(cas):                         # (sans charge, rien n'est vérifié : ni taux, ni ★ — « a 3 ★ 0,0 % » avant, CROI-07)
        rows = [(a, None, hors, chemin) for a, _, hors, chemin in rows]
    pp = next((a for a, t, hors, _ in rows if t is not None and t <= 1.0 and not hors), None)
    h = []
    for a, t, hors, chemin in rows:
        bd = AFF.bande(t) if t is not None else "p"
        attrs = (f' data-plus-petite=""' if a == pp else "") + (' class="on"' if abs(a - cur) < 1e-9 else "")
        if hors:
            attrs += f' disabled title="au-delà de 0,7·t_min = {SP.fr(amax, 1)} mm ({C.esc(CT.BORNE_GORGE)})"'
        h.append(f'<button type="button" data-sd-gorge="{SP.nb(a)}" data-chemin="{chemin}" data-valeur="{SP.val(a)}"{attrs}>'
                 f'{lettre} {SP.nb(a)}{" ★" if a == pp else ""} <span class="sdr-taux" data-bande="{bd}">{C.esc(taux_texte(t)) if t is not None else "—"}</span></button>')
    return "".join(h)


def _vues_gabarit(res: Dict, vs: List[Dict], toile: Optional[Dict]) -> List[Dict]:
    """Un gabarit (C1 … C7) garde le dessin du kit pour la vue « Assemblage » (spécification § 8.4), construit pour la TOILE de
    l'écran : ses textes grandissent jusqu'à 9 px au moins (``dessin_formats.assez_grand`` ; lot DH, étape 5)."""
    T = toile or SD.TOILE_DEFAUT
    vs = [dict(v, svg=indices_svg(v["svg"])) for v in vs]          # (la vue Efforts : « V_z −60 kN », le nom du champ, avec son indice)

    def dessiner(k: float) -> str:
        cle, _titre, d = SC.vue_principale(res, k)
        return indices_svg(SC.svg(d, f"sdr_{cle}"))
    try:
        if "efforts" in res and "pieces" in res:
            svg = DF.assez_grand(dessiner, [(T["largeur"], T["hauteur"] - (SD.BARRE if T["largeur"] < SD.TELEPHONE else 0))])
            vs[0] = dict(vs[0], svg=svg.replace("<svg ", '<svg data-sd-vue="assemblage" ', 1))
    except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError):     # pragma: no cover — un dessin impossible n'arrête pas le calcul
        pass
    return vs


def resultat(etat: Dict) -> Dict:
    """La réponse de l'écran « phrase » : la phrase et ses éditeurs (``donnees``), la carte (``resultat``), les deux vues
    du dessin (``vues``), le résumé de la note (son cas le plus grave ; la phrase du cas ouvert, pour le .stab)."""
    toile = _toile(etat)
    cas = _cas(etat)
    resultats = [None if SP.sorte(c) == "neuf" else ET.verifier(c) for c in etat["cas"]]
    res = resultats[etat["actif"]]
    s = SP.sorte(cas)
    nom = cas.get("nom") or f"S{etat['actif'] + 1}"
    g = _champs_gabarit(etat, cas, res) if s != "neuf" else {}
    niveaux = ["c" if r is None else niveau_cas(r) for r in resultats]
    donnees = SP.phrase_html(cas, res, nom) + SP.editeurs(etat, cas, res, g, niveaux)
    f = _fragments_carte(cas, res) if res is not None else {}
    carte = SCT.carte(etat, cas, res, f, niveau_cas(res) if res is not None else "c")
    sc = None
    if res is not None:
        try:
            sc = SCN.scene(cas, res, SD.options_vue(cas))
        except (ValueError, KeyError, TypeError, ZeroDivisionError):    # pragma: no cover — une scène impossible n'arrête pas le calcul
            sc = None
    vs = SD.vues(cas, res, sc, toile)
    if s == "gabarit" and res is not None:             # (sans charge, pas de point qui gouverne : « ◉ 0,0 % » n'est pas un résultat)
        vs = _vues_gabarit(dict(res, gouvernant=None) if SP.charge_absente(cas) else res, vs, toile)
    return {"resultat": carte, "volets": "", "vues": vs, "phrase": "", "statut_html": "", "resume": _resume_phrase(etat, resultats),
            "donnees": donnees, "elements": ""}
