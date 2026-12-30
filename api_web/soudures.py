# -*- coding: utf-8 -*-
"""Le module « Soudures » du site : l'état d'une note (des CAS, celui du moteur ``acier/soudures/etat``), les champs de
saisie, le résultat cordon par cordon, les fenêtres de calcul (les formules de la méthode choisie, substituées), les
quatre lectures d'une même soudure (Eurocode directionnelle et simplifiée, méthode ELS du bureau, k Eurocode), les
sélecteurs (la gorge, le profilé) et les dessins de dessinateur — rendus en fragments HTML.

Le calcul est celui du moteur ``acier/soudures`` : ``etat.verifier(cas)``. Ce fichier ne calcule rien ; il reprend
seulement les quelques effets de saisie que l'ancien écran (Streamlit, retiré le 27/12/2026) portait dans son code
d'écran, à l'identique (tests/test_api_web_soudures.py les rejouait contre lui ; ce qu'il prouvait est gardé par le gel,
tests/parite_gelee) :

- la case « par tronçons » : cochée, n = max(1, n) ; décochée, n = 0 (``_troncons``) ;
- le tableau des cordons libres (C8) relu ligne par ligne (``elements_depuis_lignes``) : noms complétés, valeurs
  manquantes prises aux défauts du type, côté ±1, retours d'angle remis à « non » ;
- « Prendre la valeur Eurocode » : k = round(k équivalent, 1) ; « Revenir à 100 » ; « ＋ Cas » : une console C3 qui
  garde la méthode du cas ouvert ; le changement de configuration (``etat.changer_config``) ;
- les minimums des champs (une valeur sous le minimum, que l'ancien écran n'acceptait pas, est REFUSÉE avec un message) ;
- une note venue d'un fichier ne porte que ce que l'écran laisse saisir (``controler_cas``) : là où l'ancien écran
  affichait autre chose que ce qu'il calculait (valeur hors d'un menu, côté ±2 ramené à +1…), le site refuse et le dit.

La méthode, la preuve de parité, ce qui est couvert et les défauts trouvés dans l'ancien écran :
docs/acier/SOUDURES_SITE.md.

Ce fichier tient l'ÉTAT de la note, les gorges, les sélecteurs et la réponse du module. Le reste est rangé par sujet :
api_web/soudures_mots.py (les menus, les minimums, les aides — leur source — et l'écriture des valeurs), soudures_ecriture.py
(ce qu'un geste sur la phrase écrit), soudures_saisie.py (les champs), soudures_resultat.py (le verdict, les tableaux, les vues).

Des retouches d'ÉCRITURE seulement (jamais de calcul) ; la note garde celle du moteur, comme l'ancien écran la gardait
(défauts écrits dans docs/acier/SOUDURES_SITE.md) :

- un nombre négatif élevé au carré s'imprime « −157,9² » (qui se lit −(157,9²)) ; le site écrit « (−157,9)² » (la
  règle a UNE écriture, ``acier.substitution.parentheses``, que suit la forme numérique de chaque substitution — la
  note PDF aussi ; l'ancien écran gardait l'ancienne) ;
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
import re
from typing import Dict, List, Optional, Sequence

from acier.profiles import catalogue as CAT
from acier.profiles import familles as FA
from acier.profiles import geometrie as _GEO  # noqa: F401 — chargé à la demande par le moteur (pourtour d'un tube) : dans le paquet du site
from acier import materiaux as MA
from acier.soudures import configurations as CF
from acier.soudures import controles as CT
from acier.soudures import deux_plats as DP
from acier.soudures import libres as LB
from acier.soudures import referentiel as RF
from acier.soudures import criteres as K
from acier.soudures import etat as ET
from acier.soudures import affichage as AFF
from acier.soudures.affichage import taux_texte
from acier.soudures import personnaliser as PS
from acier.soudures import scene as SCN

from . import commun as C
from . import elements as EL
from . import etabli_compact as E
from . import note_cas as NC
from . import soudures_carte as SCT
from . import soudures_dessin as SD
from . import soudures_phrase as SP
from . import soudures_ecriture as SE
from . import soudures_mots as SM
from . import soudures_resultat as SR
from . import soudures_saisie as SS

MODULE = "soudures"
PAGE = "soudures"
GENRE = E.Genre("Cas", "le cas", "ce cas", "un cas")
NOM_DEFAUT = "S1"                # le nom d'un cas neuf : court (il tient dans la ligne de l'élément, tablette et téléphone)
CLASSES_BLOC = {"p": "ok", "f": "warn", "r": "nok", "v": "warn", "c": "inc"}


# ------------------------------------------------------------------ l'état de la note : des cas
def nouvel_etat() -> Dict:
    """La note NEUVE (04/12/2026, l'écran « phrase », décision § 18.2) : un cas « S1 » sans pièce ni cordon ni charge — la
    feuille des préréglages s'ouvre (``cas_neuf``). Avant : la console C3 de l'écran Streamlit, ses efforts par défaut
    (écart voulu, nommé dans tests/test_api_web_soudures.py)."""
    e = ET.nouvel_etat()
    e["cas"] = [SE.cas_neuf(NOM_DEFAUT)]
    return e


def normaliser(etat: Dict) -> Dict:
    """L'état reçu (navigateur, fichier .stab) relu par le moteur (``etat.depuis_json`` :
    clés manquantes complétées, configuration contrôlée), puis le tableau des cordons libres relu comme l'ancien
    écran le relisait à chaque affichage. Une note abîmée lève une erreur claire."""
    if not isinstance(etat, dict) or not isinstance(etat.get("cas"), list) or not etat["cas"]:
        raise ValueError("note de soudures illisible : aucun cas")
    if not all(isinstance(c, dict) for c in etat["cas"]):
        raise ValueError("note de soudures abîmée : un cas illisible")
    actif = etat.get("actif", 0)
    if not (isinstance(actif, int) and not isinstance(actif, bool)) and not (isinstance(actif, str) and re.fullmatch(r"-?\d+", actif)):
        raise ValueError(f"note de soudures abîmée : cas ouvert illisible (« {SM._lu(actif)} »)")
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
            SE.controler_ecran(cas)
            SE._ecran_coherent(cas)
            _normaliser_c8(cas)
        SE._lire_deux_plats(out)
    except (ValueError, TypeError, AttributeError, KeyError) as e:
        raise ValueError(f"note de soudures abîmée : {e}") from None
    if "toile" in etat:            # (l'écran « phrase ») la taille de la toile, que ``resultat`` lit et RETIRE (``_toile``)
        out["toile"] = etat["toile"]
    return out


def controler_cas(cas: Dict) -> None:
    """Une note venue d'un fichier ne porte que ce que l'écran laisse saisir. L'ancien écran, lui, AFFICHAIT la
    première option d'un menu dont la valeur n'est pas dans la liste (g = 9,8 N/kg se lisait « 9,81 ») tout en calculant
    avec la valeur du fichier, ramenait en silence un côté ±2 à +1, et s'arrêtait sur une valeur sous le minimum d'un
    champ : le site refuse la note et dit pourquoi (ValueError)."""
    cfg, p, m = cas["config"], cas["params"], cas["methode"]
    nom = cas.get("nom") or cfg

    def refus(quoi: str):
        raise ValueError(f"{nom} : {quoi}")
    if m.get("mode") not in SM.MODES:
        refus(f"méthode inconnue « {m.get('mode')} »")
    if m.get("ec") not in SM.CRITERES:
        refus(f"critère inconnu « {m.get('ec')} »")
    if not SM._est_nombre(m.get("g")) or float(m["g"]) not in SM.G_OPTIONS:
        refus(f"g = {SM._lu(m.get('g'))} N/kg : l'écran ne propose que 9,81 ou 10")
    if not isinstance(m.get("plafond_compression", False), bool):
        refus(f"plafond en compression : « {SM._lu(m.get('plafond_compression'))} » (oui ou non)")
    for k in ("gamma_M2", "k", "gamma_F"):
        if not SM._est_nombre(m.get(k)) or m[k] < SM.MINIMUMS[("methode", k)]:
            refus(f"{k} = {SM._lu(m.get(k))} : au moins {C.nb(SM.MINIMUMS[('methode', k)])}")
    for k in SM.NUMERIQUES[cfg]:
        if not SM._est_nombre(p.get(k)):
            refus(f"{k} = « {SM._lu(p.get(k))} » : un nombre entre −{C.fr(SM.BORNE, 0)} et {C.fr(SM.BORNE, 0)} attendu")
        mini = SM.MINIMUMS.get(("params", k))
        if mini is not None and p[k] < mini:
            refus(f"{k} = {C.nb(p[k])} mm : au moins {C.nb(mini)} mm")

    def troncons_lisibles(tr) -> bool:
        n, lt = tr.get("n", 0), tr.get("l", 60.0)
        return (SM._est_nombre(n) and 0 <= n <= SM.N_TRONCONS_MAX and n == int(n) and SM._est_nombre(lt)
                and lt >= SM.MINIMUMS[("troncons", "l")])
    for k in SM.TRONCONS[cfg]:
        tr = p.get(k) or {}
        if not isinstance(tr, dict) or not troncons_lisibles(tr):
            refus(f"tronçons {SM._lu(tr)} : n entier de 0 à {SM.N_TRONCONS_MAX} et l ≥ 1 mm")
    for k in ("nuance_A", "nuance_B"):
        if p.get(k, "S235") not in ET.nuances():
            refus(f"nuance inconnue « {p.get(k)} »")
    for k in ("jonction", "jonction_semelles", "jonction_ame"):
        if k in CF.PARAMS_DEFAUT[cfg] and p.get(k) not in CF.JONCTIONS:
            refus(f"jonction inconnue « {p.get(k)} »")
    if cfg == "C1" and p.get("frontaux") not in SM.FRONTAUX:
        refus(f"cordons frontaux : {SM._lu(p.get('frontaux'))} (0, 1 ou 2)")
    if cfg == "C5" and p.get("semelles") not in SM.SEMELLES:
        refus(f"semelles : « {p.get('semelles')} »")
    if cfg == "C7" and p.get("penetration") not in SM.PENETRATIONS:
        refus(f"pénétration : « {p.get('penetration')} »")
    if cfg in ("C3", "C4") and p.get("poteau", "plat") != "plat" and p.get("poteau") not in SM._profils("I/H"):
        refus(f"poteau inconnu au catalogue : « {p.get('poteau')} »")
    if cfg in SM.GROUPES_PROFIL and p.get("profil") not in SM._profils(SM.GROUPES_PROFIL[cfg]):
        refus(f"profilé inconnu au catalogue : « {p.get('profil')} »")
    if cfg == "C4" and any(c not in SM.COTES_C4 for c in p.get("cotes", [])):
        refus(f"côtés : {p.get('cotes')}")
    for k, _, _, _ in CF.EFFORTS[cfg]:
        if not SM._est_nombre(cas["efforts"].get(k, 0.0)):
            refus(f"effort {k} = « {SM._lu(cas['efforts'].get(k))} » : un nombre entre −{C.fr(SM.BORNE, 0)} et {C.fr(SM.BORNE, 0)} attendu")
    if cfg == "C8":
        els = p.get("elements") if "elements" in p else p.get("cordons")
        if not isinstance(els, list):
            refus("cordons libres illisibles")
        for el in els:
            if not isinstance(el, dict):
                refus("cordon libre illisible")
            nom = str(el.get("nom", ""))
            if el.get("cote", 1) not in (1, -1):
                refus(f"cordon « {nom} » : côté {SM._lu(el.get('cote'))} (+1 ou −1)")
            for k in SM.COORDS_SEGMENT + SM.COORDS_ARC + ("a",):
                if el.get(k) is not None and not SM._est_nombre(el[k]):
                    refus(f"cordon « {nom} » : {k} = « {SM._lu(el[k])} » n'est pas un nombre lisible")
            if SM._est_nombre(el.get("a")) and el["a"] < SM.MINIMUMS[("element", "a")]:
                refus(f"cordon « {nom} » : gorge {C.nb(el['a'])} mm (au moins 1 mm)")
            tr = el.get("troncons") or {}
            if not isinstance(tr, dict) or not troncons_lisibles(tr):
                refus(f"cordon « {nom} » : tronçons {SM._lu(tr)} (n entier de 0 à {SM.N_TRONCONS_MAX}, l ≥ 1 mm)")
            controler_v2(el, refus, nom)
        for lab, reg in (p.get("passes") or {}).items():
            tr = (reg or {}).get("troncons") or {}
            if not isinstance(reg, dict) or not isinstance(tr, dict) or not troncons_lisibles(tr):
                refus(f"passe « {lab} » : tronçons {SM._lu(tr)} (n entier de 0 à {SM.N_TRONCONS_MAX}, l ≥ 1 mm)")
        for k in ("tA", "tB", "t_min"):
            if p.get(k) is not None and not (SM._est_nombre(p[k]) and p[k] >= 0):
                refus(f"{k} = « {SM._lu(p[k])} » : une épaisseur positive (mm) attendue")
        for k in ("produit_A", "produit_B"):
            if p.get(k) is not None and p[k] not in MA.PRODUITS:
                refus(f"{k} : « {p[k]} » ({', '.join(MA.PRODUITS)})")
        # (07/12/2026, D8 de la relecture ; 24/12/2026, SOUD-05) « recouvrement » : la réponse que la carte écrit, oui ou non —
        # jamais une longueur ni une gorge ; une note d'avant portait {L_j, a}, relus « oui » (``_normaliser_c8``)
        rec = p.get("recouvrement")
        if rec is not None and not isinstance(rec, (bool, dict)):
            refus(f"recouvrement {SM._lu(rec)} : oui ou non")
    dp = p.get("deux_plats")
    if dp is not None:
        if not isinstance(dp, dict) or dp.get("mode") not in DP.MODES:
            refus(f"deux plats : {SM._lu(dp)} (mode {' ou '.join(DP.MODES)})")
        if not isinstance(dp.get("symetrie_etablie", False), bool):
            refus("deux plats : symétrie établie oui ou non")
        for pl in dp.get("plats") or []:
            if not isinstance(pl, dict) or not isinstance(pl.get("efforts"), dict) or not all(SM._est_nombre(v) for v in pl["efforts"].values()):
                refus(f"deux plats : efforts d'un plat illisibles ({SM._lu(pl)})")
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
            refus(f"cordon « {nom} » : {k} = « {SM._lu(el[k])} » (oui ou non)")
    for k in LB.TEXTES_V2:
        if el.get(k) is not None and not (isinstance(el[k], str) and len(el[k]) <= 80):
            refus(f"cordon « {nom} » : {k} = « {SM._lu(el[k])} » (un texte court)")
    if el.get("soudure") is not None and el["soudure"] not in LB.SOUDURES:
        refus(f"cordon « {nom} » : soudure « {el['soudure']} » ({', '.join(LB.SOUDURES)})")
    for k in ("t", "p", "longueur", "balayage"):
        if el.get(k) is not None and not SM._est_nombre(el[k]):
            refus(f"cordon « {nom} » : {k} = « {SM._lu(el[k])} » n'est pas un nombre lisible")
    # (04/12/2026) un bord soudé sur une partie (``prereglages.porter``) : sa portion (longueur > 0, début et début effectif
    # ≥ 0) et l'arête entière (quatre coordonnées) — ce que l'écran écrit, rien d'autre
    po = el.get("portion")
    if po is not None:
        if not isinstance(po, dict) or set(po) - {"longueur", "debut", "debut_effectif"} or not SM._est_nombre(po.get("longueur")) or po["longueur"] <= 0 \
                or any(po.get(k) is not None and (not SM._est_nombre(po[k]) or po[k] < 0) for k in ("debut", "debut_effectif")):
            refus(f"cordon « {nom} » : portion soudée illisible (« {SM._lu(po)} »)")
    ar = el.get("arete")
    if ar is not None and (not isinstance(ar, dict) or set(ar) != {"x1", "y1", "x2", "y2"} or not all(SM._est_nombre(ar[k]) for k in ar)):
        refus(f"cordon « {nom} » : arête illisible (« {SM._lu(ar)} »)")


def gerer_elements(etat: Dict, action: str, index: Optional[int] = None) -> None:
    """Les cas de la note, comme la barre d'outils de l'écran Streamlit : ouvrir un cas, « ＋ Cas » (une console C3 qui
    garde la méthode du cas ouvert ; le site la nomme court, « S<n> »), copier un cas (``index`` ; sans : le cas ouvert —
    la copie s'insère juste après, l'écran Streamlit la posait en fin de note), en supprimer un (jamais le dernier)."""
    cas = etat["cas"]
    if index is not None and not (isinstance(index, int) and not isinstance(index, bool)) \
            and not (isinstance(index, str) and re.fullmatch(r"-?\d+", index)):
        raise ValueError(f"cas inconnu : « {SM._lu(index)} »")
    if action == "activer":
        etat["actif"] = min(max(0, int(index or 0)), len(cas) - 1)
    elif action == "ajouter":
        # (04/12/2026, l'écran « phrase ») un cas NEUF : la feuille des préréglages, la méthode du cas ouvert gardée ; avant,
        # une console C3 (l'écran Streamlit) — écart voulu, nommé dans tests/test_api_web_soudures.py
        cas.append(SE.cas_neuf(EL.nom_libre(cas, "S"), SM._cas(etat)["methode"]))
        etat["actif"] = len(cas) - 1
    elif action == "dupliquer":
        i = etat["actif"] if index is None else int(index)
        if not 0 <= i < len(cas):
            raise ValueError(f"cas inconnu : « {SM._lu(index)} »")
        d = copy.deepcopy(cas[i])
        d["nom"] = f"{d['nom']} (copie)"
        cas.insert(i + 1, d)
        etat["actif"] = i + 1
    elif action == "supprimer" and len(cas) > 1:
        i = int(index or 0)
        if not 0 <= i < len(cas):                       # ramené dans la liste, « 99 » supprimerait le dernier cas
            raise ValueError(f"cas inconnu : « {SM._lu(index)} »")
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
    for k in SM.COORDS_SEGMENT + SM.COORDS_ARC + ("a",):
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
    """Le tableau relu comme l'ancien écran le relisait à chaque affichage (C8 seulement), les clés v2 gardées."""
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
            SE._regenerer(cas)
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


def modifier(etat: Dict, chemin: Sequence, valeur) -> Optional[str]:
    """Écrit une saisie dans le cas ouvert, avec les effets de l'écran Streamlit. ``chemin`` : les clés de l'état
    (« params », « a »), un indice pour un élément libre ; « + » ajoute un élément libre, « <i>/- » le retire.
    Rend un message si la saisie est refusée (la note reste alors intacte), None sinon."""
    chemin = [int(c) if isinstance(c, str) and re.fullmatch(r"-?\d+", c) else c for c in chemin]
    avant = copy.deepcopy(etat)
    try:
        info = _ecrire(etat, chemin, valeur)
        if chemin and chemin[0] in SE.NOUVEAUX_CHEMINS:
            # (07/12/2026) l'état rendu par une saisie de l'écran « phrase » est déjà RELU (le tableau des cordons libres,
            # comme ``normaliser``) : sa relecture suivante ne le change plus. Avant, une tuile posée rendait des éléments
            # sans les colonnes d'arc que la relecture ajoute — réécrire un champ tel qu'il est affiché changeait la note
            # (tests/test_api_web_modules.py, le contrôle commun des établis)
            _normaliser_c8(SM._cas(etat))
        if chemin and chemin[0] != "import":
            _question_recouvrement(SM._cas(avant), SM._cas(etat))
    except SM._Refus as e:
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
        raise SM._Refus("Saisie sans destination")
    tete = chemin[0]
    if tete in SE.NOUVEAUX_CHEMINS:                 # l'écran « phrase » (04/12/2026)
        return SE._ecrire_phrase(etat, [str(c) for c in chemin], valeur)
    if tete == "identification":
        if len(chemin) != 2 or chemin[1] not in ("projet", "partie", "indice"):
            raise SM._Refus("Champ d'identification inconnu")
        etat.setdefault("identification", {"projet": "", "partie": "", "indice": "0"})[chemin[1]] = str(valeur or "")
        return
    cas = SM._cas(etat)
    neuf = SP.sorte(cas) == "neuf"
    if neuf and tete in ("efforts", "params"):
        raise SM._Refus("Choisir d'abord où sont les cordons")
    if chemin == ["nom"]:
        cas["nom"] = str(valeur or "")
    elif chemin == ["config"]:
        v = str(valeur)
        if v not in CF.CONFIGS:
            raise SM._Refus(f"Configuration inconnue : « {v} »")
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
            cles = list(SE.EFFORTS_CHANTIER)          # (un montant posé : les efforts dans les axes du chantier)
        if chemin[1] not in cles:
            raise SM._Refus(f"Effort inconnu pour {cas['config']} : {chemin[1]}")
        # (l'écran « phrase ») un champ vidé vaut 0 ; la charge est posée dès qu'une composante est saisie. (07/12/2026) Un
        # champ VIDE d'une charge pas encore posée la laisse absente : il n'a rien saisi (réécrire un champ tel qu'il est
        # affiché ne change rien — le contrôle commun des établis, tests/test_api_web_modules.py)
        if valeur in (None, "") and cas.get("ecran") is not None and cas["ecran"].get("charge_absente"):
            return
        cas["efforts"][chemin[1]] = 0.0 if valeur in (None, "") and cas.get("ecran") is not None else SM._nombre(valeur)
        if cas.get("ecran") is not None:
            cas["ecran"]["charge_absente"] = False
    elif tete == "params" and len(chemin) >= 2:
        _params(cas, chemin[1:], valeur)
    else:
        raise SM._Refus(f"Champ inconnu : {'/'.join(str(c) for c in chemin)}")


def _methode(cas: Dict, k: str, valeur) -> None:
    m = cas["methode"]
    if k == "mode":
        if valeur not in SM.MODES:
            raise SM._Refus(f"Méthode inconnue : « {valeur} »")
        m["mode"] = valeur
    elif k == "ec":
        if valeur not in SM.CRITERES:
            raise SM._Refus(f"Critère inconnu : « {valeur} »")
        m["ec"] = valeur
    elif k == "g":
        x = SM._nombre(valeur)
        if x not in SM.G_OPTIONS:
            raise SM._Refus("g vaut 9,81 ou 10 N/kg")
        m["g"] = float(x)
    elif k in ("gamma_M2", "k", "gamma_F"):
        m[k] = SM._nombre(valeur, SM.MINIMUMS[("methode", k)])
    elif k == "k_eurocode":                      # le bouton « Prendre la valeur Eurocode »
        ac, pourquoi = SM.acier_du_cas(cas)
        if ac is None:
            raise SM._Refus(f"Acier de référence impossible : {pourquoi}")
        kq = K.k_equivalent_eurocode(ac["fu"], ac["bw"], m["gamma_M2"], m["gamma_F"], m["g"])
        m["k"] = round(kq["k_kg_mm_cm"], 1)
    elif k == "k_bureau":                        # le bouton « Revenir à 100 »
        m["k"] = K.K_BUREAU
    elif k == "plafond_compression":
        # (07/12/2026) la case « plafond σ⊥ aussi en compression (convention interne) » du mot méthode : elle était rendue,
        # mais sa saisie refusée — une case morte (trouvée par le contrôle commun des établis, tests/test_api_web_modules.py)
        on = C.lire_bool(valeur)
        if on is None:
            raise SM._Refus("Plafond σ⊥ en compression : oui ou non")
        m["plafond_compression"] = bool(on)
    else:
        raise SM._Refus(f"Champ de méthode inconnu : {k}")


def _voisin(famille: str, ref: Optional[Dict]) -> str:
    """Dans une autre famille, le profilé de taille la plus proche (de masse la plus proche à taille égale)."""
    cands = [r for r in CAT.par_nom().values() if r["famille"] == famille]
    if not cands:
        raise SM._Refus(f"Famille inconnue : « {famille} »")
    if ref is None:
        ref = CAT.par_nom()[CF.POTEAU_DEFAUT]
    return min(cands, key=lambda r: (abs(SM._taille(r) - SM._taille(ref)), abs(r["masse"] - ref["masse"])))["nom"]


def _params(cas: Dict, ch: List, valeur) -> None:
    p = cas["params"]
    cfg = cas["config"]
    k = ch[0]
    if k in SM.TRONCONS[cfg] and len(ch) == 2:
        tr = p.setdefault(k, dict(CF.CONTINU))
        if ch[1] == "on":                        # la case de l'écran Streamlit (_troncons)
            tr["n"] = max(1, int(tr.get("n") or 0)) if bool(valeur) else 0
        elif ch[1] in ("n", "l"):
            tr[ch[1]] = SM._nombre(valeur, SM.MINIMUMS[("troncons", ch[1])], entier=ch[1] == "n", unite="mm" if ch[1] == "l" else "",
                                maxi=SM.N_TRONCONS_MAX if ch[1] == "n" else None)
        else:
            raise SM._Refus(f"Champ de tronçons inconnu : {ch[1]}")
        return
    if k == "cotes" and cfg == "C4" and len(ch) == 2:
        if ch[1] not in SM.COTES_C4:
            raise SM._Refus(f"Côté inconnu : {ch[1]}")
        cur = [c for c in p.get("cotes", []) if c in SM.COTES_C4]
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
        raise SM._Refus(f"Champ inconnu : {'/'.join(str(c) for c in ch)}")
    if cfg == "C8" and k in ("tA", "tB") and cas.get("ecran") is not None:
        # (l'écran « phrase ») les épaisseurs des pièces : la borne de bonne pratique de la gorge, f_y d'une pleine pénétration
        PS.changer_epaisseur(p, k, None if valeur in (None, "") else SM._nombre(valeur, 1.0, unite="mm"))
    elif k in SM.NUMERIQUES[cfg]:
        p[k] = SM._nombre(valeur, SM.MINIMUMS.get(("params", k)), unite="mm")
    elif k in SM.BOOLEENS[cfg]:
        p[k] = bool(valeur)
    elif k in ("nuance_A", "nuance_B"):
        if valeur not in ET.nuances():
            raise SM._Refus(f"Nuance inconnue : « {valeur} »")
        p[k] = valeur
    elif k in ("jonction", "jonction_semelles", "jonction_ame") and k in CF.PARAMS_DEFAUT[cfg]:
        if valeur not in CF.JONCTIONS:
            raise SM._Refus(f"Jonction inconnue : « {valeur} »")
        p[k] = valeur
    elif k == "frontaux" and cfg == "C1":
        x = SM._nombre(valeur, entier=True)
        if x not in SM.FRONTAUX:
            raise SM._Refus("Cordons frontaux : 0, 1 ou 2")
        p[k] = x
    elif k == "semelles" and cfg == "C5":
        if valeur not in SM.SEMELLES:
            raise SM._Refus(f"Semelles : « {valeur} » inconnu")
        p[k] = valeur
    elif k == "penetration" and cfg == "C7":
        if valeur not in SM.PENETRATIONS:
            raise SM._Refus(f"Pénétration : « {valeur} » inconnue")
        p[k] = valeur
    elif k == "poteau" and cfg in ("C3", "C4"):
        if valeur != "plat" and valeur not in SM._profils("I/H"):
            raise SM._Refus(f"Poteau inconnu au catalogue : « {valeur} »")
        p[k] = valeur
    elif k == "poteau_famille" and cfg in ("C3", "C4"):    # le premier menu du support : plat, ou une famille I/H
        cur = p.get("poteau") or "plat"
        rec = CAT.par_nom().get(cur)
        if valeur == "plat":
            p["poteau"] = "plat"
        elif valeur not in SM._familles("I/H"):
            raise SM._Refus(f"Famille inconnue : « {valeur} »")
        elif rec is None or rec["famille"] != valeur:
            p["poteau"] = _voisin(valeur, rec)
    elif k == "profil" and cfg in SM.GROUPES_PROFIL:
        if valeur not in SM._profils(SM.GROUPES_PROFIL[cfg]):
            raise SM._Refus(f"Profilé inconnu au catalogue : « {valeur} »")
        p[k] = valeur
    elif k == "profil_famille" and cfg in SM.GROUPES_PROFIL:
        rec = CAT.par_nom().get(p.get("profil") or "")
        if valeur not in SM._familles(SM.GROUPES_PROFIL[cfg]):
            raise SM._Refus(f"Famille inconnue : « {valeur} »")
        if rec is None or rec["famille"] != valeur:
            p["profil"] = _voisin(valeur, rec)
    else:
        raise SM._Refus(f"Champ inconnu pour {cfg} : {k}")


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
            raise SM._Refus("Cordon inconnu")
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
            raise SM._Refus("Il faut au moins un cordon")
        if not isinstance(ch[0], int) or not 0 <= ch[0] < len(lignes):      # « -1 » retirerait le dernier en silence
            raise SM._Refus("Cordon inconnu")
        del lignes[ch[0]]
        del extras[ch[0]]
    elif len(ch) >= 2 and isinstance(ch[0], int):
        if not 0 <= ch[0] < len(lignes):
            raise SM._Refus("Cordon inconnu")
        row = lignes[ch[0]]
        k = ch[1] if len(ch) == 2 else "/".join(ch[1:])
        ex = extras[ch[0]]
        if k == "type":
            if valeur not in ("segment", "arc"):
                raise SM._Refus(f"Type inconnu : « {valeur} »")
            if valeur != row["type"]:
                for c in ("longueur", "balayage", "portion", "arete", "frontal"):
                    ex.pop(c, None)
                row["type"] = valeur
                # amélioration du site : le nouveau type prend ses valeurs par défaut quand celles de la ligne le rendraient
                # dégénéré (un segment devenu arc a r = 0 dans l'écran Streamlit, qui le refuse ensuite)
                if valeur == "arc" and not (row.get("r") or 0) > 0:
                    row.update({c: CF.ELEMENT_ARC[c] for c in SM.COORDS_ARC})
                if valeur == "segment" and (row.get("x1"), row.get("y1")) == (row.get("x2"), row.get("y2")):
                    row.update({c: CF.ELEMENT_SEGMENT[c] for c in SM.COORDS_SEGMENT})
        elif k == "nom":
            nom = str(valeur or "").strip()
            if nom and any(r["nom"] == nom for i, r in enumerate(lignes) if i != ch[0]):
                raise SM._Refus(f"Un autre cordon s'appelle déjà « {nom} » : leurs résultats se mêleraient")
            row["nom"] = nom
        elif k == "cote":
            x = SM._nombre(valeur, entier=True)
            if x not in (1, -1):
                raise SM._Refus("Côté : +1 ou −1")
            row["cote"] = x
        elif k == "a":
            if LB.soudure_de(dict(row, **ex)) in LB.ENTIERES:
                raise SM._Refus(SM.SANS_GORGE)
            row["a"] = SM._nombre(valeur, SM.MINIMUMS[("element", "a")], unite="mm")
        elif k in ("troncons/n", "troncons/l"):
            c = k.split("/")[1]
            row[c] = SM._nombre(valeur, SM.MINIMUMS[("element", c)], entier=c == "n", unite="mm" if c == "l" else "",
                             maxi=SM.N_TRONCONS_MAX if c == "n" else None)
        elif k in SM.COORDS_SEGMENT + SM.COORDS_ARC:
            row[k] = SM._nombre(valeur)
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
                raise SM._Refus(f"Type de soudure inconnu : « {valeur} »")
            ex[k] = valeur
            ex.pop("p", None)                               # (la pénétration du gabarit dont il venait n'est plus la sienne)
        elif k == "t":
            # l'épaisseur de SA pièce (l'âme d'un C5 n'a pas celle de sa semelle) : au plus t_B — la plus mince des deux pièces
            # d'un bout à bout ; une pleine pénétration n'a pas d'autre gorge (24/12/2026, SOUD-06)
            ex.pop(k, None)
            t = LB.epaisseur_soudee(dict(row, **ex), p)
            x = SM._nombre(valeur, 1.0, unite="mm", maxi=t)
            ex.update(t=x, t_propre=x != t)
            if LB.soudure_de(dict(row, **ex)) in LB.ENTIERES:
                row["a"] = x
        elif k in ("longueur", "balayage"):
            if valeur in (None, ""):
                ex.pop(k, None)
            else:
                ex[k] = SM._nombre(valeur, unite="mm" if k != "balayage" else "")
        else:
            raise SM._Refus(f"Champ de cordon inconnu : {k}")
    else:
        raise SM._Refus("Saisie de cordon illisible")
    p["elements"] = [dict(element_depuis_ligne(r), **ex) for r, ex in zip(lignes, extras)]
    p.pop("cordons", None)
    # les noms complétés, comme au rendu suivant (les clés v2 gardées)
    p["elements"] = [garder_v2(src, element_depuis_ligne(r)) for src, r in zip(CF.elements_c8(p), lignes_c8(p))]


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
    base = SM.PENETRATIONS_P if info["sym"].startswith("p") else SM.GORGES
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
    cas = SM._cas(etat)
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
    cas = SM._cas(etat)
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
        rows.append({"nom": _nom_gorge(info, c["valeur"]), "col": C.fr(c["A_w"] or 0, 0), "taux": None, "etat": SM._pct(c["taux"]),
                     "niveau": C.niveau(c["taux"]), "cur": abs(c["valeur"] - float(info["valeur"])) < 1e-9, "opt": opt is not None and c is opt,
                     "prop": (f"{_nom_gorge(info, c['valeur'])} · A<sub>w</sub> = {C.fr(c['A_w'] or 0, 0)} mm² · η = {SM._pct(c['taux'])}"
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
    if cfg not in SM.GROUPES_PROFIL:
        raise ValueError("pas de profilé dans cette configuration")
    groupe = SM.GROUPES_PROFIL[cfg]
    cur = cas["params"].get("profil")
    rec = CAT.par_nom().get(cur)
    fams = [f for f in (familles or []) if f in SM._familles(groupe)] or ([rec["famille"]] if rec else SM._familles(groupe)[:1])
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
    rows = [{"nom": nom, "col": C.fr(masse, 1), "taux": None, "etat": SM._pct(t), "niveau": C.niveau(t), "cur": nom == cur,
             "opt": best is not None and nom == best[1], "prop": prop(r)} for masse, nom, t, r in cands]
    noms = [x[1] for x in cands]
    i_c = noms.index(cur) if cur in noms else 0
    i_o = noms.index(best[1]) if best else i_c
    filtres = "".join(f'<button type="button" class="fchip{" on" if f in fams else ""}" data-famille="{C.esc(f)}">{C.esc(f)}</button>'
                      for f in SM._familles(groupe))
    return C.selecteur("profil", "Profilé soudé · même soudure" if cfg == "C5" else "Tube soudé · même soudure",
                       "triés par masse · chaque profilé recalculé avec les mêmes cordons · un clic le retient", filtres, rows,
                       max(0, min(i_o, i_c) - 4), "kg/m")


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
    p = SM._cas(e)["params"]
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
        soudes = [el for el in SM._a_gorge(p) if LB.est_actif(el)]
        if p.get("elements") and not soudes:
            return '<p class="sdr-note">gorge : sans objet (pleine pénétration)</p>'
        cur = float(soudes[0]["a"]) if soudes else 0.0
        if soudes and all(LB.soudure_de(el) in LB.PENETREES for el in soudes):
            amax, lettre = None, "p"                # (une pénétration : bornée par l'épaisseur de sa pièce, que le moteur refuse de dépasser)
        for a in vals:
            c = copy.deepcopy(cas)
            e = {"cas": [c], "actif": 0}
            try:
                SE._ecrire_phrase(e, ["a"], str(a))
                r = ET.verifier(e["cas"][0])
                t = r.get("taux_max")
            except (SM._Refus, ValueError, KeyError):
                t = None
            rows.append((a, t, amax is not None and a > amax + 1e-9, "a"))
    if SP.charge_absente(cas):                         # (sans charge, rien n'est vérifié : ni taux, ni ★ — « a 3 ★ 0,0 % » avant, CROI-07)
        rows = [(a, None, hors, chemin) for a, _, hors, chemin in rows]
    pp = next((a for a, t, hors, _ in rows if t is not None and t <= 1.0 and not hors), None)
    h = []
    for a, t, hors, chemin in rows:
        bd = AFF.bande(t) if t is not None else "p"
        attrs = (' data-plus-petite=""' if a == pp else "") + (' class="on"' if abs(a - cur) < 1e-9 else "")
        if hors:
            attrs += f' disabled title="au-delà de 0,7·t_min = {SP.fr(amax, 1)} mm ({C.esc(CT.BORNE_GORGE)})"'
        h.append(f'<button type="button" data-sd-gorge="{SP.nb(a)}" data-chemin="{chemin}" data-valeur="{SP.val(a)}"{attrs}>'
                 f'{lettre} {SP.nb(a)}{" ★" if a == pp else ""} <span class="sdr-taux" data-bande="{bd}">{C.esc(taux_texte(t)) if t is not None else "—"}</span></button>')
    return "".join(h)


def resultat(etat: Dict) -> Dict:
    """La réponse de l'écran « phrase » : la phrase et ses éditeurs (``donnees``), la carte (``resultat``), les deux vues
    du dessin (``vues``), le résumé de la note (son cas le plus grave ; la phrase du cas ouvert, pour le .stab)."""
    toile = SS._toile(etat)
    cas = SM._cas(etat)
    resultats = [None if SP.sorte(c) == "neuf" else ET.verifier(c) for c in etat["cas"]]
    res = resultats[etat["actif"]]
    s = SP.sorte(cas)
    nom = cas.get("nom") or f"S{etat['actif'] + 1}"
    g = SS._champs_gabarit(etat, cas, res) if s != "neuf" else {}
    niveaux = ["c" if r is None else SR.niveau_cas(r) for r in resultats]
    donnees = SP.phrase_html(cas, res, nom) + SP.editeurs(etat, cas, res, g, niveaux)
    f = SS._fragments_carte(cas, res) if res is not None else {}
    carte = SCT.carte(etat, cas, res, f, SR.niveau_cas(res) if res is not None else "c")
    sc = None
    if res is not None:
        try:
            sc = SCN.scene(cas, res, SD.options_vue(cas))
        except (ValueError, KeyError, TypeError, ZeroDivisionError):    # pragma: no cover — une scène impossible n'arrête pas le calcul
            sc = None
    vs = SD.vues(cas, res, sc, toile)
    if s == "gabarit" and res is not None:             # (sans charge, pas de point qui gouverne : « ◉ 0,0 % » n'est pas un résultat)
        vs = SR._vues_gabarit(dict(res, gouvernant=None) if SP.charge_absente(cas) else res, vs, toile)
    return {"resultat": carte, "volets": "", "vues": vs, "phrase": "", "statut_html": "", "resume": SS._resume_phrase(etat, resultats),
            "donnees": donnees, "elements": ""}
