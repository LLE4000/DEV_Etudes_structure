# -*- coding: utf-8 -*-
"""La NOTE DE CALCUL PDF du module « Dalles béton armé » sur le site — les deux types, Dalle CSP et Prédalle + dalle CSP
(décision de l'ingénieur du 09/11/2026, S4 : la note se fait SUR LE SITE et dit les chiffres du site).

Elle n'est pas réécrite : c'est le générateur VALIDÉ de l'écran Streamlit (``modules/export_pdf_dalle.py`` v2, mise en
page ``ndc_pdf``) qui la produit, dans le navigateur (Pyodide), à partir des valeurs que l'écran Streamlit aurait en
mémoire pour la même dalle (les clés « dal<i>_… », « dal<i>_sec<j>_… » de ``st.session_state``). Ce fichier TRADUIT
l'état du site (``api_web/dalle.py``) en ces valeurs (``valeurs``), appelle ``export_pdf_dalle._collecter_resultats`` —
qui refait le calcul avec ``_compute_section``, le calcul du PDF Streamlit — puis complète chaque planche de ce que le
site sait en plus.

LES AXES. Le site pose les nappes l'une sur l'autre (api_web/dalle_positions.py : la direction secondaire, base et
renforts, sur la principale ; la règle de pose de la prédalle) et en fait l'axe de calcul (jeu de pose, arrondi :
beton/position.py) ; le générateur, lui, poserait X et Y au même niveau, à sa règle d'avant (``_auto_dist_couche``).
Chaque couche reçoit donc son axe de CALCUL du site (``POS.axes``) comme une distance SAISIE
(« dist_auto » faux, « dist_axe » = l'axe, écrit sans arrondi) — ce que l'écran Prédalle de Streamlit faisait déjà pour
sa note (``modules/predalle._valeurs_pour_export``, qui figeait l'axe à 0,01 cm près). Le centre de gravité imposé passe
par « ycdg » (« ycdg_auto » vrai sinon). Le calcul de la planche est alors celui de l'écran : mêmes formules, mêmes
axes (``tests/test_note_dalle.py`` le prouve cas par cas, et ``ecarts`` le revérifie à chaque note : un écart lève,
la note ne sort pas).

CE QUE LE SITE AJOUTE À LA PLANCHE (le générateur ne le sait pas) :
- l'ÉTAT : « Données incomplètes » pour une section sans aucun effort (jamais « Vérifié »), « Non vérifié » / « Vérifié »
  sinon — l'état de l'écran (api_web/plaque_compact.etat_bloc) ;
- les NIVEAUX DESSINÉS de la coupe : les positions RÉELLES du site (le générateur écartait deux axes trop proches pour
  le dessin — ``_coupe_dalle_depuis_R._niveaux``) ; chaque couche est dessinée là où elle est posée, comme sur la coupe
  de l'écran (règle du 13/11/2026 : le jeu de pose et l'arrondi n'entrent que dans le calcul) ;
- le VERDICT d'une nappe non conforme alors que A_s ≥ A_s,néc : acier excessif (A_s > A_s,max) ou d utile ≤ 0 — le
  générateur y écrirait « A_s < A_s,requise », qui est faux ;
- les OBSERVATIONS : les avertissements que l'écran affiche sous la section (enrobage nul lu 3 cm, nappes au même
  niveau par un axe saisi, base hors de la prédalle, couches croisées sur la prédalle, d utile ≤ 0) et, une fois par
  dalle, le périmètre d'une prédalle (ce qui n'est PAS vérifié) — les textes mêmes de l'écran, sans leur balisage ;
  écrites sous les données du panneau de gauche (la coupe cède, s'il le faut, le juste nécessaire sans descendre sous
  ``coupe_min``), sinon en fin de planche ;
- la SUITE d'une planche qui déborde ses deux colonnes : une page suivante, à la même mise en page — jamais une troisième
  colonne (le propriétaire, 14/11/2026 : « il ne faut pas que tu me crées une troisième colonne qui est moche » ;
  ``planche_suite`` du kit). La dalle, la prédalle et la poutre (api_web/note_poutre.py) ont la même planche.

Plusieurs dalles : une note, une planche par section, dans l'ordre des dalles. Chaque dalle est traduite à part (γs et
le jeu sont ceux de la note sur le site, mais une note relue pourrait en porter de différents), puis les planches sont
réunies dans un seul document.
"""
import base64
import copy
import html
import json
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from beton.dalle import entree as EN
from beton.dalle import moteur as MO

from . import dalle_positions as POS
from . import dalle_predalle as AP

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ETAT_INCOMPLET = "Données incomplètes"
PARTIE = "Dalles en béton armé"
# la tolérance de ``ecarts`` (relative) : les deux calculs font les mêmes opérations sur les mêmes flottants
TOLERANCE = 1e-9
TITRE_OBSERVATIONS = "Observations"
# les OBSERVATIONS s'écrivent sous les données du panneau de gauche ; quand la place y manque, la coupe cède le juste
# nécessaire, sans descendre sous ``coupe_min`` ; au-delà, elles passent en fin de planche (``_observations_en_colonnes``).
# MESURÉ le 09/11/2026 (en réduisant la coupe de 5 en 5 pt jusqu'au premier chevauchement de deux de ses textes) : la plus
# petite coupe à deux schémas sans chevauchement fait 180 à 200 pt pour h = 10 à 15 cm, 225 (20 cm), 240 (30 cm), 245
# (40 cm), 260 (50 cm), 280 (60 cm), CSP comme prédalle — sous elle, l'étiquette de la nappe supérieure monte sur la
# ligne du titre de son schéma (« filants : dir. Y »). COUPE_MIN = (a, b) par nombre de schémas : a + b·h (h en cm),
# au-dessus de chaque mesure d'au moins 10 pt ; tests/test_note_dalle.py le revérifie (h de 12 à 60 cm).
COUPE_MIN = {1: (110.0, 0.75), 2: (205.0, 1.5)}
TETE_OBSERVATIONS = 17.0      # pt : le titre « OBSERVATIONS » et son filet, au-dessus du texte
ECART_OBSERVATIONS = 2.5      # pt : entre deux observations
INTERLIGNE = 1.32             # l'interligne des paragraphes du kit (Doc.para)
MARGE_PANNEAU = 2.0           # pt : la dernière ligne au-dessus de la marge de la page (le panneau descend à marge − 4)
CLE_HC = "hauteur_coupe"      # la hauteur de la coupe à la dernière construction (pt)
# la place des étiquettes à droite de la coupe : celle que ndc_pdf/styles.planche donne à draw_section (label_w=96) —
# le dessinateur des planches qui ont des observations dessine la même coupe (tests/test_note_dalle.py le compare)
LARGEUR_ETIQUETTES = 96
# les deux retouches du propriétaire (13/11/2026) sur la planche du générateur : le symbole d'une ligne clé-valeur collé à
# sa valeur (``Style.sym_col_v`` : 1.0, au lieu de 0,52 de la colonne) ; les lignes d'une accolade sans alignement
# des « = » (``Style.cases_align``)
SYMBOLE_COLLE = 1.0
EGALITES_ALIGNEES = False


def _beton() -> Dict:
    """Les classes de béton : le fichier que lisent le moteur du site et l'écran Streamlit (``beton_classes.json``)."""
    with open(os.path.join(RACINE, "beton_classes.json"), encoding="utf-8") as f:
        return json.load(f)


def _axe(x: float) -> str:
    """Un axe écrit pour le champ « Dist. axe » de l'écran, SANS arrondi (le générateur le relit par float) : la note
    calcule sur l'axe même du site, au bit près."""
    return repr(float(x)).replace(".", ",")


# ------------------------------------------------------------------ l'état du site → les valeurs de l'écran Streamlit
def valeurs(d: Dict, did: int = 1) -> Tuple[List[Dict], Dict]:
    """(dalles, values) de l'écran Streamlit pour UNE dalle du site (normalisée, avec ses clés « type » et « verrou ») —
    ``did`` : son numéro dans la note. Ce que ``generer_rapport_pdf`` / ``_collecter_resultats`` attendent : la liste
    ``[{"id", "nom", "sections": [{"id", "nom"}]}]`` et les valeurs de ``st.session_state``.

    Chaque couche reçoit son axe EFFECTIF du site (``POS.axes`` : l'axe saisi, sinon l'automatique du site, nappes
    posées l'une sur l'autre) comme une distance saisie ; un centre de gravité saisi passe par « ycdg ». Une prédalle
    passe sa peau (« h_pre » : la coupe et les DIMENSIONS de la planche la disent)."""
    def kd(base):
        return f"dal{did}_{base}"
    v = {"gamma_s": d["gamma_s"], "jeu_enrobage_cm": d["jeu_premier_lit"],
         f"meta_dalle_nom_{did}": d["nom"], kd("beton"): d["beton"], kd("fyk"): d["fyk"], kd("b"): d["b"],
         kd("h"): d["h"], kd("enrobage_beton"): d["enrobage"], kd("dir_principale"): d["dir_principale"]}
    if POS.type_dalle(d) == "predalle":
        v[kd("h_pre")] = d["h_pre"]
    sections = []
    for j, s in enumerate(d["sections"]):
        sid = j + 1

        def ks(base):
            return f"dal{did}_sec{sid}_{base}"
        sections.append({"id": sid, "nom": s["nom"]})
        v[f"meta_dal{did}_nom_{sid}"] = s["nom"]
        for k in EN.MOMENTS + ("V",):
            v[ks(k)] = s[k]
        axes = POS.axes(d, s)
        for f in EN.FACES:
            face = s["faces"][f]
            v[ks(f"ncouches_{f}")] = len(face["couches"])
            for i, (c, e) in enumerate(zip(face["couches"], axes[f]), start=1):
                v[ks(f"arm_type_{f}_c{i}")] = EN.LIBELLES_TYPES[c["type"]]
                v[ks(f"treillis_{f}_c{i}")] = c["treillis"]
                v[ks(f"ø_barres_{f}_c{i}")] = c["d"]
                v[ks(f"esp_barres_{f}_c{i}")] = c["esp"]
                v[ks(f"n_barres_{f}_c{i}")] = c["n"]
                v[ks(f"dist_auto_{f}_c{i}")] = False
                v[ks(f"dist_axe_{f}_c{i}")] = _axe(e)
            v[ks(f"ycdg_auto_{f}")] = face["yG"] is None
            v[ks(f"ycdg_{f}")] = "" if face["yG"] is None else _axe(face["yG"])
    return [{"id": did, "nom": d["nom"], "sections": sections}], v


# ------------------------------------------------------------------ ce que l'écran dit, en texte (pour la planche)
def _texte(fragment: str) -> str:
    """Le texte d'un fragment HTML de l'écran (un message, une aide), sans balises ni entités : la planche l'écrit tel
    que l'écran le montre — un indice de l'écran (« A<sub>s,req</sub> ») nommé « A_s,req », que la planche compose
    (``compose`` ; étape 5, S3 point 5 : il s'écrivait « As,req » à côté des formules qui le composent). Les insécables de
    l'écran restent (« 1 000 », « 5 mm » d'un tenant)."""
    t = re.sub(r"<sub>([\w,]+)</sub>", r"_\1", fragment)
    t = re.sub(r"<[^>]+>", "", t)
    return re.sub(r"[ \t\r\n]+", " ", html.unescape(t)).strip(" \t\r\n")


def _messages(fragment: str) -> List[str]:
    """Les messages d'un fragment de l'écran (``C.message`` : un ``<div class="msg…">`` chacun), en texte."""
    return [_texte(m) for m in re.findall(r'<div class="msg[^"]*">(.*?)</div>', fragment, flags=re.S)]


def observations(d: Dict, r: Dict, i: int) -> List[str]:
    """Ce que l'écran affiche sous la section ``i`` en plus des vérifications : ses avertissements (ceux du type :
    api_web/dalle._avertissements_de) ; sur la première planche de la dalle, ceux de la dalle entière (sans section)
    puis le périmètre du type (ce qui n'est pas vérifié : la prédalle, et depuis le 10/11/2026 la dalle coulée en place,
    api_web/dalle.texte_perimetre) — l'écran le dit une fois, sous le résultat de la dalle. Les textes de l'écran, sans
    balisage."""
    from . import dalle as DL
    out = _messages(DL._avertissements_de(d, r, i))
    if i == 0:                           # ce qui vaut pour toute la dalle : une fois, sur sa première planche
        out += _messages(DL._avertissements_de(d, r))
        perimetre = DL.texte_perimetre(d)
        if perimetre:
            out.append(_texte(perimetre))
    return out


def etat_label(rs: Dict) -> str:
    """L'état de la planche, celui de l'en-tête du bloc de l'écran (api_web/plaque_compact.etat_bloc) dans les mots de la
    note : « Non vérifié » d'abord (une non-conformité sans effort n'est jamais cachée), « Données incomplètes » sans
    aucun effort, « Vérifié » sinon."""
    from ndc_pdf import data as ND
    if rs["statut"] == MO.NOK:
        return ND.ETAT_LABELS["nok"]
    if not rs["sollicitee"]:
        return ETAT_INCOMPLET
    return ND.ETAT_LABELS["ok"]


# ------------------------------------------------------------------ le contrôle : la planche dit-elle l'écran ?
def _proche(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= TOLERANCE * max(1.0, abs(float(a)), abs(float(b)))


def ecarts(R: Dict, rs: Dict) -> List[Tuple]:
    """Les grandeurs où la planche (``R`` : ``export_pdf_dalle._compute_section``) diffère de l'écran (``rs`` : la
    section du moteur du site) — vide quand la note dit l'écran : hauteur (h_u,min, h_min, état), chaque nappe (axe de
    chaque couche, y_G, d, A_s,req, A_s,min, A_s posé, état), τ et τ_adm (et leur état), l'état de la section."""
    g = rs["grandeurs"]
    out = []

    def cmp(nom, a, b):
        if not _proche(a, b):
            out.append((nom, a, b))
    cmp("hu_min", R["hmin"], g["hu_min"])
    cmp("h_min", R["h_min_dalle"], g["h_min"])
    if R["etat_h"] != g["etat_hauteur"]:
        out.append(("etat_hauteur", R["etat_h"], g["etat_hauteur"]))
    cmp("As_max", R["As_max"], g["As_max"])
    for f in EN.FACES:
        cote, dk = f.split("_")
        D = R["dirs"][dk]
        geo = D[f"geo_{cote}"]
        if len(geo["couches"]) != len(rs["faces"][f]["couches"]):
            out.append((f"{f} couches", len(geo["couches"]), len(rs["faces"][f]["couches"])))
            continue
        for j, (c, c_s) in enumerate(zip(geo["couches"], rs["faces"][f]["couches"])):
            cmp(f"{f} axe {j}", c["e"], c_s["e"])
            cmp(f"{f} As/m {j}", c["As_pm"], c_s["As_pm"])
        cmp(f"yG_{f}", geo["e_cdg"], g[f"yG_{f}"])
        cmp(f"d_{f}", D["di" if cote == "inf" else "ds"], g[f"d_{f}"])
        cmp(f"M_{f}", D[f"M_{cote}"], g[f"M_{f}"])
        cmp(f"As_req_{f}", D[f"As_req_{cote}"], g[f"As_req_{f}"])
        cmp(f"As_min_{f}", D[f"As_min_{cote}"], g[f"As_min_{f}"])
        cmp(f"As_{f}", D[f"As_{cote}"], g[f"As_{f}"])
        if D[f"etat_{cote}"] != g[f"etat_{f}"]:
            out.append((f"etat_{f}", D[f"etat_{cote}"], g[f"etat_{f}"]))
    Sh = R["shear"]
    if g["V"] > 0:
        if Sh is None:
            out.append(("tau", None, g["tau"]))
        else:
            cmp("tau", Sh["tau"], g["tau"])
            cmp("tau_adm", Sh["tau_adm"], g["tau_adm"])
            if Sh["etat_tau"] != g["etat_tau"]:
                out.append(("etat_tau", Sh["etat_tau"], g["etat_tau"]))
    elif Sh is not None:
        out.append(("tau sans V", Sh["tau"], 0.0))
    # (une prédalle : la planche est celle de la PLEINE prédalle — le joint, lot 5, est ajouté par le site ; le moteur garde
    #  son statut d'avant le joint dans « pleine_predalle »)
    statut = rs.get("pleine_predalle", rs)["statut"]
    if R["etat_global"] != statut:
        out.append(("statut", R["etat_global"], statut))
    return out


# ------------------------------------------------------------------ les planches
def resultats(etat: Dict) -> List[Dict]:
    """Les planches de la note (les payloads de ``ndc_pdf.data.construire_sections_dalle``) : celles du PDF Streamlit,
    une par section de chaque dalle, complétées de ce que l'écran dit (« site » : la section calculée par le moteur du
    site, l'état, les observations). Lève ValueError si une planche ne dit pas les chiffres de l'écran (``ecarts``) :
    la note ne sort pas."""
    from modules import export_pdf_dalle as EPD
    from . import dalle as DL
    beton = _beton()
    out = []
    for di, d in enumerate(etat["dalles"]):
        r = DL._calculer(d)
        dalles, vals = valeurs(d, di + 1)
        planches = EPD._collecter_resultats(dalles, vals, beton)
        if len(planches) != len(r["sections"]):
            raise ValueError(f"dalle « {d['nom']} » : {len(planches)} planche(s) pour {len(r['sections'])} section(s)")
        for i, (pl, rs) in enumerate(zip(planches, r["sections"])):
            e = ecarts(pl["R"], rs)
            if e:
                nom, a, b = e[0]
                raise ValueError(f"La note PDF ne dirait pas les chiffres de l'écran pour « {d['nom']} · {rs['titre']} » "
                                 f"({nom} : {a!r} dans la note, {b!r} à l'écran) : elle n'est pas produite.")
            pl["site"] = rs
            pl["etat_label"] = etat_label(rs)
            pl["observations"] = observations(d, r, i)
            out.append(pl)
    return out


def _niveaux_reels(coupe: Dict, R: Dict, rs: Dict) -> None:
    """Les niveaux dessinés de la coupe = les positions RÉELLES des couches (mm, depuis la face : la règle du
    13/11/2026, beton/position.py — le dessin montre les barres là où elles sont posées ; le jeu de pose et l'arrondi
    n'entrent que dans le calcul), couche par couche, lues dans le résultat du SITE ``rs`` — dans l'ordre des schémas
    du générateur (la direction principale, puis la secondaire ; une seule quand elles sont identiques)."""
    p = R["principale"]
    s = MO.direction_secondaire(p)
    montrees = [p, s][:len(coupe["schemas"])]
    for sch, dk in zip(coupe["schemas"], montrees):
        o = MO.direction_secondaire(dk)
        for cle, direction in (("points", dk), ("filants", o)):
            for face in ("inf", "sup"):
                for c_dessin, c in zip(sch[f"{cle}_{face}"], rs["faces"][f"{face}_{direction}"]["couches"]):
                    c_dessin["e"] = float(c["e_reel"]) * 10.0


def _verdict_site(v_pdf: Dict, v: Dict, rs: Dict) -> None:
    """Le verdict d'une nappe que le moteur déclare non conforme pour une raison que « A_s ≥ A_s,néc » ne dit pas : acier
    excessif (A_s couvre A_s,néc), ou d ≤ 0 QUEL QUE SOIT le taux — la comparaison qui la rend non conforme, comme
    l'écran (api_web/dalle._verdict). (13/11/2026 : « d ≤ 0 » n'est plus répété dans les observations, l'écran le dit
    dans la ligne de la face ; au-delà de 100 %, le verdict disait seulement « A_s < A_s,néc » — la raison n'était que
    dans l'observation.)"""
    from ndc_pdf import data as ND
    if v["etat"] != MO.NOK or (v["taux"] > 1 and "d_utile_negatif" not in v["motifs"]):
        return
    cote, dk = v["cle"].split("_")
    face = "inférieure" if cote == "inf" else "supérieure"
    if "acier_excessif" in v["motifs"] and v["taux"] <= 1:
        txt = (f"Section d'armature {face} {dk.upper()} : {ND.fn(v['limite'], 0)} mm² > section d'armature maximale : "
               f"{ND.fn(v['As_max'], 0)} mm² (acier excessif)")
    elif "d_utile_negatif" in v["motifs"]:
        d_u = rs["grandeurs"]["d_" + v["cle"]]
        txt = (f"Hauteur utile {face} {dk.upper()} : d = {ND.fn(d_u, 1)} cm ≤ 0 — position des couches incompatible avec "
               "l'épaisseur")
    else:
        return
    v_pdf["verdicts"] = [dict(etat="ko", texte=ND._unites_insecables(txt))]


def joindre(v_pdf: Dict, rs: Dict, R: Dict) -> None:
    """Le JOINT d'une prédalle (lot 5, beton/predalle/joint.py) ajouté au bloc de l'armature inférieure SECONDAIRE
    (``v_pdf``, dans la forme du générateur : ``ndc_pdf.data._verif_armatures_dalle``) — la direction secondaire vérifiée
    deux fois, en pleine prédalle puis au joint.

    COURT, pour que la planche d'une prédalle tienne sur sa page comme celle d'une dalle (le propriétaire, 14/11/2026 :
    « juste le texte dans armature de couture, on va réduire ça ») : un sous-titre ; UNE ligne qui dit les barres de
    couture (posées sur la prédalle, leur longueur : 2 × le côté arrondi) et d au joint ; les formules sans libellé (le
    sous-titre dit « au joint » une fois) — A_s,req au joint, A_s,min quand il gouverne, la hauteur minimale au joint
    quand elle gouverne celle de la section ; un verdict d'une ligne. MESURÉ le 14/11/2026 : 61 à 78 pt au lieu de 90 à
    117 (l'exemple du lot 5 : 76 au lieu de 115) — sa planche tient sur une page (tests/test_note_dalle.py, avec la
    mutation qui le rallonge). Les chiffres du SITE : ``rs["joint"]``, la vérification « joint », les grandeurs
    « …_joint » ; l₀, la pose détaillée : la fenêtre de calcul de l'écran."""
    from ndc_pdf import data as ND
    fn = ND.fn
    j, g = rs["joint"], rs["grandeurs"]
    v = next(x for x in rs["verifications"] if x["cle"] == "joint")
    sec, lg = j["direction"], j["longueur"]
    ok = v["etat"] == MO.OK
    if "d_utile_negatif" in v["motifs"]:
        txt = f"Au joint {sec.upper()} : d = {fn(j['d'], 1)} cm ≤ 0 — barres de couture hors de l'épaisseur"
    else:
        txt = (f"Au joint {sec.upper()} : {fn(v['limite'], 0)} mm² {'≥' if ok else '<'} section d'armature requise : "
               f"{fn(v['valeur'], 0)} mm²")
    verdicts = [dict(etat="ok" if ok else "ko", texte=ND._unites_insecables(txt))]
    ok_h = g["etat_hauteur_joint"] == MO.OK
    if not ok_h:
        verdicts.append(_verdict_hauteur_joint(rs, False))
    M = g["M_joint"]
    # (BETO-04 : la longueur que la BASE recouverte demande, plus grosse et plus espacée que la couture — dit, sans quoi
    #  elle ne se retrouve pas depuis le Ø de la couture ; en deux mots : la ligne ne se replie pas)
    base = f" (base Ø{ND.saisie(lg['d'])})" if lg["barre"] == "base" else ""
    # (un sous-titre, la ligne des barres — « p », repliée s'il le faut —, les formules, enfin le verdict du joint : le
    #  gabarit dessine le verdict k là où il trouve (« k », k))
    items = [("s", "Au joint des prédalles"),
             ("p", f"Barres de couture {j['geometrie']['libelle']} sur {j['couture']['sur']}, 2 × {fn(lg['cote'], 0)} cm{base} : "
                   f"d = {ND.saisie_f(g['h'])} − {fn(j['yG'], 1)} = {fn(j['d'], 1)} cm"),
             ("f", "", rf"A_{{s,req}} = \frac{{{ND.sci_saisie(M * 1e6)}}}{{{fn(R['fyd'], 1)} \cdot 0,9 \cdot {fn(j['d'] * 10, 0)}}}"
                       rf" = \res{{{fn(j['As_req'], 0)} \u{{mm}}^{{2}}}}")]
    if j["As_min"] > j["As_req"]:
        items.append(_acier_min_joint(j, "sup"))
    hv = next(x for x in rs["verifications"] if x["cle"] == "hauteur")
    if hv.get("face") == "joint" or not ok_h:
        items.append(("f", "", rf"h_{{u,min}} + d_{{1}} = {fn(g['hu_min_joint'], 1)} + {fn(g['yG_joint'], 1)}"
                               rf" = \res{{{fn(g['h_min_joint'], 1)} \u{{cm}}}} {r'\le' if ok_h else '>'} h = {ND.saisie_f(g['h'])} \u{{cm}}"))
    n0 = len(v_pdf["verdicts"])
    v_pdf["items"] = list(v_pdf["items"]) + items + [("k", n0 + k) for k in range(len(verdicts))]
    v_pdf["verdicts"] = list(v_pdf["verdicts"]) + verdicts


def _verdict_hauteur_joint(rs: Dict, sup: bool) -> Dict:
    """Le verdict de la hauteur AU JOINT, sur une ligne : « Épaisseur de la dalle : 20 cm < hauteur minimale au joint :
    21,0 cm » ; pour sa face supérieure (``sup``, BETO-01), l'épaisseur est celle du béton coulé en place, h − h_p."""
    from ndc_pdf import data as ND
    g = rs["grandeurs"]
    quoi, h, k = ("Béton coulé en place", g["h_coule"], "_joint_sup") if sup else ("Épaisseur de la dalle", g["h"], "_joint")
    ok = g[f"etat_hauteur{k}"] == MO.OK
    return dict(etat="ok" if ok else "ko", texte=ND._unites_insecables(
        f"{quoi} : {ND.saisie(h)} cm {'≥' if ok else '<'} hauteur minimale au joint : {ND.fn(g[f'h_min{k}'], 1)} cm"))


def _acier_min_joint(x: Dict, opposee: str) -> Tuple:
    """La ligne A_s,min d'un bloc « Au joint des prédalles » : la valeur, que le bloc de la nappe calcule — sauf quand le
    quart de l'acier que la face ``opposee`` demande AU JOINT gouverne : il s'écrit alors en entier, à refaire à la main."""
    from ndc_pdf import data as ND
    quart = "" if x["As_min_terme"] != "opposee" else (rf"0,25 \cdot A_{{s,req,{opposee}}} = 0,25 \cdot "
                                                       rf"{ND.fn(x['As_min'] / MO.K_AS_MIN_OPPOSEE, 0)} = ")
    return ("f", "", rf"A_{{s,min}} = {quart}\res{{{ND.fn(x['As_min'], 0)} \u{{mm}}^{{2}}}}")


def epaisseur_totale(v_pdf: Dict, quoi: str) -> None:
    """Ce qui fait valoir l'ÉPAISSEUR TOTALE d'une prédalle sous un moment qui tend le dessus — la compression est en bas,
    dans la peau (BETO-01) —, dit là où elle sert : le libellé de la hauteur utile du bloc. Aucune ligne de plus."""
    v_pdf["items"] = [("f", f"{it[1]} — {quoi[0].lower()}{quoi[1:]}", it[2]) if it[:2] == ("f", "Hauteur utile") else it
                      for it in v_pdf["items"]]


def joindre_sup(v_pdf: Dict, rs: Dict, R: Dict) -> None:
    """La face SUPÉRIEURE au joint d'une prédalle (BETO-01, audit du 23/12/2026) ajoutée au bloc de l'armature supérieure
    SECONDAIRE, dans la forme de ``joindre`` : d dans le seul béton coulé en place, A_s,req au joint, la hauteur minimale au
    joint quand elle gouverne celle de la section, ses verdicts. Les joints déclarés remplis (la case de la rubrique 1) :
    l'épaisseur totale vaut, le bloc le dit (``epaisseur_totale``). Rien sans moment qui tende cette face."""
    from ndc_pdf import data as ND
    fn = ND.fn
    j, g = rs["joint"], rs["grandeurs"]
    if not g[f"M_sup_{j['direction']}"] > 0:
        return
    if j["rempli"]:
        epaisseur_totale(v_pdf, AP.JOINTS_REMPLIS)
        return
    x = j["sup"]
    ok, ok_h = x["etat"] == MO.OK, x["etat_hauteur"] == MO.OK
    verdicts = [dict(etat="ok" if ok else "ko", texte=ND._unites_insecables(
        f"Au joint {j['direction'].upper()} : d = {fn(x['d'], 1)} cm ≤ 0 — armatures hors du béton coulé en place" if x["d"] <= 0 else
        f"Au joint {j['direction'].upper()} : {fn(x['As'], 0)} mm² {'≥' if ok else '<'} section d'armature requise : {fn(x['besoin'], 0)} mm²"))]
    items = [("s", "Au joint des prédalles"),
             ("p", f"Béton coulé en place seul : d = {ND.saisie_f(g['h'])} − {ND.saisie_f(g['h_pre'])} − {fn(x['yG'], 1)} = {fn(x['d'], 1)} cm"),
             ("f", "", rf"A_{{s,req}} = \frac{{{ND.sci_saisie(x['M'] * 1e6)}}}{{{fn(R['fyd'], 1)} \cdot 0,9 \cdot {fn(max(x['d'], MO.D_CALCUL_MIN) * 10, 0)}}}"
                       rf" = \res{{{fn(x['As_req'], 0)} \u{{mm}}^{{2}}}}")]
    if x["As_min"] > x["As_req"]:
        items.append(_acier_min_joint(x, "inf"))
    hv = next(v for v in rs["verifications"] if v["cle"] == "hauteur")
    if hv.get("face") == "joint_sup" or not ok_h:
        items.append(("f", "", rf"h_{{u,min}} + d_{{1}} = {fn(x['hu_min'], 1)} + {fn(x['yG'], 1)} = \res{{{fn(x['h_min'], 1)} \u{{cm}}}}"
                               rf" {r'\le' if ok_h else '>'} h \minus h_{{p}} = {ND.saisie_f(x['h'])} \u{{cm}}"))
    if not ok_h:
        verdicts.append(_verdict_hauteur_joint(rs, True))
    n0 = len(v_pdf["verdicts"])
    v_pdf["items"] = list(v_pdf["items"]) + items + [("k", n0 + k) for k in range(len(verdicts))]
    v_pdf["verdicts"] = list(v_pdf["verdicts"]) + verdicts


def hauteur_joint(sec: Dict, rs: Dict) -> None:
    """(DF-08 et DE-04, audit du 28/11/2026) Quand le JOINT gouverne la hauteur — la ligne « Hauteur » de l'écran prend sa
    famille, ``face`` « joint », ou « joint_sup » pour sa face supérieure (BETO-01) —, le verdict du bloc 1 « Vérification de
    la hauteur » dit la hauteur minimale AU JOINT et renvoie au bloc qui la calcule (celui de l'armature secondaire,
    ``joindre`` et ``joindre_sup``) : sa couleur suit celle de la ligne de l'écran. Ses formules restent celles de la PLEINE
    prédalle (le générateur ; ``ecarts`` les compare) ; aucun chiffre ne change."""
    hv = next(x for x in rs["verifications"] if x["cle"] == "hauteur")
    if hv.get("face") not in ("joint", "joint_sup"):
        return
    # (les mots du verdict du joint, ``joindre`` — COURT : une ligne, comme celui qu'il remplace ; MESURÉ le 28/11/2026,
    #  « … au joint X : 21,0 cm (bloc 3) » passait sur deux lignes et la planche de l'exemple du lot 5 sur deux pages)
    sec["verifs"][0]["verdicts"] = [_verdict_hauteur_joint(rs, hv["face"] == "joint_sup")]


class _Blocs(list):
    """Les blocs de données d'une planche (``sec["blocs"]`` : DIMENSIONS, MATÉRIAUX, SOLLICITATIONS), qui portent en
    plus les OBSERVATIONS de l'écran à écrire dessous (``observations``) — et, après une construction, la place qui leur
    a manqué (``manque``, pt). Une liste ordinaire pour le kit : ``_data`` la parcourt comme avant."""
    def __init__(self, blocs=(), observations=()):
        super().__init__(blocs)
        self.observations = list(observations)
        self.manque = 0.0


def compose(t: str) -> Optional[str]:
    """Une observation dont un symbole porte un indice (« y_G imposé à 4,2 cm »), en texte riche du kit ; None quand elle n'en
    a pas : elle se replie comme avant (lot DH, étape 5, S3 point 5 : aucun tiret bas dans une note)."""
    from ndc_pdf import riche as RI
    r = RI.auto(t)
    return r if r != t else None


def item_observation(t: str) -> tuple:
    """L'élément de planche d'une observation : un paragraphe, riche quand un symbole s'y compose (son texte gardé en 3e)."""
    r = compose(t)
    return ("p", t) if r is None else ("pr", r, t)


def _hauteur_observations(d, S, textes: List[str], largeur: float) -> float:
    """La hauteur (pt) des observations repliées dans ``largeur`` : le titre, puis chaque texte."""
    from ndc_pdf import riche as RI

    def lignes(t):
        r = compose(t)
        return d.wrap(t, S.f_b, S.s_lab, largeur) if r is None else RI.envelopper(r, S.f_b, S.s_lab, S._ms_col(S.ink), largeur)
    return TETE_OBSERVATIONS + sum(len(lignes(t)) * S.s_lab * INTERLIGNE + ECART_OBSERVATIONS for t in textes)


def _ecrire_observations(d, S, x: float, haut: float, w: float, textes: List[str]) -> None:
    """Les observations sous les données du panneau de gauche, à partir de ``haut`` : un titre comme « DIMENSIONS »,
    puis chaque texte replié dans la largeur du panneau."""
    from ndc_pdf.kit import Frame, mix
    fr = Frame(x, haut, w, 0)
    fr.down(12)
    d.t(fr.x, fr.y, TITRE_OBSERVATIONS.upper(), S.f_v, 6.3, S.acc, track=1.15)
    fr.down(3)
    d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.12), 0.5)
    from ndc_pdf import riche as RI
    for t in textes:
        fr.down(ECART_OBSERVATIONS)
        r = compose(t)
        if r is None:
            d.para(fr, t, S.f_b, S.s_lab, S.ink, lead=INTERLIGNE)
        else:
            RI.paragraphe(d, fr, r, S.f_b, S.s_lab, S.ink, S._ms_col(S.ink), INTERLIGNE)


def _style():
    """Le style de la note : celui du générateur (``export_pdf._style_ndc`` : la palette, deux colonnes de calcul), dont
    une planche qui déborde se POURSUIT sur une page suivante (``planche_suite`` du kit — jamais une troisième colonne,
    le propriétaire, 14/11/2026), et dont les DONNÉES du panneau de gauche (``_data``) sont suivies des observations de
    l'écran, quand la planche en a (``_Blocs.observations``) et que la place, sous les données, les contient ; sinon la
    place qui manque est notée (``_Blocs.manque``) et rien n'est écrit — ``document`` fait alors de la place (la coupe
    moins haute) ou reporte les observations en fin de planche. Hériter du style est l'extension du kit : ni le kit ni
    le générateur ne changent."""
    from modules import export_pdf as EP
    base = EP._style_ndc(2)

    class StyleNote(type(base)):
        # le propriétaire, 13/11/2026 (« je préférais l'ancienne note », deux retouches) : le symbole d'une ligne
        # « Moment inférieur Y  M_y,inf  35,0 kNm » collé à sa valeur (le kit le pose au milieu de la colonne), et chaque
        # ligne de l'accolade « A_s,min = max { … } » avec son « = » à côté de son calcul (le kit les aligne tous)
        sym_col_v = SYMBOLE_COLLE
        cases_align = EGALITES_ALIGNEES
        planche_suite = True

        def _data(self, d, ms, x, y, w, blocs, *a, **k):
            bas = super()._data(d, ms, x, y, w, blocs, *a, **k)
            textes = getattr(blocs, "observations", None)
            if textes:
                besoin = _hauteur_observations(d, self, textes, w)
                place = bas - (self.margin + MARGE_PANNEAU)
                blocs.manque = max(0.0, besoin - place)
                if not blocs.manque:
                    _ecrire_observations(d, self, x, bas, w, textes)
            return bas
    s = StyleNote()
    s.n_cols = base.n_cols
    return s


def _hauteur_coupe(sec: Dict):
    """Le dessinateur du panneau de gauche (l'extension ``sec["dessin"]`` du kit) d'une planche qui a des observations :
    la coupe telle que le kit la dessine (``draw_section``, ``LARGEUR_ETIQUETTES``), sa hauteur notée (``CLE_HC``) —
    pour la réduire, s'il le faut, du juste nécessaire."""
    def dessin(d, x, y, w, h, S):
        from ndc_pdf import styles as STY
        sec[CLE_HC] = h
        STY.draw_section(d.c, x, y, w, h, sec["coupe"], S.sec_style(), label_w=LARGEUR_ETIQUETTES)
    return dessin


def coupe_min(sec: Dict) -> float:
    """La plus petite hauteur (pt) que la coupe d'une planche peut prendre sans que ses textes se chevauchent :
    COUPE_MIN de son nombre de schémas, pour son épaisseur."""
    a, b = COUPE_MIN[min(2, max(1, len(sec["coupe"]["schemas"])))]
    return a + b * float(sec["coupe"]["h"]) / 10.0


def _observations_en_colonnes(sec: Dict) -> None:
    """Le repli : les observations en fin de planche, une vérification de plus (du texte, sans verdict) ; la coupe
    reprend sa hauteur."""
    textes = list(sec["blocs"].observations)
    sec["blocs"].observations = []
    sec.pop("coupe_h", None)
    sec["verifs"].append(dict(num=len(sec["verifs"]) + 1, titre=TITRE_OBSERVATIONS,
                              items=[item_observation(t) for t in textes], verdicts=[]))


def sections(etat: Dict) -> List[Dict]:
    """Les planches mises en forme (``construire_sections_dalle``), complétées : l'état de l'écran, les niveaux du
    calcul sur la coupe, le verdict d'une nappe non conforme sous 100 %, les observations de l'écran (sous les données
    du panneau de gauche : ``sec["blocs"].observations``)."""
    from ndc_pdf import data as ND
    planches = resultats(etat)
    out = ND.construire_sections_dalle(planches)
    for sec, pl in zip(out, planches):
        rs = pl["site"]
        sec["etat"] = pl["etat_label"]
        _niveaux_reels(sec["coupe"], pl["R"], rs)
        # les vérifications 2 à 5 de la planche : les quatre nappes dans l'ordre du générateur (principale puis
        # secondaire, en bas puis en haut) — celui de l'écran, MO.ordre_faces
        par_cle = {v["cle"]: v for v in rs["verifications"]}
        for v_pdf, f in zip(sec["verifs"][1:5], MO.ordre_faces(pl["R"]["principale"])):
            _verdict_site(v_pdf, par_cle[f], rs)
        if rs.get("joint"):
            # (une prédalle : le JOINT, lot 5 — dans le bloc de l'armature inférieure secondaire, la direction secondaire
            #  vérifiée deux fois : en pleine prédalle, puis au joint ; la planche garde ses deux colonnes)
            joindre(sec["verifs"][2], rs, pl["R"])
            joindre_sup(sec["verifs"][4], rs, pl["R"])      # (sa face supérieure, dans le bloc de la supérieure secondaire)
            if rs["grandeurs"][f"M_sup_{pl['R']['principale']}"] > 0:
                epaisseur_totale(sec["verifs"][3], AP.APPUI_REMPLI)
            hauteur_joint(sec, rs)
        sec["blocs"] = _Blocs(sec["blocs"])
        if pl["observations"]:
            sec["blocs"].observations = list(pl["observations"])
            sec["dessin"] = _hauteur_coupe(sec)
    return out


def observations_de(sec: Dict) -> List[str]:
    """Les observations d'une planche, où qu'elles soient écrites (sous les données, ou en fin de planche)."""
    textes = list(getattr(sec.get("blocs"), "observations", []) or [])
    for v in sec.get("verifs", []):
        if v.get("titre") == TITRE_OBSERVATIONS:
            textes += [it[-1] for it in v["items"] if it[0] in ("p", "pr")]
    return textes


# ------------------------------------------------------------------ le document
def document(etat: Dict, infos: Optional[Dict], chemin: str):
    """Le document construit (pas encore écrit) : la garde et les planches, comme ``generer_rapport_pdf`` — chaque
    planche en DEUX colonnes de calcul ; celle qui déborde se poursuit sur une page suivante, à la même mise en page,
    jamais une troisième colonne (le propriétaire, 14/11/2026 ; ``planche_suite`` du kit, la garde compte ses pages).
    Les observations d'une planche s'écrivent sous ses données ; quand la place manque, la coupe cède le juste
    nécessaire tant qu'elle garde COUPE_MIN (ses étiquettes ne se chevauchent pas), sinon elles passent en fin de
    planche. ``d.warnings`` : ce qui déborde encore ; ``d.replis`` : les planches dont les observations sont en fin de
    planche ; ``d.coupes_reduites`` : celles dont la coupe a cédé de la place."""
    from ndc_pdf import data as ND
    secs = sections(etat)
    doc_meta = ND.construire_doc(infos or {}, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    d = _style().build(chemin, sections=secs, doc=doc_meta)
    reduites, replis = 0, 0
    for sec in secs:
        manque = sec["blocs"].manque
        if not manque:
            continue
        if sec[CLE_HC] - manque - 1.0 >= coupe_min(sec):
            sec["coupe_h"] = sec[CLE_HC] - manque - 1.0
            reduites += 1
        else:
            _observations_en_colonnes(sec)
            replis += 1
    if reduites or replis:
        d = _style().build(chemin, sections=secs, doc=doc_meta)
        for sec in secs:                 # (une coupe réduite fait toujours la place : par sûreté, le repli)
            if sec["blocs"].manque and sec["blocs"].observations:
                _observations_en_colonnes(sec)
                replis += 1
                d = _style().build(chemin, sections=secs, doc=doc_meta)
    d.replis, d.coupes_reduites = replis, reduites
    return d


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    """La note PDF (octets) : garde A4 portrait + une planche A4 paysage par section (une page, ou plusieurs quand elle
    se poursuit). Ce qui déborderait encore (un texte plus haut qu'une colonne entière, le panneau de gauche) est
    REFUSÉ avec un message : ce qui sort de la page serait perdu sans un mot — jamais une note tronquée."""
    import tempfile
    fd, chemin = tempfile.mkstemp(suffix=".pdf", prefix="note_dalle_")
    os.close(fd)
    try:
        d = document(etat, infos, chemin)
        if d.warnings:
            raise ValueError("La note ne tient pas sur sa planche (" + " ; ".join(d.warnings) + ") : elle ne sort pas "
                             "tronquée.")
        d.save()
        with open(chemin, "rb") as f:
            return f.read()
    finally:
        try:
            os.remove(chemin)
        except OSError:
            pass


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    """Le fichier à télécharger : {"nom", "type": "application/pdf", "base64"} (le routeur le contrôle). ``infos`` :
    {nom, chantier, indice, date} de la note du site → la page de garde (projet, partie, indice, date)."""
    infos = dict(infos or {})
    nom = str(infos.get("nom") or "").strip() or (etat["dalles"][0].get("nom") or "Dalles")
    chantier = str(infos.get("chantier") or "").strip()
    doc = {"nom_projet": chantier or nom, "partie": nom if chantier else PARTIE,
           "indice": str(infos.get("indice") or "A"), "date": str(infos.get("date") or "")}
    octets = pdf(copy.deepcopy(etat), doc)
    from . import commun as C
    return {"nom": C.nom_fichier(f"Note de calcul - {nom}", "pdf"), "type": "application/pdf",
            "base64": base64.b64encode(octets).decode("ascii")}
