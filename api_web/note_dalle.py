# -*- coding: utf-8 -*-
"""La NOTE DE CALCUL PDF du module « Dalles béton armé » sur le site — les deux types, Dalle CSP et Prédalle + dalle CSP
(décision de l'ingénieur du 09/11/2026, S4 : la note se fait SUR LE SITE et dit les chiffres du site).

Le calcul est celui du MOTEUR du site (``api_web/dalle._calculer`` : le moteur du type, sur les positions du site), fait
UNE fois : ce fichier le donne à la planche du kit (``ndc_pdf.data.construire_sections_dalle``) sous les noms qu'elle lit
(``planche``), puis la complète de ce que le site sait en plus.

LES AXES. Le site pose les nappes l'une sur l'autre (api_web/dalle_positions.py : la direction secondaire, base et
renforts, sur la principale ; la règle de pose de la prédalle) et en fait l'axe de calcul (jeu de pose, arrondi :
beton/position.py). La planche lit ces axes-là, ceux du moteur, et le centre de gravité imposé avec eux.

(29/12/2026, migration vers le seul site, étape 5) Jusqu'ici la planche était calculée une SECONDE fois, par le
générateur de l'ancien écran (``modules/export_pdf_dalle.py``, sur des valeurs traduites : chaque axe du site lui passait
comme une distance saisie), et chaque note comparait les deux calculs avant de sortir (``ecarts`` : un écart levait). Le
second calcul est retiré, et ce contrôle avec lui : il n'y a plus qu'un calcul (``docs/site/MIGRATION_ETAPE_5.md``).

CE QUE LE SITE AJOUTE À LA PLANCHE (le kit ne le sait pas) :
- l'ÉTAT : « Données incomplètes » pour une section sans aucun effort (jamais « Vérifié »), « Non vérifié » / « Vérifié »
  sinon — l'état de l'écran (api_web/plaque_compact.etat_bloc) ;
- les NIVEAUX DESSINÉS de la coupe : les positions RÉELLES du site (le kit écarte deux axes trop proches pour
  le dessin — ``_coupe_dalle_depuis_R._niveaux``) ; chaque couche est dessinée là où elle est posée, comme sur la coupe
  de l'écran (règle du 13/11/2026 : le jeu de pose et l'arrondi n'entrent que dans le calcul) ;
- le VERDICT d'une nappe non conforme alors que A_s ≥ A_s,néc : acier excessif (A_s > A_s,max) ou d utile ≤ 0 — le
  kit y écrirait « A_s < A_s,requise », qui est faux ;
- les OBSERVATIONS : les avertissements que l'écran affiche sous la section (enrobage nul lu 3 cm, nappes au même
  niveau par un axe saisi, base hors de la prédalle, couches croisées sur la prédalle, d utile ≤ 0) et, une fois par
  dalle, le périmètre d'une prédalle (ce qui n'est PAS vérifié) — les textes mêmes de l'écran, sans leur balisage ;
  écrites sous les données du panneau de gauche (la coupe cède, s'il le faut, le juste nécessaire sans descendre sous
  ``coupe_min``), sinon en fin de planche ;
- la SUITE d'une planche qui déborde ses deux colonnes : une page suivante, à la même mise en page — jamais une troisième
  colonne (le propriétaire, 14/11/2026 : « il ne faut pas que tu me crées une troisième colonne qui est moche » ;
  ``planche_suite`` du kit). La dalle, la prédalle et la poutre (api_web/note_poutre.py) ont la même planche.

Plusieurs dalles : une note, une planche par section, dans l'ordre des dalles, réunies dans un seul document.
"""
import base64
import copy
import html
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from beton.dalle import entree as EN
from beton.dalle import moteur as MO

from . import dalle_predalle as AP

ETAT_INCOMPLET = "Données incomplètes"
PARTIE = "Dalles en béton armé"
# les grandeurs que la planche du kit lit : celles qui portent le même nom dans le moteur (``rs["grandeurs"]``), celles
# que le kit nomme autrement (son nom : celui du moteur), et celles de chaque nappe (« As_req_inf » ← « As_req_inf_x »)
MEMES_NOMS = ("beton", "fck", "alpha_b", "fctm", "fyk", "fyd", "gamma_s", "mu", "b", "h", "V", "principale", "As_min_ec",
              "As_min_plancher", "As_max")
NOMS_PLANCHE = {"enrob_beton": "enrobage_calcul", "M_max": "M_hauteur", "hmin": "hu_min", "e_cdg_gov": "yG_hauteur",
                "h_min_dalle": "h_min", "etat_h": "etat_hauteur"}
PAR_NAPPE = ("M", "As_req", "As_min", "As", "etat")
COTES = ("inf", "sup")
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
# les deux retouches du propriétaire (13/11/2026) sur la planche du kit : le symbole d'une ligne clé-valeur collé à
# sa valeur (``Style.sym_col_v`` : 1.0, au lieu de 0,52 de la colonne) ; les lignes d'une accolade sans alignement
# des « = » (``Style.cases_align``)
SYMBOLE_COLLE = 1.0
EGALITES_ALIGNEES = False


# ------------------------------------------------------------------ le calcul du moteur → la planche du kit
def titre_section(nom: str) -> str:
    """Le titre d'une planche : « Section A » ; un nom qui commence déjà par « section » est gardé tel quel. La règle de
    la note, que celle des poutres lit aussi (api_web/note_poutre.py)."""
    nom = str(nom)
    return nom if nom.strip().lower().startswith("section") else f"Section {nom}"


def planche(s: Dict, rs: Dict) -> Dict:
    """Les grandeurs d'une section sous les noms que la planche du kit lit (le « R » de
    ``ndc_pdf.data.construire_sections_dalle``) : celles du MOTEUR (``rs`` : une section de ``api_web/dalle._calculer``),
    telles quelles — rien n'est recalculé. Une prédalle : la planche est celle de la PLEINE prédalle (les grandeurs du
    moteur des dalles, que le joint ne change pas ; son statut d'avant le joint, ``pleine_predalle``) — le joint, lot 5,
    est ajouté par ``joindre``. ``s`` : la section de l'état, pour la désignation de treillis que chaque couche garde
    (« des » : avec le type, Ø, l'espacement et l'axe, elle dit si les deux directions sont identiques — un seul schéma)."""
    g = rs["grandeurs"]

    def nappe(f):
        face = rs["faces"][f]
        return {"As_pm": face["As_pm"], "e_cdg": face["yG"], "detail": face["libelle"],
                "couches": [{"typ": c["type"], "des": c0["treillis"], "d": c["d"], "esp": c["esp"], "n": c["n"],
                             "As_pm": c["As_pm"], "e": c["e"], "valeur": c["valeur"]}
                            for c0, c in zip(s["faces"][f]["couches"], face["couches"], strict=True)]}
    R = {k: g[k] for k in MEMES_NOMS}
    R.update({k: g[m] for k, m in NOMS_PLANCHE.items()})
    R["dirs"] = {dk: {**{f"geo_{cote}": nappe(f"{cote}_{dk}") for cote in COTES},
                      **{f"{k}_{cote}": g[f"{k}_{cote}_{dk}"] for k in PAR_NAPPE for cote in COTES},
                      "di": g[f"d_inf_{dk}"], "ds": g[f"d_sup_{dk}"]} for dk in EN.DIRECTIONS}
    R.update(h_pre=g.get("h_pre", 0.0), etat_global=rs.get("pleine_predalle", rs)["statut"], shear=None)
    if g["V"] > 0:
        R["shear"] = {"tau": g["tau"], "tau_adm": g["tau_adm"], "etat_tau": g["etat_tau"], "V": g["V"]}
    return R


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


# ------------------------------------------------------------------ les planches
def resultats(etat: Dict) -> List[Dict]:
    """Les planches de la note (les payloads de ``ndc_pdf.data.construire_sections_dalle``), une par section de chaque
    dalle : les grandeurs du moteur (``planche``) et ce que l'écran dit (« site » : la section calculée par le moteur du
    site, l'état, les observations). Une section que le calcul ne rendrait pas : ValueError (``strict``) — jamais une
    note à laquelle il manque une planche."""
    from . import dalle as DL
    out = []
    for d in etat["dalles"]:
        r = DL._calculer(d)
        for i, (s, rs) in enumerate(zip(d["sections"], r["sections"], strict=True)):
            out.append({"dalle": str(d["nom"]), "section": titre_section(s["nom"]), "R": planche(s, rs), "site": rs,
                        "etat_label": etat_label(rs), "observations": observations(d, r, i)})
    return out


def _niveaux_reels(coupe: Dict, R: Dict, rs: Dict) -> None:
    """Les niveaux dessinés de la coupe = les positions RÉELLES des couches (mm, depuis la face : la règle du
    13/11/2026, beton/position.py — le dessin montre les barres là où elles sont posées ; le jeu de pose et l'arrondi
    n'entrent que dans le calcul), couche par couche, lues dans le résultat du SITE ``rs`` — dans l'ordre des schémas
    du kit (la direction principale, puis la secondaire ; une seule quand elles sont identiques)."""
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
    (``v_pdf``, dans la forme du kit : ``ndc_pdf.data._verif_armatures_dalle``) — la direction secondaire vérifiée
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
    prédalle (``planche``) ; aucun chiffre ne change."""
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
    """Le style de la note : celui du kit (``ndc_pdf.styles.Encre`` : la palette, deux colonnes de calcul), dont
    une planche qui déborde se POURSUIT sur une page suivante (``planche_suite`` du kit — jamais une troisième colonne,
    le propriétaire, 14/11/2026), et dont les DONNÉES du panneau de gauche (``_data``) sont suivies des observations de
    l'écran, quand la planche en a (``_Blocs.observations``) et que la place, sous les données, les contient ; sinon la
    place qui manque est notée (``_Blocs.manque``) et rien n'est écrit — ``document`` fait alors de la place (la coupe
    moins haute) ou reporte les observations en fin de planche. Hériter du style est l'extension du kit : il ne change
    pas."""
    from ndc_pdf.styles import Encre

    class StyleNote(Encre):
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
    return StyleNote()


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
        # les vérifications 2 à 5 de la planche : les quatre nappes dans l'ordre du kit (principale puis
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
    """Le document construit (pas encore écrit) : la garde et les planches — chaque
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
