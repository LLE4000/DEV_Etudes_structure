# -*- coding: utf-8 -*-
"""La BIBLIOTHÈQUE ACIER du site (docs/site/BIBLIOTHEQUES.md § 2.3, lot BIB5) : le gabarit de la Bibliothèque Béton
armé — le menu des rubriques à gauche ; la barre de paramètres, LE TABLEAU, la bande de la valeur retenue et les
sources à droite ; la fiche (« Pourquoi ? ») dans un volet ; l'adresse ``?rubrique=…&…`` qui garde l'état — et trois
rubriques :

- « Profilés » : le CATALOGUE DES PROFILÉS (familles, recherche, séries courantes, filtres numériques, tri, colonnes,
  lignes ; le profilé ouvert : sa vignette et ses propriétés dans la bande, sa section dessinée à l'échelle, toutes
  ses propriétés et leurs formules dans la fiche). RIEN n'y est refait : la liste, les colonnes visibles, les valeurs
  écrites, le plus léger, les raisons d'un tableau vide, les formules sont celles du module « Catalogue des profilés »
  (api_web/catalogue.py, qui les tient de acier/profiles/consultation.py, extrait mot pour mot de l'écran Streamlit) ;
  les nombres viennent de acier/donnees/profiles.json ; le dessin est celui du catalogue (api_web/dessin_catalogue.py).
- « Nuances » : les aciers de construction de la bibliothèque des assemblages (acier/donnees/bibliotheques.json : leur
  nom et β_w) lus dans LA table du site, acier/materiaux.py (NBN EN 1993-1-1 ANB:2018, 3.2.1(1) : option a ; tableaux
  3.3 à 3.12 ANB) : la ligne de l'ANB, f_y palier par palier jusqu'à la borne des modules (normes.T_MAX_TABLEAU),
  f_u ; E et ε par le moteur du flambement (acier/flambement/normes.py) ; f_vw,d par acier/resistances.py.
- « Boulons » : les boulons et leurs classes tels que les assemblages les lisent (bibliotheques.json : d, d_0, A, A_s,
  d_m, d_w ; f_yb, f_ub, α_v) ; F_t,Rd et F_v,Rd par acier/resistances.py (les fonctions des moteurs d'assemblage).

Aucune valeur n'est écrite ici (R2, R3) : ce fichier CHOISIT parmi ce que les moteurs nomment et MET EN FORME. Les
briques HTML et la relecture des paramètres sont celles de la Bibliothèque Béton armé (api_web/biblio_beton.py : une
source). Comme elle, ce fichier n'est pas un module du registre (ni MODULE : une consultation n'est pas une note) ; le
routeur l'appelle par l'action « consulter » (api_web/routeur.py, BIBLIOTHEQUES), la page bibliotheque-acier
(site/web/construire.py, page_bibliotheque) le pose par js/bibliotheque.js et js/biblio.js.

    consulter(rubrique, params, hote="page") → {rubrique, titre, barre, tableau, bande, pourquoi, sources, fiche,
                                                  params, message, bibliotheque}

Les paramètres illisibles reprennent leur défaut et ``message`` le dit ; tout texte venu des paramètres (la recherche,
un nom de profilé) est échappé.
"""
from typing import Dict, List, Optional, Sequence, Tuple

from acier import bibliotheques as BQ
from acier import materiaux as MA
from acier import resistances as RS
from acier.flambement import normes as NO
from acier.soudures import criteres as CR

from . import biblio_beton as BB
from . import biblio_profils as BP
from . import commun as C

BIBLIOTHEQUE = "acier"
TITRE = "Bibliothèque Acier"
PAGE = "bibliotheque-acier"
VERSION = "2026-12-01"       # la date des données de la bibliothèque : une fiche figée dit quel moteur l'a rendue
#                              (01/12/2026 : les cinq IPE 750 du catalogue, r = 20 mm — docs/validation/profiles_ipe750_2026-12-01.md)
# (clé, titre du menu, sous-titre du menu, icône)
RUBRIQUES = (
    ("profils", "Profilés", "Le catalogue des profilés", "profil-i"),
    ("nuances", "Nuances", "Aciers de construction", "courbe-contrainte"),
    ("boulons", "Boulons", "Dimensions et classes", "boulon-hexagonal"),
)
CLES = tuple(r[0] for r in RUBRIQUES)
NOMS = {r[0]: r[1] for r in RUBRIQUES}
RUBRIQUE_DEFAUT = "profils"
HOTES = BB.HOTES
NBSP = C.NBSP
Lecture = BB.Lecture


def _fiche(titre: str, symbole: str, valeur, unite: str, params: Dict, termes: Sequence[Dict], sources: Sequence[str],
           avertissements: Sequence[str] = (), texte: str = "", phrase: str = "", nd: int = 2) -> Dict:
    """La fiche figée de la rubrique (le même format que celle de la Bibliothèque Béton armé, api_web/fiches.py la
    relirait), signée par CETTE bibliothèque."""
    f = BB._fiche(titre, symbole, valeur, unite, params, termes, sources, None, avertissements, texte=texte, phrase=phrase, nd=nd)
    f["moteur"] = f"{TITRE} {VERSION}"
    return f


def _bande(valeur: str, unite: str, symbole_html: str, nom: str, phrase: str, avert: Sequence[str] = (), devant: str = "",
           apres: str = "", bouton: Tuple[str, str] = ("lightbulb", "Pourquoi ?")) -> str:
    """La bande sous le tableau (la forme de celle du béton) : la valeur retenue en grand, son symbole et son nom, la
    phrase, les avertissements, le bouton qui ouvre la fiche. ``devant`` : ce qui précède la valeur (la vignette d'un
    profilé) ; ``apres`` : une ligne sous la valeur (le plus léger qui satisfait les filtres). Une consultation de
    l'acier n'écrit rien dans une note : ni « Inclure », ni « Utiliser cette valeur »."""
    av = "".join(f'<div class="bib-av">{C.icon("triangle-alert")}<span>{a}</span></div>' for a in avert)
    ic, lib = bouton
    return (f'<div class="bib-bande-v">{devant}<b class="bib-val">{valeur}<small>{unite}</small></b>'
            f'<div class="bib-bande-t"><span class="bib-sym">{symbole_html}</span><span class="bib-nom">{nom}</span>'
            f'<span class="bib-phr">{phrase}</span></div></div>'
            f'<div class="bib-bande-b"><button type="button" class="btn" data-pourquoi="1">{C.icon(ic)}<span>{lib}</span></button></div>{apres}{av}')


def _bloc(libelle: str, controle: str, aide: str = "") -> str:
    """Un paramètre fait de PLUSIEURS boutons (pastilles, segments) : le paramètre de la barre du béton
    (``BB._champ``), dans un ``<div>`` — un ``<label>`` renverrait un clic sur son libellé (ou entre deux pastilles) au
    PREMIER bouton qu'il contient, qui changerait la valeur sans qu'on l'ait visé."""
    h = BB._champ("", libelle, controle, aide)
    assert h.startswith("<label") and h.endswith("</label>")
    return "<div" + h[len("<label"):-len("</label>")] + "</div>"


def _tete_fiche(titre: str, sous: str) -> str:
    return (f'<div class="bib-pq-h"><div><b>{titre}</b><span>{sous}</span></div>'
            f'<button type="button" class="btn icon ghost" data-fermer-pourquoi="1" aria-label="Fermer">{C.icon("x")}</button></div>')


# ================================================================================================ 1 · profilés
# La rubrique vit dans api_web/biblio_profils.py (refonte du 01/12/2026 : barre compacte, aperçu du profilé, fiche
# agrandie) ; ses noms restent lisibles ici, où le routeur et les tests les cherchent.
_r_profils = BP.rendre
_lire_profils = BP._lire_profils
RECHERCHE_MAX, AUCUNE = BP.RECHERCHE_MAX, BP.AUCUNE


# ================================================================================================ 2 · nuances
# LA table des aciers du site (acier/materiaux.py) : NBN EN 1993-1-1 ANB:2018, 3.2.1(1) — l'option a, seule admise ;
# tableaux 3.3 à 3.12 ANB. La rubrique montre les produits LAMINÉS (profilés, plats, tôles : EN 10025-2 et -3) des
# nuances de la bibliothèque des assemblages (acier/donnees/bibliotheques.json, qui n'en garde que le nom et β_w), et
# les paliers de f_y jusqu'à acier/flambement/normes.T_MAX_TABLEAU, la borne du domaine des modules Flambement et
# Barres : au-delà, les tableaux de l'ANB continuent (les Assemblages, les Soudures et les Garde-corps les lisent
# jusqu'au bout, acier/bibliotheques.acier), la rubrique s'arrête.
REGLE_ANB = "NBN EN 1993-1-1 ANB:2018, 3.2.1(1) : option a ; tableaux 3.3 à 3.12 ANB"
# la phrase des sources sur la borne de la rubrique ({t} : normes.T_MAX_TABLEAU) — elle ne parle que des modules qui
# s'arrêtent là ; les autres lisent les tableaux de l'ANB jusqu'au bout
PHRASE_BORNE = ("Au-delà de {t} mm, les tableaux de l'ANB continuent ; la rubrique s'arrête à {t} mm, la borne des modules "
                "Flambement et Barres.")
PRODUIT = "lamine"
NUANCE_DEFAUT = "S355"          # la nuance ouverte par défaut ; ses paliers donnent les colonnes du tableau
SOURCE_BQ = ("β_w (EN 1993-1-8 tableau 4.1) : acier/donnees/bibliotheques.json — la bibliothèque des moteurs d'assemblage, "
             "de soudure et de garde-corps (extraite du corrigé de référence, acier/bibliotheques.py), qui ne garde de chaque acier "
             "que son nom et β_w")
SOURCE_NO = "E (EN 1993-1-1 §3.2.6) et ε = √(235 / f_y) (tableau 5.2) — acier/flambement/normes.py"
SOURCE_SOUDURE = ("EN 1993-1-8 §4.5.3.3 — f_vw,d = f_u / (√3 · β_w · γ_M2), acier/resistances.py ; γ_M2 de acier/soudures/criteres.py ; "
                  "f_u de l'épaisseur retenue")


def _symboles(sources: Sequence[str]) -> List[str]:
    """Les lignes de source (du texte : « f_vw,d », « γ_M2 ») écrites avec leurs indices."""
    return [C.symb_math(s) for s in sources]


def _th_haut(sym: str, unite: str, titre: str) -> str:
    """Un en-tête sur les deux rangées de l'en-tête (``BB._th``, haut de deux rangées)."""
    h = BB._th(sym, unite, titre)
    assert h.startswith("<th ")
    return '<th rowspan="2"' + h[len("<th"):]


def _paliers(nom: str, grandeur: str) -> List[Tuple[float, bool, str, float]]:
    """La ligne de l'ANB de ``nom`` (produit laminé) palier par palier : [(borne supérieure en mm, incluse, texte,
    valeur)] — MA.bornes, la fonction publique de la table du site (jamais sa structure interne). MA.HorsTable si la
    nuance n'y est pas."""
    return MA.bornes(nom, PRODUIT, grandeur)


def _palier_de(paliers: Sequence[Tuple[float, bool, str, float]], t: float) -> int:
    """Le rang du palier qui contient l'épaisseur ``t`` (mm), lu sur les bornes chiffrées (``_paliers``) : une borne
    incluse (« ≤ 16 ») contient t = 16, une borne exclue (« < 3 ») non. ValueError au-delà du dernier."""
    for i, (sup, incluse, _txt, _v) in enumerate(paliers):
        if t < sup or (incluse and t <= sup):
            return i
    raise ValueError(f"épaisseur {t:g} mm au-delà du dernier palier")


def _court(bas: float, sup: float, incluse: bool, premier: bool) -> str:
    """Un palier écrit court pour l'en-tête du tableau (« ≤ 16 », « 16–40 », « < 3 », « 3–100 ») : son texte entier est
    dans l'infobulle de l'en-tête, dans la barre et dans la justification."""
    return f"{'≤' if incluse else '<'} {sup:g}" if premier else f"{bas:g}–{sup:g}"


def _colonnes_nuances() -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, float]]]:
    """Les colonnes du tableau, lues sur la nuance par défaut : les paliers de f_y jusqu'à la borne des modules
    [(clé, texte, court)] — la clé est la borne supérieure du palier (« 40 » : 16 < t ≤ 40 mm) ; les paliers de f_u qui
    couvrent ces épaisseurs [(texte, court, une épaisseur du palier en mm)]."""
    t_max = NO.T_MAX_TABLEAU
    fy, fu, bas = [], [], 0.0
    for sup, inc, txt, _v in _paliers(NUANCE_DEFAUT, "fy"):
        if sup > t_max:
            break
        fy.append((f"{sup:g}", txt.removesuffix(" mm"), _court(bas, sup, inc, not fy)))
        bas = sup
    bas = 0.0
    for sup, inc, txt, _v in _paliers(NUANCE_DEFAUT, "fu"):
        fu.append((txt.removesuffix(" mm"), _court(bas, sup, inc, not fu), (bas + sup) / 2))   # (lu au MILIEU du palier)
        bas = sup
        if sup >= t_max:
            break
    return fy, fu


def _lire_nuance(nom: str, t: float, fy_cles: Sequence[str], fu_t: Sequence[float]) -> Optional[Dict]:
    """Ce que la rubrique montre d'une nuance, lu dans la table du site pour l'épaisseur retenue ``t`` (mm) : None si
    la nuance n'y est pas (aucune valeur inventée)."""
    try:
        pal_fu = _paliers(nom, "fu")
        sup0 = pal_fu[0][0]
        return {"ligne": MA.ligne(nom, PRODUIT), "fy": MA.fy(nom, t, PRODUIT), "fu": MA.fu(nom, t, PRODUIT),
                "fy_cols": [MA.fy(nom, float(k), PRODUIT) for k in fy_cles], "fu_cols": [MA.fu(nom, x, PRODUIT) for x in fu_t],
                "src_fy": MA.source(nom, t, PRODUIT, "fy"), "src_fu": MA.source(nom, t, PRODUIT, "fu"),
                # le palier de f_u de l'épaisseur retenue (son texte : MA.bornes) ; le premier palier (« t < 3 mm »), sa
                # valeur et SA référence imprimée par MA.source, lue au milieu du palier
                "fu_palier": _palier_de(pal_fu, t), "fu_txt": pal_fu[_palier_de(pal_fu, t)][2],
                "fu_mince": (pal_fu[0][2], pal_fu[0][3]), "src_fu_mince": MA.source(nom, sup0 / 2.0, PRODUIT, "fu"),
                "bw": float(BQ.find(BQ.DB["aciers"], nom)["bw"])}
    except MA.HorsTable:
        return None


def _nom_contredit(nom: str, lg: Dict[str, str]) -> bool:
    """Le nom d'une nuance contredit-il sa ligne de l'ANB ? « S355 N/NL » et « S460 N/NL » désignent les sous-nuances N
    et NL de l'EN 10025-3 (mêmes R_eH et R_m) : leur nom commence par la désignation de leur ligne (S355N, S460N) — non.
    « S355 (fu 490) », lu sur la ligne S355JR (f_u = 470), porte dans son nom une valeur qui n'est pas la sienne — oui :
    seul ce nom-là appelle l'avertissement (nom des notes enregistrées, gardé tel quel)."""
    return nom in MA.ALIAS and not nom.replace(" ", "").startswith(lg["designation"])


def _lignes_anb(noms: Sequence[str]) -> str:
    """Les lignes de l'ANB des nuances de la rubrique, tableau par tableau (« tableau 3.3 ANB, EN 10025-2:2004 : S235JR,
    S275JR, S355JR »), dans l'ordre de la bibliothèque."""
    par: Dict[Tuple[str, str], List[str]] = {}
    for n in noms:
        try:
            lg = MA.ligne(n, PRODUIT)
        except MA.HorsTable:
            continue
        des = par.setdefault((lg["tableau"], lg["norme"]), [])
        if lg["designation"] not in des:
            des.append(lg["designation"])
    return " ; ".join(f"tableau {tab}, {norme} : {', '.join(des)}" for (tab, norme), des in par.items())


def _r_nuances(params: Dict, hote: str) -> Dict:
    L = Lecture(params)
    aciers = BQ.DB["aciers"]
    noms = [a["n"] for a in aciers]
    fy_cols, fu_cols = _colonnes_nuances()
    paliers = {k: txt for k, txt, _ in fy_cols}
    nuance = L.choix("nuance", noms, NUANCE_DEFAUT)
    # (la clé d'un palier est sa borne supérieure : une adresse d'avant le lot A, « epaisseur=40 » ou « 80 », ouvre le
    #  palier qui finit là — le plus défavorable de l'ancienne colonne)
    ep = L.choix("epaisseur", tuple(paliers), fy_cols[0][0])
    p = L.out
    t = float(ep)
    lus = {n: _lire_nuance(n, t, tuple(paliers), [x for _, _, x in fu_cols]) for n in noms}
    a = lus[nuance]
    fy = a["fy"] if a else None
    # le palier de f_u qui contient l'épaisseur retenue (celui de f_vw,d) : la colonne allumée, lue sur les bornes des
    # paliers de la nuance qui donne les colonnes (jamais sur le texte de la référence imprimée)
    ref = lus.get(NUANCE_DEFAUT)
    j_fu = ref["fu_palier"] if ref and ref["fu_palier"] < len(fu_cols) else None
    # (les libellés d'épaisseur portent « < » : échappés là où ils entrent dans le HTML — relecture BIB5)
    barre = BB._barre(BB._champ("nuance", "Nuance", BB._select("nuance", nuance, [(n, n) for n in noms]))
                      + _bloc("Épaisseur (mm)", BB._segments("epaisseur", ep, [(k, C.esc(txt)) for k, txt, _ in fy_cols]),
                              f"f_y selon l'épaisseur nominale de la paroi — {REGLE_ANB}"))
    # l'en-tête sur deux rangées (celui des Sections de la Bibliothèque Béton armé) : les paliers écrits court, leur texte
    # entier en infobulle ; la désignation de la ligne de l'ANB sous le nom de chaque nuance. Après β_w, la colonne ε
    # (comme avant le lot A), qui suit le palier retenu : ε = √(235 / f_y) de ce palier. f_vw,d reste dans la bande, la
    # fiche et la justification (il n'était pas au tableau avant le lot A).
    court_ep = next(c for k, _, c in fy_cols if k == ep)
    th1 = ('<tr class="r1"><th class="nm" rowspan="2">Nuance<span class="u">désignation</span></th>'
           f'<th colspan="{len(fy_cols)}" title="{C.esc("R_eH minimale selon l’épaisseur nominale t — " + REGLE_ANB)}">f<sub>y</sub> · MPa · t (mm)</th>'
           f'<th colspan="{len(fu_cols)}" title="{C.esc("R_m minimale selon l’épaisseur nominale t — " + REGLE_ANB)}">f<sub>u</sub> · MPa · t (mm)</th>'
           + _th_haut("β_w", "", "facteur de corrélation des soudures d'angle (EN 1993-1-8 tableau 4.1) — bibliotheques.json")
           + _th_haut("ε", court_ep, f"√(235 / f_y), f_y du palier retenu ({paliers[ep]} mm) — EN 1993-1-1 tableau 5.2, acier/flambement/normes.py")
           + "</tr>")
    th2 = ('<tr class="r2">' + "".join(f'<th class="k{" on" if k == ep else ""}" title="{C.esc(txt)} mm"><b>{C.esc(c)}</b></th>' for k, txt, c in fy_cols)
           + "".join(f'<th class="k{" on" if j == j_fu else ""}" title="{C.esc(txt)} mm"><b>{C.esc(c)}</b></th>' for j, (txt, c, _) in enumerate(fu_cols)) + "</tr>")
    corps = ""
    for n in noms:
        x = lus[n]
        on = ' class="on"' if n == nuance else ""
        if x is None:
            vide = BB._td("—", {"nuance": n}, "vide", "nuance absente de la table du site (acier/materiaux.py)")
            corps += f'<tr{on}><th class="nm">{C.esc(n)}</th>{vide * (len(fy_cols) + len(fu_cols) + 2)}</tr>'
            continue
        lg = x["ligne"]
        cases = "".join(BB._td(C.fr(v, 0), {"nuance": n, "epaisseur": k}, "cur" if (n == nuance and k == ep) else ("col" if k == ep else ""))
                        for (k, _, _), v in zip(fy_cols, x["fy_cols"]))
        cases += "".join(BB._td(C.fr(v, 0), {"nuance": n}, "col" if j == j_fu else "") for j, v in enumerate(x["fu_cols"]))
        cases += BB._td(C.fr(x["bw"], 2), {"nuance": n}) + BB._td(C.fr(NO.epsilon(x["fy"]), 2), {"nuance": n})
        titre = f'tableau {lg["tableau"]} ({lg["norme"]}), {lg["designation"]}'
        corps += f'<tr{on}><th class="nm" title="{C.esc(titre)}">{C.esc(n)}<br><small>{C.esc(lg["designation"])}</small></th>{cases}</tr>'
    tableau = BB._tableau(th1 + th2, corps, "bib-nuances")
    avert = []
    if a is None:
        avert.append(f"{C.esc(nuance)} : nuance absente de la table du site (acier/materiaux.py) — aucune valeur n'est inventée.")
    elif _nom_contredit(nuance, a["ligne"]):
        lg = a["ligne"]
        avert.append(f"« {C.esc(nuance)} » : nom des notes enregistrées, gardé tel quel ; la table du site le lit sur la ligne "
                     f"{C.esc(lg['designation'])} du tableau {C.esc(lg['tableau'])} ({C.esc(lg['norme'])}) : f<sub>u</sub> = {C.fr(a['fu'], 0)}{NBSP}MPa "
                     f"pour {C.esc(a['fu_txt'])}.")
    sources = [f"{REGLE_ANB} — f_y et f_u selon l'épaisseur nominale, acier/materiaux.py (la table du site), produits laminés : "
               f"{_lignes_anb(noms)}. " + PHRASE_BORNE.format(t=C.fr(NO.T_MAX_TABLEAU, 0)),
               SOURCE_BQ, SOURCE_NO, SOURCE_SOUDURE]
    if a is not None:
        lg = a["ligne"]
        fvw = RS.fvw_d(a["fu"], a["bw"], CR.GAMMA_M2)
        termes = [
            {"symbole": "f_y", "nom": "LIMITE D'ÉLASTICITÉ", "valeur": a["fy"], "unite": "MPa", "regle": a["src_fy"] + " — acier/materiaux.py"},
            {"symbole": "f_u", "nom": "résistance à la traction (épaisseur retenue)", "valeur": a["fu"], "unite": "MPa", "regle": a["src_fu"] + " — acier/materiaux.py"},
        ]
        mince_txt, mince_v = a["fu_mince"]
        if a["fu_palier"] != 0:          # l'épaisseur retenue n'est pas dans le premier palier de f_u : il est dit à part
            termes.append({"symbole": "f_u", "nom": f"résistance à la traction ({mince_txt})", "valeur": mince_v, "unite": "MPa",
                           "regle": a["src_fu_mince"] + " — acier/materiaux.py"})
        termes += [
            {"symbole": "β_w", "nom": "facteur de corrélation des soudures d'angle", "valeur": a["bw"], "unite": "", "regle": "EN 1993-1-8 tableau 4.1 — bibliotheques.json"},
            {"symbole": "E", "nom": "module d'élasticité", "valeur": NO.E_ACIER, "unite": "MPa", "regle": "EN 1993-1-1 §3.2.6 — acier/flambement/normes.py"},
            {"symbole": "ε", "nom": "coefficient des classes de section", "valeur": NO.epsilon(a["fy"]), "unite": "", "regle": f"√(235 / f_y) = √(235 / {C.fr(a['fy'], 0)}) — tableau 5.2"},
            {"symbole": "γ_M2", "nom": "coefficient partiel des assemblages", "valeur": CR.GAMMA_M2, "unite": "", "regle": "ANB — acier/soudures/criteres.py"},
            {"symbole": "f_vw,d", "nom": "résistance de calcul au cisaillement d'un cordon", "valeur": fvw, "unite": "MPa",
             "regle": f"f_u / (√3 · β_w · γ_M2) = {C.fr(a['fu'], 0)} / (√3 · {C.nb(a['bw'], 2)} · {C.nb(CR.GAMMA_M2, 2)}) — EN 1993-1-8 §4.5.3.3"},
        ]
        # un autre nom de la même ligne (« S355 N/NL » : S355N) le dit simplement, sans avertissement
        ligne_txt = (f"lu sur la ligne {C.esc(lg['designation'])} du tableau {C.esc(lg['tableau'])}" if nuance in MA.ALIAS and not _nom_contredit(nuance, lg)
                     else f"{C.esc(lg['designation'])}, tableau {C.esc(lg['tableau'])}")
        phrase = (f"{C.esc(nuance)} · {ligne_txt} · {C.esc(paliers[ep])} mm · "
                  f"f<sub>u</sub> = {C.fr(a['fu'], 0)}{NBSP}MPa · β<sub>w</sub> = {C.fr(a['bw'], 2)} · ε = {C.fr(NO.epsilon(a['fy']), 2)}")
    else:
        termes = [{"symbole": "f_y", "nom": "LIMITE D'ÉLASTICITÉ", "valeur": "—", "unite": "MPa", "regle": "nuance absente de la table du site"}]
        phrase = f"{C.esc(nuance)} · {C.esc(paliers[ep])} mm"
    val = C.fr(fy, 0) if fy is not None else "—"
    return {"titre": "Nuances d'acier", "barre": barre, "tableau": tableau,
            "bande": _bande(val, "MPa", "f<sub>y</sub>", "limite d'élasticité", phrase, avert),
            "pourquoi": BB._pourquoi(f"Acier {C.esc(nuance)}", f"{REGLE_ANB} ; EN 1993-1-8 §4.5.3", termes, _symboles(sources), avert),
            "sources": BB._sources(*_symboles(sources)),
            "fiche": _fiche(f"Acier {nuance}", "f_y", fy, "MPa", p, termes, [BB._texte_brut(s) for s in sources], avert, texte=val, phrase=phrase),
            "params": p, "message": L.message()}


# ================================================================================================ 3 · boulons
VUES_BOULONS = (("boulons", "Boulons"), ("classes", "Classes"))
SOURCE_RS = ("EN 1993-1-8 tableau 3.4 — F_t,Rd = 0,9 · f_ub · A_s / γ_M2, F_v,Rd = α_v · f_ub · A_s / γ_M2 par plan dans le filetage : "
             "acier/resistances.py (les fonctions des moteurs d'assemblage) ; γ_M2 de acier/soudures/criteres.py")


def _r_boulons(params: Dict, hote: str) -> Dict:
    L = Lecture(params)
    bl, cl = BQ.DB["boulons"], BQ.DB["classes"]
    boulon = L.choix("boulon", [b["n"] for b in bl], "M16")
    classe = L.choix("classe", [c["n"] for c in cl], "8.8")
    vue = L.choix("vue", tuple(k for k, _ in VUES_BOULONS), "boulons")
    p = L.out
    b, c = BQ.find(bl, boulon), BQ.find(cl, classe)
    g = CR.GAMMA_M2

    def ft(x):
        return RS.Ft_Rd(float(c["fub"]), float(x["As"]), g)

    def fv(x):
        return RS.Fv_Rd(float(c["av"]), float(c["fub"]), float(x["As"]), g)
    barre = BB._barre(BB._champ("boulon", "Boulon", BB._select("boulon", boulon, [(x["n"], x["n"]) for x in bl]))
                      + _bloc("Classe", BB._segments("classe", classe, [(x["n"], x["n"]) for x in cl]))
                      + _bloc("Tableau", BB._segments("vue", vue, VUES_BOULONS)))
    if vue == "boulons":
        th = ('<tr><th class="nm">Boulon</th>' + BB._th("d", "mm", "diamètre nominal") + BB._th("d_0", "mm", "diamètre du trou")
              + BB._th("A", "mm²", "section de la tige lisse") + BB._th("A_s", "mm²", "section résistante dans le filetage")
              + BB._th("d_m", "mm", "diamètre moyen de la tête ou de l'écrou (poinçonnement)") + BB._th("d_w", "mm", "diamètre de la rondelle")
              + BB._th("F_t,Rd", f"kN · {classe}", f"traction, classe {classe}, γ_M2 = {C.nb(g, 2)}")
              + BB._th("F_v,Rd", f"kN · {classe}", f"cisaillement par plan dans le filetage, classe {classe}, γ_M2 = {C.nb(g, 2)}") + "</tr>")
        corps = ""
        for x in bl:
            n = x["n"]
            on = ' class="on"' if n == boulon else ""
            sel = {"boulon": n}
            corps += (f'<tr{on}><th class="nm">{C.esc(n)}</th>{BB._td(C.fr(x["d"], 0), sel)}{BB._td(C.fr(x["d0"], 0), sel)}'
                      f'{BB._td(C.fr(x["A"], 1), sel)}{BB._td(C.fr(x["As"], 1), sel)}{BB._td(C.nb(x["dm"], 1), sel)}{BB._td(C.fr(x["dw"], 0), sel)}'
                      f'{BB._td(C.fr(ft(x), 1), sel)}{BB._td(C.fr(fv(x), 1), sel, "cur" if n == boulon else "")}</tr>')
        tableau = BB._tableau(th, corps, "bib-boulons")
        valeur, unite, sym, nom = C.fr(fv(b), 1), "kN", "F<sub>v,Rd</sub>", "résistance au cisaillement par plan (filetage)"
    else:
        th = ('<tr><th class="nm">Classe</th>' + BB._th("f_yb", "MPa", "limite d'élasticité du boulon") + BB._th("f_ub", "MPa", "résistance ultime du boulon")
              + BB._th("α_v", "", "coefficient du cisaillement dans le filetage (tableau 3.4)") + "</tr>")
        corps = ""
        for x in cl:
            n = x["n"]
            on = ' class="on"' if n == classe else ""
            sel = {"classe": n}
            corps += (f'<tr{on}><th class="nm">{C.esc(n)}</th>{BB._td(C.fr(x["fyb"], 0), sel)}{BB._td(C.fr(x["fub"], 0), sel, "cur" if n == classe else "")}'
                      f'{BB._td(C.nb(x["av"], 2), sel)}</tr>')
        tableau = BB._tableau(th, corps, "bib-classes bib-petit")
        valeur, unite, sym, nom = C.fr(c["fub"], 0), "MPa", "f<sub>ub</sub>", f"résistance ultime, classe {C.esc(classe)}"
    termes = [
        {"symbole": "d", "nom": "diamètre nominal", "valeur": float(b["d"]), "unite": "mm", "regle": "bibliotheques.json"},
        {"symbole": "d_0", "nom": "diamètre du trou", "valeur": float(b["d0"]), "unite": "mm", "regle": "bibliotheques.json"},
        {"symbole": "A_s", "nom": "section résistante dans le filetage", "valeur": float(b["As"]), "unite": "mm²", "regle": "bibliotheques.json"},
        {"symbole": "f_ub", "nom": f"résistance ultime, classe {classe}", "valeur": float(c["fub"]), "unite": "MPa", "regle": "bibliotheques.json"},
        {"symbole": "α_v", "nom": "coefficient du cisaillement dans le filetage", "valeur": float(c["av"]), "unite": "", "regle": "bibliotheques.json (tableau 3.4)"},
        {"symbole": "γ_M2", "nom": "coefficient partiel des assemblages", "valeur": g, "unite": "", "regle": "ANB — acier/soudures/criteres.py"},
        {"symbole": "F_t,Rd", "nom": "RÉSISTANCE À LA TRACTION", "valeur": ft(b), "unite": "kN",
         "regle": f"0,9 · f_ub · A_s / γ_M2 = 0,9 · {C.fr(c['fub'], 0)} · {C.nb(b['As'], 1)} / {C.nb(g, 2)} — tableau 3.4, acier/resistances.Ft_Rd"},
        {"symbole": "F_v,Rd", "nom": "RÉSISTANCE AU CISAILLEMENT PAR PLAN", "valeur": fv(b), "unite": "kN",
         "regle": f"α_v · f_ub · A_s / γ_M2 = {C.nb(c['av'], 2)} · {C.fr(c['fub'], 0)} · {C.nb(b['As'], 1)} / {C.nb(g, 2)} — tableau 3.4, acier/resistances.Fv_Rd"},
    ]
    sources = [SOURCE_BQ, SOURCE_RS]
    phrase = (f"{C.esc(boulon)} classe {C.esc(classe)} · F<sub>t,Rd</sub> = {C.fr(ft(b), 1)}{NBSP}kN · F<sub>v,Rd</sub> = {C.fr(fv(b), 1)}{NBSP}kN "
              f"(plan dans le filetage) · A<sub>s</sub> = {C.fr(b['As'], 1)}{NBSP}mm² · d<sub>0</sub> = {C.fr(b['d0'], 0)}{NBSP}mm")
    return {"titre": "Boulons", "barre": barre, "tableau": tableau,
            "bande": _bande(valeur, unite, sym, nom, phrase),
            "pourquoi": BB._pourquoi(f"Boulon {C.esc(boulon)} {C.esc(classe)}", "EN 1993-1-8 tableau 3.4", termes, _symboles(sources), nd=2),
            "sources": BB._sources(*_symboles(sources)),
            "fiche": _fiche(f"Boulon {boulon} {classe}", "F_v,Rd", fv(b), "kN", p, termes, [BB._texte_brut(s) for s in sources], texte=C.fr(fv(b), 1), phrase=phrase),
            "params": p, "message": L.message()}


# ================================================================================================ la porte
RENDUS = {"profils": _r_profils, "nuances": _r_nuances, "boulons": _r_boulons}


def consulter(rubrique: Optional[str], params: Optional[Dict], hote: str = "page") -> Dict:
    """La rubrique rendue pour ces paramètres (les absents prennent leur défaut, les illisibles aussi — ``message`` le
    dit) ; une rubrique inconnue ouvre la première. ``hote`` : « page » ou « note » (une note ne reçoit rien de
    l'acier : la bande est la même)."""
    if hote not in HOTES:
        raise ValueError(f"hôte inconnu : {hote!r} (page ou note)")
    r = rubrique if rubrique in RENDUS else RUBRIQUE_DEFAUT
    out = RENDUS[r](params if isinstance(params, dict) else {}, hote)
    out["rubrique"] = r
    out["bibliotheque"] = BIBLIOTHEQUE
    if rubrique is not None and rubrique != r:
        out["message"] = " ; ".join(m for m in (f"rubrique « {str(rubrique)[:40]} » inconnue : « {NOMS[r]} » ouverte", out.get("message")) if m)
    return out


def menu(actif: str = RUBRIQUE_DEFAUT) -> str:
    """Le menu des rubriques (la page le porte en dur, js/biblio.js allume l'entrée ouverte)."""
    return "".join(f'<button type="button" class="bib-m{" on" if k == actif else ""}" data-rubrique="{k}" aria-pressed="{"true" if k == actif else "false"}">'
                   f'{C.icon(ic)}<span class="bib-mt">{t}</span><span class="bib-ms">{st}</span></button>' for k, t, st, ic in RUBRIQUES)

